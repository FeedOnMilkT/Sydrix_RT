"""One model in the engine, as the calibrations measure it: runs the evaluation's probe
(tools/eval/eval_probe.cpp) with whatever graphs a measurement wants."""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path

for tools in ("bench", "eval"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / tools))
import texts  # noqa: E402
from common import REPO_ROOT, gpu_lock, headroom_option  # noqa: E402

PROBE = REPO_ROOT / "build/release/tools/eval/sydrix_eval_probe"
SCENARIOS = REPO_ROOT / "tools/eval/scenarios.json"
# A pause that lets the Neural Engine fall asleep (10 s).
PAUSE_S = 11.0
# What the engine says when not even a session has room.
NO_ROOM = "positions fit"
# What it says when other programs have taken the memory that the graphs need.
SCARCE = (
    "the Neural Engine's copy of weights needs",
    "the Neural Engine's surfaces needs",
    "under memory pressure",
)
# Until the system has the memory of a program that has ended.
SETTLE_S = 10.0
# Core ML keeps a compiled copy of every graph a program ever loaded, also of deleted candidates.
CORE_ML_CACHE = Path.home() / "Library/Caches" / PROBE.name / "com.apple.e5rt.e5bundlecache"


def chip_id() -> str:
    roofline = REPO_ROOT / "build/release/tools/bench/roofline/sydrix_roofline"
    cmd = [str(roofline), "chip-id"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def wired_bytes() -> int:
    """What the system must not move or compress right now, of all programs."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = re.search(r"page size of (\d+) bytes", out)
    pages = re.search(r"Pages wired down:\s+(\d+)", out)
    assert page and pages, out
    return int(page[1]) * int(pages[1])


class NoMemory(Exception):
    """The system never had enough left for the graphs of a measurement."""


class Engine:
    """One model in the engine, with whatever graphs a measurement wants."""

    def __init__(self, sdx_path: Path, bits: int, framework: str, scratch: Path) -> None:
        self.sdx_path, self.bits, self.framework = sdx_path, bits, framework
        self.scratch = scratch
        self.words = texts.write(scratch / "words.json", texts.spoken(sdx_path))
        self.locked_alone: int | None = None  # what locked() compares with

    def run(self, options: list[str], root: Path | None, graphs: int = 0, tries: int = 6) -> dict:
        """`graphs`: how many of those in `root`, or of its sets of graphs without weights, have to
        be in use."""
        out = self.scratch / "probe.json"
        cmd = [str(PROBE), str(self.sdx_path), "--out", str(out), *options]
        cmd += [*headroom_option(self.sdx_path), "--ane-bits", str(self.bits if root else 0)]
        cmd += ["--calib-dir", str(root), "--framework", self.framework] if root else []
        with gpu_lock():
            done = subprocess.run(cmd, capture_output=True, text=True)
        scarce = root is not None and any(sign in done.stderr for sign in SCARCE)
        if done.returncode != 0 and NO_ROOM in done.stderr:
            raise NoMemory(done.stderr.strip().splitlines()[-1])
        if done.returncode != 0 and not scarce:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr[-2000:]}")
        if done.returncode == 0:
            doc = json.loads(out.read_text())
            if root is None or doc["ane"].get("sets", doc["ane"]["graphs"]) >= graphs:
                return doc
        if tries == 1:
            raise NoMemory(f"no memory for {graphs} graphs")
        time.sleep(SETTLE_S)
        return self.run(options, root, graphs, tries - 1)

    def room(self, context: int = 2048, headroom: bool = False) -> int:
        """Bytes next to the model and a session of `context` tokens. What the system has left
        moves, and the engine loads only what fits. `headroom`: with what the engine lets graphs
        without weights take of the memory that it leaves to other programs."""
        options = ["--prompts", str(context)]
        key = "with_headroom_bytes" if headroom else "available_bytes"
        return round(statistics.median(self.run(options, None)[key] for _ in range(3)))

    def seconds(
        self, prompts: Iterable[int], sets: list[list[int]], root: Path | None, rounds: int = 3
    ) -> list[dict[int, dict]]:
        """Per set of graphs: by prompt length the median seconds, those of the Neural Engine, and
        all that were measured, round by round."""
        path = self.scratch / "sets.json"
        path.write_text(json.dumps(sets))
        doc = self.run(
            ["--prompts", ",".join(map(str, prompts)), "--graph-sets", str(path)]
            + ["--words", str(self.words), "--rounds", str(rounds)],
            root,
            max((i + 1 for s in sets for i in s), default=0),
        )
        out: list[dict[int, dict]] = [{} for _ in sets]
        for i, p in enumerate(doc["prompts"]):
            ane = p["ane_seconds"] / len(p["seconds"])
            median = statistics.median(p["seconds"])
            out[i % len(sets)][p["tokens"]] = {"s": median, "ane_s": ane, "all_s": p["seconds"]}
        return out

    def locked(self, tokens: int, graphs: int, root: Path) -> int:
        """Bytes that the system locks while `graphs` of `root` are in use, beyond what it locks for
        the GPU alone. That is a multiple of their weights, and no account of the program shows it.
        The most seen, because the system unlocks some of it between passes."""

        def most(root: Path | None, graphs: int) -> int:
            before, seen, done = wired_bytes(), [0], threading.Event()

            def watch() -> None:
                while not done.wait(0.1):
                    seen.append(wired_bytes())

            watcher = threading.Thread(target=watch)
            watcher.start()
            try:
                self.seconds([2 * tokens], [list(range(graphs))], root, rounds=5)
            finally:
                done.set()
                watcher.join()
            time.sleep(SETTLE_S / 2)
            return max(seen) - before

        if self.locked_alone is None:
            self.locked_alone = most(None, 0)
        return most(root, graphs) - self.locked_alone

    def after_pause(self, prompt: int, root: Path | None, sets: list[list[int]]) -> list[float]:
        """Per set of graphs: median seconds of a prompt that comes after PAUSE_S without work."""
        turns = self.scratch / "pause.json"
        turns.write_text(
            json.dumps({"scenarios": {"pause": {"turns": 3 * [[prompt, 2, PAUSE_S]]}}})
        )
        found = self.conversations(turns, root, sets, 1)["pause"]
        return [statistics.median(t["prefill_s"] for t in rounds[0]) for rounds in found]

    def conversations(
        self, scenarios: Path, root: Path | None, sets: list[list[int]], rounds: int
    ) -> dict[str, list]:
        """Whole conversations, with each of the sets in turn. By name and set: all rounds."""
        path = self.scratch / "sets.json"
        path.write_text(json.dumps(sets))
        options = ["--scenarios", str(scenarios), "--words", str(self.words), "--seconds", "0"]
        options += ["--rounds", str(rounds), "--graph-sets", str(path)]
        doc = self.run(options, root, max((i + 1 for s in sets for i in s), default=0))
        return {
            name: [[r["turns"] for r in found["rounds"] if r["graphs"] == s] for s in sets]
            for name, found in doc["scenarios"].items()
        }

    def judge(self, judged: texts.Texts, root: Path, graphs: int, alone: bool = False) -> dict:
        """All `graphs` of `root` together, or each on its own."""
        path = texts.write(self.scratch / "texts.json", judged)
        options = ["--texts", str(path)]
        if alone:
            path = self.scratch / "sets.json"
            path.write_text(json.dumps([[i] for i in range(graphs)]))
            options += ["--graph-sets", str(path)]
        return self.run(options, root, graphs)
