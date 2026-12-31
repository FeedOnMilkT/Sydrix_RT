"""Finds how the engine runs one model fastest on this Mac, and writes its schedule
(ADR-024, docs/specs/schedule.md).

This tool knows no parameter. The engine runs the model with an empty schedule and writes down all
numbers that it has for it, and the trials that the modules declare next to them: what to try, and
what to time (format::Params, engine/src/format/schedule.hpp). There are three kinds: the fastest
of some candidates, the size from which on another way of doing the work wins, and how long passes
take. So a new parameter, or a model with a new kind of layer, changes nothing here.

The search only proposes a number. It is changed when runs that alternate between the old and the
new value leave no doubt (99%) that the model is faster with it, by 0.3% or more on average: what
counts as faster for whole conversations as well (tools/eval/ab.py). The file lists
all numbers, so that a later change of a default does not reach a model that was measured. Runs one
model at a time and takes some minutes for each. A parameter that the engine has got since then:
--only its name.

Usage: scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx [more.sdx ...] [--dry-run]
                            [--only prefill_ms]
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench
for tools in ("ane", "eval"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / tools))

import schedule_file  # noqa: E402
from ab import paired_change  # noqa: E402
from common import REPO_ROOT, engine_command, git_revision, sydrix_home  # noqa: E402
from sdx_file import PLANES, Sdx  # noqa: E402

Json = dict[str, Any]
Change = Callable[[Json], None]  # writes other numbers into the sections of a schedule
Timer = Callable[[int, Change | None], float]  # ms for a size

PROFILER = REPO_ROOT / "build/release/tools/bench/kernels/sydrix_kernel_profile"
CHIP_RE = re.compile(r"^chip (\S+)", re.MULTILINE)
DECODE_RE = re.compile(r"^decode at depth \d+, (\d+) per pass: [\d.]+ tok/s, ([\d.]+) ms/pass",
                       re.MULTILINE)
PREFILL_RE = re.compile(r"^prefill (\d+) tokens: ([\d.]+) tok/s", re.MULTILINE)
NEVER = 1_000_000  # as a threshold: above every size
# Tokens are decoded for this long at a time. How far runs are off depends on that and not on the
# model: with Ling 1.8% at 170 ms and 0.3% at 900 ms.
DECODE_MS = 900
FEWEST_TOKENS = 24
ALIKE = 0.01  # in the search for a threshold, two times this close say nothing
# Pairs are added until the interval of the change is this narrow to either side, or a quarter of
# the change. Not until there is a verdict: that would find a difference where there is none.
HALF_WIDTH = 0.003
MIN_PAIRS = 4
MAX_PAIRS = 12


class Bench:
    """Runs one model with the schedule that has been found so far, or with a change of it."""

    def __init__(self, model: Path, scratch: Path) -> None:
        self.model = model
        self.file = scratch / "candidate.schedule.json"
        self.complete = scratch / "sections.json"
        self.log: list[str] = []
        self.begin({})

    def begin(self, sections: Json) -> None:
        """Starts from these numbers; the engine adds its defaults for all that they lack."""
        out = self.run(sections, "--tokens", "1", "--reps", "1",
                       "--write-schedule", str(self.complete))  # fmt: skip
        chip = CHIP_RE.search(out)
        assert chip is not None
        self.chip = chip.group(1)
        written = json.loads(self.complete.read_text())
        self.sections: Json = written["sections"]
        self.trials: list[Json] = written["trials"]
        self.tokens = FEWEST_TOKENS
        self.tokens = tokens_for(self.decode_ms(1))

    def run(self, sections: Json, *options: str) -> str:
        self.file.write_text(json.dumps(schedule_file.document(sections)))
        cmd = engine_command(PROFILER, self.model, "--schedule", str(self.file), *options)
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)}\n{res.stderr}")
        return res.stdout

    def with_change(self, change: Change | None) -> Json:
        sections = copy.deepcopy(self.sections)
        if change is not None:
            change(sections)
        return sections

    def decode_ms(self, depth: int, change: Change | None = None, rows: int = 1) -> float:
        """ms for a pass of `rows` tokens that verifies them (logits of each), or for a token."""
        tokens = -(-self.tokens // rows) * rows  # whole passes, as many tokens as for one at a time
        options = ["--rows", str(rows)] if rows != 1 else []
        out = self.run(self.with_change(change), "--depth", str(depth),
                       "--tokens", str(tokens), "--reps", "3", *options)  # fmt: skip
        match = DECODE_RE.search(out)
        assert match is not None and int(match.group(1)) == rows
        return float(match.group(2))

    def prefill_ms(self, rows: int, change: Change | None = None) -> float:
        out = self.run(self.with_change(change), "--tokens", "0", "--prefill", str(rows),
                       "--reps", "4")  # fmt: skip
        match = PREFILL_RE.search(out)
        assert match is not None
        return rows / float(match.group(2)) * 1e3

    def sweep(self, title: str, depth: int, candidates: dict[str, Change], rows: int = 1) -> None:
        """Keeps the candidate that decodes fastest, if it is really faster than what we have."""
        others = {n: c for n, c in candidates.items() if self.with_change(c) != self.sections}
        if not others:
            return

        def decode(size: int, change: Change | None = None) -> float:
            return self.decode_ms(size, change, rows) if rows != 1 else self.decode_ms(size, change)

        current = decode(depth)
        times = {name: decode(depth, c) for name, c in others.items()}
        best = min(times, key=lambda name: times[name])
        listing = "  ".join(f"{name} {ms:.2f}" for name, ms in times.items())
        print(f"  {title}: {current:.2f} ms/token | {listing}", flush=True)
        if times[best] < current and self.confirmed(decode, depth, others[best]):
            others[best](self.sections)
            self.log.append(f"{title}: {best}")

    def confirmed(self, time: Timer, size: int, change: Change) -> bool:
        """A minimum of many noisy times is often luck, so the winner has to win again."""
        old: list[float] = []
        new: list[float] = []
        while True:
            pair = [(None, old), (change, new)]
            for c, times in pair if len(old) % 2 == 0 else reversed(pair):
                times.append(time(size, c))
            if len(old) < MIN_PAIRS:
                continue
            r = paired_change(old, new)
            narrow = r["half_width"] <= max(HALF_WIDTH, abs(r["change"]) / 4)
            if narrow or len(old) == MAX_PAIRS:
                break
        print(f"    again: {r['change']:+.2%} ({r['low']:+.2%} .. {r['high']:+.2%}, "
              f"{len(old)} pairs)", flush=True)  # fmt: skip
        return bool(r["verdict"] == "faster")


def tokens_for(ms: float) -> int:
    return max(FEWEST_TOKENS, math.ceil(DECODE_MS / ms))


def first_that_wins(values: list[int], wins: Callable[[int], bool]) -> int | None:
    """The smallest value from which on `wins` holds, if it holds for the largest."""
    low, high = 0, len(values)  # values[high:] win
    while low < high:
        middle = (low + high) // 2
        if wins(values[middle]):
            high = middle
        else:
            low = middle + 1
    return values[high] if high < len(values) else None


def change_of(trial: Json, values: list[Any]) -> Change:
    """Writes `values` where the trial says: into its section, or into all entries of it that have
    what `where` names."""
    numbers = dict(zip(trial["names"], values, strict=True))

    def change(sections: Json) -> None:
        section = sections[trial["section"]]
        for entry in section if isinstance(section, list) else [section]:
            if all(entry[name] == value for name, value in trial["where"].items()):
                entry.update(numbers)

    return change


def numbers_of(trial: Json, sections: Json) -> list[int]:
    """What the first thing that the trial is for has now."""
    section = sections[trial["section"]]
    entry = next(e for e in (section if isinstance(section, list) else [section])
                 if all(e[name] == value for name, value in trial["where"].items()))  # fmt: skip
    return [entry[name] for name in trial["names"]]


def title_of(trial: Json) -> str:
    where = ", ".join(f"{name} {value}" for name, value in trial["where"].items())
    return f"{trial['section']}{f' ({where})' if where else ''}: {' x '.join(trial['names'])}"


def without(sections: Json, names: set[str]) -> Json:
    """The sections without these numbers, so that the engine takes its defaults."""

    def rest(entry: Json) -> Json:
        return {name: value for name, value in entry.items() if name not in names}

    return {section: [rest(e) for e in entries] if isinstance(entries, list) else rest(entries)
            for section, entries in sections.items()}  # fmt: skip


def share_of(trial: Json, sizes: dict[tuple[str, int], int]) -> float:
    """The part of the bytes of all matrices that the trial is about; 1 for other things."""
    if not {"dtype", "cols"} <= trial["where"].keys():
        return 1.0
    of_these = sizes.get((trial["where"]["dtype"], trial["where"]["cols"]), 0)
    return of_these / sum(sizes.values())


def matrix_bytes(model: Path) -> dict[tuple[str, int], int]:
    """The bytes of the matrices of the layers, by dtype and columns."""
    total: dict[tuple[str, int], int] = {}
    for t in Sdx(model).header["tensors"]:
        if t["dtype"] in PLANES and t["name"].startswith("layers.") and len(t["shape"]) == 2:
            group, planes, _, _ = PLANES[t["dtype"]]
            key = (t["dtype"], t["shape"][1])
            total[key] = total.get(key, 0) + t["shape"][0] * t["shape"][1] // group * sum(planes)
    return total


def find_fastest(bench: Bench, trial: Json) -> None:
    candidates = {"x".join(map(str, c)): change_of(trial, c) for c in trial["candidates"]}
    bench.sweep(title_of(trial), trial["context"], candidates, trial.get("rows", 1))


def find_threshold(bench: Bench, trial: Json) -> None:
    title, sizes = title_of(trial), trial["candidates"]
    time = bench.prefill_ms if trial["size"] == "rows" else bench.decode_ms
    current = numbers_of(trial, bench.sections)[0]

    def wins(size: int) -> bool:
        below = time(size, change_of(trial, [NEVER]))
        # Not a lower one: a layer that attends a short window would take the other way as well.
        above = time(size, change_of(trial, [size]))
        print(f"  {title}, at {size}: {below:.2f} ms below it, {above:.2f} ms from it on",
              flush=True)  # fmt: skip
        if abs(above - below) < ALIKE * below:
            return size >= current  # as good as each other: no reason to change anything
        return above < below

    # If it does not win anywhere, then above all sizes that were tried.
    found = first_that_wins(sizes, wins) or sizes[-1] + 1
    # Between the two they differ, the most where the old one is the furthest off.
    between = [size for size in sizes if min(found, current) <= size < max(found, current)]
    if not between:
        return
    worst = between[0] if found > current else between[-1]
    if bench.confirmed(time, worst, change_of(trial, [found])):
        change_of(trial, [found])(bench.sections)
        bench.log.append(f"{title}: {current} -> {found}")


def find_times(bench: Bench, trial: Json) -> None:
    times = [[tokens, round(bench.prefill_ms(tokens), 3)] for tokens in trial["candidates"]]
    listing = "  ".join(f"{tokens} {ms:.1f}" for tokens, ms in times)
    print(f"  {title_of(trial)}: {listing}", flush=True)
    change_of(trial, [times])(bench.sections)


FINDERS = {"fastest": find_fastest, "threshold": find_threshold, "times": find_times}


def tune(bench: Bench, only: set[str]) -> None:
    """`only`: the parameters to look at; empty: all of them."""
    sizes = matrix_bytes(bench.model)
    # What all the rest is measured with comes first: the largest matrices. None is left out for its
    # size: in Ling those of 0.1% of the bytes take 1.7% of the time. How long passes take depends
    # on every other number.
    shares = [(share_of(t, sizes), t) for t in bench.trials]
    shares.sort(key=lambda s: (s[1]["find"] == "times", not s[1]["where"], -s[0]))
    for _, trial in shares:
        if not only or only & set(trial["names"]):
            FINDERS[trial["find"]](bench, trial)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", nargs="+", type=Path, help=".sdx files")
    parser.add_argument("--dry-run", action="store_true", help="measure, but write no file")
    parser.add_argument("--defaults", action="store_true",
                        help="measure nothing: write down the defaults of this engine")  # fmt: skip
    parser.add_argument("--only", action="append", default=[], metavar="NAME",
                        help="measure this one anew and keep all others as they are")  # fmt: skip
    args = parser.parse_args()
    only = set(args.only)
    for model in args.models:
        print(f"{model}:", flush=True)
        model_id = Sdx(model).header["model_id"]
        with tempfile.TemporaryDirectory() as scratch:
            bench = Bench(model, Path(scratch))
            calib_dir = sydrix_home() / "calib" / bench.chip / model_id
            out = schedule_file.path_of(calib_dir, model.stem)
            before = schedule_file.read(out)
            if only:
                bench.begin(without(before["sections"], only))
            if not args.defaults:
                tune(bench, only)
        for line in bench.log:
            print(f"  -> {line}")
        kept = [line for line in before.get("measured", {}).get("numbers", [])
                if only and not only & set(re.findall(r"\w+", line))]  # fmt: skip
        revision, dirty = git_revision()
        parts = {
            "sections": bench.sections,
            "for": {"model": model_id, "file": model.name, "chip": bench.chip},
            "measured": {
                "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "macos": platform.mac_ver()[0],
                "engine": revision + ("+changes" if dirty else ""),
                "numbers": kept + bench.log,
            },
        }
        if args.dry_run:
            print(json.dumps(parts, indent=1))
            continue
        schedule_file.write(out, parts)
        print(f"  wrote {out}", flush=True)
        if bench.log and "neural_engine" in before:
            print("  the Neural Engine's part was measured with other numbers: "
                  "scripts/dev ane-calibrate measures it again", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
