"""Did a change of the shared code make a model slower? (ADR-024 ⑥)

`scripts/dev guard` plays one short conversation on every model that has a schedule on this Mac and
compares the seconds until the answers start, and those for the answers, with the baseline of this
chip (tools/bench/baselines/guard-<chip>.json). One run says little about a percent or two, so a
model that looks slower is then compared with the revision of the baseline in alternating runs
(ab.py), and only that decides.

    scripts/dev guard              about 20 s per model, and 3 min for each that looks slower
    scripts/dev guard --update     the same, and makes what is measured now the baseline unless a
                                   model got slower; for a committed tree
    scripts/dev guard --update --no-ab    takes the new times as they are: for a change that is
                                   worth what it costs
    scripts/dev guard --check      runs nothing: says whether shared code changed since (lint)

Exit code 1: a model got slower.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import ab  # noqa: E402
import texts  # noqa: E402
from common import REPO_ROOT, git_revision, sydrix_home  # noqa: E402

Json = dict[str, Any]

BASELINES = REPO_ROOT / "tools" / "bench" / "baselines"
OUT_DIR = REPO_ROOT / ".scratch" / "guard"
CONVERSATION = "chat"
RUNS = 2  # of which the faster counts: what disturbs a run only makes it slower
SUSPICIOUS = 0.01
# What all models run through. Files that a single family of ops has are the business of the models
# with such layers, but telling them apart is not worth it: a run is cheap.
SHARED = ["engine/src", "engine/shaders", "engine/CMakeLists.txt"]


def fingerprint(root: Path = REPO_ROOT, paths: list[str] | None = None) -> str:
    """Of the source that decides how fast a model runs."""
    digest = hashlib.sha256()
    for path in SHARED if paths is None else paths:
        top = root / path
        for file in sorted(f for f in ([top] if top.is_file() else top.rglob("*")) if f.is_file()):
            digest.update(f"{file.relative_to(root)}\n".encode())
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()[:16]


def guarded(chip: str) -> list[Path]:
    """The .sdx files that calibration has seen here."""
    home = sydrix_home()
    found = []
    for schedule in sorted((home / "calib" / chip).glob("*/*.schedule.json")):
        sdx = (
            home / "models" / schedule.parent.name / schedule.name.replace(".schedule.json", ".sdx")
        )
        if sdx.is_file():
            found.append(sdx)
    return found


def judge(base: dict[str, float], now: dict[str, float]) -> dict[str, float]:
    """The change of every phase, as a part of the baseline."""
    return {phase: now[phase] / base[phase] - 1 for phase in ab.PHASES}


def measure(sdx: Path, scenarios: Path, scratch: Path) -> dict[str, float]:
    extra = texts.words_option(sdx, scratch)
    runs = [ab.phases_of(ab.run_probe(ab.PROBE, sdx, extra, 1, scratch / f"run{i}.json",
                                      scenarios=scenarios)) for i in range(RUNS)]  # fmt: skip
    return {phase: min(r[phase] for r in runs) for phase in ab.PHASES}


def keep_absent(old: Json, new: Json) -> Json:
    """The models timed now, and the last times of those that are not installed any more."""
    return dict(sorted((old | new).items()))


def reminder(baseline: Path) -> str:
    """For lint: what to do about shared code that no model has been timed with."""
    if not baseline.is_file():
        return ""
    if json.loads(baseline.read_text())["source"] == fingerprint():
        return ""
    return ("note: engine code changed since the models were last timed; before merging run "
            "scripts/dev guard, then --update once committed")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--update", action="store_true", help="write the baseline")
    ap.add_argument("--check", action="store_true", help="only look at the source")
    ap.add_argument("--no-ab", action="store_true",
                    help="do not look closer at a suspicious model: it counts as slower, or with "
                         "--update its new times are taken")  # fmt: skip
    args = ap.parse_args()
    chips = [p.parent.name for p in (sydrix_home() / "calib").glob("*/roofline.json")]
    if len(chips) != 1:
        if args.check:
            return 0  # not a machine that measures
        raise SystemExit("run scripts/dev roofline first")
    baseline = BASELINES / f"guard-{chips[0]}.json"
    if args.check:
        if note := reminder(baseline):
            print(note)
        return 0

    old: Json = json.loads(baseline.read_text()) if baseline.is_file() else {"models": {}}
    revision, dirty = git_revision()
    if args.update and dirty:
        raise SystemExit("--update needs a committed tree: a later run compares with the revision")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new: Json = {"revision": revision, "source": fingerprint(), "models": {}}
    slower = []
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as folder:
        scratch = Path(folder)
        every = json.loads(ab.SCENARIOS.read_text())
        scenarios = scratch / "scenarios.json"
        every["scenarios"] = {CONVERSATION: every["scenarios"][CONVERSATION]}
        scenarios.write_text(json.dumps(every))
        for sdx in guarded(chips[0]):
            name = f"{sdx.parent.name}/{sdx.stem}"
            now = measure(sdx, scenarios, scratch)
            new["models"][name] = {k: round(v, 4) for k, v in now.items()}
            text = f"{name}: prompts {now['prompts']:.3f} s, answers {now['answers']:.3f} s"
            if name not in old["models"]:
                print(f"{text} (no baseline)", flush=True)
                continue
            change = judge(old["models"][name], now)
            print(text + "".join(f", {k} {v:+.1%}" for k, v in change.items()), flush=True)
            if max(change.values()) <= SUSPICIOUS or (args.update and args.no_ab):
                continue
            if args.no_ab:
                slower.append(name)
                continue
            print(f"  looks slower; in alternating runs against {old['revision']}:", flush=True)
            result = ab.run_ab(old["revision"], name, 4, 1, OUT_DIR / sdx.parent.name,
                               scenarios=scenarios)  # fmt: skip
            print(ab.main_report(result), flush=True)
            if ab.slower(result["result"]):
                slower.append(name)
    if args.update and slower:
        print("the baseline stays as it was; --update --no-ab takes the new times all the same")
    elif args.update:
        new["models"] = keep_absent(old["models"], new["models"])
        baseline.write_text(json.dumps(new, indent=1) + "\n")
        print(f"wrote {baseline.relative_to(REPO_ROOT)}")
    print(f"SLOWER: {', '.join(slower)}" if slower else "no model got slower")
    return int(bool(slower))


if __name__ == "__main__":
    raise SystemExit(main())
