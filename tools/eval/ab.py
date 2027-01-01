"""A/B comparison of two builds, or of two settings of one build, on the conversations (ADR-013).

`scripts/dev eval --ab <git-ref | probe:"args">`: the baseline is the other revision (built in a
worktree under .scratch/ab/) or the probe without the extra arguments; the candidate is this tree,
or the probe with them. Whole runs of one probe process alternate A B B A A B B A ..., one process
at a time, and every adjacent pair gives one ratio of conversation seconds. The mean log-ratio and
its confidence interval say whether the candidate is faster, slower or the same.

Reading the prompts and writing the answers are judged by themselves as well: one that got faster
hides that the other got slower (P7 made the answers of two models 1% slower that way).
"""

from __future__ import annotations

import contextlib
import json
import math
import shlex
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import texts  # noqa: E402
from common import (  # noqa: E402
    REPO_ROOT,
    dedicated_profile,
    engine_command,
    gpu_lock,
    model_file,
)

Json = dict[str, Any]

SCENARIOS = Path(__file__).resolve().parent / "scenarios.json"
PROBE = REPO_ROOT / "build" / "release" / "tools" / "eval" / "sydrix_eval_probe"
AB_DIR = REPO_ROOT / ".scratch" / "ab"
# A difference is only reported when its interval excludes 0 and it is at least this large.
MIN_EFFECT = 0.003
# Pairs further than this many standard deviations (at least MIN_SCALE) from the median are spoilt.
OUTLIER_SIGMA = 4.0
MIN_SCALE = 0.003
# Pairs are added until the interval of all conversations together reaches no further than this to
# either side of its middle. The verdict must not end the run: looking at it after every pair and
# stopping at the first difference would report one far more often than 1% of the time.
TARGET_HALF_WIDTH = 0.0075
MAX_PAIRS = 16
PHASES = ("prompts", "answers")
# Two-sided 99% quantiles of Student's t by degrees of freedom; the verdict is deliberately strict,
# because every pair of builds is judged on every conversation.
T_99 = {1: 63.657, 2: 9.925, 3: 5.841, 4: 4.604, 5: 4.032, 6: 3.707, 7: 3.499, 8: 3.355, 9: 3.250,
        10: 3.169, 12: 3.055, 14: 2.977, 16: 2.921, 20: 2.845, 30: 2.750, 60: 2.660}  # fmt: skip


def t_quantile(df: int) -> float:
    """The next tabulated value at or below `df`: a little too wide, never too narrow."""
    if df < 1:
        raise ValueError("a confidence interval needs two pairs")
    return T_99[max(k for k in T_99 if k <= df)] if df < 60 else 2.576


def outliers(logs: list[float]) -> set[int]:
    """Pairs that a disturbance of the machine spoiled: far from the others, judged by the median
    absolute deviation. A real change moves every pair alike and never lands here."""
    mid = statistics.median(logs)
    scale = max(1.4826 * statistics.median(abs(x - mid) for x in logs), MIN_SCALE)
    return {i for i, x in enumerate(logs) if abs(x - mid) > OUTLIER_SIGMA * scale}


def paired_change(base: list[float], cand: list[float]) -> Json:
    """Ratio candidate / baseline of paired seconds, as a change with a 99% interval."""
    if len(base) != len(cand) or len(base) < 3:
        raise ValueError("pairs of at least three runs are needed")
    all_logs = [math.log(c / b) for b, c in zip(base, cand, strict=True)]
    dropped = outliers(all_logs)
    logs = [x for i, x in enumerate(all_logs) if i not in dropped]
    mean = statistics.fmean(logs)
    half = t_quantile(len(logs) - 1) * statistics.stdev(logs) / math.sqrt(len(logs))
    low, high = (math.expm1(x) for x in (mean - half, mean + half))
    change = math.expm1(mean)
    if low > 0 and change >= MIN_EFFECT:
        verdict = "slower"
    elif high < 0 and change <= -MIN_EFFECT:
        verdict = "faster"
    else:
        verdict = "same"
    return {"n": len(logs), "dropped": len(dropped), "change": change, "low": low, "high": high,
            "verdict": verdict, "bound": max(abs(low), abs(high)), "half_width": half}  # fmt: skip


def describe(name: str, r: Json) -> str:
    spoilt = f", {r['dropped']} spoilt by the machine and left out" if r["dropped"] else ""
    interval = f"{r['low']:+.2%} .. {r['high']:+.2%}, {r['n']} pairs{spoilt}"
    if r["verdict"] == "same":
        return (
            f"{name}: no difference larger than {r['bound']:.1%} ({r['change']:+.2%}; {interval})"
        )
    return f"{name}: {r['verdict']} by {abs(r['change']):.1%} ({r['change']:+.2%}; {interval})"


def rounds_of(doc: Json) -> dict[str, list[list[Json]]]:
    """The turns of every round of every conversation, in the layout of any version of the probe, as
    the baseline may be an old revision."""
    out = {}
    for name, scenario in doc["scenarios"].items():
        rounds = scenario["rounds"] if isinstance(scenario, dict) else scenario
        out[name] = [r["turns"] if isinstance(r, dict) else r for r in rounds]
    return out


def seconds_of(doc: Json) -> dict[str, float]:
    """Seconds of one run per conversation: the median of its rounds."""
    return {name: statistics.median(sum(t["wall_s"] for t in r) for r in rounds)
            for name, rounds in rounds_of(doc).items()}  # fmt: skip


def phases_of(doc: Json) -> dict[str, float]:
    """Seconds of one run until the first tokens of the answers, and for the rest of them."""
    first = rest = 0.0
    for rounds in rounds_of(doc).values():
        first += statistics.median(sum(t["ttft_s"] for t in r) for r in rounds)
        rest += statistics.median(sum(t["wall_s"] - t["ttft_s"] for t in r) for r in rounds)
    return {"prompts": first, "answers": rest}


def slower(result: Json) -> bool:
    """Whether the candidate takes longer, as a whole or in one of its phases."""
    return any(result[n]["verdict"] == "slower" for n in ("all", *PHASES) if n in result)


def order(blocks: int) -> list[str]:
    """A B B A per block: the two adjacent pairs of a block run in opposite orders."""
    return ["A", "B", "B", "A"] * blocks


def comparable(runs: list[tuple[str, dict[str, float]]]) -> list[int]:
    """The runs of the pairs in which both played every conversation. A conversation that the
    system had no memory for is missing in a run, and the sums of such a run look fast."""
    every = {name for _, seconds in runs for name in seconds}
    return [i for first in range(0, len(runs) - 1, 2)
            if runs[first][1].keys() == runs[first + 1][1].keys() == every
            for i in (first, first + 1)]  # fmt: skip


def pairs_of(
    runs: list[tuple[str, dict[str, float]]],
) -> dict[str, tuple[list[float], list[float]]]:
    """Per conversation (and "all" for their sum): the baseline and candidate seconds of the
    adjacent pairs, taking the runs two by two."""
    out: dict[str, tuple[list[float], list[float]]] = {}
    for (who1, s1), (who2, s2) in zip(runs[0::2], runs[1::2], strict=True):
        if {who1, who2} != {"A", "B"}:
            raise ValueError("a pair needs one run of each")
        base, cand = (s1, s2) if who1 == "A" else (s2, s1)
        for name in (*s1, "all"):
            b = sum(base.values()) if name == "all" else base[name]
            c = sum(cand.values()) if name == "all" else cand[name]
            out.setdefault(name, ([], []))[0].append(b)
            out[name][1].append(c)
    return out


def result_of(
    runs: list[tuple[str, dict[str, float]]], phases: list[tuple[str, dict[str, float]]]
) -> Json:
    result = {n: paired_change(*p) for n, p in pairs_of(runs).items()}
    return result | {n: paired_change(*p) for n, p in pairs_of(phases).items() if n in PHASES}


def git(*args: str, cwd: Path = REPO_ROOT) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


class Build:
    """The probe of another revision, built in a worktree that is gone again afterwards."""

    def __init__(self, ref: str, log: Path) -> None:
        self.sha = git("rev-parse", "--short", ref)
        self.dir = AB_DIR / self.sha
        self.log = log

    def __enter__(self) -> Path:
        AB_DIR.mkdir(parents=True, exist_ok=True)
        if self.dir.exists():
            self.remove()
        git("worktree", "add", "--detach", str(self.dir), self.sha)
        with self.log.open("w") as f:
            for cmd in (["cmake", "--preset", "release"],
                        ["cmake", "--build", "--preset", "release", "--target",
                         "sydrix_eval_probe"]):  # fmt: skip
                if subprocess.run(cmd, cwd=self.dir, stdout=f, stderr=f, check=False).returncode:
                    raise SystemExit(f"building {self.sha} failed; see {self.log}")
        return self.dir / "build" / "release" / "tools" / "eval" / "sydrix_eval_probe"

    def __exit__(self, *_: object) -> None:
        self.remove()

    def knows(self, option: str) -> bool:
        return f'"{option}"' in (self.dir / "tools" / "eval" / "eval_probe.cpp").read_text()

    def legacy(self) -> bool:
        """The probe of a revision before --rounds takes the old way to say 'just one round'."""
        return not self.knows("--rounds")

    def remove(self) -> None:
        subprocess.run(["git", "worktree", "remove", "--force", str(self.dir)], cwd=REPO_ROOT,
                       capture_output=True, check=False)  # fmt: skip
        shutil.rmtree(self.dir, ignore_errors=True)
        subprocess.run(
            ["git", "worktree", "prune"], cwd=REPO_ROOT, capture_output=True, check=False
        )


def run_probe(probe: Path, model: Path, extra: list[str], rounds: int, out: Path,
              legacy: bool = False, knows: Callable[[str], bool] = lambda _: True,
              scenarios: Path = SCENARIOS) -> Json:  # fmt: skip
    """`knows`: whether the probe has an option for what the model's card says."""
    cmd = engine_command(probe, model, knows=knows)
    cmd += [
        "--out",
        str(out),
        "--scenarios",
        str(scenarios),
        "--seconds",
        "0",
    ]
    if legacy:
        cmd += ["--prefill", "0", "--depths", "0", "--gen", "2", "--reps", "1"]
    else:
        cmd += ["--rounds", str(rounds)]
    with gpu_lock():
        done = subprocess.run([*cmd, *extra], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr[-800:]}")
    return json.loads(out.read_text())


def run_ab(spec: str, model: str, pairs: int, rounds: int, out: Path, extra: str = "",
           scenarios: Path = SCENARIOS) -> Json:  # fmt: skip
    """Runs the comparison; `spec` is a git ref or 'probe:<arguments of the candidate>'."""
    name, _, quant = model.partition("/")
    path = model_file(name, quant)
    if not path.is_file():
        raise SystemExit(f"{path} is missing")
    out.mkdir(parents=True, exist_ok=True)
    base_extra = [*shlex.split(extra), *texts.words_option(path, out)]
    ref = None if spec.startswith("probe:") else Build(spec, out / "ab-build.log")
    cand_extra = base_extra
    if ref is None:
        cand_extra = [*base_extra, *shlex.split(spec.removeprefix("probe:"))]
    runs: list[tuple[str, dict[str, float]]] = []
    phases: list[tuple[str, dict[str, float]]] = []
    with contextlib.ExitStack() as stack:
        base_probe = stack.enter_context(ref) if ref else PROBE
        if ref and dedicated_profile(name).get("squeeze_mib") and not ref.knows("--squeeze-mib"):
            # The old probe cannot make room for itself. What this one squeezes out of idle programs
            # stays compressed, and the timed runs of both go without.
            run_probe(PROBE, path, base_extra, rounds, out / "room.json", scenarios=scenarios)
        for _ in range(MAX_PAIRS // 2):
            for who in order(1):
                candidate = who == "B"
                doc = run_probe(
                    PROBE if candidate or ref is None else base_probe,
                    path,
                    cand_extra if candidate else base_extra,
                    rounds,
                    out / f"run{len(runs):02d}-{who}.json",
                    legacy=bool(ref) and not candidate and ref.legacy(),
                    knows=ref.knows if ref else lambda _: True,
                    scenarios=scenarios,
                )
                seconds = seconds_of(doc)
                runs.append((who, seconds))
                phases.append((who, phases_of(doc)))
                shown = ", ".join(f"{k} {v:.3f} s" for k, v in seconds.items())
                print(f"  run {len(runs)} {who}: {shown}", flush=True)
                for missing, why in doc.get("no_memory", {}).items():
                    print(f"    {missing} was not played: {why}", flush=True)
            usable = [runs[i] for i in comparable(runs)]
            if len(usable) >= 2 * max(pairs, 3):
                total = paired_change(*pairs_of(usable)["all"])
                if total["half_width"] <= TARGET_HALF_WIDTH:
                    break
    kept = comparable(runs)
    if len(kept) < 2 * 3:
        raise SystemExit("too few pairs in which both played every conversation: "
                         "close other programs and repeat it")  # fmt: skip
    result = result_of([runs[i] for i in kept], [phases[i] for i in kept])
    return {"spec": spec, "model": model, "rounds": rounds,
            "incomplete_pairs": (len(runs) - len(kept)) // 2,
            "runs": [{"who": w, "seconds": s} for w, s in runs], "result": result}  # fmt: skip


def main_report(ab: Json) -> str:
    if ab["spec"].startswith("probe:"):
        arguments = ab["spec"].removeprefix("probe:") or "(none)"
        what = (
            f"this tree with the arguments {arguments} (candidate) against this tree without them"
        )
    else:
        what = f"this tree (candidate) against {ab['spec']}"
    lines = [f"A/B on {ab['model']}: {what}"]
    titles = {"all": "all conversations", "prompts": "until the answers start",
              "answers": "the answers"}  # fmt: skip
    for name, r in ab["result"].items():
        lines.append("  " + describe(titles.get(name, name), r))
    if left_out := ab.get("incomplete_pairs"):
        lines.append(f"  {left_out} pairs left out: no memory for some of the conversations")
    return "\n".join(lines)
