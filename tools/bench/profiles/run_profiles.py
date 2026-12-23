"""What the resource profiles cost the app in front (ADR-012).

Runs the fixed foreground load (foreground.cpp) alone, then next to an engine that prefills and next
to one that decodes, under each profile. The engine is `sydrix bench` in a loop, so its own speed
and its share of the GPU come from the same moments.

The load is run alone before and after every engine run: a drift between the two (another program
woke up) makes that pair invalid instead of making the profile look bad.

Outputs .scratch/bench/<YYYYMMDD-HHMMSS>-profiles/profiles.json and a table.

Usage: python tools/bench/profiles/run_profiles.py [--model qwen3-4b]
           [--profiles dedicated,companion] [--seconds 10] [--duty 0] [--ane int8|off]
           [--context 2048] [--skip-build]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import REPO_ROOT, SYDRIX_BIN, build_sydrix, git_revision  # noqa: E402

FOREGROUND = REPO_ROOT / "build" / "release" / "tools" / "bench" / "profiles" / "sydrix_foreground"
DECODED = 256
DRIFT_LIMIT = 0.05


def foreground(seconds: float) -> dict[str, Any]:
    out = subprocess.run([str(FOREGROUND), "--seconds", str(seconds)], capture_output=True,
                         text=True, check=True).stdout  # fmt: skip
    return json.loads(out)


def phases(context: int) -> dict[str, list[str]]:
    """Arguments of `sydrix bench`: long tests, so that the load only sees the phase it should."""
    depth = min(512, context - DECODED)
    return {
        "prefill": ["-p", str(context), "-n", "0", "-d", "0"],
        "decode": ["-p", "0", "-n", str(DECODED), "-d", str(depth)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--profiles", default="dedicated,companion")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--duty", type=int, default=0, help="GPU duty cycle in percent (0 = profile's)")
    ap.add_argument("--max-cb-us", type=int, default=0, help="longest command buffer (0: default)")
    ap.add_argument("--ane", default="int8")
    ap.add_argument("--context", type=int, default=2048, help="tokens; less when memory is short")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not args.skip_build:
        build_sydrix()
        subprocess.run(["cmake", "--preset", "release"], cwd=REPO_ROOT, check=True,
                       stdout=subprocess.DEVNULL)  # fmt: skip
        subprocess.run(["cmake", "--build", "--preset", "release", "--target", FOREGROUND.name],
                       cwd=REPO_ROOT, check=True, stdout=subprocess.DEVNULL)  # fmt: skip
    rows = []
    foreground(1)  # compile the shader, wake the GPU
    before = foreground(args.seconds)
    for profile in args.profiles.split(","):
        for phase, tests in phases(args.context).items():
            with tempfile.TemporaryDirectory() as tmp:
                ready = Path(tmp) / "ready"
                out = Path(tmp) / "bench.json"
                cmd = [str(SYDRIX_BIN), "--profile", profile, "bench", args.model, *tests,
                       "--ane", args.ane, "--seconds", str(args.seconds + 2),
                       "--gpu-duty", str(args.duty), "--max-cb-us", str(args.max_cb_us),
                       "--ready-file", str(ready), "--out", str(out)]  # fmt: skip
                engine = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, text=True)  # fmt: skip
                while not ready.exists():
                    if engine.poll() is not None:
                        raise SystemExit(f"sydrix bench failed:\n{engine.communicate()[1]}")
                    time.sleep(0.02)
                load = foreground(args.seconds)
                log = engine.communicate()[1]
                if engine.returncode != 0:
                    raise SystemExit(f"sydrix bench failed:\n{log}")
                doc = json.loads(out.read_text())
                test = doc["tests"][0]
            after = foreground(args.seconds)
            alone = {k: (before[k] + after[k]) / 2 for k in ("fps", "cpu_blocks_per_s")}
            drift = max(abs(before[k] - after[k]) / alone[k] for k in alone)
            rows.append({
                "profile": profile, "phase": phase, "with_engine": load, "before": before,
                "after": after, "drift": drift, "valid": drift <= DRIFT_LIMIT,
                "fps_loss": 1 - load["fps"] / alone["fps"],
                "cpu_loss": 1 - load["cpu_blocks_per_s"] / alone["cpu_blocks_per_s"],
                "engine_tok_s": test["tokens_per_second"]["mean"],
                "engine_gpu_busy": test["gpu_busy_fraction"],
                "engine_ane_busy": test["ane_busy_fraction"],
                "engine_shared_layers": doc["shared_layers"],
                "engine_log": log.splitlines(),
                "max_cb_us": test["max_cb_gpu_us"],
            })  # fmt: skip
            before = after

    commit, dirty = git_revision()
    created = dt.datetime.now().astimezone()
    doc = {"created": created.isoformat(timespec="seconds"), "commit": commit, "dirty": dirty,
           "model": args.model, "context": args.context, "duty": args.duty,
           "max_cb_us": args.max_cb_us, "ane": args.ane, "rows": rows}  # fmt: skip
    dest = REPO_ROOT / ".scratch" / "bench" / f"{created:%Y%m%d-%H%M%S}-profiles"
    dest.mkdir(parents=True)
    (dest / "profiles.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("| profile | phase | fps loss | late frames | frame p95 | CPU loss | engine tok/s | "
          "engine GPU | ANE (layers) | max CB |")  # fmt: skip
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        w = r["with_engine"]
        print(f"| {r['profile']} | {r['phase']} | {r['fps_loss']:.1%} | "
              f"{w['late'] / w['frames']:.1%} | {r['before']['latency_ms']['p95']:.1f} -> "
              f"{w['latency_ms']['p95']:.1f} ms | {r['cpu_loss']:.1%} | {r['engine_tok_s']:.1f} | "
              f"{r['engine_gpu_busy']:.0%} | {r['engine_ane_busy']:.0%} "
              f"({r['engine_shared_layers']}) | {r['max_cb_us'] / 1000:.1f} ms |"
              + ("" if r["valid"] else f" INVALID: drifted {r['drift']:.1%} alone"))  # fmt: skip
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
