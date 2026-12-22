"""Run the full roofline suite on this Mac and write roofline.json (dev plan §5.2, §10.1).

Steps:
  1. sydrix_roofline solo      CPU/GPU bandwidth, compute peaks, GPU sync latencies
  2. ane_roofline.py solo      ANE compute sweep, weight streaming, Core ML call overhead
  3. contention matrix         every subset of {gpu, cpu, ane} streams memory at the same time
                               -> the shared-bus ceiling (Gables model)

Outputs:
  $SYDRIX_HOME/calib/<chip-id>/roofline.json    machine-readable parameters for RooflineModel
  .scratch/bench/<YYYYMMDD>-roofline/           raw JSON of every step + logs + ANE models
  --baseline: also copy roofline.json to tools/bench/baselines/roofline-<chip-id>.json

Nothing in here is specific to one chip: run it on any Apple Silicon Mac.
Usage: scripts/dev roofline [--seconds 6] [--baseline]
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench

from common import sydrix_home  # noqa: E402
from gpu_slot import gpu_slot  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIN = REPO_ROOT / "build" / "release" / "tools" / "bench" / "roofline" / "sydrix_roofline"
ANE_SCRIPT = Path(__file__).resolve().parent / "ane_roofline.py"
SCHEMA = "sydrix.roofline/1"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def sysctl(name: str) -> str:
    return sh("sysctl", "-n", name)


def chip_metadata(roofline_bin: Path) -> dict:
    brand = sysctl("machdep.cpu.brand_string")
    match = re.search(r'"gpu-core-count" = (\d+)', sh("ioreg", "-rc", "AGXAccelerator", "-d1"))
    gpu_cores = int(match.group(1)) if match else 0
    power = sh("pmset", "-g", "batt").splitlines()[0]
    return {
        "id": sh(str(roofline_bin), "chip-id"),  # the engine looks calibration up by this id
        "brand": brand,
        "gpu_cores": gpu_cores,
        "performance_cores": int(sysctl("hw.perflevel0.physicalcpu")),
        "efficiency_cores": int(sysctl("hw.perflevel1.physicalcpu")),
        "memory_bytes": int(sysctl("hw.memsize")),
        "os": f"macOS {platform.mac_ver()[0]}",
        "power_source": "ac" if "AC Power" in power else "battery",
    }


def run_json(cmd: list[str], log_path: Path) -> dict:
    with log_path.open("w") as err:
        out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=err, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def contend(units: tuple[str, ...], args, ane_dir: Path, raw: Path) -> dict:
    """Starts every unit's streaming load, releases them together, returns achieved bytes/s."""
    label = "+".join(units)
    procs: list[subprocess.Popen] = []
    err_log = (raw / f"contend-{label}.log").open("w")
    if "gpu" in units or "cpu" in units:
        cmd = [str(args.bin), "contend", "--wait-go", "--seconds", str(args.seconds)]
        if "gpu" in units:
            cmd.append("--gpu")
        if "cpu" in units:
            cmd += ["--cpu-threads", str(args.cpu_threads)]
        procs.append(
            subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_log, text=True
            )
        )
    if "ane" in units:
        cmd = [
            "uv",
            "run",
            "--project",
            str(REPO_ROOT / "tools"),
            "python",
            str(ANE_SCRIPT),
            "load",
            "--work-dir",
            str(ane_dir),
            "--seconds",
            str(args.seconds),
        ]
        procs.append(
            subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_log, text=True
            )
        )
    for p in procs:
        line = p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"{label}: expected READY, got {line!r}")
    for p in procs:
        p.stdin.write("go\n")
        p.stdin.flush()
    result: dict = {}
    for p in procs:
        out, _ = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"{label}: worker exited with {p.returncode}")
        data = json.loads(out.strip().splitlines()[-1])
        for key, unit in (("gpu_read", "gpu"), ("cpu_read", "cpu"), ("ane_read", "ane")):
            if key in data:
                result[unit] = data[key]
    err_log.close()
    result["total"] = sum(v for k, v in result.items() if k in ("gpu", "cpu", "ane"))
    log(f"[contend] {label:12s} " + "  ".join(f"{k}={v / 1e9:6.1f}GB/s" for k, v in result.items()))
    return result


def best(entry: dict) -> float:
    return float(entry["best"])


def summarize(chip: dict, solo: dict, ane: dict, shared: dict) -> dict:
    gpu, cpu = solo["gpu"], solo["cpu"]
    sgemm = max(best(v) for k, v in cpu["compute"].items() if k.startswith("accelerate_sgemm"))
    ane_peak_name, ane_peak = max(ane["compute"].items(), key=lambda kv: kv[1]["best"])
    return {
        "schema": SCHEMA,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "chip": chip,
        "units": {
            "gpu": {
                "peak_flops": {
                    "f16_matrix": best(gpu["compute"]["mma_f16"]),
                    "f32_matrix": best(gpu["compute"]["mma_f32"]),
                    "f16_alu": best(gpu["compute"]["fma_f16"]),
                    "f32_alu": best(gpu["compute"]["fma_f32"]),
                },
                "bandwidth": {k: best(gpu["bandwidth"][k]) for k in ("read", "write", "copy")},
            },
            "cpu": {
                "peak_flops": {
                    "amx_f32": sgemm,
                    "neon_f32": best(cpu["compute"]["neon_f32_all"]),
                    "neon_f16": best(cpu["compute"].get("neon_f16_all", {"best": 0})),
                },
                "bandwidth": {
                    k: best(cpu["bandwidth"][k])
                    for k in ("read_1p", "read_p", "read_e", "read_all")
                    if k in cpu["bandwidth"]
                },
            },
            "ane": {
                "cores": ane["ane_cores"],
                "peak_flops": {"f16": ane_peak["best"], "f16_at": ane_peak_name},
                "flops_by_tokens": {str(v["tokens"]): v["best"] for v in ane["compute"].values()},
                "bandwidth": {"weight_stream": ane["bandwidth"]["weight_stream"]["best"]},
                "call_overhead_s": ane["call_overhead_s"]["median"],
            },
        },
        "shared_bandwidth": shared,
        "bus_ceiling": max(v["total"] for v in shared.values()),
        "sync": {
            "gpu_empty_cb_roundtrip_s": gpu["sync"]["empty_cb_roundtrip_s"],
            "gpu_dispatch_roundtrip_s": gpu["sync"]["dispatch_roundtrip_s"],
            "gpu_shared_event_pingpong_s": gpu["sync"]["shared_event_pingpong_s"],
            "ane_call_overhead_s": ane["call_overhead_s"]["median"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="sydrix_roofline executable")
    parser.add_argument(
        "--seconds", type=float, default=6.0, help="duration of each contention run"
    )
    parser.add_argument("--cpu-threads", type=int, default=0, help="0 = all performance cores")
    parser.add_argument(
        "--baseline", action="store_true", help="also update tools/bench/baselines/"
    )
    args = parser.parse_args()
    if not args.bin.exists():
        sys.exit(
            f"{args.bin} not found: build it with `scripts/dev roofline` or the release preset"
        )

    chip = chip_metadata(args.bin)
    if args.cpu_threads == 0:
        args.cpu_threads = chip["performance_cores"]
    if chip["power_source"] != "ac":
        log("warning: running on battery; results may be throttled")
    raw = REPO_ROOT / ".scratch" / "bench" / f"{dt.date.today():%Y%m%d}-roofline"
    ane_dir = raw / "ane-models"
    raw.mkdir(parents=True, exist_ok=True)
    log(f"chip {chip['id']}  raw output -> {raw}")

    # The measuring steps saturate the GPU and the memory bus, so they hold the machine-wide
    # GPU slot like run_bench.py does. The child processes (sydrix_roofline, ane_roofline.py)
    # never take the slot themselves, so there is no self-deadlock. The slot is released by
    # gpu_slot's finally block even when a step raises.
    with gpu_slot("roofline", wait_seconds=600):
        log("[1/3] CPU/GPU solo")
        solo = run_json([str(args.bin), "solo"], raw / "solo.log")
        (raw / "solo.json").write_text(json.dumps(solo, indent=2))

        log("[2/3] ANE solo (first run builds ~0.6 GB of Core ML models)")
        ane = run_json(
            [
                "uv",
                "run",
                "--project",
                str(REPO_ROOT / "tools"),
                "python",
                str(ANE_SCRIPT),
                "solo",
                "--work-dir",
                str(ane_dir),
            ],
            raw / "ane.log",
        )
        (raw / "ane.json").write_text(json.dumps(ane, indent=2))

        log("[3/3] shared-bandwidth contention matrix")
        shared = {}
        for r in (1, 2, 3):
            for units in itertools.combinations(("gpu", "cpu", "ane"), r):
                shared["+".join(units)] = contend(units, args, ane_dir, raw)
        (raw / "shared.json").write_text(json.dumps(shared, indent=2))

    result = summarize(chip, solo, ane, shared)
    home = sydrix_home()
    target = home / "calib" / chip["id"] / "roofline.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    shutil.copy(target, raw / "roofline.json")
    log(f"wrote {target}")
    if args.baseline:
        baseline = REPO_ROOT / "tools" / "bench" / "baselines" / f"roofline-{chip['id']}.json"
        shutil.copy(target, baseline)
        log(f"wrote {baseline}")


if __name__ == "__main__":
    main()
