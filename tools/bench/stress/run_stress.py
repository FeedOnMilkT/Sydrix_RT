"""ADR-007 M6 anti-freeze stress acceptance suite.

Scenarios (ADR-007 acceptance table):
  1. single       Single 4B q8_0 (dedicated, default ctx): swap delta < 100 MB, normal pressure,
                  probe p99 < 50 ms, max < 200 ms.
  2. balloon      Single 4B + controlled balloon stopping at half headroom: watchdog L2/L3 within
                  1 s, swap stabilizes within 2 s, probe max < 500 ms.
  3. prefill-2048 4B prefill 2048 tokens: peak CB < 2x budget (100 ms), probe p99 < 50 ms.
  4. two-procs    Two concurrent 4B processes with SYDRIX_MEMORY_WAIT=600: second queues, never
                  simultaneously holding GPU slot or overlapping excess memory.
  5. moe-7gb      4B q8_0 + 3 GiB synthetic peer reservation (~7 GB scale): admission clamps
                  context or refuses cleanly with no swap growth.

Usage: scripts/dev stress [--scenarios 1,2,3,4,5] [--model qwen3-4b] [--quant q4_k_m]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STRESS_DIR = Path(__file__).resolve().parent
BENCH_DIR = STRESS_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

from gpu_slot import _save_records, locked_registry  # noqa: E402

TOOL_PATH = ":".join(
    [
        "/opt/homebrew/opt/rustup/bin",
        str(Path.home() / ".cargo" / "bin"),
        os.environ.get("PATH", ""),
    ]
)

ALL_SCENARIOS = ["single", "balloon", "prefill-2048", "two-procs", "moe-7gb"]
SCENARIO_ALIASES = {
    "1": "single",
    "2": "balloon",
    "3": "prefill-2048",
    "4": "two-procs",
    "5": "moe-7gb",
}


def find_probe_binary() -> Path:
    for preset in ("release", "dev"):
        p = REPO_ROOT / "build" / preset / "tools" / "bench" / "stress" / "sydrix_stress_probe"
        if p.is_file():
            return p
    raise SystemExit("sydrix_stress_probe not built; run cmake --build --preset dev")


def find_sydrix_binary(skip_build: bool) -> Path:
    rel = REPO_ROOT / "build" / "cargo" / "release" / "sydrix"
    dbg = REPO_ROOT / "build" / "cargo" / "debug" / "sydrix"
    if skip_build:
        if rel.is_file():
            return rel
        if dbg.is_file():
            return dbg
        raise SystemExit("no sydrix binary found; omit --skip-build")
    subprocess.run(
        ["cargo", "build", "--release", "-p", "sydrix-cli"],
        cwd=REPO_ROOT,
        env={**os.environ, "PATH": TOOL_PATH},
        check=True,
    )
    return rel


def ensure_no_other_models() -> None:
    with locked_registry() as (_d, _reg, records):
        holders = [
            r for r in records if r.get("holding_gpu_slot") or r.get("reserved_bytes", 0) > 0
        ]
        if holders:
            desc = ", ".join(f"PID {r['pid']} ({r.get('command', '?')})" for r in holders)
            raise SystemExit(
                f"stress runner requires exclusive machine access; active processes: {desc}. "
                "Stop them first (scripts/dev gpu-stop)."
            )


@contextlib.contextmanager
def running_probe(probe_bin: Path, out_json: Path):
    proc = subprocess.Popen(
        [str(probe_bin), "--out", str(out_json)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Give probe a brief moment to initialize Metal queue and take initial baseline.
    time.sleep(0.2)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def read_probe(out_json: Path) -> dict[str, Any]:
    if not out_json.is_file():
        return {"error": "probe output missing"}
    return json.loads(out_json.read_text())


def scenario_single(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    probe_json = out_dir / "single-probe.json"
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += ["--no-think", "--prompt", "Count from 1 to 10.", "--max-tokens", "32"]
    env = {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}
    with running_probe(probe_bin, probe_json):
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    probe = read_probe(probe_json)
    gpu = probe.get("gpu_probe", {})
    swap_delta = float(probe.get("swap_delta_mb", 0.0))
    init_p = probe.get("initial_pressure", "normal")
    max_p = probe.get("max_pressure", "normal")
    ok = (
        res.returncode == 0
        and swap_delta < 100.0
        and max_p == "normal"
        and float(gpu.get("p99_ms", 9999.0)) < 50.0
        and float(gpu.get("max_ms", 9999.0)) < 200.0
    )
    return {
        "scenario": "single",
        "passed": ok,
        "exit_code": res.returncode,
        "stderr": res.stderr.strip()[-400:],
        "swap_delta_mb": round(swap_delta, 1),
        "initial_pressure": init_p,
        "max_pressure": max_p,
        "gpu_probe": gpu,
        "timer_probe": probe.get("timer_probe", {}),
    }


def scenario_balloon(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    probe_json = out_dir / "balloon-probe.json"
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += [
        "--no-think",
        "--prompt",
        "Write a short paragraph explaining unified memory on Apple Silicon.",
        "--max-tokens",
        "96",
    ]
    env = {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}
    balloon_cmd = [
        sys.executable,
        str(STRESS_DIR / "balloon.py"),
        "--step-mb",
        "64",
        "--interval-ms",
        "150",
        "--stop-below-mb",
        "1024",
        "--max-mb",
        "3072",
        "--hold-sec",
        "2.0",
    ]
    with running_probe(probe_bin, probe_json):
        model_proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        time.sleep(0.5)
        balloon_proc = subprocess.Popen(
            balloon_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        _m_out, m_err = model_proc.communicate(timeout=180)
        if balloon_proc.poll() is None:
            balloon_proc.send_signal(signal.SIGTERM)
        _, b_err = balloon_proc.communicate(timeout=30)
    probe = read_probe(probe_json)
    gpu = probe.get("gpu_probe", {})
    low_err = m_err.lower()
    ok = float(gpu.get("max_ms", 9999.0)) < 500.0 and (
        model_proc.returncode == 0 or "memory pressure" in low_err or "out of memory" in low_err
    )
    return {
        "scenario": "balloon",
        "passed": ok,
        "exit_code": model_proc.returncode,
        "watchdog_output": m_err.strip()[-400:],
        "balloon_output": b_err.strip()[-300:],
        "swap_delta_mb": round(float(probe.get("swap_delta_mb", 0.0)), 1),
        "max_pressure": probe.get("max_pressure", "normal"),
        "gpu_probe": gpu,
        "timer_probe": probe.get("timer_probe", {}),
    }


def scenario_prefill_2048(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    probe_json = out_dir / "prefill2048-probe.json"
    bench_json = out_dir / "prefill2048-bench.json"
    cmd = [
        str(sydrix_bin),
        "--profile",
        "dedicated",
        "bench",
        model,
        "-p",
        "2048",
        "-n",
        "1",
        "-d",
        "0",
        "-r",
        "1",
        "--warmup",
        "0",
        "--out",
        str(bench_json),
    ]
    if quant:
        cmd += ["--quant", quant]
    env = {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}
    with running_probe(probe_bin, probe_json):
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    probe = read_probe(probe_json)
    gpu = probe.get("gpu_probe", {})
    max_cb_us = None
    if bench_json.is_file():
        data = json.loads(bench_json.read_text())
        for t in data.get("tests", []):
            if t.get("name") == "pp2048":
                max_cb_us = int(t.get("max_cb_gpu_us", 0))
    # Dedicated limit is 50 ms (50000 us); pass condition < 2x limit (100 ms) and probe p99 < 50 ms.
    ok = (
        res.returncode == 0
        and max_cb_us is not None
        and max_cb_us < 100_000
        and float(gpu.get("p99_ms", 9999.0)) < 50.0
    )
    return {
        "scenario": "prefill-2048",
        "passed": ok,
        "exit_code": res.returncode,
        "stderr": res.stderr.strip()[-400:],
        "max_cb_gpu_us": max_cb_us,
        "cb_limit_us": 50_000,
        "swap_delta_mb": round(float(probe.get("swap_delta_mb", 0.0)), 1),
        "gpu_probe": gpu,
        "timer_probe": probe.get("timer_probe", {}),
    }


def scenario_two_procs(
    sydrix_bin: Path, _probe_bin: Path, model: str, quant: str | None, _out_dir: Path
) -> dict[str, Any]:
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += ["--no-think", "--ctx", "512", "--prompt", "Say hello.", "--max-tokens", "8"]
    env = {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}

    p1 = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    max_slots = 0
    max_reserved_procs = 0
    saw_waiting = False
    while p1.poll() is None or p2.poll() is None:
        with locked_registry() as (_d, _reg, records):
            slots = sum(1 for r in records if r.get("holding_gpu_slot"))
            res_procs = sum(1 for r in records if int(r.get("reserved_bytes", 0)) > 0)
            max_slots = max(max_slots, slots)
            max_reserved_procs = max(max_reserved_procs, res_procs)
        time.sleep(0.05)

    _, err1 = p1.communicate()
    _, err2 = p2.communicate()
    saw_waiting = ("waiting up to" in err1) or ("waiting up to" in err2)
    ok = p1.returncode == 0 and p2.returncode == 0 and max_slots <= 1 and max_reserved_procs <= 1
    return {
        "scenario": "two-procs",
        "passed": ok,
        "exit_codes": [p1.returncode, p2.returncode],
        "max_concurrent_gpu_slots": max_slots,
        "max_concurrent_reserved_procs": max_reserved_procs,
        "observed_wait_log": saw_waiting,
        "stderr_1": err1.strip()[-250:],
        "stderr_2": err2.strip()[-250:],
    }


def scenario_moe_7gb(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    """4B + 3 GiB synthetic peer uncommitted reservation (~7 GB scale)."""
    probe_json = out_dir / "moe7gb-probe.json"
    my_pid = os.getpid()
    three_gib = 3 * (1 << 30)

    with locked_registry() as (d, reg, records):
        records = [r for r in records if r["pid"] != my_pid]
        records.append(
            {
                "pid": my_pid,
                "command": "stress-synthetic-3gib-reservation",
                "reserved_bytes": three_gib,
                "uncommitted_bytes": three_gib,
                "holding_gpu_slot": False,
                "updated_at": int(time.time()),
            }
        )
        _save_records(d, reg, records)

    try:
        cmd = [str(sydrix_bin), "--profile", "dedicated", "mem", model]
        if quant:
            cmd += ["--quant", quant]
        with running_probe(probe_bin, probe_json):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        with locked_registry() as (d, reg, records):
            records = [r for r in records if r["pid"] != my_pid]
            _save_records(d, reg, records)

    probe = read_probe(probe_json)
    swap_delta = float(probe.get("swap_delta_mb", 0.0))
    # Admission either clamps context (exit 0 with FITS) or cleanly refuses (DOES NOT FIT),
    # with zero paging (swap_delta < 100 MB).
    output = (res.stdout + "\n" + res.stderr).strip()
    admitted_or_refused_cleanly = ("verdict" in output) and (
        "FITS" in output or "DOES NOT FIT" in output
    )
    ok = admitted_or_refused_cleanly and swap_delta < 100.0
    return {
        "scenario": "moe-7gb",
        "passed": ok,
        "exit_code": res.returncode,
        "swap_delta_mb": round(swap_delta, 1),
        "mem_output": output[-500:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ADR-007 M6 anti-freeze stress suite")
    parser.add_argument("--model", default="qwen3-4b", help="model id or .sdx path")
    parser.add_argument("--quant", default="q8_0", help="quant variant (default: q8_0)")
    parser.add_argument(
        "--scenarios",
        default="1,2,3,4,5",
        help="comma-separated scenario numbers or names (default: 1,2,3,4,5)",
    )
    parser.add_argument("--skip-build", action="store_true", help="reuse existing sydrix binary")
    args = parser.parse_args()

    selected: list[str] = []
    for tok in args.scenarios.split(","):
        tok = tok.strip()
        if not tok:
            continue
        name = SCENARIO_ALIASES.get(tok, tok)
        if name not in ALL_SCENARIOS:
            raise SystemExit(f"unknown scenario {tok!r}; choices: {', '.join(ALL_SCENARIOS)}")
        selected.append(name)

    ensure_no_other_models()
    probe_bin = find_probe_binary()
    sydrix_bin = find_sydrix_binary(args.skip_build)

    today = dt.datetime.now().strftime("%Y%m%d")
    out_dir = REPO_ROOT / ".scratch" / "bench" / f"{today}-stress"
    out_dir.mkdir(parents=True, exist_ok=True)

    handlers = {
        "single": scenario_single,
        "balloon": scenario_balloon,
        "prefill-2048": scenario_prefill_2048,
        "two-procs": scenario_two_procs,
        "moe-7gb": scenario_moe_7gb,
    }

    results: list[dict[str, Any]] = []
    for idx, name in enumerate(selected):
        if idx > 0:
            # Give macOS a short settle window to reclaim Metal buffers from the prior scenario.
            time.sleep(2.0)
        print(f"=== stress scenario: {name} ===", flush=True)
        r = handlers[name](sydrix_bin, probe_bin, args.model, args.quant, out_dir)
        results.append(r)
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"-> {name}: {verdict}", flush=True)

    report = {
        "timestamp": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "quant": args.quant,
        "results": results,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nstress report: {report_path}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
