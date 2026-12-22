"""ADR-007 M6 anti-freeze stress acceptance suite.

Scenarios (ADR-007 acceptance table):
  1. single       Single 4B q8_0 (dedicated, default ctx): swap delta < 100 MB, normal pressure,
                  probe p99 < 50 ms, max < 200 ms.
  2. balloon      Single 4B generating while a balloon (--through-warn) grows until an L2
                  condition holds: reclaimable below 960 MB, or swap growing faster than 64 MB/s
                  over 1 s (sampled here, independently of the engine). Pass: the watchdog
                  reaches L2 or L3 within 1 s of the first of the two, swap growth stops within
                  2 s of L3 when L3 was entered (L2 frees nothing), probe max < 500 ms. Never
                  passes when L2 was not reached.
  3. prefill-2048 4B prefill 2048 tokens: peak CB < 2x budget (100 ms), probe p99 < 50 ms.
  4. two-procs    Two concurrent 4B processes with SYDRIX_MEMORY_WAIT=600: second queues, never
                  simultaneously holding GPU slot or overlapping excess memory.
  5. moe-7gb      4B + 3 GiB synthetic peer reservation (~7 GB scale). A real `run` attempt: pass
                  when refused cleanly with OutOfMemory or run with a clamped context, and swap
                  delta < 100 MB. The `sydrix mem` output is kept in the result.

Quant: q8_0 is the default (ADR-007). For single, balloon and prefill-2048, if `sydrix mem` says
the weights cannot fit at any context, the scenario falls back to q4_k_m. The result records
quant_requested, quant_used and the reason.

Results are merged into .scratch/bench/<date>-stress/report.json by (scenario, model, quant). Each
result carries its own timestamp, quant and git revision with a dirty flag. The exit status
reflects only the scenarios run in this invocation.

Usage: scripts/dev stress [--scenarios 1,2,3,4,5] [--model qwen3-4b] [--quant q8_0]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import IO, Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STRESS_DIR = Path(__file__).resolve().parent
BENCH_DIR = STRESS_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(STRESS_DIR))

from balloon import probe_swap_used_mb  # noqa: E402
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

DEFAULT_QUANT = "q8_0"
FALLBACK_QUANT = "q4_k_m"
QUANT_FALLBACK_SCENARIOS = frozenset({"single", "balloon", "prefill-2048"})

# Balloon: stop slightly under the 1024 MB L2 line (half of the 2048 MB dedicated headroom floor).
BALLOON_STOP_BELOW_MB = 960.0
# Large enough to reach the line on an idle 16 GB machine next to a 4B model; the balloon's real
# stops are the line itself, critical pressure and swap growth.
BALLOON_MAX_MB = 4096
BALLOON_MAX_SECONDS = 90
BALLOON_MAX_TOKENS = 1024  # keeps decoding until the balloon has reached the line
BALLOON_PROMPT = (
    "Write a long, detailed essay on how unified memory works on Apple Silicon: caches, "
    "bandwidth, paging and memory pressure. Keep writing for as long as you can."
)
READY_TIMEOUT_S = 240
MODEL_TIMEOUT_S = 300
WATCHDOG_ENTRY_LIMIT_S = 1.0
SWAP_STOP_LIMIT_S = 2.0
SWAP_STEP_MB = 1.0
# The engine's swapout condition for L2 (WatchdogConfig in engine/src/runtime/watchdog.hpp).
SWAP_RATE_LIMIT_MB_S = 64.0
SWAP_RATE_WINDOW_S = 1.0
PROBE_MAX_LIMIT_MS = 500.0
MOE_SWAP_LIMIT_MB = 100.0

LEVEL_NAMES = {0: "L0 (normal)", 1: "L1 (tighten)", 2: "L2 (throttle)", 3: "L3 (release)"}
READY_RE = re.compile(r"^ready\s+context\s+(\d+) tokens")
WATCHDOG_LEVEL_RE = re.compile(r"\[memory watchdog\] L([0-3]) \(")
WATCHDOG_NORMAL_RE = re.compile(r"\[memory watchdog\] returned to normal")
BALLOON_THRESHOLD_RE = re.compile(r"balloon: threshold crossed epoch=([\d.]+)")
BALLOON_STOP_RE = re.compile(r"balloon: stopping growth \((\w+)\)")
MEM_FIT_RE = re.compile(r"max fitting ctx\s+(\d+)\s*/\s*(\d+) tokens")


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


class StampedLines:
    """Reads one pipe on a thread; every line is stamped with time.time() when it arrives."""

    def __init__(self, stream: IO[str]) -> None:
        self._lines: list[tuple[float, str]] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._pump, args=(stream,), daemon=True)
        self._thread.start()

    def _pump(self, stream: IO[str]) -> None:
        for raw in stream:
            stamp = time.time()
            with self._lock:
                self._lines.append((stamp, raw.rstrip("\n")))

    def snapshot(self) -> list[tuple[float, str]]:
        with self._lock:
            return list(self._lines)

    def text(self) -> str:
        return "\n".join(line for _, line in self.snapshot())

    def wait_for(self, pattern: re.Pattern[str], timeout: float) -> float | None:
        """Stamp of the first line matching `pattern`, or None on timeout or pipe close."""
        deadline = time.monotonic() + timeout
        while True:
            for stamp, line in self.snapshot():
                if pattern.search(line):
                    return stamp
            if not self._thread.is_alive() or time.monotonic() >= deadline:
                return None
            time.sleep(0.05)

    def join(self, timeout: float = 10.0) -> None:
        self._thread.join(timeout)


def spawn_stamped(
    cmd: list[str], env: dict[str, str]
) -> tuple[subprocess.Popen, StampedLines, StampedLines]:
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc, StampedLines(proc.stdout), StampedLines(proc.stderr)


class SwapSampler:
    """Samples vm.swapusage every interval on a thread, stamped with wall-clock time."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.samples: list[tuple[float, float]] = []
        self.error: str | None = None
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used = probe_swap_used_mb()
            except (subprocess.CalledProcessError, ValueError, OSError) as exc:
                # Recorded, not swallowed: an unreadable swap counter fails the scenario.
                self.error = f"{type(exc).__name__}: {exc}"
                return
            self.samples.append((time.time(), used))
            self._stop.wait(self._interval)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def parse_watchdog_events(lines: list[tuple[float, str]]) -> list[tuple[float, int]]:
    """(stamp, level) for every watchdog level change printed by `sydrix run`, in order."""
    events: list[tuple[float, int]] = []
    for stamp, line in lines:
        m = WATCHDOG_LEVEL_RE.search(line)
        if m:
            events.append((stamp, int(m.group(1))))
        elif WATCHDOG_NORMAL_RE.search(line):
            events.append((stamp, 0))
    return events


def first_entry_epoch(events: list[tuple[float, int]], level: int) -> float | None:
    return next((stamp for stamp, lvl in events if lvl >= level), None)


def swap_stop_latency(samples: list[tuple[float, float]], reference: float) -> float:
    """Seconds from `reference` to the last swap increase after it (0.0 if swap never grew)."""
    last_growth: float | None = None
    for prev, cur in zip(samples, samples[1:], strict=False):
        grew = cur[1] - prev[1] > SWAP_STEP_MB
        if grew and cur[0] >= reference:
            last_growth = cur[0]
    return 0.0 if last_growth is None else last_growth - reference


def swap_rate_epoch(samples: list[tuple[float, float]]) -> float | None:
    """First time swap grew faster than the L2 limit, averaged over the last window."""
    for i, (now, used) in enumerate(samples):
        past = next((s for s in reversed(samples[:i]) if now - s[0] >= SWAP_RATE_WINDOW_S), None)
        if past is not None and (used - past[1]) / (now - past[0]) > SWAP_RATE_LIMIT_MB_S:
            return now
    return None


def evaluate_balloon(
    *,
    ready: bool,
    model_rc: int,
    model_timed_out: bool,
    model_text: str,
    balloon_stop_reason: str | None,
    threshold_epoch: float | None,
    watchdog_events: list[tuple[float, int]],
    swap_samples: list[tuple[float, float]],
    swap_error: str | None,
    gpu_max_ms: float,
) -> dict[str, Any]:
    """ADR-007 balloon pass condition. Returns passed, reasons and the measured latencies."""
    reasons: list[str] = []
    if not ready:
        reasons.append("model never printed its ready line (did not load)")
    if model_timed_out:
        reasons.append(f"model did not finish within {MODEL_TIMEOUT_S} s")
    if model_rc != 0 and "memory pressure" not in model_text.lower():
        reasons.append(f"model exited {model_rc} without a memory-pressure stop")
    if swap_error:
        reasons.append(f"swap sampling failed: {swap_error}")

    highest = max((lvl for _, lvl in watchdog_events), default=0)
    swap_epoch = swap_rate_epoch(swap_samples)
    condition_epoch = min((e for e in (threshold_epoch, swap_epoch) if e is not None), default=None)
    if condition_epoch is None:
        reasons.append(
            "no L2 condition was created: reclaimable stayed above "
            f"{BALLOON_STOP_BELOW_MB:.0f} MB and swap grew slower than "
            f"{SWAP_RATE_LIMIT_MB_S:.0f} MB/s "
            f"(stop reason: {balloon_stop_reason or 'unknown'})"
        )
    entry = first_entry_epoch(watchdog_events, 2)
    entry_latency: float | None = None
    swap_latency: float | None = None
    if entry is None:
        reasons.append(f"watchdog never reached L2 (highest level {LEVEL_NAMES[highest]})")
    else:
        if condition_epoch is not None:
            entry_latency = entry - condition_epoch
            if entry_latency > WATCHDOG_ENTRY_LIMIT_S:
                reasons.append(
                    f"watchdog entered L2 {entry_latency:.2f} s after its condition held "
                    f"(limit {WATCHDOG_ENTRY_LIMIT_S:.0f} s)"
                )
    release = first_entry_epoch(watchdog_events, 3)
    if release is not None:
        swap_latency = swap_stop_latency(swap_samples, release)
        if swap_latency > SWAP_STOP_LIMIT_S:
            reasons.append(
                f"swap still growing {swap_latency:.2f} s after L3 "
                f"(limit {SWAP_STOP_LIMIT_S:.0f} s)"
            )
    if gpu_max_ms >= PROBE_MAX_LIMIT_MS:
        reasons.append(f"probe max {gpu_max_ms:.1f} ms (limit {PROBE_MAX_LIMIT_MS:.0f} ms)")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "highest_watchdog_level": LEVEL_NAMES[highest],
        "l2_condition": None
        if condition_epoch is None
        else ("reclaimable" if condition_epoch == threshold_epoch else "swap_rate"),
        "watchdog_entry_latency_s": None if entry_latency is None else round(entry_latency, 3),
        "swap_stop_latency_s": None if swap_latency is None else round(swap_latency, 3),
    }


def parse_ready_context(text: str) -> int | None:
    """Context length from the `ready    context N tokens` line that `sydrix run` prints."""
    for line in text.splitlines():
        m = READY_RE.search(line)
        if m:
            return int(m.group(1))
    return None


def card_default_context(model: str) -> int | None:
    """Dedicated-profile default context from configs/models/<model>.toml, or None."""
    path = REPO_ROOT / "configs" / "models" / f"{model}.toml"
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return int(tomllib.load(fh)["profiles"]["dedicated"]["max_context"])


def classify_moe_run(
    rc: int | None, output: str, ready_ctx: int | None, default_ctx: int | None
) -> tuple[str, str]:
    """(outcome, reason). Outcome is refused_oom, clamped, or a failing label."""
    if rc is None:
        return "timeout", "run did not finish in time"
    if "OutOfMemory" in output:
        return "refused_oom", "refused at admission with OutOfMemory"
    if rc != 0:
        return "error", f"run exited {rc} without OutOfMemory"
    if ready_ctx is None:
        return "error", "run exited 0 but printed no ready context line"
    if default_ctx is None:
        return "error", "no default context to compare the ready context against"
    if ready_ctx < default_ctx:
        return "clamped", f"ran with clamped context {ready_ctx} (default {default_ctx})"
    return "full_context", f"ran at the full default context {ready_ctx}; admission did not clamp"


def quant_decision(
    scenario: str, requested: str, fit_ctx: int | None, mem_tail: str = ""
) -> dict[str, Any]:
    """Quant to use for a scenario. Falls back only when `sydrix mem` says nothing fits."""
    decision: dict[str, Any] = {
        "quant_requested": requested,
        "quant_used": requested,
        "quant_fallback_reason": None,
    }
    if scenario not in QUANT_FALLBACK_SCENARIOS or requested == FALLBACK_QUANT:
        return decision
    if fit_ctx is None:
        decision["quant_check"] = (
            f"sydrix mem printed no fit line; kept {requested}: {mem_tail[-200:]}"
        )
    elif fit_ctx == 0:
        decision["quant_used"] = FALLBACK_QUANT
        decision["quant_fallback_reason"] = (
            f"sydrix mem: {requested} weights do not fit at any context (max fitting ctx 0)"
        )
    return decision


def mem_fit_context(sydrix_bin: Path, model: str, quant: str) -> tuple[int | None, str]:
    """(max fitting context, raw output) from `sydrix mem`. Does not load weights."""
    cmd = [str(sydrix_bin), "--profile", "dedicated", "mem", model, "--quant", quant]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = res.stdout + "\n" + res.stderr
    m = MEM_FIT_RE.search(out)
    return (int(m.group(1)) if m else None), out


def choose_quant(sydrix_bin: Path, scenario: str, model: str, requested: str) -> dict[str, Any]:
    if scenario not in QUANT_FALLBACK_SCENARIOS or requested == FALLBACK_QUANT:
        return quant_decision(scenario, requested, None)
    fit, out = mem_fit_context(sydrix_bin, model, requested)
    decision = quant_decision(scenario, requested, fit, out)
    if decision["quant_fallback_reason"]:
        print(
            f"quant fallback: {requested} -> {FALLBACK_QUANT}: {decision['quant_fallback_reason']}"
        )
    return decision


def git_info() -> dict[str, Any]:
    rev = _git("rev-parse", "--short", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_rev": rev.strip() if rev is not None else None,
        "git_dirty": bool(status.strip()) if status is not None else None,
    }


def _git(*args: str) -> str | None:
    res = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return res.stdout if res.returncode == 0 else None


def result_key(result: dict[str, Any]) -> tuple[str, str, str]:
    return (result["scenario"], result["model"], result["quant"])


def merge_results(
    existing: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Earlier results stay; a result with the same (scenario, model, quant) is replaced."""
    merged: dict[tuple[str, str, str], dict[str, Any]] = {result_key(r): r for r in existing}
    for r in new:
        merged[result_key(r)] = r
    return list(merged.values())


def load_existing_results(path: Path, today: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text())  # a corrupt report must stop the run, not be overwritten
    if data.get("date") != today:
        print(f"ignoring report from {data.get('date')}: {path}")
        return []
    return list(data.get("results", []))


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        BALLOON_PROMPT,
        "--max-tokens",
        str(BALLOON_MAX_TOKENS),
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
        str(BALLOON_STOP_BELOW_MB),
        "--through-warn",
        "--max-mb",
        str(BALLOON_MAX_MB),
        "--max-seconds",
        str(BALLOON_MAX_SECONDS),
        "--hold-sec",
        "2.0",
    ]
    sampler = SwapSampler()
    model_proc: subprocess.Popen | None = None
    balloon_proc: subprocess.Popen | None = None
    m_err: StampedLines | None = None
    b_err: StampedLines | None = None
    ready_at: float | None = None
    timed_out = False
    try:
        with running_probe(probe_bin, probe_json):
            sampler.start()
            model_proc, _m_out, m_err = spawn_stamped(cmd, env)
            ready_at = m_err.wait_for(READY_RE, READY_TIMEOUT_S)
            if ready_at is None:
                model_proc.kill()
            else:
                # Start the balloon only once generation is underway, so it overlaps decoding.
                balloon_proc, _b_out, b_err = spawn_stamped(balloon_cmd, dict(os.environ))
            try:
                model_proc.wait(timeout=MODEL_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                timed_out = True
                model_proc.kill()
            model_rc = model_proc.wait()
    finally:
        if balloon_proc is not None:
            stop_process(balloon_proc)
        if model_proc is not None and model_proc.poll() is None:
            model_proc.kill()
            model_proc.wait()
        sampler.stop()
        for lines in (m_err, b_err):
            if lines is not None:
                lines.join()

    assert model_proc is not None and m_err is not None
    balloon_text = b_err.text() if b_err is not None else ""
    threshold_m = BALLOON_THRESHOLD_RE.search(balloon_text)
    stop_m = BALLOON_STOP_RE.search(balloon_text)
    probe = read_probe(probe_json)
    gpu = probe.get("gpu_probe", {})
    verdict = evaluate_balloon(
        ready=ready_at is not None,
        model_rc=model_rc,
        model_timed_out=timed_out,
        model_text=m_err.text(),
        balloon_stop_reason=stop_m.group(1) if stop_m else None,
        threshold_epoch=float(threshold_m.group(1)) if threshold_m else None,
        watchdog_events=parse_watchdog_events(m_err.snapshot()),
        swap_samples=sampler.samples,
        swap_error=sampler.error,
        gpu_max_ms=float(gpu.get("max_ms", 9999.0)),
    )
    (out_dir / "balloon-swap-samples.json").write_text(json.dumps(sampler.samples))
    swap_values = [used for _, used in sampler.samples]
    swap_delta = (max(swap_values) - swap_values[0]) if swap_values else 0.0
    return {
        "scenario": "balloon",
        "passed": verdict["passed"],
        "reasons": verdict["reasons"],
        "exit_code": model_rc,
        "timed_out": timed_out,
        "highest_watchdog_level": verdict["highest_watchdog_level"],
        "l2_condition": verdict["l2_condition"],
        "watchdog_entry_latency_s": verdict["watchdog_entry_latency_s"],
        "swap_stop_latency_s": verdict["swap_stop_latency_s"],
        "threshold_epoch": threshold_m.group(1) if threshold_m else None,
        "balloon_stop_reason": stop_m.group(1) if stop_m else None,
        "watchdog_output": m_err.text()[-400:],
        "balloon_output": balloon_text[-300:],
        "swap_delta_mb": round(swap_delta, 1),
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
    """4B + 3 GiB synthetic peer uncommitted reservation (~7 GB scale), then a real run."""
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

    mem_cmd = [str(sydrix_bin), "--profile", "dedicated", "mem", model]
    run_cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        mem_cmd += ["--quant", quant]
        run_cmd += ["--quant", quant]
    run_cmd += ["--no-think", "--prompt", "Say hello.", "--max-tokens", "16"]
    # No GPU-slot wait: admission must answer immediately, not queue behind the reservation.
    env = {k: v for k, v in os.environ.items() if k != "SYDRIX_MEMORY_WAIT"}
    run_res: subprocess.CompletedProcess[str] | None = None
    try:
        with running_probe(probe_bin, probe_json):
            mem_res = subprocess.run(mem_cmd, capture_output=True, text=True, check=False)
            try:
                run_res = subprocess.run(
                    run_cmd, env=env, capture_output=True, text=True, check=False, timeout=300
                )
            except subprocess.TimeoutExpired:
                run_res = None
    finally:
        with locked_registry() as (d, reg, records):
            records = [r for r in records if r["pid"] != my_pid]
            _save_records(d, reg, records)

    probe = read_probe(probe_json)
    swap_delta = float(probe.get("swap_delta_mb", 0.0))
    run_out = "" if run_res is None else run_res.stdout + "\n" + run_res.stderr
    outcome, why = classify_moe_run(
        None if run_res is None else run_res.returncode,
        run_out,
        parse_ready_context(run_out),
        card_default_context(model),
    )
    reasons: list[str] = []
    if outcome not in ("refused_oom", "clamped"):
        reasons.append(why)
    if swap_delta >= MOE_SWAP_LIMIT_MB:
        reasons.append(f"swap grew {swap_delta:.1f} MB (limit {MOE_SWAP_LIMIT_MB:.0f} MB)")
    mem_output = (mem_res.stdout + "\n" + mem_res.stderr).strip()
    return {
        "scenario": "moe-7gb",
        "passed": not reasons,
        "reasons": reasons,
        "outcome": outcome,
        "outcome_reason": why,
        "exit_code": None if run_res is None else run_res.returncode,
        "mem_exit_code": mem_res.returncode,
        "mem_output": mem_output[-500:],
        "run_output": run_out.strip()[-500:],
        "swap_delta_mb": round(swap_delta, 1),
        "gpu_probe": probe.get("gpu_probe", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ADR-007 M6 anti-freeze stress suite")
    parser.add_argument("--model", default="qwen3-4b", help="model id or .sdx path")
    parser.add_argument(
        "--quant", default=DEFAULT_QUANT, help=f"quant variant (default: {DEFAULT_QUANT})"
    )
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
    report_path = out_dir / "report.json"
    # Read the earlier report before running anything, so a corrupt file stops the run early.
    existing = load_existing_results(report_path, today)
    git = git_info()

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
        choice = choose_quant(sydrix_bin, name, args.model, args.quant)
        r = handlers[name](sydrix_bin, probe_bin, args.model, choice["quant_used"], out_dir)
        r.update(choice)
        r["model"] = args.model
        r["quant"] = choice["quant_used"]
        r["timestamp"] = utc_now()
        r.update(git)
        results.append(r)
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"-> {name}: {verdict}", flush=True)
        for reason in r.get("reasons", []):
            print(f"   reason: {reason}", flush=True)

    report = {
        "date": today,
        "updated_at": utc_now(),
        "results": merge_results(existing, results),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nstress report: {report_path}")
    passed = sum(1 for r in results if r["passed"])
    print(f"this run: {passed}/{len(results)} passed")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
