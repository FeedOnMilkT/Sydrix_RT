"""ADR-007 M6 anti-freeze stress acceptance suite.

The model is by default the largest installed one that this machine can load right now: the more
memory it wires, the harder every scenario is.

Scenarios (ADR-007 acceptance table):
  1. single       The model alone (dedicated, default ctx) answers questions of many kinds, so
                  that a MoE model uses most of its experts: swap delta < 100 MB, normal
                  pressure, probe p99 < 50 ms, max < 200 ms.
  2. balloon      The model generating while a balloon (--through-warn) grows until an L2
                  condition holds: reclaimable below 960 MB, or swap growing faster than 64 MB/s
                  over 1 s (sampled here, independently of the engine). Pass: the watchdog
                  reaches L2 or L3 within 1 s of the first of the two, swap growth stops within
                  2 s of L3 when L3 was entered (L2 frees nothing), probe max < 500 ms. Never
                  passes when L2 was not reached.
  3. prefill-2048 Prefill of 2048 tokens: peak CB < 2x budget (100 ms), probe p99 < 50 ms.
  4. two-procs    Two concurrent processes with SYDRIX_MEMORY_WAIT=600: second queues, never
                  simultaneously holding GPU slot or overlapping excess memory.
  5. refusal      The model next to a synthetic peer reservation of at least 3 GiB, large enough
                  that the full context does not fit. Pass: refused cleanly with OutOfMemory or
                  run with a clamped context, and swap delta < 100 MB. The `sydrix mem` output is
                  kept in the result.
  6. release      Not in the default run, because it makes the system swap a little over 1 GiB. A
                  `run` that stays open answers while a balloon grows until the watchdog itself
                  reaches L3. Pass: the process has given back the KV state within 1 s of L3, the
                  system has the KV state and the Neural Engine's copy back within 1.5 s, and the
                  process is still running.
  7. floor        Not in the default run, because it measures instead of accepting: how little
                  reclaimable memory may be left next to the model, which is what the minimum
                  headroom of admission should be. The model generates while a balloon takes
                  memory down to each level and holds there. Levels are shares of the headroom
                  floor that `sydrix mem` reports, those above what the loaded model leaves being
                  left out. A level is safe when, for as long as it holds, the model generates,
                  swap grows by less than 32 MB, pressure stays normal and the probe stays within
                  the limits of `single`. Pass: the highest level is safe.

Quant: with --quant q8_0, single, balloon, prefill-2048 and release fall back to q4_k_m if
`sydrix mem` says the weights cannot fit at any context. The result records quant_requested,
quant_used and the reason.

Results are merged into .scratch/bench/<date>-stress/report.json by (scenario, model, quant, ctx).
Each result carries its own timestamp, quant and git revision with a dirty flag. The exit status
reflects only the scenarios run in this invocation.

Usage: scripts/dev stress [--scenarios 1,2,3,4,5,6,7] [--model <id>] [--quant <quant>] [--ctx N]
                          [--levels 1,0.75,0.625,0.5]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

STRESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STRESS_DIR.parent))  # tools/bench

from balloon import probe_reclaimable_mb, probe_swap_used_mb  # noqa: E402
from common import REPO_ROOT, SYDRIX_BIN, build_sydrix, git_revision, sydrix_home  # noqa: E402
from gpu_slot import locked_registry, reserved_memory  # noqa: E402
from observe import (  # noqa: E402
    SWAP_RATE_LIMIT_MB_S,
    MemorySampler,
    StampedLines,
    SwapSampler,
    first_entry_epoch,
    parse_watchdog_events,
    read_probe,
    running_probe,
    spawn_stamped,
    stop_process,
    swap_rate_epoch,
    swap_stop_latency,
)

ALL_SCENARIOS = [
    "single",
    "balloon",
    "prefill-2048",
    "two-procs",
    "refusal",
    "release",
    "floor",
]
SCENARIO_ALIASES = {
    "1": "single",
    "2": "balloon",
    "3": "prefill-2048",
    "4": "two-procs",
    "5": "refusal",
    "6": "release",
    "7": "floor",
}

DEFAULT_QUANT = "q4_k_m"
FALLBACK_QUANT = "q4_k_m"
QUANT_FALLBACK_SCENARIOS = frozenset({"single", "balloon", "prefill-2048", "release"})

# Balloon: stop slightly under the 1024 MB L2 line (half of the 2048 MB dedicated headroom floor).
BALLOON_STOP_BELOW_MB = 960.0
# Large enough to reach the line on an idle 16 GB machine next to a 4B q4_k_m model; the balloon's
# real stops are the line itself, critical pressure and swap growth.
BALLOON_MAX_MB = 6144
BALLOON_MAX_SECONDS = 90
BALLOON_MAX_TOKENS = 1024  # keeps decoding until the balloon has reached the line
BALLOON_PROMPT = (
    "Write a long, detailed essay on how unified memory works on Apple Silicon: caches, "
    "bandwidth, paging and memory pressure. Keep writing for as long as you can."
)
# Release: past the 1 GiB of swap growth that is L3, but not far.
RELEASE_SWAP_LIMIT_MB = 1280
RELEASE_MAX_MB = 10240
RELEASE_CTX = 4096  # leaves room for the Neural Engine's copy of a 4B model
RELEASE_MAX_TOKENS = 3500
RELEASE_LIMIT_S = 1.0
# The GPU driver keeps memory wired for about 1 s after its last use (ADR-010).
RELEASE_WIRED_LIMIT_S = 1.5
RELEASE_WATCH_S = 3.0
SINGLE_ANSWER_TOKENS = 300
SINGLE_SWAP_STOP_MB = 512.0
SINGLE_PROMPTS = (
    "Write a Rust function that merges overlapping intervals, with tests.",
    "用中文介绍一下长江流域的地理和历史。",
    "Prove that there are infinitely many primes, then give a second, different proof.",
    "Write a SQL schema and three queries for a library that lends books.",
    "Explain how to diagnose a full disk on a Linux server, with the shell commands.",
    "Écris une courte histoire sur un phare abandonné.",
    "Write a Python script that parses nginx logs and prints the slowest URLs as JSON.",
    "请用中文写一份周报，内容是修复了登录接口的超时问题。",
    "Compare the causes of the French and the Russian revolution.",
    "Write a C++ lock-free single-producer single-consumer queue and explain the memory order.",
)
# Floor: from the full headroom down to the minimum, which is half of it.
FLOOR_LEVELS = "1,0.75,0.625,0.5"
FLOOR_HOLD_S = 8.0
FLOOR_CTX = 4096  # what a model is let in with when memory is tight
FLOOR_ANSWERS = 200  # more than it gets to before the balloon is done
FLOOR_ANSWER_TOKENS = 400
FLOOR_PROMPT = "Explain one aspect of unified memory on Apple Silicon in several paragraphs."
FLOOR_SWAP_LIMIT_MB = 32.0
READY_TIMEOUT_S = 240
MODEL_TIMEOUT_S = 300
WATCHDOG_ENTRY_LIMIT_S = 1.0
SWAP_STOP_LIMIT_S = 2.0
PROBE_MAX_LIMIT_MS = 500.0
REFUSAL_SWAP_LIMIT_MB = 100.0

LEVEL_NAMES = {0: "L0 (normal)", 1: "L1 (tighten)", 2: "L2 (throttle)", 3: "L3 (release)"}
READY_RE = re.compile(r"^ready\s+context\s+(\d+) tokens")
UNITS_RE = re.compile(r"^ready\s.* on ([a-z+]+),", re.MULTILINE)
STATE_RE = re.compile(r"^state \(KV\)\s+([\d.]+) (GiB|MiB)", re.MULTILINE)
L3_RE = re.compile(r"\[memory watchdog\] L3 \(")
BALLOON_THRESHOLD_RE = re.compile(r"balloon: threshold crossed epoch=([\d.]+)")
BALLOON_STOP_RE = re.compile(r"balloon: (?:stopping growth|releasing) \((\w+)\)")
MEM_HEADROOM_RE = re.compile(r"^headroom floor\s+([\d.]+) GiB", re.MULTILINE)
ANSWER_RE = re.compile(r"^\[prompt \d+ tokens")
MEM_FIT_RE = re.compile(r"max fitting ctx\s+(\d+)\s*/\s*(\d+) tokens")


def find_probe_binary() -> Path:
    for preset in ("release", "dev"):
        p = REPO_ROOT / "build" / preset / "tools" / "bench" / "stress" / "sydrix_stress_probe"
        if p.is_file():
            return p
    raise SystemExit("sydrix_stress_probe not built; run cmake --build --preset dev")


def find_sydrix_binary(skip_build: bool) -> Path:
    if not skip_build:
        return build_sydrix()
    debug = REPO_ROOT / "build" / "cargo" / "debug" / "sydrix"
    for binary in (SYDRIX_BIN, debug):
        if binary.is_file():
            return binary
    raise SystemExit("no sydrix binary found; omit --skip-build")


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


def used_units(text: str) -> str | None:
    """Compute units from the `ready` line: a scenario says nothing about a unit it did not use."""
    m = UNITS_RE.search(text)
    return m.group(1) if m else None


def card_default_context(model: str) -> int | None:
    """Dedicated-profile default context from configs/models/<model>.toml, or None."""
    path = REPO_ROOT / "configs" / "models" / f"{model}.toml"
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return int(tomllib.load(fh)["profiles"]["dedicated"]["max_context"])


def classify_refusal(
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


def largest_model(sydrix_bin: Path) -> tuple[str, str]:
    """(model, quant) of the largest installed .sdx that `sydrix mem` would load right now."""
    files = sorted(
        (sydrix_home() / "models").glob("*/*.sdx"), key=lambda p: p.stat().st_size, reverse=True
    )
    for p in files:
        fit, _ = mem_fit_context(sydrix_bin, p.parent.name, p.stem)
        if fit:
            return p.parent.name, p.stem
    raise SystemExit("no installed model fits the memory that is free right now")


def result_key(result: dict[str, Any]) -> tuple[str, str, str, int]:
    return (result["scenario"], result["model"], result["quant"], result.get("ctx", 0))


def merge_results(
    existing: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Earlier results stay; a result with the same key is replaced."""
    merged: dict[tuple[str, str, str, int], dict[str, Any]] = {result_key(r): r for r in existing}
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
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path, ctx: int = 0
) -> dict[str, Any]:
    probe_json = out_dir / "single-probe.json"
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += ["--ctx", str(ctx), "--no-think", "--max-tokens", str(SINGLE_ANSWER_TOKENS)]
    env = {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}
    memory: list[tuple[float, float]] = []  # (reclaimable, swap) in MB, twice a second
    stopped = ""
    with running_probe(probe_bin, probe_json):
        proc, _out, err = spawn_stamped(cmd, env, stdin=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            with contextlib.suppress(BrokenPipeError):  # it was refused, see its output
                proc.stdin.write("".join(f"{p}\n/reset\n" for p in SINGLE_PROMPTS))
                proc.stdin.close()
            deadline = time.monotonic() + MODEL_TIMEOUT_S
            while proc.poll() is None and not stopped:
                memory.append((probe_reclaimable_mb()[0], probe_swap_used_mb()))
                if memory[-1][1] - memory[0][1] > SINGLE_SWAP_STOP_MB:
                    stopped = f"stopped: swap grew by more than {SINGLE_SWAP_STOP_MB:.0f} MB"
                elif time.monotonic() > deadline:
                    stopped = f"stopped: not done within {MODEL_TIMEOUT_S} s"
                time.sleep(0.5)
        finally:
            stop_process(proc)
            err.join()
    (out_dir / "single-memory.json").write_text(json.dumps(memory))
    probe = read_probe(probe_json)
    gpu = probe.get("gpu_probe", {})
    swap_delta = float(probe.get("swap_delta_mb", 9999.0))
    max_p = probe.get("max_pressure", "unknown")
    answers = sum(1 for _, line in err.snapshot() if ANSWER_RE.search(line))
    reasons = [
        text
        for bad, text in (
            (stopped != "", stopped),
            (proc.returncode != 0, f"exit code {proc.returncode}"),
            (answers < len(SINGLE_PROMPTS), f"{answers} of {len(SINGLE_PROMPTS)} answers"),
            (swap_delta >= 100.0, f"swap grew {swap_delta:.0f} MB"),
            (max_p != "normal", f"pressure {max_p}"),
            (float(gpu.get("p99_ms", 9999.0)) >= 50.0, f"probe p99 {gpu.get('p99_ms')} ms"),
            (float(gpu.get("max_ms", 9999.0)) >= 200.0, f"probe max {gpu.get('max_ms')} ms"),
        )
        if bad
    ]
    return {
        "scenario": "single",
        "passed": not reasons,
        "reasons": reasons,
        "units": used_units(err.text()),
        "exit_code": proc.returncode,
        "stderr": err.text()[:600],
        "swap_delta_mb": round(swap_delta, 1),
        "lowest_reclaimable_mb": round(min((r for r, _ in memory), default=0.0)),
        "max_pressure": max_p,
        "gpu_probe": gpu,
        "timer_probe": probe.get("timer_probe", {}),
    }


def scenario_balloon(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path, ctx: int = 0
) -> dict[str, Any]:
    probe_json = out_dir / "balloon-probe.json"
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += [
        "--ctx",
        str(ctx),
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
        "units": used_units(m_err.text()),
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


def drop_after(samples: list[tuple[float, float]], epoch: float, mb: float) -> dict[str, Any]:
    """How much a memory reading fell after `epoch`, and how long it took to fall by `mb`."""
    before = next((v for t, v in reversed(samples) if t <= epoch), 0.0)
    after = [(t, v) for t, v in samples if t > epoch]
    done = next((t for t, v in after if before - v >= mb), None)
    return {
        "expected_mb": round(mb),
        "fell_mb": round(before - min((v for _, v in after), default=before)),
        "latency_s": None if done is None else round(done - epoch, 3),
    }


def evaluate_release(
    *,
    release_epoch: float | None,
    memory: list[tuple[float, float, float]],
    state_mb: float,
    ane_mb: float,
    alive: bool,
) -> dict[str, Any]:
    """Were the KV state and the Neural Engine's copy given back in time after the L3?"""
    if release_epoch is None:
        return {"passed": False, "reasons": ["the watchdog never reached L3"]}
    footprint = drop_after([(t, f) for t, f, _ in memory], release_epoch, state_mb)
    wired = drop_after([(t, w) for t, _, w in memory], release_epoch, state_mb + ane_mb)
    reasons = [] if alive else ["the process ended"]
    for name, drop, limit in (
        ("footprint", footprint, RELEASE_LIMIT_S),
        ("wired memory", wired, RELEASE_WIRED_LIMIT_S),
    ):
        if drop["latency_s"] is None:
            reasons.append(f"{name} fell by {drop['fell_mb']} of {drop['expected_mb']} MB")
        elif drop["latency_s"] > limit:
            reasons.append(f"{name} fell after {drop['latency_s']} s (limit {limit} s)")
    return {"passed": not reasons, "reasons": reasons, "footprint": footprint, "wired": wired}


def release_sizes_mb(sydrix_bin: Path, model: str, quant: str | None) -> tuple[float, float]:
    """(KV state of the release scenario's context, the Neural Engine's copy of the weights)"""
    cmd = [str(sydrix_bin), "--profile", "dedicated", "mem", model, "--ctx", str(RELEASE_CTX)]
    cmd += ["--quant", quant] if quant else []
    # Exits 1 when the model would not fit at this moment, which does not matter here.
    out = subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    m = STATE_RE.search(out)
    if m is None:
        raise SystemExit(f"sydrix mem printed no state line:\n{out}")
    state = float(m.group(1)) * (1024.0 if m.group(2) == "GiB" else 1.0)
    found = sydrix_home().glob(f"calib/*/{model}/ane/{quant}/coreml-8bit/manifest.json")
    ane = max((json.loads(p.read_text())["weight_bytes"] for p in found), default=0) / 2**20
    return state, ane


def scenario_release(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    probe_json = out_dir / "release-probe.json"
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model, "--ctx", str(RELEASE_CTX)]
    cmd += ["--quant", quant] if quant else []
    cmd += ["--no-think", "--max-tokens", str(RELEASE_MAX_TOKENS)]
    balloon_cmd = [sys.executable, str(STRESS_DIR / "balloon.py"), "--through-warn"]
    balloon_cmd += ["--interval-ms", "100", "--stop-below-mb", "0", "--hold-sec", "0"]
    balloon_cmd += ["--max-mb", str(RELEASE_MAX_MB), "--max-seconds", str(BALLOON_MAX_SECONDS)]
    balloon_cmd += ["--swap-limit-mb", str(RELEASE_SWAP_LIMIT_MB)]
    sampler = SwapSampler()
    release_epoch: float | None = None
    memory: MemorySampler | None = None
    balloon_proc: subprocess.Popen | None = None
    b_err: StampedLines | None = None
    alive = False
    with running_probe(probe_bin, probe_json):
        sampler.start()
        proc, _out, err = spawn_stamped(cmd, dict(os.environ), stdin=subprocess.PIPE)
        try:
            if err.wait_for(READY_RE, READY_TIMEOUT_S) is not None:
                memory = MemorySampler(proc.pid)
                assert proc.stdin is not None
                proc.stdin.write(BALLOON_PROMPT + "\n")
                proc.stdin.flush()  # and left open: the process must outlive the release
                balloon_proc, _b_out, b_err = spawn_stamped(balloon_cmd, dict(os.environ))
                release_epoch = err.wait_for(L3_RE, BALLOON_MAX_SECONDS + 10)
                time.sleep(RELEASE_WATCH_S if release_epoch is not None else 0)
                alive = proc.poll() is None
        finally:
            if balloon_proc is not None:
                stop_process(balloon_proc)
            if memory is not None:
                memory.stop()
            proc.kill()
            proc.wait()
            sampler.stop()
            for lines in (err, b_err):
                if lines is not None:
                    lines.join()
    samples = memory.samples if memory is not None else []
    (out_dir / "release-memory.json").write_text(json.dumps(samples))
    units = used_units(err.text())
    state_mb, ane_mb = release_sizes_mb(sydrix_bin, model, quant)
    verdict = evaluate_release(
        release_epoch=release_epoch,
        memory=samples,
        state_mb=state_mb,
        ane_mb=ane_mb if "ane" in (units or "") else 0.0,
        alive=alive,
    )
    swap_values = [used for _, used in sampler.samples]
    probe = read_probe(probe_json)
    return {
        "scenario": "release",
        "units": units,
        **verdict,
        "watchdog_output": err.text()[-600:],
        "balloon_output": b_err.text()[-300:] if b_err is not None else "",
        "swap_delta_mb": round(max(swap_values) - swap_values[0], 1) if swap_values else 0.0,
        "max_pressure": probe.get("max_pressure", "normal"),
        "gpu_probe": probe.get("gpu_probe", {}),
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
    units = None
    if bench_json.is_file():
        data = json.loads(bench_json.read_text())
        units = data.get("prefill_units")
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
        "units": units,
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
        "units": used_units(err1),
        "exit_codes": [p1.returncode, p2.returncode],
        "max_concurrent_gpu_slots": max_slots,
        "max_concurrent_reserved_procs": max_reserved_procs,
        "observed_wait_log": saw_waiting,
        "stderr_1": err1.strip()[-250:],
        "stderr_2": err2.strip()[-250:],
    }


def refusal_peer_bytes(mem_output: str) -> int:
    """At least 3 GiB, and enough that the model misses its full context by 1 GiB: how much 3 GiB
    leaves depends on what the machine has free."""
    gib = {
        key: float(m.group(1))
        for key in ("available now", "total needed")
        if (m := re.search(rf"^{key}\s+([\d.]+) GiB", mem_output, re.MULTILINE))
    }
    spare = gib["available now"] - gib["total needed"] if len(gib) == 2 else 0.0
    return int(max(3.0, spare + 1.0) * (1 << 30))


def scenario_refusal(
    sydrix_bin: Path, probe_bin: Path, model: str, quant: str | None, out_dir: Path
) -> dict[str, Any]:
    """A real run next to a synthetic peer reservation of 3 GiB or more."""
    probe_json = out_dir / "refusal-probe.json"
    mem_cmd = [str(sydrix_bin), "--profile", "dedicated", "mem", model]
    run_cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        mem_cmd += ["--quant", quant]
        run_cmd += ["--quant", quant]
    run_cmd += ["--no-think", "--prompt", "Say hello.", "--max-tokens", "16"]
    # No GPU-slot wait: admission must answer immediately, not queue behind the reservation.
    env = {k: v for k, v in os.environ.items() if k != "SYDRIX_MEMORY_WAIT"}
    run_res: subprocess.CompletedProcess[str] | None = None
    idle = subprocess.run(mem_cmd, capture_output=True, text=True, check=False)
    peer_bytes = refusal_peer_bytes(idle.stdout)
    peer = reserved_memory("stress-synthetic-reservation", peer_bytes)
    with peer, running_probe(probe_bin, probe_json):
        mem_res = subprocess.run(mem_cmd, capture_output=True, text=True, check=False)
        with contextlib.suppress(subprocess.TimeoutExpired):
            run_res = subprocess.run(
                run_cmd, env=env, capture_output=True, text=True, check=False, timeout=300
            )

    probe = read_probe(probe_json)
    swap_delta = float(probe.get("swap_delta_mb", 0.0))
    run_out = "" if run_res is None else run_res.stdout + "\n" + run_res.stderr
    outcome, why = classify_refusal(
        None if run_res is None else run_res.returncode,
        run_out,
        parse_ready_context(run_out),
        card_default_context(model),
    )
    reasons: list[str] = []
    if outcome not in ("refused_oom", "clamped"):
        reasons.append(why)
    if swap_delta >= REFUSAL_SWAP_LIMIT_MB:
        reasons.append(f"swap grew {swap_delta:.1f} MB (limit {REFUSAL_SWAP_LIMIT_MB:.0f} MB)")
    mem_output = (mem_res.stdout + "\n" + mem_res.stderr).strip()
    return {
        "scenario": "refusal",
        "peer_reserved_gib": round(peer_bytes / (1 << 30), 2),
        "passed": not reasons,
        "reasons": reasons,
        "units": used_units(run_out),
        "outcome": outcome,
        "outcome_reason": why,
        "exit_code": None if run_res is None else run_res.returncode,
        "mem_exit_code": mem_res.returncode,
        "mem_output": mem_output[-500:],
        "run_output": run_out.strip()[-500:],
        "swap_delta_mb": round(swap_delta, 1),
        "gpu_probe": probe.get("gpu_probe", {}),
    }


def safe_floor(levels: list[dict[str, Any]]) -> float | None:
    """The lowest level that is safe, as is every level above it. None: the first is not."""
    lowest = None
    for r in levels:
        gpu = r["gpu_probe"]
        r["reasons"] = [
            text
            for bad, text in (
                (r["cut_short"], "the balloon had to let go"),
                (r["model_idle"], "the model was not generating"),
                (r["swap_delta_mb"] >= FLOOR_SWAP_LIMIT_MB, f"swap grew {r['swap_delta_mb']} MB"),
                (r["max_pressure"] != "normal", f"pressure {r['max_pressure']}"),
                (float(gpu.get("p99_ms", 9999.0)) >= 50.0, f"probe p99 {gpu.get('p99_ms')} ms"),
                (float(gpu.get("max_ms", 9999.0)) >= 200.0, f"probe max {gpu.get('max_ms')} ms"),
            )
            if bad
        ]
    for r in levels:
        if r["reasons"]:
            break
        lowest = r["level_mb"]
    return lowest


def scenario_floor(
    sydrix_bin: Path,
    probe_bin: Path,
    model: str,
    quant: str | None,
    out_dir: Path,
    ctx: int = 0,
    levels: tuple[float, ...] = (),
) -> dict[str, Any]:
    cmd = [str(sydrix_bin), "--profile", "dedicated", "run", model]
    if quant:
        cmd += ["--quant", quant]
    cmd += ["--ctx", str(ctx or FLOOR_CTX), "--no-think"]
    cmd += ["--max-tokens", str(FLOOR_ANSWER_TOKENS)]
    _, mem_output = mem_fit_context(sydrix_bin, model, quant or DEFAULT_QUANT)
    headroom = MEM_HEADROOM_RE.search(mem_output)
    if headroom is None:
        raise SystemExit(f"sydrix mem printed no headroom line:\n{mem_output}")
    levels_mb = [round(share * float(headroom.group(1)) * 1024) for share in levels]
    # Longer than a probe runs, so that the balloon still holds when the probe ends.
    balloon_cmd = [sys.executable, str(STRESS_DIR / "balloon.py"), "--through-warn"]
    balloon_cmd += ["--interval-ms", "100", "--hold-sec", str(FLOOR_HOLD_S + 2.0)]
    balloon_cmd += ["--max-mb", str(RELEASE_MAX_MB), "--max-seconds", "150"]
    model_proc: subprocess.Popen | None = None
    balloon_proc: subprocess.Popen | None = None
    m_err: StampedLines | None = None
    b_err: StampedLines | None = None
    measured: list[dict[str, Any]] = []
    left_mb: float | None = None
    try:
        model_proc, _m_out, m_err = spawn_stamped(
            cmd, {**os.environ, "SYDRIX_MEMORY_WAIT": "600"}, stdin=subprocess.PIPE
        )
        if m_err.wait_for(READY_RE, READY_TIMEOUT_S) is not None:
            assert model_proc.stdin is not None
            # /reset: every answer starts from an empty context, so it never fills up.
            model_proc.stdin.write(f"{FLOOR_PROMPT}\n/reset\n" * FLOOR_ANSWERS)
            model_proc.stdin.flush()
            m_err.wait_for(ANSWER_RE, READY_TIMEOUT_S)  # by now the GPU has wired the weights
            left_mb = probe_reclaimable_mb()[0]
            levels_mb = [mb for mb in levels_mb if mb < left_mb]
            balloon_cmd += ["--stop-below-mb", *(str(mb) for mb in levels_mb)]
            if levels_mb:
                balloon_proc, _b_out, b_err = spawn_stamped(balloon_cmd, dict(os.environ))
            for level in levels_mb:
                at = re.compile(rf"threshold crossed epoch=[\d.]+ level={level:.0f}$")
                if b_err.wait_for(at, BALLOON_MAX_SECONDS) is None:
                    break  # it let go, or ran into its cap, before it got there
                probe_json = out_dir / f"floor-{level:.0f}-probe.json"
                started = time.time()
                with running_probe(probe_bin, probe_json):
                    time.sleep(FLOOR_HOLD_S)
                probe = read_probe(probe_json)
                events = parse_watchdog_events(m_err.snapshot())
                answers = sum(1 for _, line in m_err.snapshot() if ANSWER_RE.search(line))
                measured.append(
                    {
                        "level_mb": level,
                        "cut_short": "balloon: releasing" in b_err.text(),
                        "model_idle": model_proc.poll() is not None or answers >= FLOOR_ANSWERS,
                        "swap_delta_mb": round(float(probe.get("swap_delta_mb", 9999.0)), 1),
                        "max_pressure": probe.get("max_pressure", "unknown"),
                        "watchdog_level": LEVEL_NAMES[
                            max(
                                (lvl for t, lvl in events if t >= started),
                                default=events[-1][1] if events else 0,
                            )
                        ],
                        "gpu_probe": probe.get("gpu_probe", {}),
                        "timer_probe": probe.get("timer_probe", {}),
                    }
                )
    finally:
        for proc in (balloon_proc, model_proc):  # the balloon first: it frees memory at once
            if proc is not None:
                stop_process(proc)
        for lines in (m_err, b_err):
            if lines is not None:
                lines.join()
    lowest = safe_floor(measured)
    reasons = [f"{r['level_mb']:.0f} MB: {why}" for r in measured for why in r["reasons"]]
    if not levels_mb:
        reasons.append("the loaded model leaves less than the lowest level")
    elif len(measured) < len(levels_mb):
        stop = re.search(r"balloon: (?!threshold).*\(\w+\).*", b_err.text() if b_err else "")
        reasons.append(
            f"reached {len(measured)} of {len(levels_mb)} levels; {stop.group(0) if stop else ''}"
        )
    return {
        "scenario": "floor",
        "passed": lowest is not None,
        "units": used_units(m_err.text()),
        "left_by_model_mb": None if left_mb is None else round(left_mb),
        "lowest_safe_mb": lowest,
        "levels": measured,
        "reasons": reasons,
        "model_output": m_err.text()[-400:],
        "balloon_output": b_err.text()[-1200:] if b_err is not None else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ADR-007 M6 anti-freeze stress suite")
    parser.add_argument(
        "--model", help="model id or .sdx path (default: the largest installed one that fits)"
    )
    parser.add_argument("--quant", help=f"quant variant of --model (default: {DEFAULT_QUANT})")
    parser.add_argument(
        "--scenarios",
        default="1,2,3,4,5",
        help="comma-separated scenario numbers or names (default: 1,2,3,4,5)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=0,
        help="context of single and balloon (default: the model card's); a short one leaves room "
        "for the Neural Engine's copy of a 4B model",
    )
    parser.add_argument(
        "--levels",
        default=FLOOR_LEVELS,
        help=f"for floor, shares of the full headroom (default: {FLOOR_LEVELS})",
    )
    parser.add_argument("--skip-build", action="store_true", help="reuse existing sydrix binary")
    args = parser.parse_args()
    levels = tuple(sorted((float(share) for share in args.levels.split(",")), reverse=True))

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
    if args.model is None:
        args.model, args.quant = largest_model(sydrix_bin)
    args.quant = args.quant or DEFAULT_QUANT
    print(f"model: {args.model} {args.quant}")

    today = dt.datetime.now().strftime("%Y%m%d")
    out_dir = REPO_ROOT / ".scratch" / "bench" / f"{today}-stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    # Read the earlier report before running anything, so a corrupt file stops the run early.
    existing = load_existing_results(report_path, today)
    git_rev, git_dirty = git_revision()

    handlers = {
        "single": scenario_single,
        "balloon": scenario_balloon,
        "prefill-2048": scenario_prefill_2048,
        "two-procs": scenario_two_procs,
        "refusal": scenario_refusal,
        "release": scenario_release,
        "floor": scenario_floor,
    }

    results: list[dict[str, Any]] = []
    for idx, name in enumerate(selected):
        if idx > 0:
            # Give macOS a short settle window to reclaim Metal buffers from the prior scenario.
            time.sleep(2.0)
        print(f"=== stress scenario: {name} ===", flush=True)
        choice = choose_quant(sydrix_bin, name, args.model, args.quant)
        extra: dict[str, Any] = {}
        if name in ("single", "balloon", "floor"):
            extra["ctx"] = args.ctx
        if name == "floor":
            extra["levels"] = levels
        r = handlers[name](
            sydrix_bin, probe_bin, args.model, choice["quant_used"], out_dir, **extra
        )
        r.update(choice)
        r["ctx"] = args.ctx if "ctx" in extra else 0
        r["model"] = args.model
        r["quant"] = choice["quant_used"]
        r["timestamp"] = utc_now()
        r["git_rev"] = git_rev
        r["git_dirty"] = git_dirty
        results.append(r)
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"-> {name}: {verdict} on {r['units']}", flush=True)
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
