"""Controlled memory-pressure balloon for ADR-007 M6 stress testing.

Allocates and touches memory in small steps, checking macOS reclaimable memory and swap before
every step. By default it stops growing as soon as reclaimable memory falls below
`--stop-below-mb` (half the headroom floor) or OS pressure reaches warn. `--through-warn` keeps
growing through warn so the watchdog's L2 (reclaimable below half the headroom floor) is actually
reached; it still stops at `--stop-below-mb`.

Always in force:
- critical pressure (level 4): stop and release all memory immediately, no hold;
- swap used more than `--swap-limit-mb` (512; at most 1536) above its value at start: stop and
  release immediately, no hold;
- `--max-mb` is a hard cap on allocation, and `--max-seconds` a wall-clock limit.
Near the threshold the step shrinks to 32 MB so the stop point is not overshot.

The balloon holds for `--hold-sec` (or until SIGTERM) and then exits cleanly, so it can never
freeze the machine.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time

_STOP = False

PRESSURE_WARN = 2
PRESSURE_CRITICAL = 4
SWAP_GROWTH_LIMIT_MB = 512.0
MAX_SWAP_GROWTH_LIMIT_MB = 1536.0  # the engine's L3 needs more than 1 GiB
NEAR_THRESHOLD_MB = 512.0
FINE_STEP_MB = 32
FILL_BLOCK_BYTES = 1024 * 1024

# Reasons that release memory without holding. Everything else holds for --hold-sec first.
IMMEDIATE_RELEASE_REASONS = frozenset({"critical", "swap"})


def _on_signal(_sig: int, _frame: object) -> None:
    global _STOP
    _STOP = True


def probe_reclaimable_mb() -> tuple[float, int]:
    """Returns (reclaimable_mb, pressure_level) via vm_stat and sysctl."""
    vm = subprocess.check_output(["vm_stat"], text=True)
    ps_match = re.search(r"page size of (\d+) bytes", vm)
    page_size = int(ps_match.group(1)) if ps_match else 16384

    def pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm)
        return int(m.group(1)) if m else 0

    # As reclaimable_pages() in engine/src/resource/memory.cpp; vm_stat's "free" already leaves out
    # the speculative pages, which are file-backed.
    reclaim_pages = pages("Pages free") + pages("File-backed pages") + pages("Pages purgeable")
    reclaim_mb = reclaim_pages * page_size / (1024.0 * 1024.0)
    pressure_out = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
    ).strip()
    pressure = int(pressure_out) if pressure_out.isdigit() else 1
    return reclaim_mb, pressure


_SWAP_UNIT_MB = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0}


def parse_swap_used_mb(vm_swapusage: str) -> float:
    """Parses `sysctl -n vm.swapusage`, e.g. 'total = 2048.00M  used = 12.50M  free = ...'."""
    m = re.search(r"used\s*=\s*([\d.]+)([KMG])", vm_swapusage)
    if m is None:
        raise ValueError(f"unrecognised vm.swapusage output: {vm_swapusage!r}")
    return float(m.group(1)) * _SWAP_UNIT_MB[m.group(2)]


def probe_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return parse_swap_used_mb(out)


def next_step_mb(reclaim_mb: float, stop_below_mb: float, step_mb: int, room_mb: int) -> int:
    """MB to allocate next: a fine step near the threshold, never past the cap's room."""
    step = step_mb
    if reclaim_mb - stop_below_mb < NEAR_THRESHOLD_MB:
        step = min(step, FINE_STEP_MB)
    return max(1, min(step, room_mb))


def decide_stop(
    *,
    reclaim_mb: float,
    pressure: int,
    swap_growth_mb: float,
    allocated_mb: int,
    elapsed_s: float,
    stop_below_mb: float,
    max_mb: int,
    max_seconds: float,
    through_warn: bool,
    swap_limit_mb: float = SWAP_GROWTH_LIMIT_MB,
) -> str:
    """Returns the reason to stop growing, or "" to keep growing.

    Safety checks come first and are not affected by `through_warn`.
    """
    if pressure >= PRESSURE_CRITICAL:
        return "critical"
    if swap_growth_mb > min(swap_limit_mb, MAX_SWAP_GROWTH_LIMIT_MB):
        return "swap"
    if reclaim_mb <= stop_below_mb:
        return "threshold"
    if not through_warn and pressure >= PRESSURE_WARN:
        return "warn"
    if allocated_mb >= max_mb:
        return "cap"
    if elapsed_s >= max_seconds:
        return "time"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe memory-pressure balloon for ADR-007 M6")
    parser.add_argument("--step-mb", type=int, default=64, help="MB per step")
    parser.add_argument("--interval-ms", type=int, default=200, help="sleep between steps")
    parser.add_argument(
        "--stop-below-mb",
        type=float,
        default=1024.0,
        help="stop growing when reclaimable RAM drops below this MB (half headroom floor)",
    )
    parser.add_argument(
        "--through-warn",
        action="store_true",
        help="keep growing through OS pressure warn; stop only at --stop-below-mb or critical",
    )
    parser.add_argument("--max-mb", type=int, default=4096, help="hard safety cap in MB")
    parser.add_argument(
        "--max-seconds", type=float, default=120.0, help="wall-clock limit for growing, seconds"
    )
    parser.add_argument("--swap-limit-mb", type=float, default=SWAP_GROWTH_LIMIT_MB)
    parser.add_argument("--hold-sec", type=float, default=3.0, help="hold time after stopping")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Random data: macOS compresses idle zero pages to almost nothing, so a zero-filled balloon
    # takes no memory from the system. Compression works per page, so one repeated block is enough.
    fill = os.urandom(FILL_BLOCK_BYTES)
    chunks: list[bytearray] = []
    allocated_mb = 0
    swap_start_mb = probe_swap_used_mb()
    started = time.monotonic()
    reason = ""

    while True:
        if _STOP:
            reason = "signal"
            break
        reclaim_mb, pressure = probe_reclaimable_mb()
        swap_growth_mb = probe_swap_used_mb() - swap_start_mb
        reason = decide_stop(
            reclaim_mb=reclaim_mb,
            pressure=pressure,
            swap_growth_mb=swap_growth_mb,
            allocated_mb=allocated_mb,
            elapsed_s=time.monotonic() - started,
            stop_below_mb=args.stop_below_mb,
            max_mb=args.max_mb,
            max_seconds=args.max_seconds,
            through_warn=args.through_warn,
            swap_limit_mb=args.swap_limit_mb,
        )
        if reason:
            if reason == "threshold":
                # Wall-clock stamp so the runner can compare it with watchdog log arrival times.
                print(
                    f"balloon: threshold crossed epoch={time.time():.3f} "
                    f"reclaimable={reclaim_mb:.0f} MiB allocated={allocated_mb} MiB",
                    file=sys.stderr,
                    flush=True,
                )
            print(
                f"balloon: stopping growth ({reason}) at {allocated_mb} MiB "
                f"(reclaimable={reclaim_mb:.0f} MiB, pressure={pressure}, "
                f"swap_growth={swap_growth_mb:.0f} MiB)",
                file=sys.stderr,
                flush=True,
            )
            break

        step_mb = next_step_mb(
            reclaim_mb, args.stop_below_mb, args.step_mb, args.max_mb - allocated_mb
        )
        step_bytes = step_mb * 1024 * 1024
        chunks.append(bytearray(fill * (step_bytes // FILL_BLOCK_BYTES)))
        allocated_mb += step_mb
        time.sleep(args.interval_ms / 1000.0)

    if reason not in IMMEDIATE_RELEASE_REASONS and reason != "signal":
        deadline = time.monotonic() + args.hold_sec
        while not _STOP and time.monotonic() < deadline:
            time.sleep(0.1)

    chunks.clear()
    print(f"balloon: released {allocated_mb} MiB", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
