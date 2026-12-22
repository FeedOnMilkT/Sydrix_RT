"""Controlled memory-pressure balloon for ADR-007 M6 stress testing.

Allocates and touches memory in small steps, checking macOS reclaimable memory before every
step, and stops growing as soon as reclaimable memory falls below `--stop-below-mb` (half the
headroom floor) or OS pressure hits warn/critical. Holds for `--hold-sec` (or until SIGTERM)
and exits cleanly so it can never freeze the machine.
"""

from __future__ import annotations

import argparse
import re
import signal
import subprocess
import sys
import time

_STOP = False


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

    # vm_stat prints free excluding speculative, so add speculative here.
    reclaim_pages = (
        pages("Pages free")
        + pages("Pages speculative")
        + pages("Pages inactive")
        + pages("Pages purgeable")
    )
    reclaim_mb = reclaim_pages * page_size / (1024.0 * 1024.0)
    pressure_out = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
    ).strip()
    pressure = int(pressure_out) if pressure_out.isdigit() else 1
    return reclaim_mb, pressure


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
    parser.add_argument("--max-mb", type=int, default=4096, help="hard safety cap in MB")
    parser.add_argument("--hold-sec", type=float, default=3.0, help="hold time after stopping")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    chunks: list[bytearray] = []
    allocated_mb = 0
    step_bytes = args.step_mb * 1024 * 1024

    while not _STOP and allocated_mb < args.max_mb:
        reclaim_mb, pressure = probe_reclaimable_mb()
        if reclaim_mb <= args.stop_below_mb or pressure >= 2:
            print(
                f"balloon: stopping growth at {allocated_mb} MiB "
                f"(reclaimable={reclaim_mb:.0f} MiB, pressure={pressure})",
                file=sys.stderr,
                flush=True,
            )
            break
        buf = bytearray(step_bytes)
        # Touch one byte per 16 KiB page so pages are physically backed.
        for off in range(0, step_bytes, 16384):
            buf[off] = 1
        chunks.append(buf)
        allocated_mb += args.step_mb
        time.sleep(args.interval_ms / 1000.0)

    deadline = time.monotonic() + args.hold_sec
    while not _STOP and time.monotonic() < deadline:
        time.sleep(0.1)

    chunks.clear()
    print(f"balloon: released {allocated_mb} MiB", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
