"""Watching a stress run: the desktop latency probe, stamped output lines, swap samples and the
engine's watchdog messages."""

from __future__ import annotations

import contextlib
import ctypes
import json
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, Any

from balloon import probe_swap_used_mb

SWAP_STEP_MB = 1.0
# The engine's swapout condition for L2 (WatchdogConfig in engine/src/resource/watchdog.hpp).
SWAP_RATE_LIMIT_MB_S = 64.0
SWAP_RATE_WINDOW_S = 1.0
WATCHDOG_LEVEL_RE = re.compile(r"\[memory watchdog\] L([0-3]) \(")
WATCHDOG_NORMAL_RE = re.compile(r"\[memory watchdog\] returned to normal")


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
    cmd: list[str], env: dict[str, str], stdin: int | None = None
) -> tuple[subprocess.Popen, StampedLines, StampedLines]:
    pipe = subprocess.PIPE
    proc = subprocess.Popen(cmd, env=env, stdin=stdin, stdout=pipe, stderr=pipe, text=True)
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


def probe_wired_mb() -> float:
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of (\d+) bytes", vm)
    wired = re.search(r"Pages wired down:\s+(\d+)\.", vm)
    if page is None or wired is None:
        raise ValueError(f"unrecognised vm_stat output: {vm!r}")
    return int(wired.group(1)) * int(page.group(1)) / 2**20


class MemorySampler:
    """Samples (time, footprint of one process, wired memory of the system), in MB.

    The Neural Engine's copy of the weights is wired but in no process's footprint.
    """

    _RUSAGE_INFO_V0 = 0
    _FOOTPRINT_WORD = 9  # ri_phys_footprint: after a 16-byte uuid and seven 64-bit counters

    def __init__(self, pid: int, interval_s: float = 0.02) -> None:
        self.samples: list[tuple[float, float, float]] = []
        self._pid, self._interval = pid, interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        info = (ctypes.c_uint64 * 64)()
        while not self._stop.is_set():
            if libproc.proc_pid_rusage(self._pid, self._RUSAGE_INFO_V0, info) != 0:
                return  # the process is gone
            footprint = info[self._FOOTPRINT_WORD] / 2**20
            self.samples.append((time.time(), footprint, probe_wired_mb()))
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
