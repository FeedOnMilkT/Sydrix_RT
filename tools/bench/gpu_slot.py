"""Machine-wide GPU heavy-task slot and registry helper (ADR-007 ⑥).

Matches `engine/src/resource/coordinator.cpp`: coordinates via `$SYDRIX_HOME/run/memory.json`
guarded by `fcntl.flock` on `$SYDRIX_HOME/run/memory.lock`, pruning dead PIDs (exited
processes that their parent has not reaped yet count as dead).

Can be imported as a context manager (`with gpu_slot("llama-bench", wait_seconds=600): ...`)
or invoked directly by `scripts/dev gpu-stop` / `gpu-status`.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import fcntl
import json
import os
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from common import sydrix_home


def run_dir() -> Path:
    return sydrix_home() / "run"


_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return exc.errno == errno.EPERM
    # kill() also succeeds for zombies; they no longer have an executable path.
    path = ctypes.create_string_buffer(4096)
    return _LIBPROC.proc_pidpath(pid, path, len(path)) > 0 or ctypes.get_errno() != errno.ESRCH


def _load_records(registry: Path) -> list[dict[str, Any]]:
    if not registry.is_file():
        return []
    try:
        data = json.loads(registry.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict) or not isinstance(data.get("processes"), list):
        return []
    return [
        r
        for r in data["processes"]
        if isinstance(r, dict) and isinstance(r.get("pid"), int) and pid_alive(r["pid"])
    ]


def _save_records(directory: Path, registry: Path, records: list[dict[str, Any]]) -> None:
    tmp = directory / f"memory.json.tmp.{os.getpid()}"
    payload = {"version": 1, "processes": records}
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(registry)


@contextlib.contextmanager
def locked_registry(
    directory: Path | None = None,
) -> Iterator[tuple[Path, Path, list[dict[str, Any]]]]:
    d = directory or run_dir()
    d.mkdir(parents=True, exist_ok=True)
    lock_path = d / "memory.lock"
    reg_path = d / "memory.json"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            records = _load_records(reg_path)
            yield d, reg_path, records
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _without_self(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["pid"] != os.getpid()]


def _own_record(
    command: str, reserved_bytes: int, uncommitted_bytes: int, holding_gpu_slot: bool
) -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "command": command,
        "reserved_bytes": reserved_bytes,
        "uncommitted_bytes": uncommitted_bytes,
        "holding_gpu_slot": holding_gpu_slot,
        "updated_at": int(time.time()),
    }


def _unregister(directory: Path | None) -> None:
    with locked_registry(directory) as (d, reg, records):
        _save_records(d, reg, _without_self(records))


@contextlib.contextmanager
def reserved_memory(command: str, n_bytes: int, directory: Path | None = None) -> Iterator[None]:
    """Announces `n_bytes` this process is about to allocate, without taking the GPU slot."""
    with locked_registry(directory) as (d, reg, records):
        own = _own_record(command, n_bytes, n_bytes, holding_gpu_slot=False)
        _save_records(d, reg, [*_without_self(records), own])
    try:
        yield
    finally:
        _unregister(directory)


@contextlib.contextmanager
def gpu_slot(
    command: str,
    wait_seconds: int = 600,
    reserved_bytes: int = 0,
    directory: Path | None = None,
) -> Iterator[None]:
    """Acquires the single machine-wide GPU heavy-task slot for external tools (llama-bench)."""
    my_pid = os.getpid()
    deadline = time.monotonic() + wait_seconds
    logged = False

    while True:
        holder: dict[str, Any] | None = None
        with locked_registry(directory) as (d, reg, records):
            for r in records:
                if r["pid"] != my_pid and r.get("holding_gpu_slot"):
                    holder = r
                    break
            if holder is None:
                own = _own_record(command, reserved_bytes, 0, holding_gpu_slot=True)
                _save_records(d, reg, [*_without_self(records), own])
                break
        if wait_seconds <= 0 or time.monotonic() >= deadline:
            cmd = holder.get("command", "?")
            raise SystemExit(
                f"GPU heavy-task slot is held by PID {holder['pid']} ({cmd}); "
                "wait or run scripts/dev gpu-stop"
            )
        if not logged:
            logged = True
            print(
                f"waiting up to {wait_seconds}s for GPU slot held by PID {holder['pid']} "
                f"({holder.get('command', '?')})...",
                file=sys.stderr,
            )
        time.sleep(0.2)

    try:
        yield
    finally:
        _unregister(directory)


def _format_bytes(n: int) -> str:
    if n >= (1 << 30):
        return f"{n / (1 << 30):.2f} GiB"
    return f"{(n + (1 << 20) - 1) >> 20} MiB"


def cmd_status() -> int:
    with locked_registry() as (d, reg, records):
        _save_records(d, reg, records)
        if not records:
            print("no active Sydrix processes registered")
            return 0
        for r in records:
            slot = "GPU-SLOT" if r.get("holding_gpu_slot") else "idle"
            print(
                f"PID {r['pid']:<7} {slot:<8} {_format_bytes(int(r.get('reserved_bytes', 0))):<10} "
                f"{r.get('command', 'sydrix')}"
            )
    return 0


def cmd_stop(dry_run: bool = False) -> int:
    my_pid = os.getpid()
    targets: list[dict[str, Any]] = []
    with locked_registry() as (d, reg, records):
        targets = [r for r in records if r["pid"] != my_pid]
        if not targets:
            _save_records(d, reg, [])
            print("no active Sydrix processes to stop")
            return 0
        for r in targets:
            action = "would SIGTERM" if dry_run else "SIGTERM"
            print(
                f"{action} PID {r['pid']} ({r.get('command', 'sydrix')}, "
                f"{_format_bytes(int(r.get('reserved_bytes', 0)))}, "
                f"slot={r.get('holding_gpu_slot', False)})"
            )
            if not dry_run:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(r["pid"], signal.SIGTERM)
    if not dry_run:
        time.sleep(0.5)
        with locked_registry() as (d, reg, records):
            _save_records(d, reg, records)
            remaining = [r for r in records if r["pid"] != my_pid]
            if remaining:
                pids = ", ".join(str(r["pid"]) for r in remaining)
                print(f"still exiting: PID {pids}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or stop registered Sydrix GPU processes")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    stop_p = sub.add_parser("stop")
    stop_p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.cmd == "status":
        return cmd_status()
    return cmd_stop(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
