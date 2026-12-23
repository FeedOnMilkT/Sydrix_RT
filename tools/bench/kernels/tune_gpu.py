"""Measures the ChipProfile row of this Mac's GPU (docs/dev/extending.md).

For every model given, sweeps the launch shape of each matrix dtype's GEMV, the row count from
which the GEMM wins, and the simdgroups of the decode attention, then prints the values to put in
this chip's row in engine/src/backends/metal/chip_profile.cpp. A shape only replaces the current one
when it is more than 1% faster, so noise does not change the table. Runs one model at a time.

Take the largest model that fits comfortably: small ones hide the matmuls behind fixed costs.
A q8_0 file tunes q8_0, a q4_k_m file q4_k and q6_k.

Usage: scripts/dev tune-gpu ~/.sydrix/models/qwen3-4b/q8_0.sdx ~/.sydrix/models/qwen3-4b/q4_k_m.sdx
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench

from common import REPO_ROOT  # noqa: E402

PROFILER = REPO_ROOT / "build/release/tools/bench/kernels/sydrix_kernel_profile"
CHIP_RE = re.compile(r"^chip (\S+), parameters of (\S+)", re.MULTILINE)
DECODE_RE = re.compile(
    r"^decode at depth \d+, 1 per pass: [\d.]+ tok/s, ([\d.]+) ms/pass", re.MULTILINE
)
PREFILL_RE = re.compile(r"^prefill (\d+) tokens: ([\d.]+) tok/s", re.MULTILINE)
DTYPES = {"q8_0": ["q8_0"], "q4_k_m": ["q4_k", "q6_k"]}
GEMV_SHAPES = ["2x1", "2x2", "2x4", "4x1", "4x2", "4x4", "8x1", "8x2"]
KEYS_PER_SG = [8, 16, 32]
MAX_GEMM_ROWS = 8
MIN_GAIN = 0.01


def profile(model: Path, *options: str) -> str:
    cmd = [str(PROFILER), str(model), *options]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\n{res.stderr}")
    return res.stdout


def decode_ms(model: Path, depth: int, *options: str) -> float:
    match = DECODE_RE.search(
        profile(model, "--depth", str(depth), "--tokens", "24", "--reps", "3", *options)
    )
    assert match is not None
    return float(match.group(1))


def prefill_ms(model: Path, rows: int, *options: str) -> float:
    match = PREFILL_RE.search(
        profile(model, "--tokens", "0", "--prefill", str(rows), "--reps", "4", *options)
    )
    assert match is not None
    return rows / float(match.group(2)) * 1e3


def sweep(title: str, model: Path, depth: int, flag: str, values: list[str]) -> str | None:
    """The fastest value of one option, or None when the current one is as good."""
    current = decode_ms(model, depth)
    times = {v: decode_ms(model, depth, flag, v) for v in values}
    best = min(times, key=lambda v: times[v])
    listing = "  ".join(f"{v.split('=')[-1]} {ms:.2f}" for v, ms in times.items())
    print(f"  {title}: current {current:.2f} ms/token | {listing}", flush=True)
    return best if times[best] < current * (1 - MIN_GAIN) else None


def gemm_threshold(model: Path, dtypes: list[str]) -> int:
    """Smallest row count from which the GEMM stays faster than one GEMV per row."""

    def forced(rows: int) -> list[str]:
        return [arg for d in dtypes for arg in ("--gemm-min-rows", f"{d}={rows}")]

    threshold = MAX_GEMM_ROWS + 1
    for rows in range(MAX_GEMM_ROWS, 1, -1):
        gemv = prefill_ms(model, rows, *forced(1000))
        gemm = prefill_ms(model, rows, *forced(2))
        print(f"  {rows} rows: gemv {gemv:.1f} ms, gemm {gemm:.1f} ms", flush=True)
        if gemm >= gemv:
            break
        threshold = rows
    return threshold


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", nargs="+", type=Path, help=".sdx files named <quant>.sdx")
    args = parser.parse_args()
    changes: list[str] = []
    for model in args.models:
        dtypes = DTYPES.get(model.stem)
        if dtypes is None:
            raise SystemExit(f"{model}: expected one of {', '.join(f'{q}.sdx' for q in DTYPES)}")
        print(f"{model}", flush=True)
        for dtype in dtypes:
            best = sweep(f"gemv {dtype}", model, 0, "--gemv", [f"{dtype}={s}" for s in GEMV_SHAPES])
            if best is not None:
                rows, sgs = best.split("=")[1].split("x")
                changes.append(f"gemv[{dtype}] = {{{rows}, {sgs}}}")
        keys = sweep(
            "attention keys/sg", model, 1024, "--attn-keys-per-sg", [str(k) for k in KEYS_PER_SG]
        )
        if keys is not None:
            changes.append(f"attention_decode_keys_per_sg = {keys}  ({model.stem})")
        threshold = gemm_threshold(model, dtypes)
        changes += [f"gemm_min_rows[{d}] = {threshold}" for d in dtypes]
    chip = CHIP_RE.search(profile(args.models[0], "--tokens", "1", "--reps", "1"))
    assert chip is not None
    print(f"\nchip {chip.group(1)} (currently using the row of {chip.group(2)}); measured:")
    for line in changes:
        print(f"  {line}")
    print("Everything not listed is as good as the current value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
