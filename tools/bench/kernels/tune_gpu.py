"""Measures the ChipProfile row of this Mac's GPU (docs/dev/extending.md).

For every model given, sweeps for each dtype of its matrices the launch shape of the GEMV and the
row count from which the GEMM wins, then the simdgroups of the decode attention and the length of
the context from which its matrix kernel wins, and prints the values to put in this chip's row in
engine/src/backends/metal/chip_profile.cpp. A shape only replaces the current one when it is more
than 1% faster, so noise does not change the table. Runs one model at a time.

Take the largest model that fits comfortably: small ones hide the matmuls behind fixed costs.
A file tunes the dtypes that make up most of what a token reads; those below MIN_SHARE are left out,
because their time drowns in the noise. Which ones they are is up to the file, not to its name.

Usage: scripts/dev tune-gpu ~/.sydrix/models/qwen3-4b/q8_0.sdx ~/.sydrix/models/qwen3-4b/q4_k_m.sdx
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ane"))

from common import REPO_ROOT  # noqa: E402
from sdx_file import PLANES, Sdx  # noqa: E402

PROFILER = REPO_ROOT / "build/release/tools/bench/kernels/sydrix_kernel_profile"
CHIP_RE = re.compile(r"^chip (\S+), parameters of (\S+)", re.MULTILINE)
DECODE_RE = re.compile(
    r"^decode at depth \d+, 1 per pass: [\d.]+ tok/s, ([\d.]+) ms/pass", re.MULTILINE
)
PREFILL_RE = re.compile(r"^prefill (\d+) tokens: ([\d.]+) tok/s", re.MULTILINE)
MIN_SHARE = 0.08  # of the bytes of all matrices
GEMV_SHAPES = ["2x1", "2x2", "2x4", "4x1", "4x2", "4x4", "8x1", "8x2"]
KEYS_PER_SG = [8, 16, 32]
MATRIX_SGS = [64, 128, 256]
MATRIX_KEYS = [512, 1024, 1536, 2048, 4096]  # where the matrix kernel can take over
NARROW = 1024  # SDX_GEMV_NARROW
MAX_GEMM_ROWS = 8
MIN_GAIN = 0.01
SHORT = 64  # tokens of context, which the profiler needs; the attention takes no time yet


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


def matrix_dtypes(model: Path) -> dict[str, bool]:
    """The dtypes worth tuning on this file, the one with the most bytes first, and whether most of
    these bytes are in narrow matrices, which have a row count of their own (GemvShape)."""
    total = dict.fromkeys(PLANES, 0)
    narrow = dict.fromkeys(PLANES, 0)
    for t in Sdx(model).header["tensors"]:
        if t["dtype"] in total and t["name"].startswith("layers."):
            group, planes, _, _ = PLANES[t["dtype"]]
            n_bytes = t["shape"][0] * t["shape"][1] // group * sum(planes)
            total[t["dtype"]] += n_bytes
            narrow[t["dtype"]] += n_bytes if t["shape"][1] <= NARROW else 0
    least = MIN_SHARE * sum(total.values())
    found = sorted((d for d, n in total.items() if n > least), key=lambda d: -total[d])
    return {d: 2 * narrow[d] > total[d] for d in found}


def gemm_threshold(model: Path, dtype: str) -> int:
    """Smallest row count from which the GEMM stays faster than one GEMV per row."""

    def forced(rows: int) -> list[str]:
        return ["--gemm-min-rows", f"{dtype}={rows}"]

    threshold = MAX_GEMM_ROWS + 1
    for rows in range(MAX_GEMM_ROWS, 1, -1):
        gemv = prefill_ms(model, rows, *forced(1000))
        gemm = prefill_ms(model, rows, *forced(2))
        print(f"  {dtype}, {rows} rows: gemv {gemv:.1f} ms, gemm {gemm:.1f} ms", flush=True)
        if gemm >= gemv:
            break
        threshold = rows
    return threshold


def matrix_attention_threshold(model: Path) -> int | None:
    """Smallest of MATRIX_KEYS from which the matrix kernel of the decode attention stays faster."""
    threshold = None
    for keys in reversed(MATRIX_KEYS):
        direct = decode_ms(model, keys, "--attn-matrix-min-keys", "1000000")
        matrix = decode_ms(model, keys, "--attn-matrix-min-keys", "1")
        print(f"  attention, {keys} keys: {direct:.2f} ms, matrix {matrix:.2f} ms", flush=True)
        if matrix >= direct:
            break
        threshold = keys
    return threshold


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", nargs="+", type=Path, help=".sdx files")
    args = parser.parse_args()
    changes: list[str] = []
    for model in args.models:
        dtypes = matrix_dtypes(model)
        print(f"{model}: {', '.join(dtypes)}", flush=True)
        for dtype, narrow in dtypes.items():
            shapes = [f"{dtype}={s}" for s in GEMV_SHAPES]
            best = sweep(f"gemv {dtype}", model, SHORT, "--gemv", shapes)
            if best is not None:
                rows, sgs = best.split("=")[1].split("x")
                if narrow:
                    changes.append(f"gemv[{dtype}].narrow_rows_per_sg = {rows}  ({sgs} sgs)")
                else:
                    changes.append(f"gemv[{dtype}] = {{{rows}, {sgs}}}")
        keys = sweep(
            "attention keys/sg", model, 1024, "--attn-keys-per-sg", [str(k) for k in KEYS_PER_SG]
        )
        if keys is not None:
            changes.append(f"attention_decode_keys_per_sg = {keys}  ({model.parent.name})")
        sgs = sweep(
            "attention matrix sgs", model, 4096, "--attn-matrix-sgs", [str(s) for s in MATRIX_SGS]
        )
        if sgs is not None:
            changes.append(f"attention_matrix_sgs = {sgs}  ({model.parent.name})")
        least = matrix_attention_threshold(model)
        if least is not None:
            changes.append(f"attention_matrix_min_keys = {least}  ({model.parent.name})")
        changes += [f"gemm_min_rows[{d}] = {gemm_threshold(model, d)}" for d in dtypes]
    chip = CHIP_RE.search(profile(args.models[0], "--tokens", "1", "--reps", "1"))
    assert chip is not None
    print(f"\nchip {chip.group(1)} (currently using the row of {chip.group(2)}); measured:")
    for line in changes:
        print(f"  {line}")
    print("Everything not listed is as good as the current value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
