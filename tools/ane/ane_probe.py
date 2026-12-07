"""Check that a Core ML matmul actually runs with the Neural Engine enabled, and time it.

This is the seed of the ANE roofline microbenchmark (development-plan.md §5.2, P0).
Compiled models go to .scratch/ane/. Usage: scripts/dev ane-probe [--size 1024]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


class MatMul(torch.nn.Module):
    """Linear expressed as 1x1 Conv2d, the ANE-friendly layout used by NPUMoE."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(size, size, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def time_predict(model: ct.models.MLModel, x: np.ndarray, iters: int) -> float:
    model.predict({"x": x})  # warm-up (first call compiles / loads)
    start = time.perf_counter()
    for _ in range(iters):
        model.predict({"x": x})
    return (time.perf_counter() - start) / iters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024, help="channels (K = N)")
    parser.add_argument("--tokens", type=int, default=128, help="sequence length (M)")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    out_dir = REPO_ROOT / ".scratch" / "ane"
    out_dir.mkdir(parents=True, exist_ok=True)

    module = MatMul(args.size).eval()
    example = torch.randn(1, args.size, 1, args.tokens)
    traced = torch.jit.trace(module, example)
    x = example.numpy().astype(np.float16)
    flops = 2.0 * args.size * args.size * args.tokens

    for label, units in [
        ("cpu_only", ct.ComputeUnit.CPU_ONLY),
        ("cpu_and_gpu", ct.ComputeUnit.CPU_AND_GPU),
        ("cpu_and_ne", ct.ComputeUnit.CPU_AND_NE),
    ]:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="x", shape=example.shape, dtype=np.float16)],
            outputs=[ct.TensorType(name="y", dtype=np.float16)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=units,
            minimum_deployment_target=ct.target.macOS14,
        )
        mlmodel.save(out_dir / f"matmul_{args.size}_{args.tokens}_{label}.mlpackage")
        seconds = time_predict(mlmodel, x, args.iters)
        print(f"{label:12s} {seconds * 1e3:8.3f} ms   {flops / seconds / 1e12:6.2f} TFLOP/s")


if __name__ == "__main__":
    main()
