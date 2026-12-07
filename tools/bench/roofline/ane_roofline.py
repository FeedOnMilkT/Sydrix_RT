"""ANE half of the roofline microbenchmark (development-plan.md §5.2, P0).

The Neural Engine is only reachable through Core ML, so every measurement here is a Core ML
prediction of an ML Program made of 1x1 convolutions (the ANE-friendly form of a Linear layer,
as in NPUMoE). Timings include Core ML's per-call overhead; `call_overhead_s` measures that floor
so it can be separated from the compute/bandwidth terms.

  solo --work-dir DIR            compute sweep, weight-streaming bandwidth, call overhead,
                                 and which device Core ML actually placed each op on -> JSON
  load --work-dir DIR --seconds S
                                 contention mode: prints READY, waits for a line on stdin, then
                                 streams the bandwidth model for S seconds -> JSON {ane_read}

Run through run_roofline.py, which also starts the CPU/GPU side.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # coremltools warns about the torch version; torch is unused here

import coremltools as ct  # noqa: E402
from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.mil import types  # noqa: E402

UNITS = ct.ComputeUnit.CPU_AND_NE

# (name, channels C, layers L, tokens M). A model is a chain of L CxC 1x1 convs on (1, C, 1, M).
COMPUTE_SWEEP = [(f"c2048_m{m}", 2048, 8, m) for m in (1, 16, 64, 128, 256, 512)]
BANDWIDTH_MODEL = ("bw_c4096_l8_m1", 4096, 8, 1)  # 256 MiB of fp16 weights, far beyond any cache
OVERHEAD_MODEL = ("overhead_c64_m1", 64, 1, 1)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build(work_dir: Path, name: str, channels: int, layers: int, tokens: int) -> Path:
    path = work_dir / f"{name}.mlpackage"
    if path.exists():
        return path
    log(f"[ane] building {name}")
    rng = np.random.default_rng(0)
    weights = [
        (rng.standard_normal((channels, channels, 1, 1), dtype=np.float32) * 0.02).astype(
            np.float16
        )
        for _ in range(layers)
    ]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, channels, 1, tokens), dtype=types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        for i, w in enumerate(weights):
            x = mb.conv(x=x, weight=w, name=f"conv{i}")
        return x

    model = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=UNITS,
        minimum_deployment_target=ct.target.macOS14,
    )
    model.save(str(path))
    return path


def load(path: Path) -> ct.models.MLModel:
    return ct.models.MLModel(str(path), compute_units=UNITS)


def input_for(model: ct.models.MLModel) -> dict[str, np.ndarray]:
    spec = model.get_spec().description.input[0]
    shape = tuple(spec.type.multiArrayType.shape)
    return {spec.name: np.full(shape, 0.01, dtype=np.float16)}


def time_predict(model: ct.models.MLModel, warmup: int = 3, reps: int = 15) -> tuple[float, float]:
    x = input_for(model)
    for _ in range(warmup):
        model.predict(x)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model.predict(x)
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return samples[0], samples[len(samples) // 2]


def placement(model: ct.models.MLModel) -> dict[str, int]:
    """Counts ops per device that Core ML's compute plan prefers (ANE vs CPU/GPU fallback)."""
    try:
        from coremltools.models.compute_plan import MLComputePlan

        plan = MLComputePlan.load_from_path(
            path=model.get_compiled_model_path(), compute_units=UNITS
        )
        counts: dict[str, int] = {}
        ops = plan.model_structure.program.functions["main"].block.operations
        for op in ops:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue
            device = type(usage.preferred_compute_device).__name__
            counts[device] = counts.get(device, 0) + 1
        return counts
    except Exception as exc:  # compute plans are best-effort diagnostics
        return {"error": str(exc)}


def ane_cores() -> int:
    from coremltools.models.compute_device import MLComputeDevice, MLNeuralEngineComputeDevice

    for device in MLComputeDevice.get_all_compute_devices():
        if isinstance(device, MLNeuralEngineComputeDevice):
            return int(device.total_core_count)
    return 0


def solo(work_dir: Path) -> dict:
    result: dict = {"ane_cores": ane_cores(), "compute": {}, "placement": {}}

    name, c, layers, m = OVERHEAD_MODEL
    model = load(build(work_dir, name, c, layers, m))
    best, median = time_predict(model, warmup=20, reps=200)
    result["call_overhead_s"] = {"best": best, "median": median}

    for name, c, layers, m in COMPUTE_SWEEP:
        model = load(build(work_dir, name, c, layers, m))
        best, median = time_predict(model)
        flops = 2.0 * c * c * m * layers
        result["compute"][name] = {
            "channels": c,
            "layers": layers,
            "tokens": m,
            "flops": flops,
            "best": flops / best,
            "median": flops / median,
            "seconds_best": best,
        }
        result["placement"][name] = placement(model)

    name, c, layers, m = BANDWIDTH_MODEL
    model = load(build(work_dir, name, c, layers, m))
    best, median = time_predict(model, warmup=3, reps=10)
    weight_bytes = 2.0 * c * c * layers
    result["bandwidth"] = {
        "weight_bytes": weight_bytes,
        "weight_stream": {"best": weight_bytes / best, "median": weight_bytes / median},
        "seconds_best": best,
    }
    result["placement"][name] = placement(model)
    return result


def load_mode(work_dir: Path, seconds: float) -> dict:
    name, c, layers, m = BANDWIDTH_MODEL
    model = load(build(work_dir, name, c, layers, m))
    x = input_for(model)
    for _ in range(3):
        model.predict(x)
    print("READY", flush=True)
    sys.stdin.readline()
    calls = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        model.predict(x)
        calls += 1
    elapsed = time.perf_counter() - t0
    return {"mode": "contend", "ane_read": calls * 2.0 * c * c * layers / elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["solo", "load"])
    parser.add_argument("--work-dir", type=Path, required=True, help="where .mlpackage files go")
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    out = solo(args.work_dir) if args.mode == "solo" else load_mode(args.work_dir, args.seconds)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
