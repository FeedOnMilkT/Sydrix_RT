"""Builds the Neural Engine graphs of a model's FFNs (ADR-010, docs/specs/ane-artifacts.md).

The last `units` intermediate units of every FFN but the last layer's become one Core ML graph per
layer; the engine computes the other units on the GPU at the same time. The weights are read from
the .sdx, so the graphs belong to exactly that file. How many units: calibrate.py.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

FRAMEWORK = "coreml"
TOKENS = 256  # the one chunk size worth a graph (bench-p3-ane-feasibility-m2pro.md)
UNIT_STEP = 256  # a K-quant super-block: the GPU's share must end on one

# Bytes per plane of one quantization group, and the order of the planes in a GGUF block.
PLANES = {
    "q8_0": (32, (32, 2), (1, 0), "Q8_0"),
    "q4_k": (256, (128, 12, 4), (2, 1, 0), "Q4_K"),
    "q6_k": (256, (128, 64, 16, 2), (0, 1, 2, 3), "Q6_K"),
}


class Sdx:
    """The header and tensors of a .sdx file (docs/specs/sdx-format.md)."""

    def __init__(self, path: Path) -> None:
        with path.open("rb") as f:
            magic, version, length = struct.unpack("<4sIQ", f.read(16))
            if magic != b"SYDX" or version != 1:
                raise SystemExit(f"{path} is not a .sdx v1 file")
            self.header = json.loads(f.read(length))
        self.data_offset = -(-(16 + length) // 65536) * 65536
        self.raw = np.memmap(path, np.uint8, mode="r")
        self.tensors = {t["name"]: t for t in self.header["tensors"]}

    def parts(self, name: str) -> list[dict]:
        """The tensor itself, or its row parts."""
        if name in self.tensors:
            return [self.tensors[name]]
        parts = []
        while f"{name}.part{len(parts)}" in self.tensors:
            parts.append(self.tensors[f"{name}.part{len(parts)}"])
        if not parts:
            raise SystemExit(f"no tensor {name}")
        return parts

    def load(self, t: dict) -> np.ndarray:
        """f32 [rows, cols], bit-identical to dequantizing the GGUF it came from."""
        import gguf
        from gguf.quants import dequantize

        rows, cols = t["shape"]
        start = self.data_offset + t["offset"]
        raw = self.raw[start : start + t["bytes"]]
        if t["dtype"] == "f16":
            return raw.view(np.float16).reshape(rows, cols).astype(np.float32)
        group, sizes, order, name = PLANES[t["dtype"]]
        n = rows * cols // group
        planes, offset = [], 0
        for size in sizes:
            planes.append(raw[offset : offset + n * size].reshape(n, size))
            offset += -(-n * size // 256) * 256
        blocks = np.concatenate([planes[i] for i in order], axis=1).reshape(rows, -1)
        return dequantize(blocks, gguf.GGMLQuantizationType[name]).reshape(rows, cols)


def convert(gate: np.ndarray, up: np.ndarray, down: np.ndarray, bits: int):
    """y = down(silu(gate(x)) * up(x)) as 1x1 convolutions over [1, hidden, 1, TOKENS] f16."""
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    def weight(w: np.ndarray) -> np.ndarray:
        return w.astype(np.float16)[:, :, None, None]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, gate.shape[1], 1, TOKENS), dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def ffn(x):
        act = mb.silu(x=mb.conv(x=x, weight=weight(gate), name="gate"))
        act = mb.mul(x=act, y=mb.conv(x=x, weight=weight(up), name="up"))
        return mb.conv(x=act, weight=weight(down), name="y")

    model = ct.convert(
        ffn,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    if bits == 8:
        config = cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=0)
        return cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=config))
    # Scales per block would be more accurate, but the Neural Engine does not take them; a table of
    # 16 values per 16 channels is the best 4-bit form it runs.
    config = cto.OpPalettizerConfig(
        mode="kmeans",
        nbits=4,
        granularity="per_grouped_channel",
        group_size=16,
        weight_threshold=0,
    )
    return cto.palettize_weights(model, cto.OptimizationConfig(global_config=config))


def build_layer(sdx_path: Path, out: Path, layer: int, units: int, bits: int) -> dict:
    """Writes out/l<layer>.mlmodelc and returns its manifest entry."""
    warnings.filterwarnings("ignore")
    logging.getLogger("coremltools").setLevel(logging.ERROR)
    os.environ["TQDM_DISABLE"] = "1"
    from coremltools.models.utils import compile_model

    sdx = Sdx(sdx_path)
    gate_up_parts = sdx.parts(f"layers.{layer}.ffn.gate_up")
    down_parts = sdx.parts(f"layers.{layer}.ffn.down")
    gate_up = np.concatenate([sdx.load(t) for t in gate_up_parts])
    down = np.concatenate([sdx.load(t) for t in down_parts])
    inter = down.shape[1]
    name = f"l{layer}.mlmodelc"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        package = Path(tmp) / f"l{layer}.mlpackage"
        model = convert(gate_up[inter - units : inter], gate_up[-units:], down[:, -units:], bits)
        model.save(str(package))
        compile_model(str(package), str(out / name))
    sources = {t["name"]: t["xxh64"] for t in gate_up_parts + down_parts}
    return {"layer": layer, "file": name, "sources": sources}


def ffn_shape(sdx: Sdx) -> tuple[int, int]:
    """(hidden, intermediate)"""
    return sdx.header["arch"]["hidden"], sdx.parts("layers.0.ffn.down")[0]["shape"][1]


def split_layers(sdx: Sdx) -> int:
    """The last layer runs on the output rows only and stays on the GPU."""
    return sdx.header["arch"]["n_layers"] - 1


def candidate_units(inter: int) -> list[int]:
    """Shares that leave the GPU whole super-blocks."""
    return list(range(inter % UNIT_STEP or UNIT_STEP, inter, UNIT_STEP))


def artifact_dir(calib_dir: Path, sdx_path: Path, bits: int) -> Path:
    """Where the engine looks for the graphs."""
    return calib_dir / "ane" / sdx_path.stem / f"{FRAMEWORK}-{bits}bit"


def build(sdx_path: Path, units: int, bits: int, calib_dir: Path, jobs: int = 4) -> Path:
    """Writes the graphs and their manifest under `calib_dir`; returns the artifact directory."""
    sdx = Sdx(sdx_path)
    hidden, inter = ffn_shape(sdx)
    if units not in candidate_units(inter):
        raise SystemExit(f"units must leave the GPU a multiple of {UNIT_STEP} of the {inter} units")
    out = artifact_dir(calib_dir, sdx_path, bits)
    out.mkdir(parents=True)
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        tasks = [
            pool.submit(build_layer, sdx_path, out, layer, units, bits)
            for layer in range(split_layers(sdx))
        ]
        layers = [task.result() for task in tasks]
    manifest = {
        "format": "sydrix-ane-ffn",
        "version": 1,
        "framework": FRAMEWORK,
        "weight_bits": bits,
        "tokens": TOKENS,
        "hidden": hidden,
        "units": units,
        "weight_bytes": sum(f.stat().st_size for f in out.rglob("weight.bin")),
        "layers": layers,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out
