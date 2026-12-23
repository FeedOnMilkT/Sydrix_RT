"""Builds the Neural Engine graphs of a model's FFNs (ADR-010, docs/specs/ane-artifacts.md).

The last `units` intermediate units of the FFNs of split_layers() become one graph per layer, for
Core ML or Core AI; the engine computes the other units on the GPU at the same time. The weights
are read from the .sdx, so the graphs belong to exactly that file. How many units: calibrate.py.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import tempfile
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import coreai_ffn
import numpy as np
from weight_table import tabulate

VERSION = 2  # of the manifest and of the arithmetic in the graphs
TOKENS = 256  # the one chunk size worth a graph (bench-p3-ane-feasibility-m2pro.md)
UNIT_STEP = 256  # a K-quant super-block: the GPU's share must end on one

# Largest silu(gate(x)) * up(x) the graphs may form: half of what f16 holds.
UNIT_LIMIT = 32768.0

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

        rows, cols = t["shape"] if len(t["shape"]) == 2 else (1, t["shape"][0])
        start = self.data_offset + t["offset"]
        raw = self.raw[start : start + t["bytes"]]
        if t["dtype"] in ("f16", "f32"):
            dtype = np.float16 if t["dtype"] == "f16" else np.float32
            return raw.view(dtype).reshape(rows, cols).astype(np.float32)
        group, sizes, order, name = PLANES[t["dtype"]]
        n = rows * cols // group
        planes, offset = [], 0
        for size in sizes:
            planes.append(raw[offset : offset + n * size].reshape(n, size))
            offset += -(-n * size // 256) * 256
        blocks = np.concatenate([planes[i] for i in order], axis=1).reshape(rows, -1)
        return dequantize(blocks, gguf.GGMLQuantizationType[name]).reshape(rows, cols)


def unit_scale(gate: np.ndarray, up: np.ndarray, norm: np.ndarray) -> float:
    """A power of two <= 1 that keeps every silu(gate(x)) * up(x) within UNIT_LIMIT.

    It holds for every prompt: x is `norm` times a vector no longer than sqrt(hidden), and
    |a.v| |b.v| <= |v|^2 (|a| |b| + |a.b|) / 2.
    """
    a, b = gate * norm, up * norm
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    bound = norm.size / 2 * float((lengths + np.abs((a * b).sum(axis=1))).max())
    return min(1.0, 2.0 ** np.floor(np.log2(UNIT_LIMIT / bound)))


def convert_coreml(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, bits: int, scale: float, tokens: int
):
    """y = down(silu(gate(x)) * up(x)) as 1x1 convolutions over [1, hidden, 1, tokens] f16.

    The product is formed `scale` times as large (unit_scale()); `down` makes up for it.
    """
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.converters.mil.mil.types.type_mapping import np_uint4_dtype

    def weight(w: np.ndarray):
        tables, indices = tabulate(w, bits)
        if bits == 4:
            indices = indices.astype(np_uint4_dtype)
        return mb.constexpr_lut_to_dense(
            indices=indices[:, :, None, None], lut=tables[:, None, None, None, :, None]
        )

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, gate.shape[1], 1, tokens), dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def ffn(x):
        act = mb.silu(x=mb.conv(x=x, weight=weight(gate), name="gate"))
        act = mb.mul(x=act, y=mb.conv(x=x, weight=weight(up * scale), name="up"))
        return mb.conv(x=act, weight=weight(down / scale), name="y")

    return ct.convert(
        ffn,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )


def write_coreml(gate, up, down, bits: int, scale: float, tokens: int, out: Path) -> None:
    """The compiled graph of one layer at `out`."""
    warnings.filterwarnings("ignore")
    logging.getLogger("coremltools").setLevel(logging.ERROR)
    os.environ["TQDM_DISABLE"] = "1"
    from coremltools.models.utils import compile_model

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        package = Path(tmp) / f"{out.stem}.mlpackage"
        convert_coreml(gate, up, down, bits, scale, tokens).save(str(package))
        compile_model(str(package), str(out))


@dataclass(frozen=True)
class Framework:
    """What differs between the ways to reach the Neural Engine; the graphs compute the same."""

    suffix: str  # of a compiled graph
    weights: str  # the files in it that hold the weights
    write: Callable[..., None]  # (gate, up, down, bits, scale, tokens, out)


FRAMEWORKS = {
    "coreml": Framework("mlmodelc", "weight.bin", write_coreml),
    "coreai": Framework("aimodelc", "*.weights", coreai_ffn.write),
}


def build_layer(
    sdx_path: Path, out: Path, layer: int, units: int, bits: int, framework: str
) -> dict:
    """Writes the graph of one layer into `out` and returns its manifest entry."""
    sdx = Sdx(sdx_path)
    gate_up_parts = sdx.parts(f"layers.{layer}.ffn.gate_up")
    down_parts = sdx.parts(f"layers.{layer}.ffn.down")
    gate_up = np.concatenate([sdx.load(t) for t in gate_up_parts])
    down = np.concatenate([sdx.load(t) for t in down_parts])
    norm = sdx.tensors[f"layers.{layer}.ffn_norm"]
    inter = down.shape[1]
    gate, up = gate_up[inter - units : inter], gate_up[-units:]
    scale = unit_scale(gate, up, sdx.load(norm))
    fw = FRAMEWORKS[framework]
    name = f"l{layer}.{fw.suffix}"
    fw.write(gate, up, down[:, -units:], bits, scale, TOKENS, out / name)
    sources = {t["name"]: t["xxh64"] for t in [*gate_up_parts, *down_parts, norm]}
    return {"layer": layer, "file": name, "sources": sources}


def ffn_shape(sdx: Sdx) -> tuple[int, int]:
    """(hidden, intermediate)"""
    return sdx.header["arch"]["hidden"], sdx.parts("layers.0.ffn.down")[0]["shape"][1]


def split_layers(sdx: Sdx) -> range:
    """The layers that are split; the others stay on the GPU.

    Errors of the first layers grow on their way through all the later ones, and the first layers
    are also the ones the Neural Engine computes least accurately. The last layer runs on the
    output rows only.
    """
    n = sdx.header["arch"]["n_layers"]
    return range(n // 9, n - 1)


def candidate_units(inter: int) -> list[int]:
    """Shares that leave the GPU whole super-blocks, or nothing."""
    return list(range(inter % UNIT_STEP or UNIT_STEP, inter + 1, UNIT_STEP))


def artifact_dir(calib_dir: Path, sdx_path: Path, bits: int, framework: str = "coreml") -> Path:
    """Where the engine looks for the graphs."""
    return calib_dir / "ane" / sdx_path.stem / f"{framework}-{bits}bit"


def build(
    sdx_path: Path,
    units: int,
    bits: int,
    calib_dir: Path,
    framework: str = "coreml",
    jobs: int = 4,
) -> Path:
    """Writes the graphs and their manifest under `calib_dir`; returns the artifact directory."""
    sdx = Sdx(sdx_path)
    hidden, inter = ffn_shape(sdx)
    if units not in candidate_units(inter):
        raise SystemExit(f"units must leave the GPU a multiple of {UNIT_STEP} of the {inter} units")
    out = artifact_dir(calib_dir, sdx_path, bits, framework)
    out.mkdir(parents=True)
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        tasks = [
            pool.submit(build_layer, sdx_path, out, layer, units, bits, framework)
            for layer in split_layers(sdx)
        ]
        layers = [task.result() for task in tasks]
    manifest = {
        "format": "sydrix-ane-ffn",
        "version": VERSION,
        "framework": framework,
        "weight_bits": bits,
        "tokens": TOKENS,
        "hidden": hidden,
        "units": units,
        "weight_bytes": sum(f.stat().st_size for f in out.rglob(FRAMEWORKS[framework].weights)),
        "layers": layers,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out
