"""Reads weights from a .sdx file (docs/specs/sdx-format.md), bit-identical to its GGUF."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

# Bytes per plane of one quantization group, the order of the planes in a GGUF block, its name.
PLANES = {
    "q8_0": (32, (32, 2), (1, 0), "Q8_0"),
    "q5_0": (32, (16, 4, 2), (2, 1, 0), "Q5_0"),
    "q4_k": (256, (128, 12, 4), (2, 1, 0), "Q4_K"),
    "q5_k": (256, (128, 32, 12, 4), (3, 2, 1, 0), "Q5_K"),
    "q6_k": (256, (128, 64, 16, 2), (0, 1, 2, 3), "Q6_K"),
}


class Sdx:
    def __init__(self, path: Path) -> None:
        with path.open("rb") as f:
            magic, version, length = struct.unpack("<4sIQ", f.read(16))
            if magic != b"SYDX" or version != 1:
                raise SystemExit(f"{path} is not a .sdx v1 file")
            self.header = json.loads(f.read(length))
        self.data_offset = -(-(16 + length) // 65536) * 65536
        self.raw = np.memmap(path, np.uint8, mode="r")
        self.tensors = {t["name"]: t for t in self.header["tensors"]}

    @property
    def arch(self) -> dict:
        return self.header["arch"]

    def layer(self, i: int) -> dict:
        """The {mixer, ffn} description of a layer; a missing or null part is one it lacks."""
        layers = self.arch["layers"]  # all of them, or a pattern that repeats
        pattern = layers["pattern"] if isinstance(layers, dict) else layers
        return pattern[i % len(pattern)]

    def mixture(self) -> dict | None:
        """The description of the mixture-of-experts FFN, which need not be in every layer."""
        ffns = (self.layer(i).get("ffn") for i in range(self.arch["n_layers"]))  # null: none
        return next((f for f in ffns if f and f["kind"] == "moe"), None)

    def products(self) -> dict[str, tuple[int, int]]:
        """[rows, cols] of every quantized matrix that a Block hands to another compute unit
        (ADR-015), by its name without row parts: the mixers' (`layers.<i>.attn.*`) and those of a
        layer's FFN unless it is a mixture of experts (`layers.<i>.ffn.*`), whose experts are
        stacked in matrices of their own kind. Which tensors there are comes from the header alone,
        so it is the same for every model; a layer may lack a mixer or an FFN."""
        found: dict[str, tuple[int, int]] = {}
        for t in self.header["tensors"]:
            m = re.fullmatch(r"layers\.(\d+)\.(attn|ffn)\.(.+?)(\.part\d+)?", t["name"])
            if not m or len(t["shape"]) != 2 or t["dtype"] not in PLANES:
                continue
            layer, role = int(m[1]), m[2]
            if role == "ffn" and (self.layer(layer).get("ffn") or {}).get("kind") == "moe":
                continue
            whole = f"layers.{layer}.{role}.{m[3]}"
            rows, cols = t["shape"]
            found[whole] = (found.get(whole, (0, 0))[0] + rows, cols)
        return found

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

    def matrix(self, name: str) -> np.ndarray:
        """f32 [rows, cols], put together from its row parts."""
        return np.concatenate([self.rows(t) for t in self.parts(name)])

    def vector(self, name: str) -> np.ndarray:
        return self.rows(self.tensors[name]).reshape(-1)

    def rows(self, t: dict, first: int = 0, last: int | None = None) -> np.ndarray:
        """f32 [last - first, cols] of a tensor; reads nothing else."""
        rows, cols = t["shape"] if len(t["shape"]) == 2 else (1, t["shape"][0])
        last = rows if last is None else last
        start = self.data_offset + t["offset"]
        raw = self.raw[start : start + t["bytes"]]
        if t["dtype"] in ("f16", "f32"):
            dtype = np.float16 if t["dtype"] == "f16" else np.float32
            return raw.view(dtype).reshape(rows, cols)[first:last].astype(np.float32)
        import gguf
        from gguf.quants import dequantize

        group, sizes, order, name = PLANES[t["dtype"]]
        per_row = cols // group
        planes, offset = [], 0
        for size in sizes:
            row = per_row * size
            plane = raw[offset + first * row : offset + last * row]
            planes.append(plane.reshape(-1, size))
            offset += -(-rows * row // 256) * 256
        blocks = np.concatenate([planes[i] for i in order], axis=1).reshape(last - first, -1)
        return dequantize(blocks, gguf.GGMLQuantizationType[name]).reshape(last - first, cols)
