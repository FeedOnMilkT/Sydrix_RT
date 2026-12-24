"""Headers of made-up models for the tests: what the calibration reads of a .sdx, without a file."""

from __future__ import annotations

from sdx_file import Sdx

Tensor = tuple[str, str, list[int]]  # name, dtype, shape


def sdx(hidden: int, layers: list[dict], tensors: list[Tensor]) -> Sdx:
    out = Sdx.__new__(Sdx)
    out.header = {
        "model_id": "made-up",
        "arch": {"hidden": hidden, "n_layers": len(layers), "layers": layers},
        "tensors": [{"name": n, "dtype": d, "shape": s} for n, d, s in tensors],
    }
    out.tensors = {t["name"]: t for t in out.header["tensors"]}
    return out


def parts(name: str, dtype: str, rows: list[int], cols: int) -> list[Tensor]:
    """A matrix as the converter writes it when its sources are of different quantizations."""
    if len(rows) == 1:
        return [(name, dtype, [rows[0], cols])]
    return [(f"{name}.part{i}", dtype, [r, cols]) for i, r in enumerate(rows)]


def qwen35() -> Sdx:
    """Qwen3.5-4B: three gated delta nets, then a gated attention, a dense FFN in all."""
    h, ff = 2560, 9216
    ffn = {"kind": "dense_swiglu", "intermediate": ff}
    layers, tensors = [], [("tok_embd", "q6_k", [248320, h])]
    for i in range(32):
        full = i % 4 == 3
        layers.append({"mixer": {"kind": "gqa" if full else "gated_delta_net"}, "ffn": ffn})
        at = f"layers.{i}."
        tensors += [(at + "attn_norm", "f32", [h]), (at + "ffn_norm", "f32", [h])]
        if full:
            tensors += parts(at + "attn.qkv", "q4_k", [10240], h)
            tensors += [(at + "attn.q_norm", "f32", [256]), (at + "attn.k_norm", "f32", [256])]
        else:
            tensors += parts(at + "attn.proj", "q5_k", [8192, 8192, 64], h)
            tensors += [(at + "attn.conv", "f32", [8192, 4])]
            tensors += [(at + "attn.decay_scale", "f32", [32])]
        tensors += parts(at + "attn.o", "q4_k", [h], 4096)
        tensors += parts(at + "ffn.gate_up", "q4_k", [18432], h)
        tensors += parts(at + "ffn.down", "q6_k", [h], ff)
    return sdx(h, layers, tensors)


def nemotron() -> Sdx:
    """Nemotron-3-Nano-4B: every layer one sub-block, Mamba-2 (M), attention (*) or FFN (-)."""
    h = 3136
    layers, tensors = [], [("tok_embd", "q6_k", [131072, h])]
    for i, kind in enumerate("M-M-M*-" * 6):
        at = f"layers.{i}."
        if kind == "M":
            layers.append({"mixer": {"kind": "mamba2"}, "ffn": None})
            tensors += [(at + "attn_norm", "f32", [h]), (at + "attn.conv", "f32", [9216, 4])]
            tensors += parts(at + "attn.proj", "q5_k", [17504], h)
            tensors += parts(at + "attn.o", "q4_k", [h], 7680)
        elif kind == "*":
            layers.append({"mixer": {"kind": "gqa"}})  # no "ffn" key at all
            tensors += [(at + "attn_norm", "f32", [h])]
            tensors += parts(at + "attn.qkv", "q4_k", [7168], h)
            tensors += parts(at + "attn.o", "q4_k", [h], 5120)
        else:
            layers.append({"mixer": None, "ffn": {"kind": "dense", "intermediate": 12544}})
            tensors += [(at + "ffn_norm", "f32", [h])]
            tensors += parts(at + "ffn.up", "q4_k", [12544], h)
            tensors += parts(at + "ffn.down", "q6_k", [h], 12544)
    return sdx(h, layers, tensors)
