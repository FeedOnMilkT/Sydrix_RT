"""Golden reference for a quantized GGUF (ADR-002 Q7): dequantize every GGUF tensor to float32
with the `gguf` package, map llama.cpp tensor names back to HF names, and load them into the
model built from the original HF repo's config. The result computes with exactly the weights the
.sdx converted from the same GGUF holds (the converter re-lays them out without changing values).

Memory: a 4B model is 16 GB in float32, as much as the whole machine. So the model is built
without allocating weights (parameters on the meta device), each tensor is dequantized once into
an .npy cache under .scratch/gguf-f32/, and the parameters are memory-mapped from there: the OS
pages weights in from disk during the forward pass instead of holding all of them. The HF
repo's own safetensors are never needed (config + tokenizer only).

Architectures whose GGUF tensors map 1:1 onto HF tensors (or are plain concatenations of them,
like Mellum's fused gate/up experts) need only a name map. One whose llama.cpp conversion
changed values (Qwen3.5: norm weights + 1, value heads reordered, A_log as -exp(A_log); Nemotron-H:
Q/K row permutation, reshaped SSM parameters) lists the inverse of each change in UNDO; it runs
once per tensor, on the dequantized values, before they land in the cache. A family without a
transformers class (CUSTOM_FAMILIES) has its own module here in tools/golden/ and chooses its
parameter layout, so it can hold such transformed tensors as they are (Ling's MLA k_b / v_b).

`layers` truncates the model (ADR-003 tier 3, families without a small model): only the tensors
of the first `layers` blocks are dequantized and loaded, so HF's config must be cut the same way
(see `truncate_config`). Blocks past the config's `num_hidden_layers`, which include the MTP
block of Mellum (blk.<N>.nextn.*), are never read: HF ignores them too.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers import AutoConfig, AutoModelForCausalLM

# llama.cpp block tensor name -> HF module path, per general.architecture.
BLOCK_NAMES = {
    "qwen3": {
        "attn_norm": "input_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "ffn_norm": "post_attention_layernorm",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    },
    # transformers' `mellum` (MoE): the experts are two 3-D parameters, [E, 2*I, H] with the gate
    # rows first and then the up rows, and [E, H, I]; see FUSED below for the gate/up join.
    "mellum": {
        "attn_norm": "input_layernorm",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "ffn_norm": "post_attention_layernorm",
        "ffn_gate_inp": "mlp.gate",  # router [E, H]
        "ffn_down_exps": "mlp.experts.down_proj",  # a bare parameter: no ".weight" suffix
        "ffn_gate_up_exps": "mlp.experts.gate_up_proj",  # built from ffn_gate_exps + ffn_up_exps
    },
}
# Ling-3.0-tiny (bailing_hybrid): KDA layers (ssm_*, attn_q/k/v) and MLA layers (attn_q_a ...)
# alternate; the MoE layers have a router, bias, stacked experts and one shared expert. The names
# are those of tools/golden/bailing_hybrid.py; see there for the GGUF-layout parameters.
BAILING_NAMES = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    # KDA
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "ssm_conv1d_q": "self_attn.q_conv",
    "ssm_conv1d_k": "self_attn.k_conv",
    "ssm_conv1d_v": "self_attn.v_conv",
    "ssm_f_a": "self_attn.f_proj",
    "ssm_beta": "self_attn.b_proj",
    "ssm_g_a": "self_attn.g_proj",
    "ssm_a": "self_attn.a_exp",  # exp(A_log), as the converter stored it
    "ssm_dt": "self_attn.dt_bias",
    "ssm_norm": "self_attn.o_norm",
    # MLA
    "attn_q_a": "self_attn.q_a_proj",
    "attn_q_a_norm": "self_attn.q_a_layernorm",
    "attn_q_b": "self_attn.q_b_proj",
    "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
    "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "attn_k_b": "self_attn.k_b",
    "attn_v_b": "self_attn.v_b",
    "attn_gate": "self_attn.g_proj",
    # both
    "attn_output": "self_attn.o_proj",
    # dense FFN (layer 0), routed and shared experts
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_inp": "mlp.gate",
    "exp_probs_b": "mlp.gate.expert_bias",
    "ffn_gate_exps": "mlp.experts.gate_proj",
    "ffn_up_exps": "mlp.experts.up_proj",
    "ffn_down_exps": "mlp.experts.down_proj",
    "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
    "ffn_up_shexp": "mlp.shared_experts.up_proj",
    "ffn_down_shexp": "mlp.shared_experts.down_proj",
}
BLOCK_NAMES["bailingmoe3"] = BAILING_NAMES
# Qwen3.5 (qwen3_5, text model only): gated delta net layers (ssm_*, attn_qkv / attn_gate) and
# full attention layers (attn_q ...), each followed by a dense SwiGLU FFN; embeddings are tied.
BLOCK_NAMES["qwen35"] = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt": "linear_attn.dt_bias",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm",
    "ssm_out": "linear_attn.out_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
# Nemotron-H: every block has an attn_norm and exactly one sub-block, in HF always `mixer`: a
# Mamba-2 mixer (ssm_*), an attention (attn_*) or a plain up / down MLP (ffn_*).
BLOCK_NAMES["nemotron_h"] = {
    "attn_norm": "norm",
    "attn_q": "mixer.q_proj",
    "attn_k": "mixer.k_proj",
    "attn_v": "mixer.v_proj",
    "attn_output": "mixer.o_proj",
    "ssm_in": "mixer.in_proj",
    "ssm_conv1d": "mixer.conv1d",
    "ssm_a": "mixer.A_log",
    "ssm_d": "mixer.D",
    "ssm_dt": "mixer.dt_bias",
    "ssm_norm": "mixer.norm",
    "ssm_out": "mixer.out_proj",
    "ffn_up": "mixer.up_proj",
    "ffn_down": "mixer.down_proj",
}
# Families without a transformers class: GGUF architecture -> module in this directory with
# load_config(hf_dir) -> config and build(config) -> model (parameters on the meta device).
CUSTOM_FAMILIES = {"bailingmoe3": "bailing_hybrid"}
# Per arch: GGUF tensors that are concatenated (axis 1, in this order) into one HF parameter,
# named by the first element's block name with `_exps` replaced.
FUSED = {"mellum": {"ffn_gate_up_exps": ("ffn_gate_exps", "ffn_up_exps")}}
# HF parameters without ".weight" / ".bias" (the GGUF side may still carry a suffix, ssm_dt.bias)
BARE_PARAMS = {
    "ffn_down_exps",
    "ffn_gate_up_exps",
    "ffn_gate_exps",
    "ffn_up_exps",
    "exp_probs_b",
    "attn_k_b",
    "attn_v_b",
    "ssm_a",
    "ssm_d",
    "ssm_dt",
}
CHUNK_FLOATS = 1 << 24  # dequantize at most this many values at a time (64 MB of float32)
GLOBAL_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
GLOBAL_OVERRIDES = {
    "nemotron_h": {
        "token_embd.weight": "model.embeddings.weight",
        "output_norm.weight": "model.norm_f.weight",
    }
}
BLOCK_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+?)(?:\.(weight|bias))?$")

# --- Undoing llama.cpp's conversion ---------------------------------------------------------
# HF value = undo(GGUF value), on a float32 array in numpy (outermost-first) shape; `cfg` is the
# HF config. UNDO[arch] is keyed by the tensor name without "blk.<N>.".
Undo = Callable[[np.ndarray, Any], np.ndarray]


def minus_one(x: np.ndarray, cfg: Any) -> np.ndarray:
    """Qwen3.5's RMSNorm computes (1 + w) * x and llama.cpp stored 1 + w."""
    return x - 1.0


def grouped_v(x: np.ndarray, axis: int, k_heads: int, v_heads: int, head_dim: int) -> np.ndarray:
    """Inverse of llama.cpp's _reorder_v_heads along `axis`. HF groups the value heads by key head
    (value head h belongs to key head h // r); llama.cpp tiled them (head i to key head i mod
    k_heads) so that ggml can broadcast. Fails if the axis is not v_heads * head_dim long."""
    shape = x.shape
    tiled = x.reshape(*shape[:axis], v_heads // k_heads, k_heads, head_dim, *shape[axis + 1 :])
    return np.swapaxes(tiled, axis, axis + 1).reshape(shape)


def log_of_negated(x: np.ndarray) -> np.ndarray:
    """A_log from the stored -exp(A_log); fails when x is not strictly negative and finite."""
    if not (np.isfinite(x).all() and (x < 0).all()):
        raise SystemExit(f"ssm_a is not -exp(A_log): min {x.min()}, max {x.max()}")
    return np.log(-x.astype(np.float64)).astype(np.float32)


def qwen_v_heads(per_head: str) -> Callable[[np.ndarray, Any], np.ndarray]:
    """Rows (axis 0) of a tensor with one block of `per_head` ("v": head_v_dim, "1": one row)
    per value head."""

    def undo(x: np.ndarray, cfg: Any) -> np.ndarray:
        dim = cfg.linear_value_head_dim if per_head == "v" else 1
        return grouped_v(x, 0, cfg.linear_num_key_heads, cfg.linear_num_value_heads, dim)

    return undo


def qwen_qkv(x: np.ndarray, cfg: Any) -> np.ndarray:
    """in_proj_qkv: q and k rows were kept, only the value rows (after them) were reordered."""
    qk = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v = qwen_v_heads("v")(x[qk:], cfg)
    return np.concatenate([x[:qk], v])


def qwen_out(x: np.ndarray, cfg: Any) -> np.ndarray:
    """out_proj: the columns (axis 1) follow the value heads."""
    return grouped_v(
        x,
        1,
        cfg.linear_num_key_heads,
        cfg.linear_num_value_heads,
        cfg.linear_value_head_dim,
    )


def qwen_a_log(x: np.ndarray, cfg: Any) -> np.ndarray:
    return qwen_v_heads("1")(log_of_negated(x), cfg)


def unpermute_heads(heads: str) -> Undo:
    """Inverse of LlamaModel.permute (rows of Q / K swap from halves to pairs inside every head),
    which the converter applies to every `q_proj` / `k_proj` of a GraniteHybrid-derived model,
    Nemotron-H included. Nemotron-H has no RoPE and the same permutation hits Q and K, so the
    attention scores do not depend on it; undone anyway so that the weights are HF's. `heads` names
    the config attribute with the head count (num_attention_heads for Q, num_key_value_heads for
    K)."""

    def undo(x: np.ndarray, cfg: Any) -> np.ndarray:
        n = getattr(cfg, heads)
        paired = x.reshape(n, x.shape[0] // n // 2, 2, *x.shape[1:])
        return np.swapaxes(paired, 1, 2).reshape(x.shape)

    return undo


def depthwise(x: np.ndarray, cfg: Any) -> np.ndarray:
    """conv1d weight [C, K] -> [C, 1, K]."""
    return x.reshape(x.shape[0], 1, x.shape[1])


def qwen_conv(x: np.ndarray, cfg: Any) -> np.ndarray:
    """conv1d [C, K] -> [C, 1, K]; its channels are laid out like the rows of in_proj_qkv."""
    return depthwise(qwen_qkv(x, cfg), cfg)


def flat(x: np.ndarray, cfg: Any) -> np.ndarray:
    """Nemotron-H's ssm_d [H, 1] and ssm_norm [groups, W / groups] back to one dimension."""
    return x.reshape(-1)


def nemotron_a_log(x: np.ndarray, cfg: Any) -> np.ndarray:
    return log_of_negated(x).reshape(-1)


UNDO: dict[str, dict[str, Undo]] = {
    "qwen35": {
        **{
            n: minus_one
            for n in (
                "attn_norm.weight",
                "post_attention_norm.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "output_norm.weight",
            )
        },  # ssm_norm (linear_attn.norm) is a plain weight and stays as it is
        "attn_qkv.weight": qwen_qkv,
        "attn_gate.weight": qwen_v_heads("v"),
        "ssm_alpha.weight": qwen_v_heads("1"),
        "ssm_beta.weight": qwen_v_heads("1"),
        "ssm_a": qwen_a_log,
        "ssm_dt.bias": qwen_v_heads("1"),
        "ssm_conv1d.weight": qwen_conv,
        "ssm_out.weight": qwen_out,
    },
    "nemotron_h": {
        "attn_q.weight": unpermute_heads("num_attention_heads"),
        "attn_k.weight": unpermute_heads("num_key_value_heads"),
        "ssm_a": nemotron_a_log,
        "ssm_d": flat,
        "ssm_norm.weight": flat,
        "ssm_conv1d.weight": depthwise,
    },
}


def hf_name(arch: str, name: str) -> str:
    global_names = {**GLOBAL_NAMES, **GLOBAL_OVERRIDES.get(arch, {})}
    if name in global_names:
        return global_names[name]
    m = BLOCK_RE.match(name)
    if not m or m.group(2) not in BLOCK_NAMES[arch]:
        raise SystemExit(f"no HF name for GGUF tensor {name!r} ({arch})")
    base = f"model.layers.{m.group(1)}.{BLOCK_NAMES[arch][m.group(2)]}"
    if m.group(2) in BARE_PARAMS:
        return base
    if m.group(3) is None:
        raise SystemExit(f"GGUF tensor {name!r} has no .weight/.bias suffix")
    return f"{base}.{m.group(3)}"


# Per-layer lists of an HF config (cut to the first `layers` entries) and the settings of its MTP
# block, an extra block after the last layer (all switched off). Nemotron-H derives
# num_hidden_layers from `layer_types` (an alias of layers_block_type, built from
# hybrid_override_pattern), so cutting that list is what cuts the model.
LAYER_LISTS = ("layer_types", "mlp_layer_types")
MTP_OFF = {
    "num_mtp_layers": 0,
    "mtp_num_hidden_layers": 0,
    "num_nextn_predict_layers": 0,
    "mtp_layer_types": None,
    "mtp_mlp_layer_types": None,
    "mtp_layers_block_type": None,
}


def truncate_config(config, layers: int) -> None:
    """Cuts an HF config to its first `layers` blocks, per-layer lists included, and drops the
    MTP block (ADR-003 tier 3)."""
    if not 0 < layers <= config.num_hidden_layers:
        raise SystemExit(f"layers = {layers} is not within 1..{config.num_hidden_layers}")
    config.num_hidden_layers = layers
    for key in LAYER_LISTS:
        if getattr(config, key, None) is not None:
            setattr(config, key, getattr(config, key)[:layers])
    for key, off in MTP_OFF.items():
        if getattr(config, key, None):
            setattr(config, key, off)
    if config.num_hidden_layers != layers:
        raise SystemExit(f"cutting the config left {config.num_hidden_layers} layers, not {layers}")


def write_dequantized(tensors: list, out: Path) -> None:
    """Dequantizes GGUF tensors into one float32 .npy; several tensors are concatenated along
    axis 1 (the fused gate/up experts). Works in slices of axis 0 so peak memory stays small."""
    # ggml dims are innermost-first; numpy/HF shapes are outermost-first.
    shapes = [tuple(int(d) for d in reversed(t.shape)) for t in tensors]
    shape = (
        (shapes[0][0], sum(s[1] for s in shapes), *shapes[0][2:]) if len(shapes) > 1 else shapes[0]
    )
    tmp = out.with_name(out.stem + ".tmp.npy")
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
    step = (
        max(1, CHUNK_FLOATS // max(1, int(np.prod(shape[1:], dtype=np.int64))))
        if len(shape) > 1
        else 1
    )
    for lo in range(0, shape[0], step):
        hi = min(lo + step, shape[0])
        col = 0
        for t, s in zip(tensors, shapes, strict=True):
            part = (
                dequantize(t.data[lo:hi], t.tensor_type)
                if len(s) > 1
                else dequantize(t.data, t.tensor_type)
            )
            part = part.astype(np.float32, copy=False).reshape(
                (hi - lo, *s[1:]) if len(s) > 1 else s
            )
            if len(s) > 1:
                dst[lo:hi, col : col + s[1]] = part
                col += s[1]
            else:
                dst[...] = part
    dst.flush()
    del dst
    tmp.rename(out)


def gguf_architecture(reader: GGUFReader) -> str:
    field = reader.fields["general.architecture"]
    return bytes(field.parts[field.data[0]]).decode()


def undo_conversion(path: Path, arch: str, name: str, cfg: Any) -> None:
    """Rewrites the cached .npy of GGUF tensor `name` with llama.cpp's conversion undone, if
    UNDO lists one for it (the tensors it applies to are at most a few hundred MB)."""
    undo = UNDO.get(arch, {}).get(re.sub(r"^blk\.\d+\.", "", name))
    if undo is None:
        return
    if cfg is None:
        raise SystemExit(f"{arch} tensors need the HF config to be converted back")
    x = undo(np.load(path), cfg)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, np.ascontiguousarray(x, dtype=np.float32))
    tmp.rename(path)


def read_state_dict(
    path: Path, cache: Path, layers: int | None = None, config: Any = None
) -> tuple[dict[str, torch.Tensor], dict]:
    """Dequantized float32 tensors under HF names, memory-mapped from `cache` (filled on first
    use, one .npy per tensor), plus a summary of the GGUF tensor types. Only the first `layers`
    blocks are read (all blocks of the HF model when None; anything past them is skipped).
    `config` is the HF config the UNDO functions of the architecture read."""
    reader = GGUFReader(path)
    arch = gguf_architecture(reader)
    if arch not in BLOCK_NAMES:
        raise SystemExit(f"GGUF architecture {arch!r} has no HF name map yet")
    if layers is None:
        layers = int(reader.fields[f"{arch}.block_count"].parts[-1][0])

    def wanted(name: str) -> bool:
        m = re.match(r"^blk\.(\d+)\.", name)
        return m is None or (int(m.group(1)) < layers and ".nextn." not in name)

    by_name = {t.name: t for t in reader.tensors if wanted(t.name)}
    # cache file name -> GGUF tensors it is made of
    jobs: dict[str, list] = {}
    fused_parts = {p for parts in FUSED.get(arch, {}).values() for p in parts}
    for name, t in by_name.items():
        m = BLOCK_RE.match(name)
        part = m.group(2) if m else None
        if part in fused_parts:
            for fused, parts in FUSED[arch].items():
                if part == parts[0]:
                    jobs[f"blk.{m.group(1)}.{fused}.{m.group(3)}"] = [
                        by_name[f"blk.{m.group(1)}.{p}.{m.group(3)}"] for p in parts
                    ]
        else:
            jobs[name] = [t]
    types: dict[str, int] = {}
    for t in by_name.values():
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    done = cache / "complete.json"
    if not done.exists():
        cache.mkdir(parents=True, exist_ok=True)
        for name, tensors in jobs.items():
            write_dequantized(tensors, cache / f"{name}.npy")
            undo_conversion(cache / f"{name}.npy", arch, name, config)
        done.write_text(json.dumps({"file": path.name, "layers": layers, "tensor_types": types}))
    state: dict[str, torch.Tensor] = {}
    for name in jobs:
        # Copy-on-write mapping: writable for torch, pages stay backed by the cache file.
        state[hf_name(arch, name)] = torch.from_numpy(np.load(cache / f"{name}.npy", mmap_mode="c"))
    return state, {"architecture": arch, "layers": layers, "tensor_types": types}


@contextlib.contextmanager
def params_on_meta() -> Iterator[None]:
    """Modules built inside get their parameters on the meta device (no memory) while buffers
    such as RoPE's inv_freq stay real; like accelerate's init_empty_weights()."""
    register = torch.nn.Module.register_parameter

    def on_meta(module: torch.nn.Module, name: str, param: torch.nn.Parameter | None) -> None:
        register(module, name, param)
        if param is not None:
            p = module._parameters[name]
            module._parameters[name] = torch.nn.Parameter(p.to("meta"), p.requires_grad)

    torch.nn.Module.register_parameter = on_meta  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register  # type: ignore[method-assign]


def build_model(
    hf_dir: Path, gguf_path: Path, cache: Path, dtype: torch.dtype, layers: int | None = None
) -> tuple[torch.nn.Module, dict]:
    """The HF model of `hf_dir`'s config.json running `gguf_path`'s dequantized weights, cut to
    its first `layers` blocks when given (`cache` must then be specific to that cut)."""
    if dtype != torch.float32:
        raise SystemExit("GGUF references run in float32 (the .npy cache is float32)")
    family = CUSTOM_FAMILIES.get(gguf_architecture(GGUFReader(gguf_path)))
    module = importlib.import_module(family) if family else None
    # A multimodal repo (Qwen3.5) holds a text config inside: only the text model is built.
    config = (
        module.load_config(hf_dir)
        if module
        else AutoConfig.from_pretrained(hf_dir).get_text_config()
    )
    if layers is not None:
        truncate_config(config, layers)
    with params_on_meta():
        model = (
            module.build(config)
            if module
            else AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="eager")
        )
    state, summary = read_state_dict(gguf_path, cache, config.num_hidden_layers, config)
    load_into(model, state)
    return model, summary


def load_into(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Sets every parameter of `model` to the GGUF values (assign, no copy); fails on any
    mismatch. A tied output head (no output.weight in the GGUF) is re-tied to the embedding."""
    tied = getattr(model.config, "tie_word_embeddings", False)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    allowed_missing = {"lm_head.weight"} if tied else set()
    if set(missing) - allowed_missing or unexpected:
        raise SystemExit(f"GGUF does not match the HF model: missing {missing}, extra {unexpected}")
    if tied:  # assign=True replaced the embedding Parameter; point the head at the new one
        model.get_output_embeddings().weight = model.get_input_embeddings().weight
    left = [n for n, p in model.named_parameters() if p.is_meta]
    left += [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise SystemExit(f"tensors without values after loading the GGUF: {left[:5]}")
