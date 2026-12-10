"""Golden reference for a quantized GGUF (ADR-002 Q7): dequantize every GGUF tensor to float32
with the `gguf` package, map llama.cpp tensor names back to HF names, and load them into the
model built from the original HF repo's config. The result computes with exactly the weights the
.sdx converted from the same GGUF holds (the converter re-lays them out without changing values).

Memory: a 4B model is 16 GB in float32, as much as the whole machine. So the model is built
without allocating weights (parameters on the meta device), each tensor is dequantized once into
an .npy cache under .scratch/gguf-f32/, and the parameters are memory-mapped from there: the OS
pages weights in from disk during the forward pass instead of holding all of them. The HF
repo's own safetensors are never needed (config + tokenizer only).

Only architectures whose GGUF tensors map 1:1 onto HF tensors are listed; an architecture whose
llama.cpp conversion transforms weights (e.g. LLaMA's Q/K row permutation) needs the inverse
transform here before it can be added.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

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
}
GLOBAL_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
BLOCK_RE = re.compile(r"^blk\.(\d+)\.([a-z_]+)\.(weight|bias)$")


def hf_name(arch: str, name: str) -> str:
    if name in GLOBAL_NAMES:
        return GLOBAL_NAMES[name]
    m = BLOCK_RE.match(name)
    if not m or m.group(2) not in BLOCK_NAMES[arch]:
        raise SystemExit(f"no HF name for GGUF tensor {name!r} ({arch})")
    return f"model.layers.{m.group(1)}.{BLOCK_NAMES[arch][m.group(2)]}.{m.group(3)}"


def read_state_dict(path: Path, cache: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Dequantized float32 tensors under HF names, memory-mapped from `cache` (filled on first
    use, one .npy per tensor), plus a summary of the GGUF tensor types."""
    reader = GGUFReader(path)
    arch_field = reader.fields["general.architecture"]
    arch = bytes(arch_field.parts[arch_field.data[0]]).decode()
    if arch not in BLOCK_NAMES:
        raise SystemExit(f"GGUF architecture {arch!r} has no HF name map yet")
    done = cache / "complete.json"
    types: dict[str, int] = {}
    for t in reader.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    if not done.exists():
        cache.mkdir(parents=True, exist_ok=True)
        for t in reader.tensors:
            # ggml dims are innermost-first; numpy/HF shapes are outermost-first.
            shape = tuple(int(d) for d in reversed(t.shape))
            values = dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
            tmp = cache / f"{t.name}.tmp.npy"
            np.save(tmp, values.reshape(shape))
            tmp.rename(cache / f"{t.name}.npy")
        done.write_text(json.dumps({"file": path.name, "tensor_types": types}))
    state: dict[str, torch.Tensor] = {}
    for t in reader.tensors:
        # Copy-on-write mapping: writable for torch, pages stay backed by the cache file.
        state[hf_name(arch, t.name)] = torch.from_numpy(
            np.load(cache / f"{t.name}.npy", mmap_mode="c")
        )
    return state, {"architecture": arch, "tensor_types": types}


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
    hf_dir: Path, gguf_path: Path, cache: Path, dtype: torch.dtype
) -> tuple[torch.nn.Module, dict]:
    """The HF model of `hf_dir`'s config.json running `gguf_path`'s dequantized weights."""
    if dtype != torch.float32:
        raise SystemExit("GGUF references run in float32 (the .npy cache is float32)")
    config = AutoConfig.from_pretrained(hf_dir)
    with params_on_meta():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation="eager")
    state, summary = read_state_dict(gguf_path, cache)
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
