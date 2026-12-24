"""Export golden reference data from HF transformers for a quantized GGUF (tests/golden/<id>.toml).

Output (temporary area, development-conventions.md §3): .scratch/golden/<model-id>/
  <case>.npz   one file per case (keys below)
  meta.json    model revision, library versions, per-case summary and sanity checks

Keys per case kind (all float arrays are float32; token arrays int32):
  prefill         tokens [T]; embd [T,H]; layers.{i}.attn_out / ffn_out / out [T,H];
                  output_norm [T,H]; logits [T,V]; for each MoE layer also
                  layers.{i}.moe_topk_idx [T,K] (int32: the experts the router chose per token)
  teacher_forced  tokens [T]; argmax [T]; topk_ids / topk_logits [T,K]; logsumexp [T];
                  logits_last [V]                     (position t predicts token t+1)
  greedy          prompt [P]; generated [N]; step_argmax [N]; step_topk_ids / step_topk_logits
                  [N,K]; step_logsumexp [N]           (step s = logits that chose generated[s])

`layers.{i}.attn_out` is the mixer output before the residual add, `ffn_out` the FFN output
before its residual add, `out` the residual stream after layer i (arch-descriptor.md §3.2). A
layer without a mixer or without an FFN has no such key: Nemotron-H's layers have one
sub-block each, so each has either attn_out (Mamba-2 or attention) or ffn_out (MLP).

The reference is the HF architecture with the GGUF's dequantized weights (ADR-002 Q7, see
gguf_reference.py): the HF repo in [model] supplies config and tokenizer only, the GGUF file in
[model.gguf] supplies the (memory-mapped) weights. An architecture without a transformers class
(Ling, CUSTOM_FAMILIES in gguf_reference.py) runs on a plain PyTorch re-implementation in
tools/golden/ instead; its case file may sit next to it. A repo that holds a multimodal config
(Qwen3.5) gives its text model only. Float models are not a target (ADR-004).
`cases_from` names the shared case file. It runs on CPU with eager attention in the case
file's dtype, so results are deterministic; files come from $HF_HUB_CACHE only
(scripts/dev hf-fetch first), no network.
Which models get a golden check at all is decided by ADR-003 (validation tiers). A model
without a small size is cut with `layers = N` in [model] or [model.gguf]: the HF config and the
dequantized tensors both stop after N blocks (gguf_reference.py), and the engine side is
converted with `sydrix convert --layers N`.

Usage:
  scripts/dev golden tests/golden/qwen3-0.6b-q4_k_m.toml [--cases prefill-en,greedy-chat]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from gguf_reference import build_model  # sibling scripts in tools/golden/
from hf_fetch import ALLOW_PATTERNS
from huggingface_hub import snapshot_download
from huggingface_hub.errors import StrictDataclassError
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def first_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def f32(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


@dataclass(frozen=True)
class TapSpec:
    """Where the taps of a model family sit: `embed` and `norm` are attributes of model.model;
    a layer's mixer is the first of `mixers` it has, its FFN the first of `ffns`. A layer with
    one sub-block only (Nemotron-H) keeps it in the attribute `single`, and the config's
    layer_types say which of the two it is."""

    embed: str = "embed_tokens"
    norm: str = "norm"
    mixers: tuple[str, ...] = ("self_attn", "linear_attn")
    ffns: tuple[str, ...] = ("mlp",)
    single: str | None = None


# Keyed by config.model_type; everything else is the standard HF decoder layout.
TAP_SPECS = {
    "nemotron_h": TapSpec(embed="embeddings", norm="norm_f", mixers=(), ffns=(), single="mixer")
}
# config.layer_types of a one-sub-block layer -> the key it is stored under
SINGLE_ROLES = {
    "linear_attention": "attn_out",
    "full_attention": "attn_out",
    "mlp": "ffn_out",
    "moe": "ffn_out",
}


class LayerTaps:
    """Forward hooks on the decoder of model.model, found by role (see TapSpec): embd, per layer
    attn_out (the mixer) and ffn_out (a layer may have only one of them) and out, and
    output_norm. A MoE block that returns (output, expert ids) also stores its routing."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.store: dict[str, np.ndarray] = {}
        self.handles = []
        inner = model.model
        spec = TAP_SPECS.get(getattr(model.config, "model_type", ""), TapSpec())
        self._hook(getattr(inner, spec.embed), "embd")
        for i, layer in enumerate(inner.layers):
            roles = {}
            for role, names in (("attn_out", spec.mixers), ("ffn_out", spec.ffns)):
                found = next((n for n in names if hasattr(layer, n)), None)
                if found:
                    roles[role] = getattr(layer, found)
            if spec.single:
                roles[SINGLE_ROLES[model.config.layer_types[i]]] = getattr(layer, spec.single)
            if not roles:
                raise SystemExit(f"layer {i} has neither a mixer nor an FFN to tap")
            for role, module in roles.items():
                self._hook(module, f"layers.{i}.{role}")
            self._hook(layer, f"layers.{i}.out")
        self._hook(getattr(inner, spec.norm), "output_norm")

    def _hook(self, module: torch.nn.Module, key: str) -> None:
        def fn(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            self.store[key] = f32(first_tensor(output)[0])  # drop batch dim
            if key.endswith(".ffn_out") and isinstance(output, tuple) and len(output) > 1:
                routed = output[1]
                if isinstance(routed, torch.Tensor) and not routed.is_floating_point():
                    self.store[key.replace(".ffn_out", ".moe_topk_idx")] = (
                        routed[0].int().cpu().numpy()
                    )

        self.handles.append(module.register_forward_hook(fn))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def load_tokenizer(local: Path):
    """AutoTokenizer also builds the model's HF config, whose validation can reject a config.json
    that is fine for the original code (Ling: kda_lower_bound is -5, not -5.0). The tokenizer
    files alone name their class, so fall back to that."""
    try:
        return AutoTokenizer.from_pretrained(local)
    except StrictDataclassError:
        name = json.loads((local / "tokenizer_config.json").read_text())["tokenizer_class"]
        return getattr(transformers, name).from_pretrained(local)


def topk_summary(logits: torch.Tensor, k: int) -> dict[str, np.ndarray]:
    """logits [T,V] -> argmax, top-k and logsumexp per row."""
    logits = logits.float()
    vals, ids = torch.topk(logits, k, dim=-1)
    return {
        "argmax": ids[:, 0].int().numpy(),
        "topk_ids": ids.int().numpy(),
        "topk_logits": vals.numpy(),
        "logsumexp": torch.logsumexp(logits, dim=-1).numpy(),
    }


def run_prefill(model, tokenizer, case: dict) -> tuple[dict, dict]:
    # Inline `text`, or a repo text like the teacher-forced cases (a long prompt: a recurrent
    # state only shows its errors after many tokens), optionally cut to `max_tokens`.
    source, text = ("inline", case["text"]) if "text" in case else case_text(case)
    tokens = tokenizer(text, return_tensors="pt").input_ids[:, : case.get("max_tokens")]
    taps = LayerTaps(model)
    try:
        with torch.no_grad():
            logits = model(tokens).logits[0]
    finally:
        taps.remove()
    data = {"tokens": tokens[0].int().numpy(), **taps.store, "logits": f32(logits)}
    meta = {"n_tokens": int(tokens.shape[1]), "top1_last": int(logits[-1].argmax())}
    if source != "inline":
        meta["source"] = source
    return data, meta


def git_show(commit: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def case_text(case: dict) -> tuple[str, str]:
    """(source, text) of a case that names a frozen repo file or a file at a git commit."""
    if "file" in case:
        source = f"tests/golden/{case['file']}"
        return source, (REPO_ROOT / source).read_text()
    return f"{case['git_commit']}:{case['path']}", git_show(case["git_commit"], case["path"])


def run_teacher_forced(model, tokenizer, case: dict) -> tuple[dict, dict]:
    source, text = case_text(case)
    ids = tokenizer(text, return_tensors="pt").input_ids[:, : case["max_tokens"]]
    with torch.no_grad():
        logits = model(ids).logits[0]
    summary = topk_summary(logits, case["topk"])
    # Self-agreement of the reference with the actual next token (not an engine metric; a
    # sanity check that the text is ordinary, predictable prose for this model).
    next_match = float((summary["argmax"][:-1] == ids[0, 1:].numpy()).mean())
    data = {"tokens": ids[0].int().numpy(), **summary, "logits_last": f32(logits[-1])}
    meta = {
        "n_tokens": int(ids.shape[1]),
        "source": source,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ref_next_token_accuracy": next_match,
    }
    return data, meta


def run_greedy(model, tokenizer, case: dict) -> tuple[dict, dict]:
    prompt_text = tokenizer.apply_chat_template(
        case["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=case.get("enable_thinking", False),
    )
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(
            prompt,
            max_new_tokens=case["new_tokens"],
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            output_logits=True,
            return_dict_in_generate=True,
        )
    generated = out.sequences[0, prompt.shape[1] :]
    step_logits = torch.stack([s[0] for s in out.logits])  # [N, V], raw (unprocessed) logits
    summary = topk_summary(step_logits, case["topk"])

    # Sanity: the KV-cache path must pick the same tokens as one full teacher-forced pass.
    with torch.no_grad():
        full = model(out.sequences).logits[0, prompt.shape[1] - 1 : -1]
    cache_vs_full = float((full.argmax(-1) == generated).float().mean())

    data = {
        "prompt": prompt[0].int().numpy(),
        "generated": generated.int().numpy(),
        **{f"step_{k}": v for k, v in summary.items()},
    }
    meta = {
        "n_prompt": int(prompt.shape[1]),
        "n_generated": int(generated.shape[0]),
        "text": tokenizer.decode(generated, skip_special_tokens=False),
        "kv_cache_vs_full_argmax_agreement": cache_vs_full,
    }
    return data, meta


RUNNERS = {"prefill": run_prefill, "teacher_forced": run_teacher_forced, "greedy": run_greedy}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("cases_file", type=Path, help="tests/golden/<model-id>.toml")
    parser.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    args = parser.parse_args()

    spec = tomllib.loads(args.cases_file.read_text())
    model_spec = spec["model"]
    if "cases_from" in model_spec:
        spec["case"] = tomllib.loads(
            (args.cases_file.parent / model_spec["cases_from"]).read_text()
        )["case"]
    wanted = {c for c in args.cases.split(",") if c}
    cases = [c for c in spec["case"] if not wanted or c["name"] in wanted]
    if wanted - {c["name"] for c in cases}:
        raise SystemExit(f"unknown cases: {sorted(wanted - {c['name'] for c in cases})}")

    def cached(repo: str, revision: str | None, extra: list[str]) -> Path:
        # Use the download's file filter, or the hub reports the cached snapshot as incomplete.
        local = Path(
            snapshot_download(
                repo,
                revision=revision,
                local_files_only=True,
                allow_patterns=ALLOW_PATTERNS + extra,
            )
        )
        if revision and revision != local.name:  # snapshots/<commit sha>
            raise SystemExit(f"cache has {repo}@{local.name}, case file pins {revision}")
        return local

    gguf_spec = model_spec.get("gguf")
    if not gguf_spec:
        raise SystemExit(f"{args.cases_file}: no [model.gguf] table (only GGUF models, ADR-004)")
    local = cached(model_spec["hf"], model_spec.get("revision") or None, [])
    resolved_revision = local.name

    torch.manual_seed(0)
    dtype = getattr(torch, model_spec["dtype"])
    tokenizer = load_tokenizer(local)
    gguf_dir = cached(gguf_spec["hf"], gguf_spec.get("revision") or None, [gguf_spec["file"]])
    stem = Path(gguf_spec["file"]).stem
    layers = gguf_spec.get("layers", model_spec.get("layers"))  # truncated model (ADR-003 tier 3)
    cache = REPO_ROOT / ".scratch" / "gguf-f32" / f"{stem}-{gguf_dir.name[:12]}"
    if layers is not None:
        cache = cache.with_name(f"{cache.name}-{layers}l")
    model, summary = build_model(local, gguf_dir / gguf_spec["file"], cache, dtype, layers)
    gguf_meta = {**gguf_spec, "revision": gguf_dir.name, **summary}
    print(f"weights from {gguf_spec['hf']}/{gguf_spec['file']}: {summary['tensor_types']}")
    model.eval()

    out_dir = REPO_ROOT / ".scratch" / "golden" / model_spec["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"cases": {}}
    meta.update(
        {
            "model_id": model_spec["id"],
            "hf": model_spec["hf"],
            "revision": resolved_revision,
            "dtype": model_spec["dtype"],
            "gguf": gguf_meta,
            "cases_file": str(args.cases_file),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        }
    )

    for case in cases:
        data, case_meta = RUNNERS[case["kind"]](model, tokenizer, case)
        np.savez(out_dir / f"{case['name']}.npz", **data)
        meta["cases"][case["name"]] = {"kind": case["kind"], **case_meta}
        print(f"{case['name']:>14}: {json.dumps(case_meta, ensure_ascii=False)}")

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
