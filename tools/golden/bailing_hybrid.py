"""Plain PyTorch reference of inclusionAI/Ling-3.0-tiny (BailingMoeV3ForCausalLM, model_type
"bailing_hybrid"): a hybrid of Kimi Delta Attention (KDA) layers and gated multi-latent attention
(MLA) layers, each followed by a dense or a mixture-of-experts FFN.

There is no transformers class for it, and the original modelling code imports `fla`, whose KDA
kernels need CUDA/triton. This file re-implements the original forward pass
(modeling_bailing_moe_v3.py of the HF repo) in readable float32 PyTorch: the KDA recurrence is a
loop over tokens, attention is eager, experts are looped. It is the golden reference, not a fast
model. Where the original delegates to fla (the KDA gate, L2 norm, scale, delta rule and the gated
RMSNorm) the formulas below are the ones fla's fused_recurrent_kda implements.

Module and parameter names follow the transformers decoder layout that export_reference.py hooks
(model.embed_tokens, model.layers[i].self_attn / .mlp, model.norm, lm_head). The GGUF tensors map
onto them through BLOCK_NAMES["bailingmoe3"] in gguf_reference.py. Two parameters hold GGUF's
layout rather than the HF one: `a_exp` is exp(A_log) (the converter stores it that way), and the
MLA up-projection is split like llama.cpp's converter did, into `k_b` (transposed) and `v_b`.

Layer types (original: layer_idx + 1 divisible by layer_group_size, or past the last full group
-> MLA, else KDA) are decided on the full model and stored in `config.layer_types`, so cutting the
model to its first N layers (gguf_reference.truncate_config) keeps each layer's kind.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

KDA, MLA = "linear_attention", "attention"
META = "meta"  # parameters are created without memory; values are assigned from the GGUF cache


@dataclass
class BailingConfig:
    """The fields of config.json the forward pass reads (names as in the HF config)."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int  # KDA head width
    rms_norm_eps: float
    vocab_size: int
    short_conv_kernel_size: int
    kda_lower_bound: float
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    layer_group_size: int
    first_k_dense_replace: int
    num_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    tie_word_embeddings: bool = False
    layer_types: list[str] = field(default_factory=list)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


def load_config(hf_dir: Path) -> BailingConfig:
    """Reads config.json by hand (no AutoConfig: the model type is unknown to transformers) and
    refuses the variants this reference does not implement."""
    raw = json.loads((Path(hf_dir) / "config.json").read_text())
    unsupported = {
        "rope_scaling": None,
        "no_kda_lora": True,  # f_proj / g_proj are plain, not low-rank pairs
        "kda_safe_gate": True,  # gate = lower_bound * sigmoid(...)
        "gated_attention_proj_granularity_type": "head_wise",
        "rope_interleave": True,
        "use_qkv_bias": False,
        "num_shared_experts": 1,
        "num_nextn_predict_layers": 0,  # the MTP block is not part of this reference
    }
    for key, want in unsupported.items():
        if raw.get(key) != want:
            raise SystemExit(f"config.json {key} = {raw.get(key)!r}: not supported here")
    if not raw.get("q_lora_rank"):
        raise SystemExit("config.json q_lora_rank must be set (low-rank query only)")
    # The original code hard-codes sigmoid scoring, expert bias and top-k normalisation; the
    # config only names them. Check that it agrees.
    for key, want in {"score_function": "sigmoid", "norm_topk_prob": True}.items():
        if raw.get(key) != want:
            raise SystemExit(f"config.json {key} = {raw.get(key)!r}: not supported here")
    names = {f.name for f in fields(BailingConfig)} - {"layer_types"}
    cfg = BailingConfig(**{k: raw[k] for k in names if k in raw})
    n, g = cfg.num_hidden_layers, cfg.layer_group_size
    cfg.layer_types = [MLA if (i + 1) % g == 0 or i >= n // g * g else KDA for i in range(n)]
    return cfg


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device=META))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def linear(n_in: int, n_out: int) -> nn.Linear:
    return nn.Linear(n_in, n_out, bias=False, device=META)


class Mlp(nn.Module):
    """down(silu(gate(x)) * up(x)); the dense layer and the shared expert."""

    def __init__(self, hidden: int, inner: int) -> None:
        super().__init__()
        self.gate_proj = linear(hidden, inner)
        self.up_proj = linear(hidden, inner)
        self.down_proj = linear(inner, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# --- mixture of experts ------------------------------------------------------------------------


class Router(nn.Module):
    """Sigmoid scores, expert bias for choosing only, group-limited top-k, weights from the
    unbiased scores normalised to sum 1 and scaled (BailingMoeV3Gate)."""

    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.weight = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size, device=META))
        self.expert_bias = nn.Parameter(torch.empty(cfg.num_experts, device=META))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [N,H] -> (expert ids [N,K], weights [N,K])."""
        c = self.cfg
        n = x.shape[0]
        scores = torch.sigmoid(F.linear(x.float(), self.weight.float()))
        choice = scores + self.expert_bias
        # A group's score is the sum of its two best experts; keep the best `topk_group` groups.
        group_score = choice.view(n, c.n_group, -1).topk(2, dim=-1)[0].sum(-1)
        kept = group_score.topk(c.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_score).scatter_(1, kept, 1.0)
        expert_mask = group_mask.unsqueeze(-1).expand(n, c.n_group, c.num_experts // c.n_group)
        masked = choice.masked_fill(expert_mask.reshape(n, -1) == 0, float("-inf"))
        ids = masked.topk(c.num_experts_per_tok, dim=-1)[1]
        picked = scores.gather(1, ids)
        weights = picked / (picked.sum(-1, keepdim=True) + 1e-20) * c.routed_scaling_factor
        return ids, weights


class Experts(nn.Module):
    """All routed experts as three stacked matrices (GGUF's ffn_{gate,up,down}_exps)."""

    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate_proj = nn.Parameter(torch.empty(e, i, h, device=META))
        self.up_proj = nn.Parameter(torch.empty(e, i, h, device=META))
        self.down_proj = nn.Parameter(torch.empty(e, h, i, device=META))

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for e in ids.unique().tolist():
            token, slot = (ids == e).nonzero(as_tuple=True)
            xe = x[token]
            act = F.silu(F.linear(xe, self.gate_proj[e])) * F.linear(xe, self.up_proj[e])
            y = F.linear(act, self.down_proj[e])
            out.index_add_(0, token, y * weights[token, slot].unsqueeze(-1))
        return out


class SparseMoe(nn.Module):
    """Routed experts plus one shared expert that every token uses with weight 1."""

    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.gate = Router(cfg)
        self.experts = Experts(cfg)
        self.shared_experts = Mlp(cfg.hidden_size, cfg.moe_shared_expert_intermediate_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B,T,H] -> (y [B,T,H], expert ids [B,T,K])."""
        b, t, h = x.shape
        flat = x.reshape(-1, h)
        ids, weights = self.gate(flat)
        y = self.experts(flat, ids, weights).view(b, t, h) + self.shared_experts(x)
        return y, ids.view(b, t, -1)


# --- Kimi Delta Attention ----------------------------------------------------------------------


class ShortConv(nn.Module):
    """Causal depthwise conv1d over time, then SiLU. weight[c, 0, 0] hits the oldest input and
    weight[c, 0, K-1] the current one; the last K-1 inputs are the state."""

    def __init__(self, channels: int, kernel: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel, device=META))

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B,T,C]; cache [B,K-1,C] or None (zeros: nothing before the first token)."""
        b, _, c = x.shape
        k = self.weight.shape[-1]
        if cache is None:
            cache = x.new_zeros(b, k - 1, c)
        window = torch.cat([cache, x], dim=1)  # [B, K-1+T, C]
        y = F.conv1d(window.transpose(1, 2), self.weight, groups=c).transpose(1, 2)
        return F.silu(y), window[:, window.shape[1] - (k - 1) :]


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    """x / sqrt(sum(x^2) + 1e-6) over the last dim, as fla's in-kernel normalisation."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


class KimiDeltaAttention(nn.Module):
    """Per head: a [D,D] state S (rows = key dim, columns = value dim),
        S *= exp(g)[:, None];  S += beta * k (v - k^T S)^T;  o = D^-0.5 * q^T S,
    with a per-key-dim decay g = lower_bound * sigmoid(exp(A_log) * (f + dt_bias)) (<= 0)."""

    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.h, self.d = cfg.num_attention_heads, cfg.head_dim
        self.lower_bound = cfg.kda_lower_bound
        self.eps = cfg.rms_norm_eps
        width = self.h * self.d
        k = cfg.short_conv_kernel_size
        self.q_proj = linear(cfg.hidden_size, width)
        self.k_proj = linear(cfg.hidden_size, width)
        self.v_proj = linear(cfg.hidden_size, width)
        self.q_conv = ShortConv(width, k)
        self.k_conv = ShortConv(width, k)
        self.v_conv = ShortConv(width, k)
        self.f_proj = linear(cfg.hidden_size, width)  # decay (before the sigmoid)
        self.b_proj = linear(cfg.hidden_size, self.h)  # beta
        self.g_proj = linear(cfg.hidden_size, width)  # output gate
        self.a_exp = nn.Parameter(torch.empty(self.h, 1, device=META))  # exp(A_log)
        self.dt_bias = nn.Parameter(torch.empty(width, device=META))
        self.o_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.o_proj = linear(width, cfg.hidden_size)

    def forward(self, x: torch.Tensor, pos: int, state: dict | None) -> tuple[torch.Tensor, dict]:
        """x [B,T,hidden]; `state` = {"S": [B,H,D,D], "conv": (q, k, v caches)} or None (fresh).
        `pos` is unused: no position encoding."""
        b, t, _ = x.shape
        h, d = self.h, self.d
        st = state or {"S": None, "conv": (None, None, None)}
        q, cq = self.q_conv(self.q_proj(x), st["conv"][0])
        k, ck = self.k_conv(self.k_proj(x), st["conv"][1])
        v, cv = self.v_conv(self.v_proj(x), st["conv"][2])
        q = l2_norm(q.view(b, t, h, d))
        k = l2_norm(k.view(b, t, h, d))
        v = v.view(b, t, h, d)
        f = self.f_proj(x).view(b, t, h, d)
        log_decay = self.lower_bound * torch.sigmoid(
            self.a_exp.view(h, 1) * (f + self.dt_bias.view(h, d))
        )
        beta = torch.sigmoid(self.b_proj(x))  # [B,T,H]
        scale = d**-0.5

        s = x.new_zeros(b, h, d, d) if st["S"] is None else st["S"]
        outs = []
        for i in range(t):
            s = s * torch.exp(log_decay[:, i]).unsqueeze(-1)  # decay along the key dim
            ki = k[:, i]
            predicted = torch.einsum("bhk,bhkv->bhv", ki, s)
            delta = beta[:, i].unsqueeze(-1) * (v[:, i] - predicted)
            s = s + torch.einsum("bhk,bhv->bhkv", ki, delta)
            outs.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, i], s))
        o = torch.stack(outs, dim=1)  # [B,T,H,D]

        gate = torch.sigmoid(self.g_proj(x).view(b, t, h, d))
        o = self.o_norm(o) * gate  # RMSNorm over head_dim, then the sigmoid gate
        return self.o_proj(o.reshape(b, t, h * d)), {"S": s, "conv": (cq, ck, cv)}


# --- gated multi-latent attention --------------------------------------------------------------


def rope_cos_sin(positions: torch.Tensor, dim: int, theta: float) -> tuple[torch.Tensor, ...]:
    """cos/sin [T, dim] for the half-split layout (frequencies repeated for both halves)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., T, R] holds adjacent (even, odd) pairs. The original gathers the evens in front of
    the odds and then rotates halves; the result stays in that gathered order. q and k are both
    permuted alike, so their dot products equal those of rotating each adjacent pair."""
    *lead, r = x.shape
    x = x.reshape(*lead, r // 2, 2).transpose(-1, -2).reshape(*lead, r)
    return x * cos + rotate_half(x) * sin


class GatedMla(nn.Module):
    """Multi-latent attention with a low-rank query, a shared rotary key, the K/V up-projection
    expanded per head (not absorbed), and a per-head sigmoid gate before the output projection."""

    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.num_attention_heads
        self.q_a_proj = linear(cfg.hidden_size, cfg.q_lora_rank)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, 1e-6)
        self.q_b_proj = linear(cfg.q_lora_rank, h * cfg.qk_head_dim)
        self.kv_a_proj_with_mqa = linear(cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
        self.kv_a_layernorm = RMSNorm(cfg.kv_lora_rank, 1e-6)
        # GGUF attn_k_b [H, kv_rank, nope] is kv_b_proj's key rows transposed; attn_v_b is
        # [H, v_dim, kv_rank]. Row j of head h of kv_b_proj is k_b[h, :, j] (j < nope), else
        # v_b[h, j - nope].
        self.k_b = nn.Parameter(torch.empty(h, cfg.kv_lora_rank, cfg.qk_nope_head_dim, device=META))
        self.v_b = nn.Parameter(torch.empty(h, cfg.v_head_dim, cfg.kv_lora_rank, device=META))
        self.g_proj = linear(cfg.hidden_size, h)
        self.o_proj = linear(h * cfg.v_head_dim, cfg.hidden_size)  # `dense` in the original

    def kv_b_weight(self) -> torch.Tensor:
        h = self.cfg.num_attention_heads
        per_head = torch.cat([self.k_b.transpose(1, 2), self.v_b], dim=1)  # [H, nope+v, R]
        return per_head.reshape(h * per_head.shape[1], -1)

    def forward(self, x: torch.Tensor, pos: int, state: dict | None) -> tuple[torch.Tensor, dict]:
        """x [B,T,hidden] at positions pos..pos+T-1; `state` = {"k": [B,H,S,192], "v": [B,H,S,128]}
        (keys after RoPE) or None."""
        c = self.cfg
        b, t, _ = x.shape
        h, nope, rope, vd = (
            c.num_attention_heads,
            c.qk_nope_head_dim,
            c.qk_rope_head_dim,
            c.v_head_dim,
        )
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(b, t, h, c.qk_head_dim).transpose(1, 2)  # [B,H,T,192]
        q_nope, q_rot = q.split([nope, rope], dim=-1)

        kv = self.kv_a_proj_with_mqa(x)
        latent, k_rot = kv.split([c.kv_lora_rank, rope], dim=-1)
        kv_up = F.linear(self.kv_a_layernorm(latent), self.kv_b_weight())
        kv_up = kv_up.view(b, t, h, nope + vd).transpose(1, 2)
        k_nope, value = kv_up.split([nope, vd], dim=-1)

        cos, sin = rope_cos_sin(torch.arange(pos, pos + t), rope, c.rope_theta)
        q_rot = rope_interleaved(q_rot, cos, sin)
        k_rot = rope_interleaved(k_rot.unsqueeze(1), cos, sin).expand(b, h, t, rope)  # shared

        query = torch.cat([q_nope, q_rot], dim=-1)
        key = torch.cat([k_nope, k_rot], dim=-1)
        if state is not None:
            key = torch.cat([state["k"], key], dim=2)
            value = torch.cat([state["v"], value], dim=2)

        scores = query @ key.transpose(2, 3) * c.qk_head_dim**-0.5  # [B,H,T,S]
        visible = torch.arange(key.shape[2])[None, :] <= (pos + torch.arange(t))[:, None]
        scores = scores.masked_fill(~visible, float("-inf"))
        o = torch.softmax(scores.float(), dim=-1) @ value  # [B,H,T,v]
        o = o.transpose(1, 2) * torch.sigmoid(self.g_proj(x).float()).unsqueeze(-1)
        return self.o_proj(o.reshape(b, t, h * vd)), {"k": key, "v": value}


# --- the model ---------------------------------------------------------------------------------


class DecoderLayer(nn.Module):
    def __init__(self, cfg: BailingConfig, index: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = KimiDeltaAttention(cfg) if cfg.layer_types[index] == KDA else GatedMla(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = (
            SparseMoe(cfg)
            if index >= cfg.first_k_dense_replace
            else Mlp(cfg.hidden_size, cfg.intermediate_size)
        )

    def forward(self, x: torch.Tensor, pos: int, state: dict | None) -> tuple[torch.Tensor, dict]:
        mixed, state = self.self_attn(self.input_layernorm(x), pos, state)
        x = x + mixed
        y = self.mlp(self.post_attention_layernorm(x))
        return x + (y[0] if isinstance(y, tuple) else y), state


@dataclass
class HybridState:
    """What carries between calls: the number of tokens seen and one state per layer (KDA: the
    delta-rule state and the conv inputs; MLA: the K/V cache)."""

    pos: int = 0
    layers: list[Any] = field(default_factory=list)


@dataclass
class Output:
    logits: torch.Tensor
    state: HybridState


class Backbone(nn.Module):
    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device=META)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class BailingHybridForCausalLM(nn.Module):
    def __init__(self, cfg: BailingConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = Backbone(cfg)
        self.lm_head = linear(cfg.hidden_size, cfg.vocab_size)

    def forward(self, input_ids: torch.Tensor, state: HybridState | None = None) -> Output:
        """input_ids [B,T]. With `state` the call continues a sequence and updates it in place."""
        state = state or HybridState()
        if not state.layers:
            state.layers = [None] * len(self.model.layers)
        x = self.model.embed_tokens(input_ids)
        for i, layer in enumerate(self.model.layers):
            x, state.layers[i] = layer(x, state.pos, state.layers[i])
        state.pos += input_ids.shape[1]
        return Output(self.lm_head(self.model.norm(x)).float(), state)


def build(cfg: BailingConfig) -> BailingHybridForCausalLM:
    """The model with parameters on the meta device; gguf_reference.load_into assigns values."""
    if cfg.tie_word_embeddings:
        raise SystemExit("tied embeddings are not implemented for this family")
    return BailingHybridForCausalLM(cfg)
