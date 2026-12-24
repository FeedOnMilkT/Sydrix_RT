"""How far prefill shared with the Neural Engine is from the GPU alone (ADR-010, ADR-013).

The same texts and references as the engine test "split with the Neural Engine". The calibration of
graphs with their own weights plans within `damage`; the evaluation reports the figures and judges
by the answers of the tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

Json = dict[str, Any]

TEXTS = ("tf-devplan", "tf-en", "tf-zh", "tf-code", "tf-chat-en", "tf-chat-zh")
DUMPS = Path(__file__).resolve().parents[2] / ".scratch" / "golden"
LIMITS = {"top1": 0.99, "close": 0.99}
# Nats per token that the shared prefill may predict real texts worse; more is a broken graph.
BROKEN_NLL = 0.05


def _read(folder: Path, key: str) -> dict[str, list[int]]:
    """One array of every text's dump; nothing unless all of them are there."""
    dumps = {name: folder / f"{name}.npz" for name in TEXTS}
    if not all(p.is_file() for p in dumps.values()):
        return {}
    return {name: np.load(p)[key].tolist() for name, p in dumps.items()}


def hf_top1(tag: str) -> dict[str, list[int]]:
    """What HF predicts on the texts for `<model>-<quant>`; nothing where it has not run it."""
    return _read(DUMPS / tag, "argmax")


def mean(texts: list[Json], key: str) -> float:
    """Of a figure per token, over all texts."""
    return sum(t[key] * t["tokens"] for t in texts) / sum(t["tokens"] for t in texts)


def damage(texts: list[Json], decode: list[Json] | None = None) -> float:
    """What a split costs in accuracy: the larger share of the two limits that it uses up; at most 1
    is accurate enough. With `decode`, being no further from the GPU's prefill than the GPU's own
    decode is (KL) counts as much as the limit on close tokens: a mixture sends tokens to other
    experts after the smallest rounding, whoever rounds."""
    close = 1 - sum(t["close_tokens"] for t in texts) / sum(t["layer_tokens"] for t in texts)
    top1 = 1 - sum(t["same_top1"] for t in texts) / sum(t["tokens"] for t in texts)
    near = close / (1 - LIMITS["close"])
    if decode:  # altered tokens grow with the size of errors, a divergence with its square
        near = min(near, (mean(texts, "kl") / mean(decode, "kl")) ** 0.5)
    return max(near, top1 / (1 - LIMITS["top1"]))


def judge(
    texts: list[Json], hf_top1: dict[str, list[int]], decode: list[Json] | None = None
) -> Json:
    """How far the shared prefill is from `hf_top1` where HF has run this very model, and from the
    GPU alone. For information: a mixture sends tokens to other experts after the smallest rounding,
    and what counts is what the answers say (tasks.py). Only predictions that have become worse
    say on their own that something is broken.
    `decode`: how far the GPU's own decode is from its prefill, to compare the figures with.
    """
    tokens = sum(t["tokens"] for t in texts)
    layer_tokens = sum(t.get("layer_tokens", 0) for t in texts)
    top1_gpu = sum(t["same_top1"] for t in texts) / tokens
    top1 = top1_gpu
    if hf_top1:
        pairs = [
            (a, b) for t in texts for a, b in zip(t["split_top1"], hf_top1[t["text"]], strict=True)
        ]
        top1 = sum(a == b for a, b in pairs) / tokens
    nll_change = mean(texts, "nll_split") - mean(texts, "nll_gpu")
    return {
        "top1": top1,
        "top1_reference": "HF" if hf_top1 else "GPU",
        "top1_gpu": top1_gpu,
        # Only of graphs with their own weights, which can be compared layer by layer.
        "close": sum(t["close_tokens"] for t in texts) / layer_tokens if layer_tokens else None,
        "nll_change": nll_change,
        "kl": mean(texts, "kl") if "kl" in texts[0] else None,
        "kl_decode": mean(decode, "kl") if decode else None,
        "top1_decode": sum(t["same_top1"] for t in decode) / sum(t["tokens"] for t in decode)
        if decode
        else None,
        "ok": nll_change < BROKEN_NLL,
        "limits": {"nll_change": BROKEN_NLL},
        "texts": [{k: v for k, v in t.items() if k != "split_top1"} for t in texts],
    }
