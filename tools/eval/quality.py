"""Whether prefill shared with the Neural Engine is accurate enough (ADR-010).

The same texts, references and limits as the engine test "split with the Neural Engine". The
calibration installs nothing that fails here, and the evaluation reports it with every speed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

Json = dict[str, Any]

TEXTS = ("tf-devplan", "tf-en", "tf-zh", "tf-code", "tf-chat-en", "tf-chat-zh")
DUMPS = Path(__file__).resolve().parents[2] / ".scratch" / "golden"
TEXT_DUMPS = DUMPS / "qwen3-0.6b-q4_k_m"  # the tokens are the same for every Qwen3
LIMITS = {"top1": 0.99, "close": 0.99}


def _read(folder: Path, key: str) -> dict[str, list[int]]:
    """One array of every text's dump; nothing unless all of them are there."""
    dumps = {name: folder / f"{name}.npz" for name in TEXTS}
    if not all(p.is_file() for p in dumps.values()):
        return {}
    return {name: np.load(p)[key].tolist() for name, p in dumps.items()}


def write_texts(path: Path) -> bool:
    """The texts as tokens, for `sydrix_eval_probe --texts`; False without `scripts/dev golden`."""
    if texts := _read(TEXT_DUMPS, "tokens"):
        path.write_text(json.dumps(texts))
    return bool(texts)


def hf_top1(tag: str) -> dict[str, list[int]]:
    """What HF predicts on the texts for `<model>-<quant>`; nothing where it has not run it."""
    return _read(DUMPS / tag, "argmax")


def judge(texts: list[Json], hf_top1: dict[str, list[int]]) -> Json:
    """The criterion of the engine test "split with the Neural Engine" (ADR-010): the top-1 tokens
    are judged against `hf_top1` where HF has run this very model, against the GPU alone otherwise.
    """
    tokens = sum(t["tokens"] for t in texts)
    layer_tokens = sum(t["layer_tokens"] for t in texts)
    top1_gpu = sum(t["same_top1"] for t in texts) / tokens
    top1 = top1_gpu
    if hf_top1:
        pairs = [
            (a, b) for t in texts for a, b in zip(t["split_top1"], hf_top1[t["text"]], strict=True)
        ]
        top1 = sum(a == b for a, b in pairs) / tokens
    close = sum(t["close_tokens"] for t in texts) / layer_tokens
    nll = sum((t["nll_split"] - t["nll_gpu"]) * t["tokens"] for t in texts) / tokens
    return {
        "top1": top1,
        "top1_reference": "HF" if hf_top1 else "GPU",
        "top1_gpu": top1_gpu,
        "close": close,
        "nll_change": nll,
        "ok": top1 >= LIMITS["top1"] and close >= LIMITS["close"],
        "limits": LIMITS,
        "texts": [{k: v for k, v in t.items() if k != "split_top1"} for t in texts],
    }
