"""Export golden reference activations/logits from HF transformers.

Output goes to .scratch/golden/<model-id>/ (temporary area, development-conventions.md §3):
  logits.npy, hidden_<layer>.npy, tokens.npy, meta.json

Usage:
  scripts/dev golden --hf Qwen/Qwen3-0.6B --model-id qwen3-0.6b --prompt "Hello"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--hf", required=True, help="HF repo id or local path")
    parser.add_argument("--model-id", required=True, help="Sydrix model id, e.g. qwen3-0.6b")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()

    out_dir = REPO_ROOT / ".scratch" / "golden" / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=getattr(torch, args.dtype))
    model.eval()

    tokens = tokenizer(args.prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(tokens, output_hidden_states=True)

    np.save(out_dir / "tokens.npy", tokens.numpy())
    np.save(out_dir / "logits.npy", out.logits.float().numpy())
    for i, hidden in enumerate(out.hidden_states):
        np.save(out_dir / f"hidden_{i:03d}.npy", hidden.float().numpy())
    meta = {
        "hf": args.hf,
        "prompt": args.prompt,
        "dtype": args.dtype,
        "num_hidden_states": len(out.hidden_states),
        "top1": int(out.logits[0, -1].argmax()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
