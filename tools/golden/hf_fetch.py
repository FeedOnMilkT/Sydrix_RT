"""Download a Hugging Face model repo into $HF_HUB_CACHE (scripts/dev sets it to
$SYDRIX_HOME/hf-cache) and print the local snapshot path and the resolved commit sha.

The sha is what sydrix-convert records as `source.revision` (sdx-format.md §2.2), so pin it
with --revision when reproducing an old conversion.

Usage:
  scripts/dev hf-fetch Qwen/Qwen3-4B-GGUF --include 'Qwen3-4B-Q4_K_M.gguf' [--revision <sha>]
  scripts/dev hf-fetch Qwen/Qwen3-4B [--anonymous]

Only quantized GGUF models are converted (ADR-004), so float weights (*.safetensors) are never
fetched: a base repo supplies config.json + tokenizer files only. GGUF repos hold one file per
quantization: .gguf files are only fetched when --include names them (glob, repeatable).

--anonymous sends no access token: public repos then work even when the locally stored
token is expired or lacks scope. Gated repos (e.g. Gemma) need a valid token instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# Only config / tokenizer files (plus --include); skips README images and float weights.
ALLOW_PATTERNS = ["*.json", "*.txt", "*.model", "*.jinja", "LICENSE*"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("repo", help="HF repo id, e.g. Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default=None, help="branch, tag or commit sha")
    parser.add_argument("--anonymous", action="store_true", help="do not send any HF token")
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="PATTERN",
        help="extra glob of files to fetch, e.g. '*Q8_0.gguf' (repeatable)",
    )
    args = parser.parse_args()

    token = False if args.anonymous else None  # None = huggingface_hub default lookup
    sha = HfApi(token=token).model_info(args.repo, revision=args.revision).sha
    path = Path(
        snapshot_download(
            args.repo, revision=sha, allow_patterns=ALLOW_PATTERNS + args.include, token=token
        )
    )
    files = sorted(p.name for p in path.iterdir())
    print(
        json.dumps(
            {"repo": args.repo, "revision": sha, "path": str(path), "files": files}, indent=2
        )
    )


if __name__ == "__main__":
    main()
