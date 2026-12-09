"""Download a Hugging Face model repo into $HF_HUB_CACHE (scripts/dev sets it to
$SYDRIX_HOME/hf-cache) and print the local snapshot path and the resolved commit sha.

The sha is what sydrix-convert records as `source.revision` (sdx-format.md §2.2), so pin it
with --revision when reproducing an old conversion.

Usage:
  scripts/dev hf-fetch Qwen/Qwen3-0.6B [--revision <sha>] [--anonymous]

--anonymous sends no access token: public repos then work even when the locally stored
token is expired or lacks scope. Gated repos (e.g. Gemma) need a valid token instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# Only what conversion / golden export / the tokenizer need; skips README images etc.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("repo", help="HF repo id, e.g. Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default=None, help="branch, tag or commit sha")
    parser.add_argument("--anonymous", action="store_true", help="do not send any HF token")
    args = parser.parse_args()

    token = False if args.anonymous else None  # None = huggingface_hub default lookup
    sha = HfApi(token=token).model_info(args.repo, revision=args.revision).sha
    path = Path(
        snapshot_download(args.repo, revision=sha, allow_patterns=ALLOW_PATTERNS, token=token)
    )
    files = sorted(p.name for p in path.iterdir())
    print(
        json.dumps(
            {"repo": args.repo, "revision": sha, "path": str(path), "files": files}, indent=2
        )
    )


if __name__ == "__main__":
    main()
