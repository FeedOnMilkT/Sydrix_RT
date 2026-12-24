"""Export chat template / tokenizer reference output from transformers for a case file such as
tests/golden/chat-qwen3.json (rendered text + token ids per case, token ids per text).

The tokenizer and chat template are the ones copied next to a converted model
($SYDRIX_HOME/models/<model-id>/tokenizer*.json), i.e. exactly what the Rust front end loads.
A case sets `enable_thinking` and any other template variable under "kwargs".
Output: .scratch/golden/<case-file stem>/expected.json, read by
crates/sydrix-chat/tests/template_parity.rs.

Usage:
  scripts/dev chat-golden tests/golden/chat-qwen3.json [--model-dir ~/.sydrix/models/qwen3-0.6b]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("cases_file", type=Path)
    # Local copy of tools/bench/common.sydrix_home: `python -I` drops the script directory from
    # sys.path, so this file cannot import the shared one. Keep the two in step.
    home = Path(os.environ.get("SYDRIX_HOME") or Path.home() / ".sydrix")
    parser.add_argument(
        "--model-dir", type=Path, default=home / "models" / "qwen3-0.6b", help="tokenizer files"
    )
    args = parser.parse_args()

    spec = json.loads(args.cases_file.read_text())
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    out: dict = {"model_dir": str(args.model_dir), "cases": {}, "texts": []}
    for case in spec["cases"]:
        # `enable_thinking`, and any other template variable of the case under "kwargs".
        kwargs = dict(case.get("kwargs", {}))
        if "enable_thinking" in case:
            kwargs["enable_thinking"] = case["enable_thinking"]
        text = tok.apply_chat_template(
            case["messages"],
            tools=case.get("tools"),
            add_generation_prompt=True,
            tokenize=False,
            **kwargs,
        )
        ids = tok.encode(text, add_special_tokens=False)
        out["cases"][case["name"]] = {"text": text, "ids": ids}
        print(f"{case['name']:>40}: {len(ids)} tokens")
    for text in spec["texts"]:
        ids = tok.encode(text, add_special_tokens=False)
        # decode is not always the input: the tokenizer normalizes (Qwen: NFC).
        decoded = tok.decode(ids, skip_special_tokens=False)
        out["texts"].append({"text": text, "ids": ids, "decoded": decoded})

    out_dir = REPO_ROOT / ".scratch" / "golden" / args.cases_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expected.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {out_dir / 'expected.json'}")


if __name__ == "__main__":
    main()
