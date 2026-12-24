"""The real text that calibration and evaluation run, as tokens of the model at hand.

Three sets that share no file, so that nothing is judged on what it was tuned for:
  judged    the teacher-forced cases of tests/golden: how accurate shared prefill is
  familiar  which experts of a mixture are busy (tools/ane/calibrate.py)
  spoken    what the prompts of the conversations consist of (run_eval.py). The time of a mixture
            of experts depends on what it reads: made-up tokens would route like no real prompt.
All of it is this repository's own text at a fixed commit: code, Markdown, Chinese and English.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "tests" / "golden"
COMMIT = "5e25cd3"
FAMILIAR = (
    "crates/sydrix-server/src/worker.rs",
    "docs/dev/development-conventions.md",
    "tools/bench/stress/run_stress.py",
    "docs/kb/thesis/notes/mlx-metal-kernels.md",
    "engine/src/capi/sydrix_capi.cpp",
    "docs/specs/c-abi.md",
)
SPOKEN = (
    "engine/src/runtime/session.cpp",
    "docs/kb/decisions/adr-008-p2-gpu-kernels.md",
    "tools/bench/run_bench.py",
    "crates/sydrix-server/src/api.rs",
)
FAMILIAR_TOKENS = 2048  # of every file
SPOKEN_TOKENS = 1024

Texts = dict[str, list[int]]


def _at(commit: str, path: str) -> str:
    cmd = ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{path}"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def excerpt(path: str, first: int = 1, last: int | None = None) -> str:
    """Lines `first` to `last` of one of this repository's files, for the tasks."""
    return "\n".join(_at(COMMIT, path).splitlines()[first - 1 : last])


def _tokens(sdx: Path, texts: dict[str, tuple[str, int]]) -> Texts:
    """Of {name: (text, most tokens)}, with the tokenizer that lies beside the model."""
    from tokenizers import Tokenizer

    path = sdx.parent / "tokenizer.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: no text without the model's tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    return {
        name: tokenizer.encode(text, add_special_tokens=False).ids[:most]
        for name, (text, most) in texts.items()
    }


def judged(sdx: Path) -> Texts:
    cases = tomllib.loads((GOLDEN / "qwen3-cases.toml").read_text())["case"]
    return _tokens(
        sdx,
        {
            c["name"]: (
                (GOLDEN / c["file"]).read_text()
                if "file" in c
                else _at(c["git_commit"], c["path"]),
                c["max_tokens"],
            )
            for c in cases
            if c["kind"] == "teacher_forced"
        },
    )


def familiar(sdx: Path) -> Texts:
    return _tokens(sdx, {p: (_at(COMMIT, p), FAMILIAR_TOKENS) for p in FAMILIAR})


def spoken(sdx: Path) -> Texts:
    return _tokens(sdx, {p: (_at(COMMIT, p), SPOKEN_TOKENS) for p in SPOKEN})


def write(path: Path, texts: Texts) -> Path:
    path.write_text(json.dumps(texts))
    return path


def words_option(sdx: Path, out: Path) -> list[str]:
    """The probe's option for real prompts, for a model whose time depends on them."""
    with sdx.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(16)[8:], "little")))
    layers = header["arch"]["layers"]  # all of them, or a pattern that repeats
    pattern = layers["pattern"] if isinstance(layers, dict) else layers
    if all((layer.get("ffn") or {}).get("kind") != "moe" for layer in pattern):
        return []
    return ["--words", str(write(out / f"{sdx.parent.name}-words.json", spoken(sdx)))]
