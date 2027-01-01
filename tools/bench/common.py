"""What the benchmark drivers share: repository paths, the sydrix binary and the git revision."""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SYDRIX_BIN = REPO_ROOT / "build" / "cargo" / "release" / "sydrix"
BUILD_SYDRIX = ["cargo", "build", "--release", "-p", "sydrix-cli"]
# What a card says about memory, and the option of the engine tools for it. The engine does the
# rest, the same for every program that loads a model.
CARD_OPTIONS = {"min_headroom_mib": "--min-headroom-mib", "squeeze_mib": "--squeeze-mib"}


def sydrix_home() -> Path:
    """$SYDRIX_HOME, or ~/.sydrix when it is unset or empty (as in coordinator.cpp)."""
    return Path(os.environ.get("SYDRIX_HOME") or Path.home() / ".sydrix")


def model_card(model: str) -> dict[str, Any]:
    """The model's card, empty without one. As in card.rs: card.toml next to the model's files,
    else configs/models/<model>.toml."""
    own = sydrix_home() / "models" / model / "card.toml"
    for path in (own, REPO_ROOT / "configs" / "models" / f"{model}.toml"):
        if path.is_file():
            return tomllib.loads(path.read_text())
    return {}


def dedicated_profile(model: str) -> dict[str, Any]:
    """[profiles.dedicated] of the model's card, empty without one."""
    return model_card(model)["profiles"]["dedicated"] if model_card(model) else {}


def model_file(model: str, quant: str = "") -> Path:
    """The file that `sydrix serve <model>` opens, as in card.rs: `quant`, else the default of the
    card, else, when that is not installed, the only one that is. It may not exist."""
    folder = sydrix_home() / "models" / model
    default = model_card(model).get("model", {}).get("default_quant", "q4_k_m")
    path = folder / f"{quant or default}.sdx"
    installed = list(folder.glob("*.sdx"))
    if not quant and not path.is_file() and len(installed) == 1:
        return installed[0]
    return path


def engine_command(binary: Path, sdx: Path, *options: str,
                   knows: Callable[[str], bool] = lambda _: True) -> list[str]:  # fmt: skip
    """How to run <model>/<quant>.sdx in an engine tool (sydrix_eval_probe, sydrix_kernel_profile)
    the way `sydrix` runs it: with the memory that its card leaves to the system and squeezes out of
    idle programs. Only the front end reads cards, so every tool starts the engine through this; one
    that does not refuses models that `sydrix` runs. `options` come last and win. `knows`: whether
    the binary has an option; those of old revisions lack some."""
    profile = dedicated_profile(sdx.parent.name)
    card = [
        text
        for key, option in CARD_OPTIONS.items()
        if profile.get(key) and knows(option)
        for text in (option, str(profile[key]))
    ]
    return [str(binary), str(sdx), *card, *options]


def tool_env() -> dict[str, str]:
    """Same toolchain prefix as scripts/dev (rust-toolchain.toml pins the version)."""
    prefix = ["/opt/homebrew/opt/rustup/bin", str(Path.home() / ".cargo" / "bin")]
    return {**os.environ, "PATH": ":".join([*prefix, os.environ.get("PATH", "")])}


def build_sydrix(log: IO[str] | None = None) -> Path:
    """Builds the release CLI (compiler output to `log`, or the terminal) and returns its path."""
    subprocess.run(BUILD_SYDRIX, cwd=REPO_ROOT, env=tool_env(), stderr=log, check=True)
    return SYDRIX_BIN


def git_revision() -> tuple[str, bool]:
    """(short commit, whether the working tree has uncommitted changes)."""

    def git(*args: str) -> str:
        cmd = ["git", *args]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()

    return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain"))


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Holds $SYDRIX_GPU_LOCK (a file, `lockf` and flock interlock on it) for a GPU job, so that
    several tools on one Mac never run models at the same time; nothing when it is unset."""
    path = os.environ.get("SYDRIX_GPU_LOCK")
    if not path:
        yield
        return
    with open(path, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"waiting for the GPU lock {path}", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
