"""What the benchmark drivers share: repository paths, the sydrix binary and the git revision."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import IO

REPO_ROOT = Path(__file__).resolve().parents[2]
SYDRIX_BIN = REPO_ROOT / "build" / "cargo" / "release" / "sydrix"
BUILD_SYDRIX = ["cargo", "build", "--release", "-p", "sydrix-cli"]


def sydrix_home() -> Path:
    """$SYDRIX_HOME, or ~/.sydrix when it is unset or empty (as in coordinator.cpp)."""
    return Path(os.environ.get("SYDRIX_HOME") or Path.home() / ".sydrix")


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
