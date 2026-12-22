#!/usr/bin/env python3
"""Checks that engine modules only include modules below them (development-conventions.md §2.1).

A module is a directory of engine/src (backends/<name> counts as one). Run by `scripts/dev lint`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine" / "src"

# What each module may include besides itself; must stay free of cycles.
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "format": {"core"},
    "sampling": {"core"},
    "backends/cpu": {"core"},
    "backends/ane": {"core", "format"},
    "backends/metal": {"core", "format"},
    "blocks": {"core", "format", "backends/metal"},
    "runtime": {
        "core",
        "format",
        "sampling",
        "backends/cpu",
        "backends/ane",
        "backends/metal",
        "blocks",
    },
    "capi": {"core", "format", "runtime"},
}
# Not modules: the public C header and the host/shader shared header.
SHARED = {"sydrix", "common"}
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def module_of(path: str) -> str:
    parts = path.split("/")
    return "/".join(parts[:2]) if parts[0] == "backends" else parts[0]


def main() -> int:
    errors = []
    for file in sorted(SRC.rglob("*")):
        if file.suffix not in {".cpp", ".hpp", ".h", ".mm"}:
            continue
        rel = file.relative_to(SRC).as_posix()
        module = module_of(rel)
        if module not in ALLOWED:
            errors.append(f"{rel}: module '{module}' is not listed in scripts/check_layers.py")
            continue
        for include in INCLUDE.findall(file.read_text()):
            target = module_of(include)
            if target == module or target in SHARED or target in ALLOWED[module]:
                continue
            errors.append(f"{rel}: '{module}' must not include '{include}'")
    print("\n".join(errors) if errors else "engine layers ok", file=sys.stderr if errors else None)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
