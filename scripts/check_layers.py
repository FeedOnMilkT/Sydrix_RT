#!/usr/bin/env python3
"""Checks the include graph of engine/src (development-conventions.md §2.1).

1. Modules only include modules below them. A module is a directory of engine/src
   (backends/<name> counts as one).
2. Units do not include each other in circles, also within a module. A unit is a header with its
   .cpp / .mm files: `watchdog.cpp` including `runtime.hpp` while `runtime.hpp` includes
   `watchdog.hpp` is a cycle, although every header on its own is fine.

Run by `scripts/dev lint`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine" / "src"

# What each module may include besides itself, lowest first: a module may only name modules listed
# above it, which keeps the table free of cycles.
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "format": {"core"},
    "resource": {"core"},
    "sampling": {"core"},
    "backends/cpu": {"core"},
    "backends/ane": {"core", "format"},
    "backends/metal": {"core", "format"},
    "blocks": {"core", "format", "backends/metal"},
    "runtime": {
        "core",
        "format",
        "resource",
        "sampling",
        "backends/cpu",
        "backends/ane",
        "backends/metal",
        "blocks",
    },
    "capi": {"core", "format", "resource", "runtime"},
}
# Not modules: the public C header and the host/shader shared header.
SHARED = {"sydrix", "common"}
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def module_of(path: str) -> str:
    parts = path.split("/")
    return "/".join(parts[:2]) if parts[0] == "backends" else parts[0]


def table_errors() -> list[str]:
    errors, seen = [], set()
    for module, allowed in ALLOWED.items():
        errors += [f"ALLOWED: '{module}' names '{m}', not listed above it" for m in allowed - seen]
        seen.add(module)
    return errors


def unit_of(rel: str) -> str:
    """`runtime/session.cpp` -> `runtime/session`; a .cpp without its own header belongs to the unit
    whose name it extends (`session_generate.cpp` -> `runtime/session`)."""
    unit = rel.rsplit(".", 1)[0]
    stem = unit
    while not (SRC / f"{stem}.hpp").exists():
        directory, _, name = stem.rpartition("/")
        if "_" not in name:
            return unit
        stem = f"{directory}/{name.rpartition('_')[0]}"
    return stem


def find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    done: set[str] = set()

    def visit(unit: str, path: list[str]) -> list[str] | None:
        if unit in path:
            return path[path.index(unit) :] + [unit]
        if unit in done:
            return None
        for target in sorted(graph.get(unit, ())):
            if cycle := visit(target, [*path, unit]):
                return cycle
        done.add(unit)
        return None

    for unit in sorted(graph):
        if cycle := visit(unit, []):
            return cycle
    return None


def main() -> int:
    errors = table_errors()
    units: dict[str, set[str]] = {}
    for file in sorted(SRC.rglob("*")):
        if file.suffix not in {".cpp", ".hpp", ".h", ".mm"}:
            continue
        rel = file.relative_to(SRC).as_posix()
        module = module_of(rel)
        if module not in ALLOWED:
            errors.append(f"{rel}: module '{module}' is not listed in scripts/check_layers.py")
            continue
        for include in INCLUDE.findall(file.read_text()):
            if (SRC / include).exists() and unit_of(include) != unit_of(rel):
                units.setdefault(unit_of(rel), set()).add(unit_of(include))
            target = module_of(include)
            if target == module or target in SHARED or target in ALLOWED[module]:
                continue
            errors.append(f"{rel}: '{module}' must not include '{include}'")
    if cycle := find_cycle(units):
        errors.append("include cycle: " + " -> ".join(cycle))
    print("\n".join(errors) if errors else "engine layers ok", file=sys.stderr if errors else None)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
