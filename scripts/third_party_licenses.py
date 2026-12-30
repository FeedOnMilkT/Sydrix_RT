#!/usr/bin/env python3
"""Prints the licenses of everything that is linked into `sydrix`, for the prebuilt package.

Usage: python3 scripts/third_party_licenses.py > THIRD_PARTY_LICENSES.txt
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = "aarch64-apple-darwin"
NAMES = ("license", "licence", "copying", "notice", "copyright", "unlicense")


def license_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith(NAMES))


def crates() -> list[tuple[str, str, Path]]:
    """(name and version, license, folder) of every crate that the program contains."""
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", TARGET]
    doc = json.loads(subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True).stdout)
    packages = {p["id"]: p for p in doc["packages"]}
    nodes = {n["id"]: n for n in doc["resolve"]["nodes"]}
    todo = [i for i, p in packages.items() if p["name"] == "sydrix-cli"]
    seen: set[str] = set()
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        todo += [
            d["pkg"]
            for d in nodes[node]["deps"]
            if any(k["kind"] is None for k in d["dep_kinds"])  # not of builds or tests
        ]
    return sorted(
        (
            f"{p['name']} {p['version']}",
            p["license"] or "see below",
            Path(p["manifest_path"]).parent,
        )
        for p in (packages[i] for i in seen)
        if p["source"]  # not this workspace
    )


def main() -> int:
    vendored = [
        (d.name, "see below", d) for d in sorted((ROOT / "third_party").iterdir()) if d.is_dir()
    ]
    texts: dict[str, list[str]] = {}
    print("sydrix contains the following software.\n")
    for name, license_id, folder in vendored + crates():
        print(f"  {name}: {license_id}")
        files = license_files(folder)
        if not files:
            print(f"{name} has no license file; its license is {license_id}", file=sys.stderr)
        for file in files:
            texts.setdefault(file.read_text(encoding="utf-8", errors="replace").strip(), []).append(
                name
            )
    for text, users in texts.items():
        print(f"\n{'=' * 80}\n{', '.join(dict.fromkeys(users))}\n{'-' * 80}\n{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
