"""A model's schedule on this Mac (docs/specs/schedule.md). Two tools write it, each its own part
and none of the other's: tune_gpu.py how the GPU works, calibrate_products.py what the Neural
Engine takes off it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def path_of(calib_dir: Path, stem: str) -> Path:
    """`calib_dir`: of the model; `stem`: of its .sdx file."""
    return calib_dir / f"{stem}.schedule.json"


def document(sections: Json) -> Json:
    return {"format": "sydrix-schedule", "version": 1, "sections": sections}


def read(path: Path) -> Json:
    """One without anything in it if there is no file."""
    return json.loads(path.read_text()) if path.is_file() else document({})


def write(path: Path, parts: Json) -> None:
    """Replaces these parts, takes those out that are None, and keeps all others."""
    doc = {name: part for name, part in (read(path) | parts).items() if part is not None}
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".writing")
    scratch.write_text(json.dumps(doc, indent=1) + "\n")
    scratch.replace(path)  # the engine never sees half of it


def old_plan(calib_dir: Path, stem: str, framework: str = "coreml", bits: int = 8) -> Path:
    """Where the Neural Engine's part was before it had a place in the schedule."""
    return calib_dir / "ane" / stem / f"{framework}-{bits}bit" / "products.json"


def neural_engine(calib_dir: Path, stem: str, framework: str, bits: int) -> Json | None:
    """What the engine finds for graphs of this kind (find_products() in ane_products.cpp)."""
    plan = read(path_of(calib_dir, stem)).get("neural_engine")
    if plan is not None:
        return plan if (plan["framework"], plan["weight_bits"]) == (framework, bits) else None
    old = old_plan(calib_dir, stem, framework, bits)
    return json.loads(old.read_text()) if old.is_file() else None


def adopt(calib_dir: Path, stem: str) -> bool:
    """Moves an old plan into the schedule. False if there is none, or the schedule has a plan."""
    old, new = old_plan(calib_dir, stem), path_of(calib_dir, stem)
    if not old.is_file() or "neural_engine" in read(new):
        return False
    plan = json.loads(old.read_text())
    del plan["format"], plan["version"]
    write(new, {"neural_engine": plan | {"weight_bits": 8}})
    old.unlink()
    return True
