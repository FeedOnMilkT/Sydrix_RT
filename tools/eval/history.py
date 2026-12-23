"""The history of the evaluation (ADR-013): one compact line per model and run in a tracked file,
so that the trend over the commits can be read without the raw records."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from common import REPO_ROOT  # noqa: E402

Json = dict[str, Any]

HISTORY = REPO_ROOT / "tools" / "bench" / "baselines" / "eval-history.jsonl"
ROW_SCHEMA = "sydrix.eval.row/1"
KEPT = ("bandwidth_use", "compute_use", "prefill_compute_use", "both_busy", "gpu_idle",
        "amplification_decode", "gpu_joules_per_generated_token", "gpu_mean_mhz")  # fmt: skip
TOP_LOSSES = 5


def row(doc: Json, m: Json) -> Json:
    """The line of one model of a record."""
    env = doc["environment"]
    conversations = m["conversations"]
    q = m["quality"]
    numeric = q["numeric"]
    return {
        "schema": ROW_SCHEMA,
        "date": doc["created"],
        "commit": env["commit"],
        "dirty": env["dirty"],
        "chip": env["chip"],
        "macos": env["macos"],
        "quick": doc["settings"]["quick"],
        "model": m["model"],
        "quant": m["quant"],
        "ane": m["ane"]["route"],
        "tasks_seconds": round(m["quality"]["tasks"].get("seconds", 0.0), 2),
        "seconds": {n: c["losses"]["wall"] for n, c in conversations.items()},
        "roofline_seconds": {n: c["losses"]["roofline"] for n, c in conversations.items()},
        "utilisation": {
            n: {k: round(c["utilisation"][k], 4) for k in KEPT if k in c["utilisation"]}
            for n, c in conversations.items()
        },
        "top_losses": {
            n: [
                {
                    "cause": i["cause"],
                    "seconds": round(i["seconds"], 4),
                    "share": round(i["share"], 4),
                }
                for i in c["losses"]["ranking"][:TOP_LOSSES]
            ]
            for n, c in conversations.items()
        },
        "quality": {
            "ok": q["ok"],
            "top1": round(numeric["top1"], 4) if numeric else None,
            "tasks": f"{q['tasks']['passed']}/{q['tasks']['total']}",
        },
        "neighbours": m.get("neighbours") or None,
    }


def append(doc: Json, path: Path = HISTORY) -> list[Json]:
    rows = [row(doc, m) for m in doc["models"]]
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    return rows


def load(path: Path = HISTORY) -> list[Json]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def percent(now: float, then: float | None) -> str:
    return "" if not then else f"{now / then - 1:+.1%}"


def trend(rows: list[Json], model: str | None = None) -> str:
    """Per model, oldest first: the seconds of every conversation with the change against the
    previous record and against the best one so far (a star marks a new best)."""
    keys = sorted({f"{r['model']}/{r['quant']}" for r in rows})
    if model:
        keys = [k for k in keys if k == model or k.split("/")[0] == model]
    if not keys:
        return "no records" + (f" of {model}" if model else "")
    lines = []
    for key in keys:
        mine = sorted((r for r in rows if f"{r['model']}/{r['quant']}" == key),
                      key=lambda r: r["date"])  # fmt: skip
        names = sorted({n for r in mine for n in r["seconds"]})
        lines += ["", f"## {key}", ""]
        head = ["date", "commit", *(f"{n} s | vs prev | vs best" for n in names),
                "bandwidth use", "quality"]  # fmt: skip
        lines += ["| " + " | ".join(head) + " |", "|" + " --- |" * (4 + 3 * len(names))]
        best: dict[str, float] = {}
        previous: Json | None = None
        for r in mine:
            cells = [r["date"][:16].replace("T", " "), r["commit"] + ("+" if r["dirty"] else "")
                     + (" quick" if r["quick"] else "")]  # fmt: skip
            use = []
            for n in names:
                s = r["seconds"].get(n)
                if s is None:
                    cells += ["", "", ""]
                    continue
                prev = previous["seconds"].get(n) if previous else None
                cells += [f"{s:.3f}", percent(s, prev), percent(s, best.get(n))]
                if s < best.get(n, float("inf")):
                    cells[-3] += " *"
                    best[n] = s
                use.append(r["utilisation"].get(n, {}).get("bandwidth_use"))
            cells.append(" / ".join(f"{u:.0%}" for u in use if u is not None))
            q = r["quality"]
            cells.append(("ok" if q["ok"] is not False else "FAILED") + f" {q['tasks']}")
            lines.append("| " + " | ".join(cells) + " |")
            previous = r
        lines.append("")
        last = mine[-1]
        for n, losses in last["top_losses"].items():
            lines.append(
                f"Top losses of the last record, {n}: "
                + "; ".join(f"{i['cause']} {i['seconds']:.2f} s" for i in losses[:3])
            )
    return "\n".join(lines).lstrip("\n") + "\n"
