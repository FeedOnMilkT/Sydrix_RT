"""The task set of the evaluation (ADR-011 ④, ADR-013): asks a running `sydrix serve`, judges by
rules, and keeps every answer for reading. What the answers say is what decides whether a way to
compute the model is accurate enough.

`scripts/dev eval` asks an installed model. For another server, say llama.cpp's with the same GGUF
file, start it (one model at a time) and ask it by hand; --against shows where the two differ:

  scripts/dev tasks http://127.0.0.1:8080 --out .scratch/tasks/llama.json
  scripts/dev tasks http://127.0.0.1:8000 --out .scratch/tasks/ours.json \\
                    --against .scratch/tasks/llama.json"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import texts

Json = dict[str, Any]

TASKS = Path(__file__).with_name("tasks.json")
MAX_TOKENS = {"tool": 128, "code": 384, "text": 48, "find": 48, "agent": 256, "dialog": 384,
              "open": 320}  # fmt: skip
# An agent has answered after so many replies, or never will.
AGENT_STEPS = 5
FILE_LINES = 200  # that read_file returns at most
# Text that compresses this well repeats itself; real answers stay above 0.3.
LOOP_RATIO = 0.2
NAMES = ("shared", "the GPU alone")  # whose answers `scripts/dev eval` compares
# Code written by the model runs without network and without write access, for a few seconds.
SANDBOX = "(version 1)(allow default)(deny network*)(deny file-write*)"
CODE_TIMEOUT_S = 5

_FILLER = (
    "On day {i} the {a} team counted {n} boxes in the {b} hall and wrote the result in the log.",
    "The {a} door was painted again in week {i}, and {n} visitors came to see the {b} garden.",
    "Report {i}: the {b} pump ran for {n} hours, then the {a} crew cleaned the filters.",
)
_WORDS = ("north", "old", "quiet", "stone", "summer", "upper", "western", "wooden")


def haystack(task: Json) -> str:
    """The same made-up log every time, with the needle at its place."""
    lines = [
        _FILLER[i % 3].format(i=i, n=(i * 37) % 91 + 3, a=_WORDS[i % 8], b=_WORDS[(i * 5 + 3) % 8])
        for i in range(task["lines"])
    ]
    lines.insert(int(task["at"] * task["lines"]), task["needle"])
    return "\n".join(lines) + "\n\n" + task["prompt"]


def attach(turn: Json) -> str:
    """The prompt of a turn, behind the file that it is about."""
    if "file" not in turn:
        return turn["prompt"]
    text = texts.excerpt(turn["file"], *turn.get("lines", (1, None)))
    return f"{turn['file']}:\n\n```\n{text}\n```\n\n{turn['prompt']}"


def request(kind: str, messages: list[Json], tools: list[Json]) -> Json:
    body: Json = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_TOKENS[kind],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        body["tools"] = tools
    return body


def ask(url: str, body: Json) -> Json:
    """The assistant message, the usage and the seconds of one chat completion."""
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as res:
        doc = json.load(res)
    return {"message": doc["choices"][0]["message"], "usage": doc["usage"],
            "finish": doc["choices"][0].get("finish_reason"),
            "seconds": time.monotonic() - started}  # fmt: skip


def read_file(arguments: str) -> str:
    """What the tool answers an agent: a file of this repository at the fixed commit."""
    try:
        args = json.loads(arguments)
        limit = min(int(args.get("limit") or FILE_LINES), FILE_LINES)
        return texts.excerpt(str(args["path"]).lstrip("./"), 1, limit)
    except (ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError):
        return "error: no such file"


def run_code(code: str, test: str) -> bool:
    with tempfile.TemporaryDirectory() as empty:
        try:
            proc = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", SANDBOX, sys.executable, "-I", "-c",
                 f"{code}\n{test}\n"],
                cwd=empty, env={}, capture_output=True, timeout=CODE_TIMEOUT_S, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0


def _same(got: Any, want: Any) -> bool:
    return str(got).strip().lower() == str(want).strip().lower()


def mentions(content: str, wanted: list[list[str]]) -> bool:
    """Whether one wording of every fact is there."""
    text = content.lower()
    return all(any(w.lower() in text for w in wordings) for wordings in wanted)


def degenerate(text: str) -> bool:
    """Empty, broken characters, or the same over and over: no reader needs to look."""
    raw = text.strip().encode()
    loops = len(raw) > 200 and len(zlib.compress(raw, 9)) < LOOP_RATIO * len(raw)
    return len(raw) < 20 or "\ufffd" in text or loops


def judge(task: Json, message: Json) -> bool:
    """One reply. `task`: the task, or one turn of a dialog."""
    content = message.get("content") or ""
    kind = task.get("kind")
    if kind == "tool":
        calls = message.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] != task["name"]:
            return False
        try:
            args = json.loads(calls[0]["function"]["arguments"])
        except ValueError:
            return False
        return all(k in args and _same(args[k], v) for k, v in task["args"].items())
    if kind == "open":
        return not degenerate(content)
    if "test" in task:
        block = re.search(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
        return run_code(block.group(1) if block else content, task["test"])
    return mentions(content, task["all"] if "all" in task else [task["any"]])


def said(message: Json) -> str:
    text = message.get("content") or ""
    if message.get("tool_calls"):
        text += json.dumps([c["function"] for c in message["tool_calls"]], ensure_ascii=False)
    return text


def play(url: str, task: Json, tools: list[Json]) -> Json:
    """One task from the first prompt to the last answer."""
    kind = task["kind"]
    turns = task["turns"] if kind == "dialog" else [task]
    offered = tools if kind == "tool" or task.get("tools") else []
    if kind == "agent":
        offered = [t for t in tools if t["function"]["name"] == "read_file"]
    messages: list[Json] = []
    out: Json = {"id": task["id"], "ok": True, "prompt_tokens": 0, "completion_tokens": 0,
                 "prefills": [], "seconds": 0.0, "answers": []}  # fmt: skip
    for turn in turns:
        prompt = haystack(task) if kind == "find" else attach(turn)
        messages.append({"role": "user", "content": prompt})
        for _ in range(AGENT_STEPS if kind == "agent" else 1):
            try:
                reply = ask(url, request(kind, messages, offered))
            except urllib.error.HTTPError as e:  # e.g. the conversation outgrew the context
                out["answers"].append(f"[refused] {e.code}: {e.read().decode(errors='replace')}")
                return out | {"ok": False}
            message = reply["message"]
            messages.append(message)
            out["answers"].append(said(message))
            out["seconds"] += reply["seconds"]
            usage = reply["usage"]
            out["prompt_tokens"] = usage["prompt_tokens"]  # of the longest one
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            out["prefills"].append(usage["prompt_tokens"] - cached)
            out["completion_tokens"] += usage["completion_tokens"]
            calls = message.get("tool_calls") or []
            if kind != "agent" or not calls:
                break
            messages += [
                {"role": "tool", "tool_call_id": c.get("id", ""), "name": c["function"]["name"],
                 "content": read_file(c["function"]["arguments"])}
                for c in calls
            ]  # fmt: skip
        out["ok"] = out["ok"] and judge(turn, message)
    return out


def run_tasks(url: str, quick: bool) -> Json:
    doc = json.loads(TASKS.read_text())
    chosen = [t for t in doc["tasks"] if t.get("quick") or not quick]
    results = [play(url, task, doc["tools"]) for task in chosen]
    return {"version": doc["version"], "passed": sum(r["ok"] for r in results),
            "total": len(results), "seconds": sum(r["seconds"] for r in results),
            "results": results}  # fmt: skip


def lost_and_won(before: Json, now: Json) -> tuple[list[str], list[str], int]:
    """Tasks that only `before` solves, tasks that only `now` solves, and how many answers are
    worded differently."""
    was = {r["id"]: r for r in before["results"]}
    both = [(was[r["id"]], r) for r in now["results"] if r["id"] in was]
    return (
        [r["id"] for p, r in both if p["ok"] and not r["ok"]],
        [r["id"] for p, r in both if r["ok"] and not p["ok"]],
        sum(p["answers"] != r["answers"] for p, r in both),
    )


def side_by_side(shared: Json, alone: Json | None, names: tuple[str, str] = NAMES) -> str:
    """The answers for reading, in Markdown: those that differ first, equal ones once. `names`: who
    gave `shared` and `alone`."""
    tasks = {t["id"]: t for t in json.loads(TASKS.read_text())["tasks"]}
    other = {r["id"]: r for r in alone["results"]} if alone else {}
    differs = [r for r in shared["results"] if r["id"] in other
               and r["answers"] != other[r["id"]]["answers"]]  # fmt: skip
    same = [r for r in shared["results"] if r not in differs]
    lines = [f"# Answers ({len(differs)} of {len(shared['results'])} worded differently than by "
             f"{names[1]})" if alone else "# Answers"]  # fmt: skip

    def show(who: str, r: Json) -> list[str]:
        head = f"**{who}** ({'ok' if r['ok'] else 'FAILED'}, {r['prompt_tokens']} prompt tokens)"
        quoted = ["\n".join(f"> {line}" for line in a.splitlines()) for a in r["answers"]]
        return ["", head, "", "\n>\n> ---\n".join(quoted)]

    for r in [*differs, *same]:
        t = tasks[r["id"]]
        lines += ["", f"## {r['id']}", ""]
        for turn in t.get("turns", [t]):
            about = f" [{turn['file']}]" if "file" in turn else ""
            lines.append(f"- {turn['prompt']}{about}")
        lines += show(names[0] if alone else "answer", r)
        if r in differs:
            lines += show(names[1], other[r["id"]])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("url", help="of an OpenAI-compatible server, without /v1")
    ap.add_argument("--quick", action="store_true", help="only some of them")
    ap.add_argument("--out", type=Path, help="keep the answers here (.json, and .md for reading)")
    ap.add_argument("--against", type=Path, help="answers that --out kept before")
    args = ap.parse_args()
    found = run_tasks(args.url.rstrip("/"), args.quick)
    before = json.loads(args.against.read_text()) if args.against else None
    failed = [r["id"] for r in found["results"] if not r["ok"]]
    print(f"{found['passed']}/{found['total']} in {found['seconds']:.0f} s"
          + (f"; failed: {', '.join(failed)}" if failed else ""))  # fmt: skip
    if before:
        lost, won, reworded = lost_and_won(before, found)
        print(f"against {args.against}: {before['passed']}/{before['total']}; lost {lost or '-'}, "
              f"won {won or '-'}, {reworded} answers worded differently")  # fmt: skip
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1))
        names = (args.out.stem, args.against.stem if args.against else "")
        args.out.with_suffix(".md").write_text(side_by_side(found, before, names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
