"""The task set of the evaluation (ADR-011 ④): asks a running `sydrix serve`, judges by rules."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

Json = dict[str, Any]

TASKS = Path(__file__).with_name("tasks.json")
MAX_TOKENS = {"tool": 128, "code": 384, "text": 48, "find": 48}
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


def request(task: Json, tools: list[Json]) -> Json:
    prompt = haystack(task) if task["kind"] == "find" else task["prompt"]
    body: Json = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS[task["kind"]],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if task["kind"] == "tool" or task.get("tools"):
        body["tools"] = tools
    return body


def ask(url: str, body: Json) -> Json:
    """The assistant message and the usage of one chat completion."""
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as res:
        doc = json.load(res)
    return {"message": doc["choices"][0]["message"], "usage": doc["usage"]}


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


def judge(task: Json, message: Json) -> bool:
    content = message.get("content") or ""
    if task["kind"] == "tool":
        calls = message.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] != task["name"]:
            return False
        try:
            args = json.loads(calls[0]["function"]["arguments"])
        except ValueError:
            return False
        return all(k in args and _same(args[k], v) for k, v in task["args"].items())
    if task["kind"] == "code":
        block = re.search(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
        return run_code(block.group(1) if block else content, task["test"])
    return any(want.lower() in content.lower() for want in task["any"])


def run_tasks(url: str, quick: bool) -> Json:
    doc = json.loads(TASKS.read_text())
    results = []
    for task in doc["tasks"]:
        if quick and not task.get("quick"):
            continue
        reply = ask(url, request(task, doc["tools"]))
        message = reply["message"]
        answer = message.get("content") or ""
        if message.get("tool_calls"):
            answer += json.dumps([c["function"] for c in message["tool_calls"]], ensure_ascii=False)
        results.append({"id": task["id"], "ok": judge(task, message), "answer": answer,
                        "prompt_tokens": reply["usage"]["prompt_tokens"]})  # fmt: skip
    return {"version": doc["version"], "passed": sum(r["ok"] for r in results),
            "total": len(results), "results": results}  # fmt: skip
