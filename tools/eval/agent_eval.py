"""What a model can do as an agent: whole tasks with tools, judged by what it leaves behind.

`tasks.py` asks for a few lines at a time, to see whether the engine computes a model well enough.
This one asks how far a model gets on its own: write code to a specification, fix faults, extend a
small project, find things out, carry things out, follow written instructions; each from easy (1)
to hard (3). The tools are those of the pi agent (agent_box.py); hidden checks run on the files that
are left, never on what the model says about them. A context that gets too long is shortened as in
pi (agent_context.py).

Outputs in .scratch/agent/<YYYYMMDD-HHMMSS>[-<topic>]/: agent.json, summary.md, every conversation.

Usage: scripts/dev agent --models ling-3.0-tiny,mellum2.1-12b-instruct [--runs 3]
                         [--tasks fix,do-csv] [--thinking on|off] [--greedy] [--topic NAME]
                         [--language en]
       scripts/dev agent --go-on .scratch/agent/<folder> --runs 3

A model that does badly may be weak, or computed wrongly. llama.cpp with the file that the model was
converted from tells which it is: the same tasks, sampling, context and seeds, beside each other.

       scripts/dev agent --models qwen3.5-4b --runs 3 --llama <llama-server> --gguf <file>

What an option of `sydrix serve` does to whole tasks: the same without and with it, in turns.

       scripts/dev agent --models qwen3.5-4b --runs 4 --serve-args=--drafts
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import shutil
import sys
import tempfile
import time
import tomllib
import urllib.error
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from agent_box import LANGUAGES, TASKS, TOOLS, Box, ToolError, load_task, load_tasks
from agent_context import Context, limits
from run_eval import REPO_ROOT, SYDRIX_BIN, build_sydrix, resolve, server
from tasks import ask

Json = dict[str, Any]

SCHEMA = "sydrix.agent/1"
OUT_DIR = REPO_ROOT / ".scratch" / "agent"
MAX_REPLIES, MAX_SECONDS = 30, 300
LLAMA_SECONDS = 2 * MAX_SECONDS  # it is slower, which is not what is asked here
SAME_CALLS = 3  # one after the other, with the same result: it will not get any further
# In the words of pi 1.9, without the paths of its own documentation.
SYSTEM = """You are a coding assistant running inside pi, a coding agent harness. Help users \
inspect files, run commands, and modify code.

<tools>
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement
- write: Create or overwrite files
</tools>

<rules>
- Use bash for file operations like ls, rg, find
- Use read to examine files instead of cat or sed.
- Use edit for precise changes (edits[].oldText must match exactly)
- Use write only for new files or complete rewrites.
- Be concise in your responses
- Show file paths clearly when working with files
</rules>

<cwd>
{cwd}
</cwd>"""


def attempt(
    url: str, task: Json, root: Path, options: Json, limits: Json, seconds: float = MAX_SECONDS
) -> tuple[Json, list[Json]]:
    """One attempt at one task: the record and the conversation."""
    box = Box(root, task)
    context = Context(SYSTEM.format(cwd=box.work), task["prompt"])
    r: Json = {"id": task["id"], "end": "replies", "replies": 0, "calls": 0, "failed_calls": 0,
               "tokens": 0, "context": 0, "shortened": 0, "model_seconds": 0.0,
               "tool_seconds": 0.0}  # fmt: skip
    options = options | {"max_tokens": limits["reply"]}

    def send(body: Json) -> Json:
        reply = ask(url, body | options)
        r["tokens"] += reply["usage"]["completion_tokens"]
        r["model_seconds"] += reply["seconds"]
        return reply

    def shorten() -> bool:
        try:
            done = context.shorten(send, limits["keep"]) is not None
        except urllib.error.HTTPError as e:
            r["why"] = e.read().decode(errors="replace")[:300]
            return False
        r["shortened"] += done
        return done

    answer, last, retried = "", Counter(), False
    started = time.monotonic()
    while r["replies"] < MAX_REPLIES and r["end"] == "replies":
        if time.monotonic() - started > seconds:
            r["end"] = "time"
            break
        if context.size() > limits["shorten_at"]:
            shorten()
        try:
            reply = send({"messages": context.messages, "tools": TOOLS})
        except urllib.error.HTTPError as e:
            what = e.read().decode(errors="replace")
            if e.code == 400 and not retried and shorten():
                retried = True
                continue
            r |= {"end": "context" if e.code == 400 else f"refused {e.code}", "why": what[:300]}
            break
        message, usage = reply["message"], reply["usage"]
        context.add(message, usage)
        r["replies"] += 1
        r["context"] = max(r["context"], usage["prompt_tokens"] + usage["completion_tokens"])
        calls = message.get("tool_calls") or []
        if not calls and reply["finish"] == "length":
            full = usage["completion_tokens"] < limits["reply"]  # the context, not the reply
            if full and not retried:
                retried = True
                context.drop_last()
                if shorten():
                    continue
            r["end"] = "context" if full else "cut off"
        elif not calls:
            answer = message.get("content") or ""
            r["end"] = "answered"
        for call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            before = time.monotonic()
            try:
                result = box.call(name, arguments)
            except ToolError as e:
                result = f"Error: {e}"
                r["failed_calls"] += 1
            r["tool_seconds"] += time.monotonic() - before
            r["calls"] += 1
            context.add({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                         "content": result})  # fmt: skip
            key = (name, arguments, result)
            last = Counter({key: last[key] + 1})
            if last[key] >= SAME_CALLS:
                r["end"] = "loop"
    r["points"] = box.judge(answer)
    r["ok"] = all(p["ok"] for p in r["points"])
    return r, context.log


def transcript(task: Json, r: Json, messages: list[Json]) -> str:
    """The conversation for reading, the verdict first."""
    out = [f"# {task['id']}: {'passed' if r['ok'] else 'FAILED'} ({r['end']})", ""]
    out += [f"- {'ok' if p['ok'] else '**no**'}: {p['name']} {p.get('why', '')}"
            for p in r["points"]]  # fmt: skip
    for m in messages[1:]:
        out += ["", f"## {m['role']}", ""]
        if m.get("reasoning_content"):
            out += ["> " + m["reasoning_content"].strip().replace("\n", "\n> "), ""]
        if m["role"] == "tool":
            out += ["~~~~", m["content"], "~~~~"]
            continue
        if m.get("content"):
            out.append(m["content"])
        for call in m.get("tool_calls") or []:
            out += [f"`{call['function']['name']}`", "~~~~", call["function"]["arguments"], "~~~~"]
    return "\n".join(out) + "\n"


def share(runs: list[Json]) -> str:
    return f"{sum(r['ok'] for r in runs)}/{len(runs)}" if runs else "–"


def summarize(doc: Json) -> str:
    """The tables: by ability, by difficulty, by task, and how the attempts went."""
    models, tasks = doc["models"], {t["id"]: t for t in doc["tasks"]}
    names = [m["name"] for m in models]
    head = lambda first: [f"| {first} | " + " | ".join(names) + " |",  # noqa: E731
                          "| :--- |" + " ---: |" * len(names)]  # fmt: skip

    def rows(key: str, values: list[Any]) -> list[str]:
        cells = lambda v: [share([r for r in m["runs"] if tasks[r["id"]][key] == v])  # noqa: E731
                           for m in models]  # fmt: skip
        return [f"| {v} | " + " | ".join(cells(v)) + " |" for v in values]

    out = [f"# Agent tasks {doc['created']}", "", f"{doc['settings']}", "", *head("Ability")]
    out += rows("group", list(dict.fromkeys(t["group"] for t in tasks.values())))
    out += ["| **all** | " + " | ".join(f"**{share(m['runs'])}**" for m in models) + " |", ""]
    out += [*head("Level"), *rows("level", sorted({t["level"] for t in tasks.values()})), ""]
    out += head("Task (passed; points of the best attempt)")
    for name, t in tasks.items():
        cells = []
        for m in models:
            runs = [r for r in m["runs"] if r["id"] == name]
            best = max((sum(p["ok"] for p in r["points"]) for r in runs), default=0)
            cells.append(f"{share(runs)}; {best}/{len(runs[0]['points'])}" if runs else "–")
        out.append(f"| {name} ({t['level']}) | " + " | ".join(cells) + " |")
    out += ["", *head("How it went")]

    def line(what: str, figure: Any) -> str:
        return f"| {what} | " + " | ".join(str(figure(m["runs"])) for m in models) + " |"

    mid = lambda key: lambda runs: f"{median(r[key] for r in runs):.4g}"  # noqa: E731
    out += [
        line("said it was done, and was not",
             lambda runs: sum(r["end"] == "answered" and not r["ok"] for r in runs)),
        line("ended otherwise", lambda runs: ", ".join(
            f"{k} {n}" for k, n in Counter(r["end"] for r in runs if r["end"] != "answered")
            .items()) or 0),
        line("tool calls / failed", lambda runs: f"{sum(r['calls'] for r in runs)} / "
             f"{sum(r['failed_calls'] for r in runs)}"),
        line("replies, median", mid("replies")), line("tokens written, median", mid("tokens")),
        line("longest context, median", mid("context")),
        line("contexts shortened", lambda runs: sum(r.get("shortened", 0) for r in runs)),
        line("seconds of the model, median", mid("model_seconds")),
        line("seconds of the model, all",
             lambda runs: round(sum(r["model_seconds"] for r in runs))),
    ]  # fmt: skip
    return "\n".join(out) + "\n"


def how_to_serve(record: Json, context: int, thinks: bool) -> tuple[list[str], Json, float]:
    """The program for this column of the report, what it has to be told with every request, and
    the seconds for a task."""
    if "gguf" not in record:
        name = record.get("of", record["name"])
        serve = [str(SYDRIX_BIN), "serve", name, "--quant", record["quant"], "--ctx", str(context)]
        return [*serve, *shlex.split(record.get("serve_args", ""))], {}, MAX_SECONDS
    card = REPO_ROOT / "configs" / "models" / f"{record['of']}.toml"
    sampling = tomllib.loads(card.read_text(encoding="utf-8"))["sampling"]
    no_think = sampling.pop("no_think", {})
    sampling |= {} if thinks else no_think
    serve = [record["program"], "-m", record["gguf"], "-c", str(context), "-np", "1", "-ngl", "99"]
    # What it keeps besides the running conversation could fill the memory of a small machine.
    return [*serve, "--jinja", "-cram", "0", "-ctxcp", "4"], sampling, LLAMA_SECONDS


def main() -> int:
    plain = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=plain)
    parser.add_argument("--models", default="", help="installed ones, separated by commas")
    parser.add_argument("--runs", type=int, default=1, help="attempts at every task")
    parser.add_argument("--tasks", default="", help="names or groups, separated by commas")
    parser.add_argument("--thinking", choices=("on", "off"), default="off")
    parser.add_argument("--greedy", action="store_true", help="instead of the card's sampling")
    parser.add_argument("--language", choices=LANGUAGES, default=LANGUAGES[0], help="of the tasks")
    parser.add_argument("--topic", default="")
    parser.add_argument("--go-on", type=Path, metavar="DIR", help="do what is missing up to --runs")
    parser.add_argument(
        "--llama", type=Path, metavar="PROGRAM", help="llama-server to compare with"
    )
    parser.add_argument("--gguf", type=Path, help="for --llama: what the one model was made from")
    parser.add_argument(
        "--serve-args", default="", help="do it again with these for the server: --serve-args=..."
    )
    args = parser.parse_args()
    if bool(args.llama) != bool(args.gguf) or (args.llama and "," in args.models):
        raise SystemExit("--llama, --gguf and a single model go together")

    if args.go_on:
        out = args.go_on
        doc = json.loads((out / "agent.json").read_text(encoding="utf-8"))
        language = doc.get("language", LANGUAGES[0])
        tasks = [load_task(TASKS / t["id"], language) for t in doc["tasks"]]
    else:
        chosen = {x for x in args.tasks.split(",") if x}
        tasks = load_tasks(args.language)
        tasks = [t for t in tasks if not chosen or chosen & {t["id"], t["group"]}]
        if not tasks or not args.models:
            raise SystemExit("--models, and some of " + ", ".join(t["id"] for t in load_tasks()))
        now = dt.datetime.now().astimezone()
        name = now.strftime("%Y%m%d-%H%M%S") + (f"-{args.topic}" if args.topic else "")
        out = OUT_DIR / name
        out.mkdir(parents=True)
        options: Json = {"chat_template_kwargs": {"enable_thinking": args.thinking == "on"}}
        if args.greedy:
            options["temperature"] = 0
        sampling = "greedy" if args.greedy else "sampling of the model card"
        doc = {
            "schema": SCHEMA,
            "created": now.isoformat(timespec="seconds"),
            "settings": f"thinking {args.thinking}, {sampling}, language {args.language}",
            "language": args.language,
            "options": options,
            "tasks": [{k: t[k] for k in ("id", "group", "level", "trap")} for t in tasks],
            "models": [
                {"name": m, "quant": q, "runs": []}
                for m, q, _ in (resolve(name) for name in args.models.split(","))
            ],
        }
        if args.serve_args:
            doc["models"] += [
                {"name": f"{of['name']} {args.serve_args}", "quant": of["quant"],
                 "of": of["name"], "serve_args": args.serve_args, "runs": []}
                for of in doc["models"]
            ]  # fmt: skip
        if args.llama:
            of = doc["models"][0]
            doc["models"].append({"name": f"{of['name']} (llama.cpp)", "quant": of["quant"],
                                  "of": of["name"], "program": str(args.llama.resolve()),
                                  "gguf": str(args.gguf.resolve()), "runs": []})  # fmt: skip
    thinks = doc["options"]["chat_template_kwargs"]["enable_thinking"]
    build_sydrix()  # else the format parsers of the last build would be tested
    boxes = Path(tempfile.mkdtemp(prefix="box", dir="/private/tmp"))
    try:
        # Every model once, then again: there is something to compare early on.
        for n in range(args.runs):
            for record in doc["models"]:
                model = record["name"]
                done = {r["id"] for r in record["runs"] if r["run"] == n}
                if len(done) == len(tasks):
                    continue
                log = out / f"{model}-serve-{n}.log"
                sizes = limits(record.get("of", model))
                serve, sampling, seconds = how_to_serve(record, sizes["context"], thinks)
                time.sleep(4)  # until the memory of the last one is free again
                with server(serve, log) as (url, _):
                    for i, task in enumerate(tasks):
                        if task["id"] in done:
                            continue
                        # Short, for the model copies it often; and without the name of the task.
                        room = boxes / str(i)
                        more = sampling | doc["options"] | {"seed": 1000 * n + i}
                        r, messages = attempt(url, task, room, more, sizes, seconds)
                        record["runs"].append(r | {"run": n})
                        text = transcript(task, r, messages)
                        (out / f"{model}-{task['id']}-{n}.md").write_text(text, encoding="utf-8")
                        shutil.rmtree(room, ignore_errors=True)
                        good = sum(p["ok"] for p in r["points"])
                        print(f"{n} {model} {task['id']} {'ok' if r['ok'] else 'FAILED'} "
                              f"{good}/{len(r['points'])} {r['end']}, {r['replies']} replies, "
                              f"{r['model_seconds']:.1f} s", flush=True)  # fmt: skip
                        (out / "agent.json").write_text(json.dumps(doc, ensure_ascii=False))
                record["gpu_alone"] = "GPU alone" in log.read_text()
    finally:
        shutil.rmtree(boxes, ignore_errors=True)
    text = summarize(doc)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
