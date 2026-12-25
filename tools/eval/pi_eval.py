"""Whether a model works in the real pi: whole tasks, and a conversation that has to be compacted.

`agent_eval.py` has the tools of pi and measures how capable a model is. This one runs pi itself
with the configuration of configs/pi/ against one `sydrix serve` that loads whatever model pi asks
for, as at home, and looks for what only shows there: tool calls that pi cannot read, markup of the
chat format in an answer, a context that overflows, the wrong model answering, memory that is not
given back. pi runs in the box of the agent tasks and cannot reach the configuration of the user.

Outputs in .scratch/pi/<YYYYMMDD-HHMMSS>/: pi.json, and the events of every run.

Usage: scripts/dev pi --models qwen3.5-4b,ling-3.0-tiny [--runs 3] [--tasks fix,do-csv]
                      [--thinking high] [--language en] [--no-long]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import time
from collections import Counter, deque
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import urlsplit

from agent_box import ENV, LANGUAGES, Box, Door, load_tasks
from run_eval import REPO_ROOT, SYDRIX_BIN, build_sydrix, server

Json = dict[str, Any]

OUT_DIR = REPO_ROOT / ".scratch" / "pi"
CONFIG = REPO_ROOT / "configs" / "pi"
MAX_SECONDS = 300
MAX_LEVEL = 2  # what a small model can be expected to do; level 3 with --tasks
# What a reply never holds unless its tool calls or its reasoning were not recognized.
MARKUP = ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "<arg_key>",
          "<think>", "</think>", "<|im_")  # fmt: skip
# The words of pi 1.9 for a call that it cannot run.
INVALID, UNKNOWN = "Validation failed for tool", "not found"
RUT, RUT_KINDS = 12, 2  # so many calls in a row, of so few kinds, lead nowhere any more
FILES, FILE_LINES = 6, 700  # of the long conversation: more than a context of 64K in all


def text_of(message: Json, kind: str = "text") -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content if kind == "text" else ""
    return "\n".join(b.get(kind, "") for b in content or [] if b.get("type") == kind)


def unreadable(event: Json) -> str | None:
    """Why pi could not run the call whose end this is; None if it ran, whatever came of it."""
    said = text_of(event.get("result") or {})
    unknown = said == f"Tool {event.get('toolName')} {UNKNOWN}"
    if not event.get("isError") or not (unknown or said.startswith(INVALID)):
        return None
    return " ".join(said.split())[:200]


def read_events(out: str) -> list[Json]:
    """The records of pi's JSON mode without the pieces of messages; other lines are left out."""
    found = []
    for line in out.split("\n"):
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue  # the last one, if pi was stopped
            if event.get("type") not in ("message_update", "tool_execution_update"):
                found.append(event)
    return found


class Rut:
    """Whether the model only repeats itself: the last calls and what came of them are of one or two
    kinds. A test that is run again after an edit is none of that, for its result changes."""

    def __init__(self) -> None:
        self.rest = ""
        self.call = ""
        self.last: deque[str] = deque(maxlen=RUT)
        self.found = False

    def __call__(self, more: str) -> bool:
        *lines, self.rest = (self.rest + more).split("\n")
        for event in read_events("\n".join(lines)):
            if event["type"] != "message_end":
                continue
            message = event["message"]
            if message.get("role") == "assistant":
                calls = [b for b in message.get("content") or [] if b.get("type") == "toolCall"]
                self.call = json.dumps([[b.get("name"), b.get("arguments")] for b in calls])
            elif message.get("role") == "toolResult":
                self.last.append(self.call + text_of(message))
                self.found |= len(self.last) == RUT and len(set(self.last)) <= RUT_KINDS
        return self.found


def figures(events: list[Json], model: str) -> Json:
    """What happened, from the events of one run."""
    ended = [e["message"] for e in events if e["type"] == "message_end"]
    replies = [m for m in ended if m.get("role") == "assistant"]
    calls = [e for e in events if e["type"] == "tool_execution_end"]
    faults = [f"call: {why}" for e in calls if (why := unreadable(e))]
    # A call that the limit of a reply cut off is shown as it is; the model did not end it.
    cut_off = [m for m in replies if m.get("stopReason") == "length"]
    for m in replies:
        if m not in cut_off:
            faults += [f"markup in an answer: {t}" for t in MARKUP if t in text_of(m)]
        if m.get("stopReason") == "error":
            faults.append(f"error: {str(m.get('errorMessage'))[:200]}")
        if (who := m.get("responseModel") or m.get("model")) and who.split(":")[0] != model:
            faults.append(f"answered by {who}")
    usage = [m.get("usage") or {} for m in replies]
    return {
        "replies": len(replies), "calls": len(calls),
        "failed_calls": sum(bool(e.get("isError")) for e in calls), "faults": faults,
        "cut_off": len(cut_off),
        "compactions": sum(e["type"] == "compaction_end" and bool(e.get("result"))
                           for e in events),
        "context": max((u.get("totalTokens", 0) for u in usage), default=0),
        "answer": text_of(replies[-1]) if replies else "",
        "settled": any(e["type"] == "agent_settled" for e in events),
    }  # fmt: skip


class Pi:
    """The installed pi with the configuration of the repository, for a server at `url`."""

    def __init__(self, url: str) -> None:
        found = shutil.which("pi")
        node = shutil.which("node")
        if found is None or node is None:
            raise SystemExit("pi or node is not installed; see https://pi.dev")
        self.program = Path(found).resolve()
        self.path = str(Path(node).parent)
        self.url = url
        # The launcher of pi's own installer lies next to what it starts; npm's is the program.
        home = self.program.parents[1]
        managed = home / "install"
        reads = (home / "bin", managed) if managed.is_dir() else (home,)
        self.door = Door(tuple(p.resolve() for p in reads), urlsplit(url).port or 80)

    def configure(self, box: Box) -> Path:
        folder = box.root / "home" / "pi"
        shutil.copytree(CONFIG, folder)
        models = json.loads((folder / "models.json").read_text(encoding="utf-8"))
        models["providers"]["sydrix"]["baseUrl"] = f"{self.url}/v1"
        (folder / "models.json").write_text(json.dumps(models), encoding="utf-8")
        return folder

    def run(self, box: Box, model: str, prompts: list[str], thinking: str) -> tuple[Json, str]:
        """pi -p with these messages, one after the other in the same conversation."""
        argv = [str(self.program), "--agent-dir", str(self.configure(box)), "--offline",
                "--no-mcp", "--no-session", "--approve", "--mode", "json", "--provider", "sydrix",
                "--model", model, "--thinking", thinking, "--", *prompts]  # fmt: skip
        started = time.monotonic()
        path = {"PATH": f"{ENV['PATH']}:{self.path}"}
        rut = Rut()
        code, out = box.run(argv, MAX_SECONDS * len(prompts), path, door=self.door, enough=rut)
        r = {"seconds": time.monotonic() - started, "exit": code, "stuck": rut.found}
        return r | figures(read_events(out), model), out


def long_talk(box: Box) -> tuple[list[str], list[str]]:
    """Files that do not fit into a context together: the messages, and what the answers hold."""
    prompts, words = [], []
    for i in range(FILES):
        word = f"{('amber', 'cobalt', 'falcon', 'harbor', 'maple', 'quartz')[i]}-{37 * (i + 3)}"
        lines = [f"{n:04d} station {(n * 7919 + i) % 977} reported {(n * 104729) % 9973} units"
                 for n in range(FILE_LINES)]  # fmt: skip
        lines[FILE_LINES // 9] = f"the code word of part {i + 1} is {word}"
        (box.work / f"part{i + 1}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        prompts.append(f"Use the read tool on part{i + 1}.log. Which code word does it name? "
                       "Answer with the code word only.")  # fmt: skip
        words.append(word)
    return prompts, words


def answers(out: str) -> list[str]:
    """The last text of every message's turn, in order."""
    found: list[str] = []
    for e in read_events(out):
        if e["type"] == "message_end" and e["message"].get("role") == "user":
            found.append("")
        elif e["type"] == "message_end" and e["message"].get("role") == "assistant" and found:
            found[-1] = text_of(e["message"]) or found[-1]
    return found


def summarize(doc: Json) -> str:
    names = list(dict.fromkeys(r["model"] for r in doc["runs"]))
    how = f"thinking {doc['thinking']}, language {doc['language']}"
    out = [f"# Real pi, {doc['created']}, {how}", "",
           "| | " + " | ".join(names) + " |", "| :--- |" + " ---: |" * len(names)]  # fmt: skip

    def line(what: str, figure: Any, long: bool = False) -> str:
        cells = []
        for name in names:
            runs = [r for r in doc["runs"] if r["model"] == name and (r["task"] == "long") == long]
            cells.append(str(figure(runs)) if runs else "–")
        return f"| {what} | " + " | ".join(cells) + " |"

    out += [
        line("tasks done", lambda rs: f"{sum(r['ok'] for r in rs)}/{len(rs)}"),
        line("tool calls", lambda rs: sum(r["calls"] for r in rs)),
        line("faults of the format", lambda rs: sum(len(r["faults"]) for r in rs)),
        line("replies cut off at their limit", lambda rs: sum(r["cut_off"] for r in rs)),
        line("seconds per task, median", lambda rs: f"{median(r['seconds'] for r in rs):.1f}"),
        line("stopped, only repeated itself", lambda rs: sum(r["stuck"] for r in rs)),
        line("out of time", lambda rs: sum(r["exit"] == -1 and not r["stuck"] for r in rs)),
        line("long conversation: answers right",
             lambda rs: " ".join(f"{r['right']}/{FILES}" for r in rs), long=True),
        line("long conversation: compactions",
             lambda rs: " ".join(str(r["compactions"]) for r in rs), long=True),
        line("long conversation: faults", lambda rs: sum(len(r["faults"]) for r in rs), long=True),
    ]  # fmt: skip
    for kind, n in Counter(f"{r['model']}: {f}" for r in doc["runs"] for f in r["faults"]).items():
        out += ["", f"- {n} × {kind}"]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", required=True, help="installed ones, separated by commas")
    parser.add_argument("--runs", type=int, default=1, help="attempts at every task")
    parser.add_argument("--tasks", default="", help="names or groups, separated by commas")
    parser.add_argument("--thinking", default="off", help="a thinking level of pi")
    parser.add_argument("--no-long", action="store_true", help="without the long conversation")
    parser.add_argument("--language", choices=LANGUAGES, default=LANGUAGES[0], help="of the tasks")
    args = parser.parse_args()

    chosen = {x for x in args.tasks.split(",") if x}
    wanted = lambda t: chosen & {t["id"], t["group"]} if chosen else t["level"] <= MAX_LEVEL  # noqa: E731
    tasks = [t for t in load_tasks(args.language) if wanted(t)]
    now = dt.datetime.now().astimezone()
    out = OUT_DIR / now.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    build_sydrix()  # else the format parsers of the last build would be tested
    doc: Json = {"schema": "sydrix.pi/1", "created": now.isoformat(timespec="seconds"),
                 "thinking": args.thinking, "language": args.language, "runs": []}  # fmt: skip
    boxes = Path(tempfile.mkdtemp(prefix="pi", dir="/private/tmp"))

    def note(r: Json, log: str) -> None:
        name = f"{r['model']}-{r['task']}-{r['run']}"
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in read_events(log)) + "\n",
            encoding="utf-8",
        )
        if not r["replies"]:
            (out / f"{name}.txt").write_text(log, encoding="utf-8")
        doc["runs"].append(r)
        (out / "pi.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        print(f"{r['run']} {r['model']} {r['task']} {'ok' if r['ok'] else 'FAILED'}, "
              f"{r['calls']} calls, {r['compactions']} compactions, {r['seconds']:.1f} s"
              + (", only repeated itself" if r["stuck"] else "")
              + "".join(f"\n    {f}" for f in r["faults"]), flush=True)  # fmt: skip

    try:
        with server([str(SYDRIX_BIN), "serve"], out / "serve.log") as (url, _):
            pi = Pi(url)
            for model in args.models.split(","):
                for n in range(args.runs):
                    for i, task in enumerate(tasks):
                        box = Box(boxes / f"{n}{i}", task)
                        r, log = pi.run(box, model, [task["prompt"]], args.thinking)
                        ok = r["settled"] and all(p["ok"] for p in box.judge(r["answer"]))
                        note({"model": model, "task": task["id"], "run": n, "ok": ok} | r, log)
                        shutil.rmtree(box.root, ignore_errors=True)
                if not args.no_long:
                    box = Box(boxes / "long", {"id": "long", "folder": boxes / "none",
                                               "protect": []})  # fmt: skip
                    prompts, words = long_talk(box)
                    r, log = pi.run(box, model, prompts, args.thinking)
                    said = answers(log)
                    right = sum(w in a for w, a in zip(words, said, strict=False))
                    note({"model": model, "task": "long", "run": 0, "right": right,
                          "ok": r["settled"] and len(said) == FILES} | r, log)  # fmt: skip
                    shutil.rmtree(box.root, ignore_errors=True)
    finally:
        shutil.rmtree(boxes, ignore_errors=True)
    text = summarize(doc)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
