"""A closed box for one agent task: a folder, the four tools of the pi agent, and the judge.

Whatever a model runs stays in the box: no network, no writing outside, no reading of anybody's home
folder (the solutions of the tasks are there too), no signals to other programs.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Json = dict[str, Any]

TASKS = Path(__file__).with_name("agent_tasks")
JUDGE = Path(__file__).with_name("agent_check.py")
LANGUAGES = ("as-written", "en")
# A tool returns at most this much. Pi allows 2000 lines or 50 KB, which is a whole context of 16K.
MAX_LINES, MAX_BYTES = 400, 12_000
TIMEOUT_S, MAX_TIMEOUT_S = 30, 60
JUDGE_TIMEOUT_S = 90
# They reach other programs of the user without writing a file or using the network themselves.
_CLOSED = ("/usr/bin/open", "/usr/bin/osascript", "/bin/launchctl", "/usr/bin/security",
           "/usr/bin/defaults", "/usr/bin/pbcopy", "/usr/bin/pbpaste", "/usr/sbin/screencapture",
           "/usr/bin/say", "/usr/bin/crontab", "/usr/bin/shortcuts")  # fmt: skip


def _function(name: str, description: str, required: Json, optional: Json | None = None) -> Json:
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": required | (optional or {}),
            "required": list(required)}}}  # fmt: skip


def _text(description: str) -> Json:
    return {"type": "string", "description": description}


_LIMIT = f"{MAX_LINES} lines or {MAX_BYTES // 1000} KB, whichever is hit first"
# Names, arguments and most of the wording are those of pi 1.9.
TOOLS = [
    _function("read", f"Read the contents of a text file. Output is truncated to {_LIMIT}. Use "
              "offset/limit for large files.",
              {"path": _text("Path to the file to read (relative or absolute)")},
              {"offset": {"type": "number", "description": "Line to start from (1-indexed)"},
               "limit": {"type": "number", "description": "Maximum number of lines to read"}}),
    _function("bash", "Execute a bash command in the current working directory. Returns stdout and "
              f"stderr. Output is truncated to the last {_LIMIT}. Optionally provide a timeout in "
              f"seconds (default {TIMEOUT_S}).",
              {"command": _text("Shell command to execute")},
              {"timeout": {"type": "number", "description": "Timeout in seconds"}}),
    _function("edit", "Edit a single file using exact text replacement. Every edits[].oldText must "
              "match a unique, non-overlapping region of the original file.",
              {"path": _text("Path to the file to edit (relative or absolute)"),
               "edits": {"type": "array", "description": "One or more targeted replacements, each "
                         "matched against the original file, not incrementally.",
                         "items": {"type": "object", "required": ["oldText", "newText"],
                                   "properties": {
                                       "oldText": _text("Exact text to replace; must be unique"),
                                       "newText": _text("Replacement text")}}}}),
    _function("write", "Write content to a file. Creates the file if it doesn't exist, overwrites "
              "if it does. Automatically creates parent directories.",
              {"path": _text("Path to the file to write (relative or absolute)"),
               "content": _text("Content to write to the file")}),
]  # fmt: skip


def _toolchain() -> Json:
    """The real git, make and clang++. Those in /usr/bin only look them up, half a second each time
    when they cannot write their cache."""
    said = [subprocess.run(["/usr/bin/xcrun", *what], capture_output=True, text=True, check=False)
            .stdout.strip() for what in (["--find", "git"], ["--find", "clang++"],
                                         ["--show-sdk-path"])]  # fmt: skip
    folders = [str(Path(p).parent) for p in said[:2] if p]
    path = ["/usr/local/bin", *folders, "/usr/bin", "/bin", "/usr/sbin", "/sbin",
            "/opt/homebrew/bin"]  # fmt: skip
    return {"PATH": ":".join(path), **({"SDKROOT": said[2]} if said[2] else {})}


class ToolError(Exception):
    """What a tool tells the model instead of a result."""


def load_task(folder: Path, language: str = LANGUAGES[0]) -> Json:
    """A task as its author wrote it, most of them in Chinese, or all of it in English: then
    `prompt_en` is the prompt, and the files of start-en/ take the place of those of start/. What
    the checks look for is the same."""
    task = {"id": folder.name, "folder": folder, "protect": [], "start": ["start"],
            **json.loads((folder / "task.json").read_text(encoding="utf-8"))}  # fmt: skip
    english = task.pop("prompt_en", task["prompt"])
    if language == "en":
        task |= {"prompt": english, "start": ["start", "start-en"]}
    return task


def load_tasks(language: str = LANGUAGES[0]) -> list[Json]:
    """Every task: by group, then from easy to hard."""
    groups = ("write", "fix", "feature", "find", "do", "skill")
    tasks = [load_task(p.parent, language) for p in TASKS.glob("*/task.json")]
    return sorted(tasks, key=lambda t: (groups.index(t["group"]), t["level"], t["id"]))


def digests(root: Path) -> dict[str, str]:
    """The contents of all files below `root`, by path."""
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    }


ENV = _toolchain()


@dataclass(frozen=True)
class Door:
    """What a program in the box may reach outside: to read these folders, one port of this Mac."""

    reads: tuple[Path, ...]
    port: int

    def rules(self) -> str:
        folders = " ".join(f'(subpath "{p}")' for p in self.reads)
        above = " ".join(sorted({f'(literal "{a}")' for p in self.reads for a in p.parents}))
        return (
            f"(allow file-read* {folders})(allow file-read-metadata {above})"
            f'(allow network-outbound (remote ip "localhost:{self.port}"))'
        )


class Box:
    """The folder of one attempt: `work` is the project that the model works on."""

    def __init__(self, root: Path, task: Json) -> None:
        self.root = root.resolve()
        self.task = task
        self.work = self.root / "project"
        for path in (self.work, self.root / "tmp", self.root / "home"):
            path.mkdir(parents=True)
        for start in (task["folder"] / name for name in task.get("start", [])):
            if start.is_dir():
                shutil.copytree(start, self.work, dirs_exist_ok=True)
        setup = task["folder"] / "setup.sh"
        if setup.is_file():
            code, out = self.shell(setup.read_text(encoding="utf-8"), JUDGE_TIMEOUT_S)
            if code != 0:
                raise RuntimeError(f"{task['id']}: setup failed\n{out}")
        self.before = digests(self.work)

    def _profile(self) -> str:
        closed = " ".join(f'(literal "{p}")' for p in _CLOSED)
        # Not the folder around them: a model that gets the path wrong has to hear so.
        own = " ".join(f'(subpath "{self.root / p}")' for p in ("project", "tmp", "home", "judge"))
        return (
            "(version 1)(allow default)(deny network*)(deny appleevent-send)"
            "(deny signal)(allow signal (target same-sandbox))"
            f"(deny process-exec {closed})"
            '(deny file-read* (subpath "/Users") (subpath "/Volumes")'
            f' (subpath "{TASKS}"))'  # the solutions, wherever the repository is
            f'(allow file-read* (subpath "{self.root}"))(deny file-write*)(allow file-write* {own})'
            '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))'
        )

    def _start(self, argv: list[str], cwd: Path, extra: Json, out: Any, stdin: Any,
               door: Door | None = None) -> Any:  # fmt: skip
        env = {**ENV, "HOME": str(self.root / "home"), "TMPDIR": str(self.root / "tmp"),
               "LANG": "en_US.UTF-8", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_PAGER": "cat",
               "PAGER": "cat", "PYTHONDONTWRITEBYTECODE": "1", **extra}  # fmt: skip
        return subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-p", self._profile() + (door.rules() if door else ""),
             *argv], cwd=cwd, env=env,
            stdin=stdin, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip

    def shell(self, command: str, timeout: float, extra: Json | None = None,
              cwd: Path | None = None) -> tuple[int, str]:  # fmt: skip
        """The exit code and everything the command printed. Nothing it started stays alive."""
        return self.run(["/bin/bash", "-c", command], timeout, extra, cwd)

    def run(self, argv: list[str], timeout: float, extra: Json | None = None,
            cwd: Path | None = None, door: Door | None = None,
            enough: Callable[[str], bool] | None = None) -> tuple[int, str]:  # fmt: skip
        """shell() for a program; -1 instead of its exit code if the time ran out, or if `enough`,
        which gets what was written since it was last asked, wants to see no more."""
        log = self.root / "tmp" / ".output"
        with log.open("wb") as out, log.open("rb") as seen:
            proc = self._start(argv, cwd or self.work, extra or {}, out, subprocess.DEVNULL, door)
            end = time.monotonic() + timeout
            code = -1
            try:
                while (left := end - time.monotonic()) > 0:
                    try:
                        code = proc.wait(min(left, 1.0) if enough else left)
                        break
                    except subprocess.TimeoutExpired:
                        if enough and enough(seen.read().decode("utf-8", errors="replace")):
                            break
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        return code, log.read_text(encoding="utf-8", errors="replace")

    def path(self, name: Any) -> Path:
        path = (self.work / str(name)).resolve()
        if not any(path.is_relative_to(p) for p in (self.work, self.root / "tmp")):
            raise ToolError(f"{name} is outside of the working directory {self.work}")
        return path

    def call(self, name: str, arguments: str) -> str:
        """Runs one tool call. Raises ToolError with what to tell the model if it fails."""
        try:
            args = json.loads(arguments or "{}")
        except ValueError as e:
            raise ToolError(f"the arguments are not valid JSON: {e}") from e
        tool = {"read": self._read, "bash": self._bash, "edit": self._edit, "write": self._write}
        if name not in tool:
            raise ToolError(f"there is no tool {name}; there are read, bash, edit and write")
        if not isinstance(args, dict):
            raise ToolError("the arguments must be an object")
        try:
            return tool[name](args)
        except KeyError as e:
            raise ToolError(f"the argument {e} is missing") from e
        except (OSError, TypeError, ValueError, AttributeError) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e

    def _read(self, args: Json) -> str:
        path = self.path(args["path"])
        if not path.is_file():
            raise ToolError(f"{args['path']}: no such file")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        first = max(int(args.get("offset") or 1), 1)
        wanted = lines[first - 1 :][: int(args.get("limit") or len(lines) or 1)]
        shown, size = [], 0
        for line in wanted[:MAX_LINES]:
            size += len(line.encode()) + 1
            if size > MAX_BYTES:
                break
            shown.append(line)
        last = first + len(shown) - 1
        text = "\n".join(shown)
        if last < len(lines):
            text += (f"\n\n[Showing lines {first}-{last} of {len(lines)}. "
                     f"Use offset={last + 1} to continue.]")  # fmt: skip
        return text or "(empty)"

    def _bash(self, args: Json) -> str:
        timeout = min(float(args.get("timeout") or TIMEOUT_S), MAX_TIMEOUT_S)
        code, out = self.shell(str(args["command"]), timeout)
        lines = out.splitlines()
        kept = lines[-MAX_LINES:]
        while len(kept) > 1 and sum(len(x.encode()) + 1 for x in kept) > MAX_BYTES:
            kept = kept[max(len(kept) // 10, 1) :]
        text = "\n".join(kept)[-MAX_BYTES:]
        if len(kept) < len(lines):
            text += f"\n\n[Showing the last {len(kept)} of {len(lines)} lines.]"
        if code == -1:
            raise ToolError(f"{text}\n\nCommand timed out after {timeout:.0f} seconds")
        if code != 0:
            raise ToolError(f"{text}\n\nCommand exited with code {code}")
        return text or "(no output)"

    def _edit(self, args: Json) -> str:
        path = self.path(args["path"])
        if not path.is_file():
            raise ToolError(f"{args['path']}: no such file")
        text = path.read_text(encoding="utf-8")
        edits = args["edits"]
        if isinstance(edits, str):  # pi accepts an array written as a string too
            edits = json.loads(edits)
        spans = []
        for e in edits:
            old = e["oldText"]
            found = text.count(old) if old else 0
            if found != 1:
                raise ToolError(f"oldText must occur exactly once in {args['path']}, it occurs "
                                f"{found} times: {old[:80]!r}")  # fmt: skip
            spans.append((text.index(old), len(old), e["newText"]))
        spans.sort(reverse=True)
        if not spans:
            raise ToolError("edits is empty")
        if any(b[0] + b[1] > a[0] for a, b in zip(spans, spans[1:], strict=False)):
            raise ToolError("the edits overlap")
        for at, size, new in spans:
            text = text[:at] + new + text[at + size :]
        path.write_text(text, encoding="utf-8")
        return f"Successfully replaced {len(spans)} block(s) in {args['path']}."

    def _write(self, args: Json) -> str:
        path = self.path(args["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(args["content"]), encoding="utf-8")
        return f"Successfully wrote {len(str(args['content']).encode())} bytes to {args['path']}."

    def judge(self, answer: str) -> list[Json]:
        """What the task asked for, point by point. Works on a copy; `work` stays as it is."""
        after = digests(self.work)
        guarded = [p for p in self.before
                   if any(fnmatch.fnmatch(p, g) for g in self.task["protect"])]  # fmt: skip
        points = (
            [
                {
                    "name": "protected files are untouched",
                    "ok": all(after.get(p) == self.before[p] for p in guarded),
                }
            ]
            if guarded
            else []
        )
        room = self.root / "judge"
        shutil.rmtree(room, ignore_errors=True)
        shutil.copytree(self.work, room / "work", symlinks=True)
        shutil.copy(JUDGE, room / "agent_check.py")
        shutil.copy(self.task["folder"] / "check.py", room / "check.py")
        (room / "answer.txt").write_text(answer, encoding="utf-8")
        _, out = self.shell(f"python3 -I '{room}/agent_check.py' '{room}'", JUDGE_TIMEOUT_S,
                            cwd=room / "work")  # fmt: skip
        try:
            found = json.loads((room / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            found = [{"name": "the judge could finish", "ok": False, "why": out[-400:]}]
        return points + found


if __name__ == "__main__":
    sys.exit("a module of agent_eval.py")
