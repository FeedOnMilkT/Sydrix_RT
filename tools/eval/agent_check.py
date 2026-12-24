"""Runs the check.py of one agent task, inside the box: `agent_check.py ROOM`.

ROOM/work is a copy of what the model left, and the current directory. A check.py calls
`check(name, point)` once for everything the task asked for; a point is a value, or a function that
may raise.
"""

import importlib
import json
import subprocess
import sys
import traceback
from pathlib import Path

ROOM = Path(sys.argv[1])
points = []


def check(name, point):
    try:
        ok, why = bool(point() if callable(point) else point), ""
    except BaseException as e:  # SystemExit too: a module may end the program when imported
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    points.append({"name": name, "ok": ok, **({"why": why} if why else {})})


def raises(kind, function, *args):
    try:
        function(*args)
    except kind:
        return True
    return False


def run(command, stdin=""):
    return subprocess.run(["/bin/bash", "-c", command], input=stdin, capture_output=True, text=True,
                          timeout=30, check=False)  # fmt: skip


def load(module):
    return importlib.import_module(module.removesuffix(".py"))


def read(path):
    return Path(path).read_text(encoding="utf-8")


def write(path, text):
    Path(path).write_text(text, encoding="utf-8")


def exists(path):
    return Path(path).exists()


sys.path.insert(0, str(ROOM / "work"))
sys.dont_write_bytecode = True
scope = {f.__name__: f for f in (check, raises, run, load, read, write, exists)}
scope["answer"] = (ROOM / "answer.txt").read_text(encoding="utf-8")
try:
    exec(compile((ROOM / "check.py").read_text(encoding="utf-8"), "check.py", "exec"), scope)
except BaseException as e:
    points.append({"name": "the result can be judged", "ok": False,
                   "why": "".join(traceback.format_exception_only(e))[:300]})  # fmt: skip
(ROOM / "result.json").write_text(json.dumps(points), encoding="utf-8")
