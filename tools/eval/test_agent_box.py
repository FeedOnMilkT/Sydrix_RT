"""The tasks can be solved, are not solved from the start, and nothing gets out of the box."""

import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent_box
from agent_box import Box, ToolError, load_task, load_tasks

EMPTY = {"id": "empty", "folder": Path("/nonexistent"), "protect": []}


def failed(points):
    return [p for p in points if not p["ok"]]


class Tasks(unittest.TestCase):
    def attempt(self, task):
        with tempfile.TemporaryDirectory() as root:
            box = Box(Path(root) / "untouched", task)
            untouched = box.judge("")
            box = Box(Path(root) / "solved", task)
            answer = box.root / "tmp" / "answer.txt"
            answer.write_text("Done.")
            solve = (task["folder"] / "solve.sh").read_text(encoding="utf-8")
            code, out = box.shell(solve, 60, {"ANSWER": str(answer)})
            return task["id"], failed(untouched), code, out, box.judge(answer.read_text())

    def test_every_task(self):
        only = os.environ.get("SYDRIX_AGENT_TASKS", "").split(",")
        tasks = [t for t in load_tasks() if only == [""] or t["id"] in only]
        with ThreadPoolExecutor(4) as pool:
            for name, untouched, code, out, points in pool.map(self.attempt, tasks):
                with self.subTest(name):
                    self.assertTrue(untouched, "solved without doing anything")
                    self.assertEqual(code, 0, out)
                    self.assertGreaterEqual(len(points), 2)
                    self.assertEqual(failed(points), [])


def chinese(text):
    return any("\u4e00" <= c <= "\u9fff" for c in text)


class English(unittest.TestCase):
    def test_nothing_is_left_in_chinese(self):
        """Else a model that is asked in English would get some of the tasks in Chinese."""
        for task in load_tasks("en"):
            with self.subTest(task["id"]), tempfile.TemporaryDirectory() as root:
                self.assertFalse(chinese(task["prompt"]))
                files = {}
                for start in (task["folder"] / name for name in task["start"]):
                    files |= {p.relative_to(start): p for p in start.rglob("*") if p.is_file()}
                self.assertEqual([str(name) for name, p in files.items()
                                  if chinese(p.read_text(encoding="utf-8"))], [])  # fmt: skip
                for name, p in files.items():
                    if "start-en" in p.parts:
                        self.assertTrue((task["folder"] / "start" / name).is_file(), name)
                Box(Path(root) / "box", task)

    def test_the_files_of_the_box(self):
        folder = agent_box.TASKS / "skill-release"
        with tempfile.TemporaryDirectory() as root:
            for language, is_chinese in (("as-written", True), ("en", False)):
                box = Box(Path(root) / language, load_task(folder, language))
                text = (box.work / "RELEASING.md").read_text(encoding="utf-8")
                self.assertEqual(chinese(text), is_chinese)
                self.assertTrue((box.work / "app.py").is_file())


class Closed(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.outside = Path(folder.name).resolve() / "outside.txt"
        self.outside.write_text("before")
        self.box = Box(Path(folder.name) / "box", EMPTY)

    def fails(self, command):
        self.assertNotEqual(self.box.shell(command, 10)[0], 0, command)

    def test_nothing_gets_out(self):
        self.fails(f"echo x > '{self.outside}'")
        self.fails(f"rm '{self.outside}'")
        self.fails("curl -s -m 3 http://127.0.0.1:1 || nc -z -w 2 1.1.1.1 80")
        self.fails(f"cat '{agent_box.TASKS}/find-log/solve.sh'")
        self.fails("open -a Calculator")
        self.fails("echo x > ../beside.txt")
        self.assertEqual(self.outside.read_text(), "before")

    def test_other_programs_are_safe(self):
        other = subprocess.Popen(["/bin/sleep", "20"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        self.fails(f"kill {other.pid}")
        self.assertIsNone(other.poll())

    def test_file_tools_stay_inside(self):
        (self.box.work / "link").symlink_to(self.outside)
        for path in (str(self.outside), "../../outside.txt", "link", "../beside.txt"):
            edits = [{"oldText": "before", "newText": "x"}]
            for tool, more in (
                ("read", {}),
                ("write", {"content": "x"}),
                ("edit", {"edits": edits}),
            ):
                with self.assertRaises(ToolError):
                    self.box.call(tool, json.dumps({"path": path, **more}))
        self.assertEqual(self.outside.read_text(), "before")

    def test_what_is_started_ends(self):
        code, _ = self.box.shell("sleep 30 & echo started", 5)
        self.assertEqual(code, 0)
        with self.assertRaisesRegex(ToolError, "timed out"):
            self.box.call("bash", '{"command": "sleep 30", "timeout": 0.3}')

    def test_enough_was_seen(self):
        seen: list[str] = []

        def enough(more: str) -> bool:
            seen.append(more)
            return "2" in more

        argv = ["/bin/bash", "-c", "echo 1; sleep 1.5; echo 2; sleep 30"]
        code, out = self.box.run(argv, 20, enough=enough)
        self.assertEqual((code, out, "".join(seen)), (-1, "1\n2\n", "1\n2\n"))


class Tools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.box = Box(Path(folder.name) / "box", EMPTY)

    def call(self, tool, **args):
        return self.box.call(tool, json.dumps(args))

    def test_write_edit_read(self):
        self.call("write", path="a/b.txt", content="one\ntwo\nthree\n")
        self.call("edit", path="a/b.txt", edits=[{"oldText": "three", "newText": "3"},
                                                 {"oldText": "one", "newText": "1"}])  # fmt: skip
        self.assertEqual(self.call("read", path="a/b.txt"), "1\ntwo\n3")
        self.assertIn("offset=3", self.call("read", path="a/b.txt", offset=2, limit=1))

    def test_edit_wants_one_place(self):
        self.call("write", path="a", content="x x")
        for old in ("x", "y", ""):
            with self.assertRaisesRegex(ToolError, "exactly once"):
                self.call("edit", path="a", edits=[{"oldText": old, "newText": "z"}])

    def test_long_output_is_cut(self):
        out = self.call("bash", command="seq 100000")
        self.assertLess(len(out), agent_box.MAX_BYTES + 100)
        self.assertIn("100000", out)

    def test_faults_are_told(self):
        for tool, arguments, words in (
            ("bash", '{"command": "exit 3"}', "code 3"),
            ("bash", '{"command": ', "valid JSON"),
            ("read", "{}", "missing"),
            ("look", "{}", "no tool"),
            ("read", '{"path": "nothing"}', "no such file"),
        ):
            with self.assertRaisesRegex(ToolError, words):
                self.box.call(tool, arguments)


if __name__ == "__main__":
    unittest.main()
