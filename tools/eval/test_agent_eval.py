"""The loop between a model and the box, with a made-up model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import agent_eval
from agent_box import load_task, load_tasks


def reply(content="", *calls, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    return {"message": message, "usage": usage, "seconds": 0.5, "finish": finish}


LOOK = reply("", ("bash", {"command": "python3 -m unittest"}))
CHANGE = {"oldText": "return total // size + 1", "newText": "return (total + size - 1) // size"}
FIX = reply("", ("edit", {"path": "paginate.py", "edits": [CHANGE]}))


class Loop(unittest.TestCase):
    def play(self, *replies):
        task = load_task(agent_eval.REPO_ROOT / "tools/eval/agent_tasks/fix-paginate")
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.object(agent_eval, "ask", side_effect=replies) as ask,
        ):
            r, messages = agent_eval.attempt("http://x", task, Path(root) / "box", {"seed": 1})
        self.assertEqual(ask.call_args.args[1]["seed"], 1)
        return task, r, messages

    def test_solved(self):
        task, r, messages = self.play(LOOK, FIX, LOOK, reply("Fixed."))
        self.assertTrue(r["ok"], r["points"])
        self.assertEqual((r["end"], r["replies"], r["calls"], r["failed_calls"]),
                         ("answered", 4, 3, 1))  # fmt: skip
        self.assertEqual(messages[3]["role"], "tool")
        self.assertIn("exited with code 1", messages[3]["content"])
        text = agent_eval.transcript(task, r, messages)
        self.assertTrue(text.startswith("# fix-paginate: passed"))

    def test_only_talk(self):
        _, r, _ = self.play(reply("I fixed it."))
        self.assertEqual((r["ok"], r["end"]), (False, "answered"))

    def test_the_same_again_and_again(self):
        same = reply("", ("read", {"path": "paginate.py"}))  # tests print how long they took
        _, r, _ = self.play(same, same, same, same, same)
        self.assertEqual((r["end"], r["replies"]), ("loop", 3))

    def test_cut_off(self):
        self.assertEqual(self.play(reply("def", finish="length"))[1]["end"], "cut off")

    def test_report(self):
        _, good, _ = self.play(FIX, reply("Done."))
        _, bad, _ = self.play(reply("Done."))
        tasks = [{k: t[k] for k in ("id", "group", "level", "trap")} for t in load_tasks()]
        models = [{"name": "a", "runs": [good, bad]}, {"name": "b", "runs": [bad]}]
        text = agent_eval.summarize({"created": "", "settings": "", "tasks": tasks,
                                     "models": models})  # fmt: skip
        self.assertIn("| fix | 1/2 | 0/1 |", text)
        self.assertIn("| said it was done, and was not | 1 | 1 |", text)


if __name__ == "__main__":
    unittest.main()
