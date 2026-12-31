"""The loop between a model and the box, with a made-up model."""

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import agent_eval
from agent_box import load_task, load_tasks


def reply(content="", *calls, finish="stop", tokens=(100, 10)):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    return {"message": message, "usage": usage, "seconds": 0.5, "finish": finish}


LOOK = reply("", ("bash", {"command": "python3 -m unittest"}))
CHANGE = {"oldText": "return total // size + 1", "newText": "return (total + size - 1) // size"}
FIX = reply("", ("edit", {"path": "paginate.py", "edits": [CHANGE]}))


class Loop(unittest.TestCase):
    limits = {"context": 1000, "reply": 200, "shorten_at": 700, "keep": 60}

    def play(self, *replies):
        task = load_task(agent_eval.REPO_ROOT / "tools/eval/agent_tasks/fix-paginate")
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.object(agent_eval, "ask", side_effect=replies) as ask,
        ):
            r, messages = agent_eval.attempt(
                "http://x", task, Path(root) / "box", {"seed": 1}, self.limits
            )
        self.bodies = [call.args[1] for call in ask.call_args_list]
        self.assertEqual({(b["seed"], b["max_tokens"]) for b in self.bodies}, {(1, 200)})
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
        _, r, _ = self.play(reply("def", finish="length", tokens=(100, 200)))
        self.assertEqual((r["end"], r["shortened"]), ("cut off", 0))

    def test_a_long_context_is_shortened(self):
        look = reply("", ("read", {"path": "paginate.py"}), tokens=(300, 10))
        full = reply("", ("bash", {"command": "ls"}), tokens=(690, 10))
        task, r, log = self.play(look, full, reply("Fix paginate."), FIX, reply("Done."))
        self.assertEqual((r["ok"], r["shortened"], r["replies"]), (True, 1, 4))
        asked, after = self.bodies[2], self.bodies[3]
        self.assertNotIn("tools", asked)
        self.assertIn(task["prompt"], asked["messages"][1]["content"])
        self.assertIn("Fix paginate.", after["messages"][1]["content"])
        self.assertEqual([m["role"] for m in after["messages"]][:3],
                         ["system", "user", "assistant"])  # fmt: skip
        self.assertNotIn(task["prompt"], json.dumps(after["messages"], ensure_ascii=False))
        # Nothing is lost for the reader.
        self.assertEqual(" ".join(m["role"] for m in log[:7]),
                         "system user assistant tool assistant tool summary")  # fmt: skip

    def test_a_reply_that_fills_the_context_gets_one_more_chance(self):
        look = reply("", ("read", {"path": "paginate.py"}))
        full = reply("x" * 400, finish="length", tokens=(600, 50))
        _, r, _ = self.play(look, look, full, reply("Fix paginate."), FIX, reply("Done."))
        self.assertEqual((r["ok"], r["shortened"], r["end"]), (True, 1, "answered"))
        self.assertNotIn("x" * 400, json.dumps(self.bodies[4]["messages"]))
        _, r, _ = self.play(look, look, full, reply("Fix paginate."), full)
        self.assertEqual((r["shortened"], r["end"]), (1, "context"))

    def test_a_refused_prompt_is_shortened_too(self):
        look = reply("", ("read", {"path": "paginate.py"}))
        refused = urllib.error.HTTPError("http://x", 400, "", {}, io.BytesIO(b"too long"))
        _, r, _ = self.play(look, look, refused, reply("Fix paginate."), FIX, reply("Done."))
        self.assertEqual((r["ok"], r["shortened"], r["end"]), (True, 1, "answered"))

    def test_report(self):
        _, good, _ = self.play(FIX, reply("Done."))
        _, bad, _ = self.play(reply("Done."))
        tasks = [{k: t[k] for k in ("id", "group", "level", "trap")} for t in load_tasks()]
        models = [{"name": "a", "runs": [good, bad]}, {"name": "b", "runs": [bad]}]
        text = agent_eval.summarize({"created": "", "settings": "", "tasks": tasks,
                                     "models": models})  # fmt: skip
        self.assertIn("| fix | 1/2 | 0/1 |", text)
        self.assertIn("| said it was done, and was not | 1 | 1 |", text)


class Serving(unittest.TestCase):
    def test_llama_cpp_is_told_what_the_card_says(self):
        ours = {"name": "ling-3.0-tiny", "quant": "q4_k_m"}
        argv, more, _ = agent_eval.how_to_serve(ours, 4096, True)
        self.assertEqual((argv[1:3], argv[-1], more), (["serve", "ling-3.0-tiny"], "4096", {}))
        theirs = ours | {"name": "x", "of": "ling-3.0-tiny", "program": "/l", "gguf": "/m.gguf"}
        argv, more, seconds = agent_eval.how_to_serve(theirs, 4096, True)
        self.assertEqual(argv[:5], ["/l", "-m", "/m.gguf", "-c", "4096"])
        self.assertIn("temperature", more)
        self.assertGreater(seconds, agent_eval.MAX_SECONDS)
        theirs["of"] = "qwen3.5-4b"  # has other values for replies without thinking
        thinking, plain = (agent_eval.how_to_serve(theirs, 4096, t)[1] for t in (True, False))
        self.assertEqual(thinking.keys(), plain.keys())
        self.assertNotEqual(thinking, plain)

    def test_the_same_model_with_other_arguments(self):
        other = {"name": "a --drafts", "of": "a", "quant": "q", "serve_args": "--drafts --ane off"}
        argv, _, _ = agent_eval.how_to_serve(other, 4096, True)
        self.assertEqual(argv[1:], ["serve", "a", "--quant", "q", "--ctx", "4096",
                                    "--drafts", "--ane", "off"])  # fmt: skip


if __name__ == "__main__":
    unittest.main()
