"""Tests of pi_eval.py: what counts as a fault of the format, from events as pi 1.9 writes them."""

import json
import unittest

import pi_eval as p


def end(tool: str, said: str, error: bool) -> dict:
    return {"type": "tool_execution_end", "toolName": tool, "isError": error,
            "result": {"content": [{"type": "text", "text": said}]}}  # fmt: skip


def reply(text: str, model: str = "m", **more) -> dict:
    return {"type": "message_end", "message": {
        "role": "assistant", "content": [{"type": "text", "text": text}], "model": model,
        "usage": {"totalTokens": 7}, "stopReason": "stop"} | more}  # fmt: skip


class Faults(unittest.TestCase):
    def test_only_a_call_that_pi_cannot_run_is_one(self):
        ran = [end("bash", "1 failed", True), end("read", "Tool x not found", False),
               end("bash", "make: Tool chain not found", True)]  # fmt: skip
        self.assertEqual([p.unreadable(e) for e in ran], [None] * 3)
        bad = [end("read", 'Validation failed for tool "read":\n  - path: missing', True),
               end("list", "Tool list not found", True)]  # fmt: skip
        self.assertTrue(all(p.unreadable(e) for e in bad))

    def test_markup_and_the_wrong_model(self):
        self.assertEqual(p.figures([reply("fine"), {"type": "agent_settled"}], "m")["faults"], [])
        found = p.figures([reply("<tool_call>\n<function=read>"), reply("x", "other")], "m")
        self.assertEqual(len(found["faults"]), 3)
        self.assertFalse(found["settled"])
        failed = p.figures([reply("", stopReason="error", errorMessage="too long")], "m")
        self.assertEqual(failed["faults"], ["error: too long"])

    def test_markup_in_reasoning_is_none(self):
        thinking = reply("done")
        thinking["message"]["content"].insert(0, {"type": "thinking", "thinking": "<tool_call>"})
        self.assertEqual(p.figures([thinking], "m")["faults"], [])


class Events(unittest.TestCase):
    def test_pieces_and_what_was_cut_off_are_left_out(self):
        lines = [{"type": "session"}, {"type": "message_update"}, reply("a\u2028b")]
        out = "warning\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in lines)
        self.assertEqual([e["type"] for e in p.read_events(out + '\n{"type": "mess')],
                         ["session", "message_end"])  # fmt: skip

    def test_the_last_text_of_every_turn(self):
        def user() -> dict:
            return {"type": "message_end", "message": {"role": "user", "content": "?"}}

        log = "\n".join(map(json.dumps, [user(), reply("let me see"), reply("amber"), user(),
                                          reply("cobalt"), reply("")]))  # fmt: skip
        self.assertEqual(p.answers(log), ["amber", "cobalt"])


if __name__ == "__main__":
    unittest.main()
