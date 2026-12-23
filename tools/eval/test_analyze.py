"""Attribution and comparison on hand-made observations (no GPU, no model)."""

import unittest

import analyze
import quality
import run_eval
import tasks


def event(unit, name, start, end, flops=0):
    return {"unit": unit, "name": name, "start_us": start, "end_us": end, "bytes": 0,
            "flops": flops}  # fmt: skip


class Attribution(unittest.TestCase):
    def test_prefill_causes(self):
        trace = {
            "wall_us": 1000.0,
            "events": [
                event("gpu", "to_channel_rows", 100, 200),
                event("gpu", "k_gemm_q4_k", 201, 500),
                event("ane", "graph0", 220, 600),
                event("gpu", "add_channel_rows", 630, 900),
            ],
        }
        out = analyze.attribute_prefill(trace)
        gpu = out["gpu"]["idle"]
        self.assertAlmostEqual(gpu["wait_ane"], 100)
        self.assertAlmostEqual(gpu["handover"], 30)
        self.assertAlmostEqual(gpu["encoder"], 1)
        self.assertAlmostEqual(gpu["cpu"], 200)
        ane = out["ane"]["idle"]
        self.assertAlmostEqual(ane["handover"], 20)
        self.assertAlmostEqual(ane["no_work"], 200 + 400)
        for unit in out.values():
            self.assertAlmostEqual(unit["covered"], 1.0)

    def test_parallel_states_of_two_chunks_side_by_side(self):
        trace = {
            "wall_us": 1000.0,
            "events": [
                event("gpu", "to_channel_rows", 100, 200),
                event("gpu", "k_gemm_q4_k", 200, 400),  # already the other chunk
                event("ane", "graph0", 220, 600),
                event("gpu", "to_channel_rows", 400, 420),
                event("ane", "graph0", 610, 800),  # its input was there long before
                event("gpu", "add_channel_rows", 650, 700),
            ],
        }
        states = analyze.parallel_states(trace)
        self.assertAlmostEqual(states["both"], 180 + 20 + 50)
        self.assertAlmostEqual(states["gpu_only"], 120)
        self.assertAlmostEqual(states["ane_only"], 180 + 140)
        self.assertAlmostEqual(sum(states.values()), 1000)
        self.assertAlmostEqual(analyze.attribute_prefill(trace)["ane"]["idle"]["handover"], 30)
        self.assertIsNone(analyze.parallel_states({"wall_us": 1.0, "events": []}))

    def test_scenario_states_cover_the_time(self):
        turn = {"wall_s": 2.0, "ttft_s": 0.5, "token_ms": [10.0, 12.0], "gpu_s": 1.7,
                "gpu_wait_s": 0.1, "ane_s": 0.4}  # fmt: skip
        slow = turn | {"wall_s": 2.2}
        got = analyze.scenario_metrics("x", [[turn, turn], [turn, turn], [slow, slow]])
        want = {"busy.both": 0.15, "busy.gpu_only": 0.7, "idle.wait_ane": 0.05, "idle.nothing": 0.1}
        for state, share in want.items():
            self.assertAlmostEqual(got[f"session.x.{state}"]["samples"][0], share)
        self.assertAlmostEqual(got["session.x.slowdown"]["value"], 0.1)

    def test_overlapping_events_do_not_add_up(self):
        trace = {"wall_us": 100.0, "events": [event("gpu", "a", 0, 80), event("gpu", "b", 40, 100)]}
        self.assertGreater(analyze.attribute_prefill(trace)["gpu"]["covered"], 1.03)

    def test_decode_causes(self):
        trace = {
            "wall_us": 100.0,
            "events": [
                event("cpu", "encode", 0, 10),
                event("gpu", "command_buffer", 12, 40),
                event("cpu", "encode", 38, 46),
                event("gpu", "command_buffer", 50, 95),
            ],
        }
        idle = analyze.attribute_decode(trace)["gpu"]["idle"]
        self.assertEqual(
            idle, {"start": 12.0, "wait_encode": 6.0, "between_steps": 4.0, "finish": 5.0}
        )


class Comparison(unittest.TestCase):
    def test_one_slow_graph(self):
        def trace(end):
            return {
                "wall_us": 100_000.0,
                "events": [
                    event("gpu", "a", 0, 1000),
                    event("ane", "graph3", 500, end),
                    event("gpu", "add_channel_rows", end + 50, 100_000),
                ],
            }

        waits = [analyze.graph_waits(trace(end))["graph3"] for end in (1100, 2100)]
        self.assertAlmostEqual(waits[0], 0.1)
        old, new = ({"pp.wait.graph3": analyze.metric([w], "ms", "lower")} for w in waits)
        self.assertEqual([c["worse"] for c in analyze.compare(old, new)], [True])

    def test_noise_and_direction(self):
        old = {
            "speed.a": analyze.metric([100, 101, 99], "tok/s", "higher"),
            "speed.b": analyze.metric([100, 101, 99], "tok/s", "higher"),
            "pp.gpu.idle.wait_ane": analyze.metric([0.02], "fraction", "lower"),
        }
        new = {
            "speed.a": analyze.metric([100.5, 99.5, 101], "tok/s", "higher"),
            "speed.b": analyze.metric([90, 91, 89], "tok/s", "higher"),
            "pp.gpu.idle.wait_ane": analyze.metric([0.10], "fraction", "lower"),
        }
        changes = analyze.compare(old, new)
        self.assertEqual({c["name"] for c in changes}, {"speed.b", "pp.gpu.idle.wait_ane"})
        self.assertTrue(all(c["worse"] for c in changes))
        self.assertFalse(any(c["worse"] for c in analyze.compare(new, old)))

    def test_only_conversations_decide(self):
        def model(seconds, speed):
            return {
                "model": "m", "quant": "q", "graphs": None,
                "metrics": {
                    "session.agent.seconds": analyze.metric([seconds] * 2, "s", "lower"),
                    "speed.pp512": analyze.metric([speed] * 2, "tok/s", "higher"),
                },
                "quality": {"ok": True, "tasks": {"version": 1, "results": []}},
            }  # fmt: skip

        def worse(seconds, speed):
            records = [
                {"environment": {}, "settings": {}, "models": [m]}
                for m in (model(4.0, 100), model(seconds, speed))
            ]
            return run_eval.compare_records(*records)["worse"]

        self.assertTrue(worse(4.08, 100))
        self.assertFalse(worse(4.04, 100))
        self.assertFalse(worse(4.0, 80))


class Tasks(unittest.TestCase):
    def test_tool_call(self):
        task = {"kind": "tool", "name": "f", "args": {"x": 40}}
        call = {"function": {"name": "f", "arguments": '{"x": 40, "y": 1}'}}
        self.assertTrue(tasks.judge(task, {"tool_calls": [call]}))
        self.assertFalse(tasks.judge(task, {"content": "f(40)"}))

    def test_code_runs_in_a_sandbox(self):
        task = {"kind": "code", "test": "assert add(1, 2) == 3"}
        good = {"content": "Sure:\n```python\ndef add(a, b):\n    return a + b\n```"}
        self.assertTrue(tasks.judge(task, good))
        self.assertFalse(tasks.judge(task, {"content": good["content"].replace("+", "-")}))
        writes = {"kind": "code", "test": "open('/tmp/sydrix-eval-test', 'w')"}
        self.assertFalse(tasks.judge(writes, good))


class Neighbours(unittest.TestCase):
    def test_only_other_programs_count(self):
        listing = " 80.5 /System/x/mediaanalysisd\n 99.0 build/sydrix\n  9,5 /a b/mediaanalysisd\n"
        found = run_eval.busy_programs(listing, {"sydrix"})
        self.assertEqual(list(found), ["mediaanalysisd"])
        self.assertAlmostEqual(found["mediaanalysisd"], 0.9)


class Quality(unittest.TestCase):
    """HF decides where it has run the model; the agreement with the GPU is always reported."""

    TEXT = {"text": "a", "tokens": 4, "same_top1": 3, "split_top1": [1, 2, 3, 4], "nll_split": 1.0,
            "nll_gpu": 1.0, "layer_tokens": 4, "close_tokens": 4}  # fmt: skip

    def test_against_hf(self) -> None:
        q = quality.judge([self.TEXT], {"a": [1, 2, 3, 4]})
        self.assertEqual((q["ok"], q["top1"], q["top1_gpu"]), (True, 1.0, 0.75))

    def test_against_the_gpu(self) -> None:
        q = quality.judge([self.TEXT], {})
        self.assertEqual((q["ok"], q["top1"], q["top1_reference"]), (False, 0.75, "GPU"))


if __name__ == "__main__":
    unittest.main()
