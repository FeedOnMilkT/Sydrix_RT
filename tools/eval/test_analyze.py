"""Analysis, comparison, history and A/B statistics on hand-made observations (no GPU, no model)."""

import io
import json
import random
import struct
import tempfile
import tomllib
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import ab
import analyze
import history
import quality
import run_eval
import tasks
import texts
from common import sydrix_home

ROOFLINE = {"units": {"gpu": {"bandwidth": {"read": 100e9},
                              "peak_flops": {"f16_matrix": 1e12, "f32_matrix": 1e12}},
                      "ane": {"peak_flops": {"f16": 2e12}}}}  # fmt: skip


def event(unit, name, start, end, flops=0, padded=None):
    return {"unit": unit, "name": name, "start_us": start, "end_us": end, "bytes": 0,
            "flops": flops, "padded_flops": flops if padded is None else padded}  # fmt: skip


def turn(**over):
    """One turn: 0.30 s of prefill, 0.30 s of decode; the GPU idles 0.06 s in the prefill."""
    base = {
        "context": 0,
        "prompt": 100,
        "generated": 10,
        "prefill_s": 0.30,
        "ttft_s": 0.31,
        "wall_s": 0.60,
        "prefill_gpu_s": 0.20,
        "gpu_s": 0.50,
        "gpu_wait_s": 0.04,
        "ane_s": 0.08,
        "prefill_cb_gap_s": 0.01,
        "cb_gap_s": 0.01,
        "token_ms": [30.0, 30.0],
    }
    return base | over


def profiled_turn():
    gemm = {"name": "gemm", "seconds": 0.4, "bytes": 1e9, "flops": 8e10, "count": 10}
    gemv = {"name": "gemv", "seconds": 0.45, "bytes": 2e9, "flops": 0, "count": 100}
    norm = {"name": "rmsnorm", "seconds": 0.15, "bytes": 0, "flops": 0, "count": 50}
    trace = {
        "wall_us": 300_000.0,
        "events": [
            event("gpu", "gemm", 20_000, 290_000),
            event("ane", "graph0", 100_000, 180_000, flops=1e9),
        ],
    }
    return {"ops_prefill": [gemm], "ops_decode": [gemv, norm], "trace_prefill": trace,
            "dropped_ops": 0}  # fmt: skip


def counters_turn():
    hw = {"dram_read_bytes.gpu": 2.4e9, "dram_write_bytes.gpu": 0.0, "gpu_energy_j": 1.0}
    pipeline = {"wall_us": 300_000.0, "events": [event("gpu", "command_buffer", 0, 300_000)]}
    return {"hw_prefill": hw, "hw_decode": hw | {"dram_read_bytes.gpu": 2e9}, "pipeline": pipeline}


def conversation(**over):
    hw = {"dram_read_bytes.gpu": 4.4e9, "dram_write_bytes.gpu": 0.0, "dram_read_bytes.ane": 0.1e9,
          "dram_write_bytes.ane": 0.0, "dram_read_bytes.cpu": 0.0, "dram_write_bytes.cpu": 0.0,
          "dram_read_bytes.other": 0.0, "dram_write_bytes.other": 0.0, "gpu_energy_j": 2.0,
          "gpu_mean_mhz": 1398.0, "gpu_top_state": 1.0, "seconds": 0.6}  # fmt: skip
    rounds = [{"turns": [turn(**over)], "hw": hw} for _ in range(3)]
    return {"rounds": rounds, "deep": {"profile": [profiled_turn()], "counters": [counters_turn()]}}


class Attribution(unittest.TestCase):
    def test_prefill_gaps_by_cause(self):
        trace = {
            "wall_us": 1000.0,
            "events": [
                event("gpu", "to_channel_rows", 100, 200),
                event("gpu", "k_gemm_q4_k", 201, 500),
                event("ane", "graph0", 220, 600),
                event("gpu", "add_channel_rows", 630, 900),
            ],
        }
        gap = {k: v * 1e6 for k, v in analyze.prefill_gaps(trace).items()}
        self.assertAlmostEqual(gap["start"], 100)
        self.assertAlmostEqual(gap["wait_ane"], 100)
        self.assertAlmostEqual(gap["handover"], 30)
        self.assertAlmostEqual(gap["between"], 1)
        self.assertAlmostEqual(gap["finish"], 100)
        self.assertAlmostEqual(gap["first_graph_wait"], 100)
        covered = sum(v for k, v in gap.items() if k != "first_graph_wait")
        self.assertAlmostEqual(covered, 100 + 100 + 30 + 1 + 100 + 0 + (630 - 600 - 30 + 0) + 0)

    def test_a_late_start_after_a_pause_is_a_loss_of_its_own(self):
        conv = conversation(pause_s=11.0, prefill_s=1.5)
        conv["deep"]["profile"][0]["pause_s"] = 11.0
        ranked = {i["kind"]: i for i in analyze.loss_ranking(conv, ROOFLINE)["ranking"]}
        t = conv["rounds"][0]["turns"][0]
        late = 1.5 - t["prefill_gpu_s"] - t["gpu_wait_s"] - t["prefill_cb_gap_s"]
        gaps = analyze.prefill_gaps(conv["deep"]["profile"][0]["trace_prefill"])
        self.assertAlmostEqual(ranked["pause"]["seconds"], late - gaps["handover"] - gaps["finish"])
        self.assertEqual(ranked["start"]["seconds"], 0.0)
        kinds = {i["kind"]: i for i in analyze.loss_ranking(conversation(), ROOFLINE)["ranking"]}
        self.assertEqual(kinds["pause"]["seconds"], 0.0)

    def test_scenario_states_cover_the_time(self):
        turn_ = {"wall_s": 2.0, "ttft_s": 0.5, "token_ms": [10.0, 12.0], "gpu_s": 1.7,
                 "gpu_wait_s": 0.1, "ane_s": 0.4}  # fmt: skip
        slow = turn_ | {"wall_s": 2.2}
        got = analyze.scenario_metrics("x", [[turn_, turn_], [turn_, turn_], [slow, slow]])
        want = {"busy.both": 0.15, "busy.gpu_only": 0.7, "idle.wait_ane": 0.05, "idle.nothing": 0.1}
        for state, share in want.items():
            self.assertAlmostEqual(got[f"session.x.{state}"]["samples"][0], share)
        self.assertAlmostEqual(got["session.x.slowdown"]["value"], 0.1)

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
        gap = {k: v * 1e6 for k, v in analyze.decode_gaps(trace).items()}
        want = {"start": 12.0, "wait_encode": 6.0, "between_steps": 4.0, "finish": 5.0}
        for k, v in want.items():
            self.assertAlmostEqual(gap[k], v)


class Losses(unittest.TestCase):
    def test_parts_add_up_to_the_wall_time(self):
        ranking = analyze.loss_ranking(conversation(), ROOFLINE)
        total = ranking["roofline"] + sum(i["seconds"] for i in ranking["ranking"])
        self.assertAlmostEqual(total, ranking["wall"])
        self.assertAlmostEqual(ranking["wall"], 0.6)
        # gemm: 0.08 s of flops allowed of 0.2 s; gemv: 0.02 s of bytes of 0.3 s
        self.assertAlmostEqual(ranking["roofline"], 0.08 + 0.02, places=6)
        by = {i["cause"]: i["seconds"] for i in ranking["ranking"]}
        self.assertAlmostEqual(by["kernel gemv (decode)"], 0.23, places=6)
        self.assertAlmostEqual(by["GPU waits for the Neural Engine"], 0.04)
        self.assertAlmostEqual(by["GPU idle between command buffers"], 0.01)
        self.assertAlmostEqual(by["start of a prompt: CPU before the first GPU work"], 0.02)
        self.assertAlmostEqual(by["end of a prompt: logits and sampling"], 0.01)
        # the profile's norm has no account: all of its time is loss
        self.assertAlmostEqual(by["kernel rmsnorm (decode, no bytes or flops accounted)"],
                               0.05, places=6)  # fmt: skip

    def test_an_injected_wait_is_ranked_first(self):
        slow = conversation(gpu_wait_s=0.30, ane_s=0.35, prefill_s=0.56, wall_s=0.86)
        ranking = analyze.loss_ranking(slow, ROOFLINE)
        top = ranking["ranking"][0]
        self.assertEqual(top["cause"], "GPU waits for the Neural Engine")
        self.assertAlmostEqual(top["seconds"], 0.30)
        self.assertAlmostEqual(top["without"], 0.86 - 0.30)
        total = ranking["roofline"] + sum(i["seconds"] for i in ranking["ranking"])
        self.assertAlmostEqual(total, ranking["wall"])

    def test_an_account_too_generous_is_flagged_not_negative(self):
        ops = {"k": {"seconds": 1.0, "bytes": 5e9, "flops": 0, "count": 1}}
        (k,) = analyze.kernel_losses(ops, 0.01, 100e9, 1e12)  # 0.05 s of bytes in 0.01 s
        self.assertTrue(k["above_roofline"])
        self.assertEqual(k["loss"], 0.0)

    def test_utilisation(self):
        conv = conversation()
        u = analyze.utilisation(conv, ROOFLINE, analyze.loss_ranking(conv, ROOFLINE))
        self.assertAlmostEqual(u["bandwidth_use"], 4.5e9 / 0.6 / 100e9)
        self.assertAlmostEqual(u["compute_use"], (8e10 + 1e9) / 0.6 / 3e12)
        self.assertAlmostEqual(u["both_busy"], 0.04 / 0.6)
        self.assertAlmostEqual(u["gpu_idle"], 0.10 / 0.6)
        self.assertAlmostEqual(u["amplification_prefill"], 2.4e9 / 1e9)
        self.assertAlmostEqual(u["amplification_decode"], 1.0)
        self.assertAlmostEqual(u["gpu_joules_per_generated_token"], 0.1)
        self.assertAlmostEqual(u["gpu_mean_mhz"], 1398.0)

    def test_without_counters_only_the_rest_is_reported(self):
        conv = conversation()
        for r in conv["rounds"]:
            del r["hw"]
        del conv["deep"]["counters"]
        u = analyze.utilisation(conv, ROOFLINE, analyze.loss_ranking(conv, ROOFLINE))
        self.assertNotIn("bandwidth_use", u)
        self.assertIn("compute_use", u)


class TwoChunks(unittest.TestCase):
    """Two chunks run side by side, and graphs of a fixed shape are partly empty."""

    def test_ops_that_overlap_share_the_time(self):
        events = [
            event("gpu", "a", 0, 100),
            event("gpu", "b", 50, 150),
            event("gpu", "a", 200, 210),
            event("ane", "g", 0, 500),
        ]
        got = analyze.busy_by_op(events)
        self.assertAlmostEqual(got["a"]["seconds"], (50 + 25 + 10) * 1e-6)
        self.assertAlmostEqual(got["b"]["seconds"], (25 + 50) * 1e-6)
        self.assertEqual(got["a"]["count"], 2)

    def test_what_the_neural_engine_brings_and_costs(self):
        conv = conversation()
        turn_ = conv["deep"]["profile"][0]
        turn_["trace_prefill"]["events"][1] |= {"flops": 1e10, "padded_flops": 4e10}
        turn_["ops_prefill"].append(
            {"name": "unpack_q4_k", "seconds": 0.1, "bytes": 0, "flops": 0, "count": 1}
        )
        got = analyze.neural_engine(conv, ROOFLINE)
        self.assertAlmostEqual(got["fill"], 0.25)
        self.assertAlmostEqual(got["padding_s"], 0.06)
        self.assertAlmostEqual(got["of_peak"], 1e10 / 0.08 / 2e12)
        self.assertAlmostEqual(got["work_share"], 1e10 / 9e10)
        self.assertEqual(got["for_it"], {"unpack_q4_k": 0.1})
        self.assertEqual(analyze.neural_engine(conversation(ane_s=0.0), ROOFLINE), {})


class Comparison(unittest.TestCase):
    def test_noise_and_direction(self):
        old = {
            "speed.a": analyze.metric([100, 101, 99], "tok/s", "higher"),
            "speed.b": analyze.metric([100, 101, 99], "tok/s", "higher"),
            "session.x.loss.wait_ane": analyze.metric([0.02], "fraction", "lower"),
        }
        new = {
            "speed.a": analyze.metric([100.5, 99.5, 101], "tok/s", "higher"),
            "speed.b": analyze.metric([90, 91, 89], "tok/s", "higher"),
            "session.x.loss.wait_ane": analyze.metric([0.10], "fraction", "lower"),
        }
        changes = analyze.compare(old, new)
        self.assertEqual({c["name"] for c in changes}, {"speed.b", "session.x.loss.wait_ane"})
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
                "quality": {"ok": True, "problems": [], "tasks": {"version": 1, "results": []}},
            }  # fmt: skip

        def worse(seconds, speed):
            records = [
                {"schema": run_eval.SCHEMA, "environment": {}, "settings": {}, "models": [m]}
                for m in (model(4.0, 100), model(seconds, speed))
            ]
            return run_eval.compare_records(*records)["worse"]

        self.assertTrue(worse(4.08, 100))
        self.assertFalse(worse(4.04, 100))
        self.assertFalse(worse(4.0, 80))

    def test_an_older_schema_is_refused(self):
        old = {"schema": "sydrix.eval/1", "environment": {}, "settings": {}, "models": []}
        new = old | {"schema": run_eval.SCHEMA}
        with self.assertRaises(SystemExit) as caught:
            run_eval.compare_records(old, new)
        self.assertIn("sydrix.eval/1", str(caught.exception))


def record(seconds, created="2026-12-23T10:00:00+08:00", commit="abc"):
    """A record of one model with the analysis of the hand-made conversation, scaled."""
    conv = conversation()
    ranking = analyze.loss_ranking(conv, ROOFLINE)
    scale = seconds / ranking["wall"]
    ranking = ranking | {
        "wall": seconds,
        "ranking": [i | {"seconds": i["seconds"] * scale} for i in ranking["ranking"]],
    }
    report = {"losses": ranking, "utilisation": analyze.utilisation(conv, ROOFLINE, ranking)}
    model = {"model": "m", "quant": "q4", "ane": {"route": "products"},
             "conversations": {"agent": report},
             "quality": {"ok": True, "numeric": {"top1": 0.995},
                         "tasks": {"passed": 9, "total": 10}},
             "neighbours": {}}  # fmt: skip
    env = {"commit": commit, "dirty": False, "chip": "chip", "macos": "27"}
    return {"created": created, "environment": env, "settings": {"quick": False}, "models": [model]}


class History(unittest.TestCase):
    def test_rows_are_compact_and_trend_shows_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "h.jsonl"
            for day, seconds in enumerate((4.0, 4.4, 3.8), 20):
                history.append(record(seconds, f"2026-12-{day}T10:00:00+08:00", f"c{day}"), path)
            rows = history.load(path)
            self.assertEqual(len(rows), 3)
            self.assertEqual(len(rows[0]["top_losses"]["agent"]), 5)
            self.assertLess(len(path.read_text().splitlines()[0]), 2500)
            table = history.trend(rows, "m")
            self.assertIn("+10.0%", table)  # 4.4 against 4.0
            self.assertIn("-13.6%", table)  # 3.8 against 4.4
            self.assertIn("-5.0%", table)  # and against the best so far, 4.0
            self.assertIn("3.800 *", table)
            self.assertIn("no records of x", history.trend(rows, "x"))
            self.assertEqual(history.load(Path(folder) / "none.jsonl"), [])


class AB(unittest.TestCase):
    def runs(self, shift, noise=0.005, pairs=6, seed=1):
        rng = random.Random(seed)
        base = [4.0 * (1 + rng.gauss(0, noise)) for _ in range(pairs)]
        cand = [b * (1 + shift) * (1 + rng.gauss(0, noise / 2)) for b in base]
        return base, cand

    def test_the_same_build_is_no_difference(self):
        for seed in range(30):
            r = ab.paired_change(*self.runs(0.0, seed=seed))
            self.assertEqual(r["verdict"], "same", (seed, r))

    def test_two_percent_is_found(self):
        for seed in range(30):
            for shift, verdict in ((0.02, "slower"), (-0.02, "faster")):
                r = ab.paired_change(*self.runs(shift, seed=seed))
                self.assertEqual(r["verdict"], verdict, (seed, shift, r))
                self.assertLess(abs(r["change"] - shift), 0.01)

    def test_a_pair_spoilt_by_the_machine_is_left_out(self):
        for shift, verdict in ((0.0, "same"), (0.02, "slower")):
            base, cand = self.runs(shift, noise=0.003)
            cand[-1] *= 1.05  # something else used the GPU during this run
            r = ab.paired_change(base, cand)
            self.assertEqual((r["verdict"], r["dropped"]), (verdict, 1), r)
        self.assertIn("1 spoilt by the machine", ab.describe("agent", r))

    def test_the_bound_of_no_difference(self):
        r = ab.paired_change(*self.runs(0.0))
        self.assertLess(r["bound"], 0.02)
        self.assertIn("no difference larger than", ab.describe("agent", r))

    def test_abba_pairs_and_both_layouts_of_the_probe(self):
        self.assertEqual(ab.order(1), ["A", "B", "B", "A"])
        runs = [("A", {"x": 1.0}), ("B", {"x": 1.1}), ("B", {"x": 2.2}), ("A", {"x": 2.0})]
        pairs = ab.pairs_of(runs)
        self.assertEqual(pairs["x"], ([1.0, 2.0], [1.1, 2.2]))
        self.assertEqual(pairs["all"], pairs["x"])
        with self.assertRaises(ValueError):
            ab.pairs_of([("A", {"x": 1.0}), ("A", {"x": 1.0})])
        turns = [{"wall_s": 1.0, "ttft_s": 0.25}, {"wall_s": 2.0, "ttft_s": 0.5}]
        new = {"scenarios": {"c": {"rounds": [{"turns": turns}], "deep": {}}}}
        old = {"scenarios": {"c": [turns]}}
        self.assertEqual(ab.seconds_of(new), ab.seconds_of(old))
        self.assertEqual(ab.seconds_of(new), {"c": 3.0})
        self.assertEqual(ab.phases_of(new), {"prompts": 0.75, "answers": 2.25})
        self.assertEqual(ab.phases_of(old), ab.phases_of(new))

    def test_a_faster_prefill_does_not_hide_slower_answers(self):
        base = {"prompts": 1.0, "answers": 4.0}
        cand = {"prompts": 0.92, "answers": 4.08}
        phases = [(who, base if who == "A" else cand) for who in ab.order(3)]
        runs = [(who, {"chat": sum(p.values())}) for who, p in phases]
        result = ab.result_of(runs, phases)
        self.assertEqual(result["all"]["verdict"], "same")
        self.assertEqual(result["prompts"]["verdict"], "faster")
        self.assertEqual(result["answers"]["verdict"], "slower")
        self.assertTrue(ab.slower(result))


class Tasks(unittest.TestCase):
    def test_a_refused_request_fails_its_task_only(self):
        body = io.BytesIO(b"prompt is too long: 8657 tokens; the context is 8192")
        refused = urllib.error.HTTPError("url", 400, "Bad Request", None, body)
        task = {"id": "t", "kind": "text", "prompt": "?", "any": ["x"]}
        with mock.patch.object(tasks, "ask", side_effect=refused):
            result = tasks.play("url", task, [])
        self.assertFalse(result["ok"])
        self.assertIn("8657 tokens", result["answers"][0])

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

    def test_every_fact_in_one_of_its_wordings(self):
        task = {"kind": "agent", "all": [["64 KiB", "65536"], ["SYDX"]]}
        self.assertTrue(tasks.judge(task, {"content": "The magic is `sydx`, aligned to 65536."}))
        self.assertFalse(tasks.judge(task, {"content": "The magic is `SYDX`."}))

    def test_open_answers_only_have_to_be_readable(self):
        fine = (
            "A cache keeps the keys and values of all earlier tokens, so that each new token " * 2
        )
        for text, ok in (
            (fine, True),
            ("", False),
            ("the the " * 60, False),
            (fine + "\ufffd", False),
        ):
            self.assertEqual(tasks.judge({"kind": "open"}, {"content": text}), ok, text[:30])

    def play(self, task, replies):
        """What the fake server was asked, and the result."""
        asked = []

        def ask(_, body):
            asked.append(json.loads(json.dumps(body)))
            usage = {"prompt_tokens": 100 * len(asked), "completion_tokens": 10,
                     "prompt_tokens_details": {"cached_tokens": 90 * (len(asked) - 1)}}  # fmt: skip
            return {"message": replies[len(asked) - 1], "usage": usage, "seconds": 0.5}

        with mock.patch.object(tasks, "ask", ask):
            offered = [{"function": {"name": name}} for name in ("read_file", "send_email")]
            return asked, tasks.play("url", task, offered)

    def test_an_agent_reads_until_it_answers(self):
        call = {"id": "1", "function": {"name": "read_file", "arguments": '{"path": "x"}'}}
        replies = [{"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "assistant", "content": "It is 40."}]  # fmt: skip
        task = {"id": "a", "kind": "agent", "prompt": "Read x.", "all": [["40"]]}
        with mock.patch.object(tasks, "read_file", lambda _: "k = 40"):
            asked, result = self.play(task, replies)
        self.assertEqual([m["role"] for m in asked[1]["messages"]], ["user", "assistant", "tool"])
        self.assertEqual(asked[1]["messages"][-1]["content"], "k = 40")
        self.assertEqual(len(asked[0]["tools"]), 1)
        self.assertTrue(result["ok"])
        self.assertEqual((result["seconds"], result["prompt_tokens"]), (1.0, 200))
        self.assertEqual(result["prefills"], [100, 200 - 90])
        endless = self.play(task, [replies[0]] * tasks.AGENT_STEPS)[1]
        self.assertFalse(endless["ok"])

    def test_every_turn_of_a_dialog_counts(self):
        turns = [{"prompt": "a", "all": [["1"]]}, {"prompt": "b", "all": [["2"]]}]
        task = {"id": "d", "kind": "dialog", "turns": turns}
        good = [{"role": "assistant", "content": c} for c in "12"]
        asked, result = self.play(task, good)
        self.assertTrue(result["ok"])
        self.assertEqual(len(asked[1]["messages"]), 3)
        self.assertFalse(self.play(task, good[::-1])[1]["ok"])

    def test_files_are_of_the_fixed_commit_and_nowhere_else(self):
        self.assertIn(
            "kLogitWindow", tasks.read_file('{"path": "engine/src/sampling/sampler.cpp"}')
        )
        for bad in ('{"path": "/etc/hosts"}', '{"path": "../x"}', "{}", "no json", "[]"):
            self.assertEqual(tasks.read_file(bad), "error: no such file")

    def test_the_task_set_is_complete(self):
        doc = json.loads(tasks.TASKS.read_text())
        self.assertEqual(len({t["id"] for t in doc["tasks"]}), len(doc["tasks"]))
        for t in doc["tasks"]:
            self.assertIn(t["kind"], tasks.MAX_TOKENS)
            for turn in t.get("turns", [t]):
                self.assertTrue(
                    t["kind"] in ("tool", "open") or {"any", "all", "test"} & {*turn}, t
                )
                self.assertTrue(tasks.attach(turn))

    def test_answers_that_differ_come_first(self):
        def results(*answers):
            ids = ("fact-france", "open-story")
            return {"results": [{"id": i, "ok": True, "answers": [a], "prompt_tokens": 9}
                                for i, a in zip(ids, answers, strict=True)]}  # fmt: skip

        text = tasks.side_by_side(results("Paris", "Once"), results("Paris", "One day"))
        self.assertIn("1 of 2", text)
        self.assertLess(text.index("## open-story"), text.index("## fact-france"))
        self.assertIn("> One day", text)


class Representative(unittest.TestCase):
    """Only whole conversations on a calibrated engine stand for the framework."""

    GRAPHS = {"route": "products", "sets": [{"tokens": 256}, {"tokens": 512}],
              "about": {"macos": "27.3", "prefill_s": {"agent": 3.0}}}  # fmt: skip
    ANE = {"route": "products", "sets": 2}

    def problems(self, graphs=GRAPHS, ane=ANE, macos="27.3", prefill=3.05, wanted=True):
        return run_eval.calibration_problems(graphs, ane, macos, {"agent": prefill}, wanted)

    def test_reasons(self):
        self.assertEqual(self.problems(), [])
        self.assertIn("never calibrated", self.problems(graphs=None)[0])
        self.assertIn("memory for 1 of 2", self.problems(ane=self.ANE | {"sets": 1})[0])
        self.assertIn("macOS", self.problems(macos="28.0")[0])
        self.assertIn("calibrate again", self.problems(prefill=3.4)[0])
        self.assertIn("on purpose", self.problems(wanted=False)[0])
        self.assertIn("not installed by", self.problems(graphs=self.GRAPHS | {"about": None})[0])


class Answers(unittest.TestCase):
    """What the answers say decides, not how similar the numbers are."""

    @staticmethod
    def results(*ok, ane=True):
        return {"ane": ane, "why_alone": "no memory",
                "results": [{"id": str(i), "ok": o, "answers": [str(o)], "prefills": [300]}
                            for i, o in enumerate(ok)]}  # fmt: skip

    def test_lost_tasks_fail_and_other_wording_does_not(self):
        alone = self.results(True, True, True, False)
        one = run_eval.judge_answers(self.results(False, True, True, True), alone, None)
        self.assertEqual((one["ok"], one["lost"], one["reworded"]), (True, ["0"], 2))
        two = run_eval.judge_answers(self.results(False, False, True, False), alone, None)
        self.assertFalse(two["ok"])
        self.assertFalse(run_eval.judge_answers(alone, alone, {"ok": False, "nll_change": 1})["ok"])
        self.assertIsNone(run_eval.judge_answers(alone, None, None)["ok"])

    def test_prefills_that_the_neural_engine_had_no_part_in_prove_nothing(self):
        many, few = self.results(*[True] * 8), self.results(*[True] * 7)
        self.assertEqual(run_eval.judge_answers(many, many, None, 200)["warnings"], [])
        self.assertIn("only 7 of 7", run_eval.judge_answers(few, few, None, 200)["warnings"][0])
        self.assertIn("only 0 of 8", run_eval.judge_answers(many, many, None, 301)["warnings"][0])

    def test_shares_from_where_the_measured_times_cross(self):
        curve = [[100, 200.0], [300, 200.0]]
        doc = {"alone_ms": [[100, 100.0], [500, 500.0]], "sets": [{"pass_ms": curve}]}
        self.assertEqual(run_eval.shares_from(doc), 201)
        self.assertIsNone(run_eval.shares_from(doc | {"sets": []}))

    def test_tasks_without_the_neural_engine_are_named(self):
        alone = self.results(True)
        found = run_eval.judge_answers(self.results(True, ane=False), alone, None)
        self.assertIn("no memory", found["warnings"][0])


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
        self.assertEqual((q["top1"], q["top1_reference"]), (0.75, "GPU"))

    def test_other_tokens_are_no_failure_but_worse_predictions_are(self) -> None:
        self.assertTrue(quality.judge([self.TEXT], {})["ok"])
        self.assertTrue(quality.judge([self.TEXT | {"nll_split": 1.02}], {})["ok"])
        self.assertFalse(quality.judge([self.TEXT | {"nll_split": 1.2}], {})["ok"])

    def test_products_have_no_figures_by_layer(self) -> None:
        text = {k: v for k, v in self.TEXT.items() if k not in ("layer_tokens", "close_tokens")}
        self.assertIsNone(quality.judge([text], {})["close"])

    def test_the_gpus_own_decode_is_reported_next_to_it(self) -> None:
        far, near = self.TEXT | {"kl": 4e-3}, {"tokens": 4, "same_top1": 4, "kl": 1e-3}
        q = quality.judge([far], {}, [near])
        self.assertEqual((q["kl"], q["kl_decode"], q["top1_decode"]), (4e-3, 1e-3, 1.0))


class Damage(unittest.TestCase):
    """How much of what is allowed a split uses up; the calibration plans with it."""

    TEXT = {"tokens": 1000, "same_top1": 998, "layer_tokens": 1000, "close_tokens": 940,
            "kl": 1e-4}  # fmt: skip
    DECODE = {"tokens": 1000, "same_top1": 990, "kl": 4e-4}

    def test_the_limit_that_is_used_up_most_counts(self) -> None:
        self.assertAlmostEqual(quality.damage([self.TEXT]), 6.0)  # 6% are not close, 1% may be
        close = self.TEXT | {"close_tokens": 1000}
        self.assertAlmostEqual(quality.damage([close]), 0.2)

    def test_as_close_as_the_gpus_own_decode_will_do_instead(self) -> None:
        self.assertAlmostEqual(quality.damage([self.TEXT], [self.DECODE]), 0.5)
        far = self.TEXT | {"kl": 16e-4}
        self.assertAlmostEqual(quality.damage([far], [self.DECODE]), 2.0)

    def test_nothing_makes_up_for_other_tokens(self) -> None:
        other = self.TEXT | {"same_top1": 970}
        self.assertAlmostEqual(quality.damage([other], [self.DECODE]), 3.0)


class Texts(unittest.TestCase):
    """What is judged must not be what was tuned for."""

    def test_the_sets_share_no_file(self) -> None:
        cases = tomllib.loads((texts.GOLDEN / "qwen3-cases.toml").read_text())["case"]
        judged = {c.get("path") for c in cases}
        self.assertFalse(set(texts.FAMILIAR) & set(texts.SPOKEN))
        self.assertFalse(judged & {*texts.FAMILIAR, *texts.SPOKEN})

    def test_tokens_are_those_that_hf_has_run(self) -> None:
        sdx = sydrix_home() / "models" / "qwen3-0.6b" / "q4_k_m.sdx"
        dumps = quality.DUMPS / "qwen3-0.6b-q4_k_m"
        if not sdx.is_file() or not dumps.is_dir():
            self.skipTest("needs qwen3-0.6b and scripts/dev golden")
        self.assertEqual(texts.judged(sdx), quality._read(dumps, "tokens"))

    def test_short_prompts_may_be_left_to_the_gpu(self) -> None:
        def conv(route, *ane_s):
            return {"ane": {"route": route}, "rounds": [{"turns": [{"ane_s": s} for s in ane_s]}]}

        chat, agent = conv("products", 0.0, 0.0), conv("products", 0.0, 1.5)
        self.assertTrue(analyze.graphs_used({"chat": chat, "agent": agent}))
        self.assertFalse(analyze.graphs_used({"chat": chat}))
        lost = conv("none", 1.5, 0.0)  # an error on the way: the GPU went on alone
        self.assertFalse(analyze.graphs_used({"agent": agent, "long": lost}))

    def test_only_mixtures_need_real_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dense = [{"ffn": {"kind": "dense_swiglu"}}]
            for layers in (dense, {"pattern": dense, "repeat": 2}):  # both forms of the header
                data = json.dumps({"arch": {"layers": layers}}).encode()
                sdx = Path(tmp) / "m.sdx"
                sdx.write_bytes(struct.pack("<4sIQ", b"SYDX", 1, len(data)) + data)
                self.assertEqual(texts.words_option(sdx, Path(tmp)), [])


if __name__ == "__main__":
    unittest.main()
