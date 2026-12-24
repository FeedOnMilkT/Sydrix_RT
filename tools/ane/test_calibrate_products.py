import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import calibrate_products as c
from pass_plan import Variant

SHAPES = SimpleNamespace(hidden=2304, inter=896, products=[(5120, 2304), (2304, 4096)])


def calibration() -> c.Calibration:
    run = c.Calibration.__new__(c.Calibration)
    run.shapes, run.graph_bytes = SHAPES, 0
    run.scratch = Path(tempfile.mkdtemp())
    run.sdx_path, run.record = Path("m/q4.sdx"), {"model": "m"}
    run.graphs = run.scratch / "graphs"
    run.graphs.mkdir()
    run.build = lambda g: (run.graphs / g["file"]).mkdir(exist_ok=True)
    return run


def turns(wall_s: float) -> list[dict]:
    return [{"wall_s": wall_s / 2, "prefill_s": wall_s / 4}] * 2


class Memory(unittest.TestCase):
    def test_sets_share_weights_but_not_activations(self):
        run = calibration()
        small, large = Variant(256, 1, 6), Variant(512, 2, 6)
        weights = 2 * (5120 * 2304 + 2304 * 4096 + 2 * 4 * 3 * 2304 * 896)
        both = run.bytes_of([small, large])
        self.assertGreater(both, weights)
        self.assertLess(both, 1.7 * weights)
        self.assertLess(both, run.bytes_of([small]) + run.bytes_of([large]) - 0.4 * weights)
        self.assertEqual(run.bytes_of([large, Variant(512, 1, 4)]), run.bytes_of([large]))
        self.assertEqual(run.bytes_of([]), 0)

    def test_conversations_without_room_are_left_out_and_named(self):
        run = calibration()
        run.say = lambda _: None

        def room(context, headroom):
            self.assertTrue(headroom)  # the engine lets them take it
            if context > 5000:
                raise c.NoMemory("at most 5000 positions fit")
            return 10_000 - context

        run.engine = SimpleNamespace(room=room)
        plays = {"long": {"turns": [[6000, 100]]}, "agent": {"turns": [[3000, 100], [800, 100, 2]]},
                 "chat": {"turns": [[100, 600]]}}  # fmt: skip
        fit, left = run.fitting({"scenarios": plays})
        self.assertEqual((sorted(fit["scenarios"]), left), (["agent", "chat"], 6000))
        self.assertEqual(run.record["left_out"], ["long"])
        with self.assertRaises(c.NoMemory):
            run.fitting({"scenarios": {"long": plays["long"]}})

    def test_every_graph_counts_once(self):
        run = calibration()
        sets = [Variant(256, 1, 6), Variant(256, 2, 6), Variant(512, 2, 6)]
        without = run.bytes_of(sets)
        run.graph_bytes = 100
        self.assertEqual(run.bytes_of(sets) - without, 6 * 100)


class Artifact(unittest.TestCase):
    def test_a_candidate_takes_every_pass_that_its_graphs_hold(self):
        run = calibration()
        folder = run.artifact("x", [Variant(256, 2, 4)]) / "ane" / "q4" / "coreml-8bit"
        doc = json.loads((folder / "products.json").read_text())
        found = doc["sets"][0]
        self.assertEqual((found["tokens"], found["experts_head"]), (256, 4))
        self.assertEqual(found["pass_ms"][-1][0], 512)
        self.assertLess(found["pass_ms"][-1][1], doc["alone_ms"][0][1])
        for g in found["graphs"]:
            self.assertTrue((folder / g["file"]).is_dir())
        self.assertEqual({g["kind"] for g in found["graphs"]}, {"product", "experts"})
        self.assertEqual((doc["version"], doc["context_ms"], found["context_ms"]), (3, 0.0, 0.0))


class Verdict(unittest.TestCase):
    def test_whole_conversations_decide(self):
        faster = {"agent": [[turns(10), turns(10.2)], [turns(9), turns(9.1)]],
                  "chat": [[turns(5)], [turns(5.05)]]}  # fmt: skip
        found = c.verdict(faster)
        self.assertTrue(found["faster"])
        self.assertAlmostEqual(found["saved"], 1 - (9.05 + 5.05) / (10.1 + 5))
        self.assertAlmostEqual(found["conversations"]["agent"]["prefill_s"]["alone"], 5.05)

    def test_what_a_longer_context_adds(self):
        def turn(context: int, prefill_s: float) -> dict:
            return {"prompt": 1000, "context": context, "prefill_s": prefill_s}

        rounds = [[turn(10, 1.0), turn(4010, 1.2), turn(5010, 1.25)]] * 2
        self.assertAlmostEqual(c.slope(rounds), 50.0)
        self.assertEqual(c.slope([[turn(10, 1.0), turn(4010, 0.9)]]), 0.0)

    def test_none_may_get_slower_and_noise_is_no_gain(self):
        slower_chat = {"agent": [[turns(10)], [turns(8)]], "chat": [[turns(5)], [turns(5.2)]]}
        self.assertFalse(c.verdict(slower_chat)["faster"])
        self.assertFalse(c.verdict({"agent": [[turns(10)], [turns(9.95)]]})["faster"])


class Times(unittest.TestCase):
    def test_the_gpu_alone_of_all_runs(self):
        runs = [{64: {"all_s": [0.1, 0.3]}}, {64: {"all_s": [0.2]}, 32: {"all_s": [0.05]}}]
        self.assertEqual(list(c.merged_alone(runs)), [32, 64])
        self.assertAlmostEqual(c.merged_alone(runs)[64], 200.0)


if __name__ == "__main__":
    unittest.main()
