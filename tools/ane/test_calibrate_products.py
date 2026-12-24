import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import calibrate_products as c
from pass_plan import Variant

MATRICES = [  # the mixers of a hybrid model, a matrix in two parts among them
    {"name": "layers.0.attn.proj.part0", "dtype": "q4_k", "shape": [8208, 1536]},
    {"name": "layers.0.attn.proj.part1", "dtype": "q6_k", "shape": [2048, 1536]},
    {"name": "layers.0.attn.o", "dtype": "q4_k", "shape": [1536, 2048]},
    {"name": "layers.0.attn.conv", "dtype": "f32", "shape": [6144, 4]},
    {"name": "layers.0.attn.o_norm", "dtype": "f32", "shape": [128]},
    {"name": "layers.0.ffn.gate_up", "dtype": "q4_k", "shape": [9216, 1536]},
    {"name": "layers.1.attn.down", "dtype": "q4_k", "shape": [848, 1536]},
    {"name": "layers.1.attn.o", "dtype": "q4_k", "shape": [1536, 2048]},
    {"name": "lm_head", "dtype": "q6_k", "shape": [157184, 1536]},
]
SHAPES = SimpleNamespace(
    hidden=2304, inter=896, products=[(5120, 2304), (2304, 4096)], shrink=4,
    busiest={512: [0.5] * 64}, side={n: 0 for n in c.SIZES},
)  # fmt: skip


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
    def test_the_big_matrices_of_any_mixer_get_graphs(self):
        self.assertEqual(c.big_products(MATRICES), [(10256, 1536), (1536, 2048)])

    def test_sets_share_weights_but_not_activations(self):
        run = calibration()
        small, large = Variant(256, 1, 6, 2), Variant(512, 2, 6, 2)
        products = 5120 * 2304 + 2304 * 4096  # the chunks of a pass share these
        experts = 2 * c.EXPERTS * 3 * 2304 * 896  # but each has its own for every call
        both = run.bytes_of([small, large])
        self.assertGreater(run.bytes_of([large]), products + 2 * experts)
        self.assertLess(run.bytes_of([large]), 1.7 * (products + 2 * experts))
        # Next to the large set the small one brings no weights.
        self.assertLess(both - run.bytes_of([large]), run.bytes_of([small]) - products - experts)
        self.assertEqual(run.bytes_of([large, Variant(512, 1, 4, 2)]), run.bytes_of([large]))
        self.assertEqual(run.bytes_of([]), 0)

    def test_the_second_chunk_is_part_of_it(self):
        run = calibration()
        small, large = Variant(256, 1, 6, 2), Variant(512, 2, 6, 2)
        without = run.bytes_of([small, large])
        run.shapes = SimpleNamespace(**vars(SHAPES) | {"side": {256: 10, 512: 1000}})
        self.assertEqual(run.bytes_of([small, large]) - without, 1000)

    def test_experts_get_the_rows_that_they_need(self):
        ling = {512: [1.0, 0.66, 0.54, 0.46, 0.4, 0.36, 0.32, 0.29], 1024: [1.0, 0.0, 0.0, 0.0]}
        self.assertEqual(c.expert_rows(ling, 512, 8), 256)
        self.assertEqual(c.expert_rows(ling, 512, 4), 320)  # the busier ones
        self.assertEqual(c.expert_rows(ling, 1024, 4), 256)
        self.assertEqual(c.expert_rows({512: [1.0] * 4}, 128, 4), 128)  # never more than there are
        self.assertEqual(c.expert_rows({512: [0.01] * 4}, 128, 4), 64)

    def test_results_are_shrunk_no_more_than_it_takes(self):
        self.assertEqual([c.weightless.shrink_for(x) for x in (0.0, 30.0, 4000.0, 5000.0, 4e6)],
                         [1, 1, 1, 2, 1024])  # fmt: skip

    def test_a_matrix_left_to_the_gpu_takes_no_memory(self):
        run = calibration()
        both, one = Variant(512, 2, 6, 2), Variant(512, 2, 6, 1)
        self.assertEqual([g["rows"] for g in c.graphs_of(one, SHAPES) if g["kind"] == "product"],
                         [5120])  # fmt: skip
        self.assertGreater(run.bytes_of([both]) - run.bytes_of([one]), 2304 * 4096)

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
        sets = [Variant(256, 1, 6, 2), Variant(256, 2, 6, 2), Variant(512, 2, 6, 2)]
        without = run.bytes_of(sets)
        run.graph_bytes = 100
        self.assertEqual(run.bytes_of(sets) - without, 6 * 100)


class Candidates(unittest.TestCase):
    def test_whether_a_matrix_stays_with_the_gpu_is_measured(self):
        run, timed = calibration(), []
        run.alone_runs, run.engine = [], SimpleNamespace(seconds=lambda *_: [{}])
        run.time = timed.extend
        # One matrix is better than two here, whatever else is tried.
        run.choose = lambda *_: [
            c.Timed(min((v for v in timed if v.calls == 2), key=lambda v: v.products), {512: 1.0})
        ]
        run.measure([512], [512], 0)
        self.assertEqual({v.products for v in timed if v.head == c.HEAD}, {1, 2})
        self.assertEqual({v.products for v in timed if v.head != c.HEAD}, {1})


class Artifact(unittest.TestCase):
    def test_a_candidate_takes_every_pass_that_its_graphs_hold(self):
        run = calibration()
        folder = run.artifact("x", [Variant(256, 2, 4, 2)]) / "ane" / "q4" / "coreml-8bit"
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
