import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import calibrate_products as c
import fake_sdx
from pass_plan import Variant

SHAPES = SimpleNamespace(
    hidden=2304, experts=(2304, 896), calls=c.CALLS, products=[(5120, 2304), (2304, 4096)],
    shrink=4, busiest={512: [0.5] * 64}, side={n: 0 for n in c.SIZES},
)  # fmt: skip
DENSE = SimpleNamespace(**vars(SHAPES) | {"experts": None, "calls": (0,)})


def calibration() -> c.Calibration:
    run = c.Calibration.__new__(c.Calibration)
    run.shapes, run.graph_bytes = SHAPES, 0
    run.sections = {"moe": {"sort_min_rows": 9}}
    run.scratch = Path(tempfile.mkdtemp())
    run.sdx_path, run.record = Path("m/q4.sdx"), {"model": "m"}
    run.graphs = run.scratch / "graphs"
    run.graphs.mkdir()
    run.build = lambda g: (run.graphs / g["file"]).mkdir(exist_ok=True)
    return run


def turns(wall_s: float) -> list[dict]:
    return [{"wall_s": wall_s / 2, "prefill_s": wall_s / 4}] * 2


class Memory(unittest.TestCase):
    def test_the_big_matrices_of_any_model_get_graphs(self):
        # By the work they make in all layers; what is under a tenth of it is too little.
        self.assertEqual(
            c.big_products(fake_sdx.qwen35()),
            [(18432, 2560), (16448, 2560), (2560, 9216)],
        )
        self.assertEqual(
            c.big_products(fake_sdx.nemotron()),
            [(17504, 3136), (12544, 3136), (3136, 12544), (3136, 7680)],
        )

    def test_matrices_that_do_not_fit_a_tensor_are_cut_into_blocks(self):
        self.assertEqual([c.groups_of(n) for n in (2560, 12544, 16384, 16385, 17504, 18432)],
                         [1, 1, 1, 2, 2, 2])  # fmt: skip
        products = [(18432, 2560), (2560, 9216)]
        shapes = SimpleNamespace(**vars(DENSE) | {"products": products})
        found = {g["rows"]: g for g in c.graphs_of(Variant(256, 0, 0, 2), shapes)}
        self.assertEqual(found[18432]["groups"], 2)
        self.assertNotIn("groups", found[2560])
        # Two blocks of 9216 rows, each with its own copy of x.
        weights, rest = c.surfaces_of(found[18432])
        self.assertEqual(weights, c.surface(2, 9216, 2560, 1) + c.surface(2, 9216, 1, 2))
        self.assertEqual(rest, c.surface(2, 2560, 256, 2) + c.surface(2, 9216, 256, 2))
        # A last block that is short is padded.
        odd = {"kind": "product", "rows": 16385, "cols": 64, "tokens": 64, "groups": 2}
        weights = c.surface(2, 8193, 64, 1) + c.surface(2, 8193, 1, 2)
        self.assertEqual(c.surfaces_of(odd)[0], weights)

    def test_a_graph_may_have_the_first_rows_only(self):
        products = [(18432, 2560), (100, 9216)]
        shapes = SimpleNamespace(**vars(DENSE) | {"products": products})
        big, small = c.graphs_of(Variant(256, 0, 0, 2, 5), shapes)
        self.assertEqual((big["rows"], big["of"]), (11520, 18432))
        self.assertNotIn("groups", big)  # these fit one tensor
        self.assertEqual((small["rows"], small["of"]), (64, 100))  # whole tiles
        self.assertNotIn("of", c.graphs_of(Variant(256, 0, 0, 2), shapes)[0])
        self.assertEqual([c.rows_for(100, n) for n in (4, 6, 8)], [64, 100, 100])

    def test_a_graph_of_the_same_file_for_another_matrix_is_loaded_again(self):
        # Rows that are cut to a tile have the same count for 18432 and 18400, and so the same file.
        products = [(18432, 2560), (18400, 2560)]
        shapes = SimpleNamespace(**vars(DENSE) | {"products": products})
        run, v = calibration(), Variant(256, 0, 0, 2, 7)
        run.shapes = shapes
        graphs = c.graphs_of(v, shapes)
        self.assertEqual(graphs[0]["file"], graphs[1]["file"])
        self.assertEqual([g["of"] for g in graphs], [18432, 18400])
        weights, rest = c.surfaces_of(graphs[0])
        self.assertEqual(run.bytes_of([v]), 2 * (weights + 2 * rest))
        # A set of smaller chunks brings its activations only: the weights are lent by the first.
        small = replace(v, tokens=128)
        smaller = c.surfaces_of(c.graphs_of(small, shapes)[0])[1]
        self.assertEqual(run.bytes_of([v, small]), run.bytes_of([v]) + 2 * (2 * smaller))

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
        root = run.artifact("x", [Variant(256, 2, 4, 2)])
        folder = root / "ane" / "q4" / "coreml-8bit"
        schedule = json.loads((root / "q4.schedule.json").read_text())
        self.assertEqual(schedule["sections"], run.sections)  # the GPU works as it will later
        doc = schedule["neural_engine"]
        found = doc["sets"][0]
        self.assertEqual((found["tokens"], found["experts_head"]), (256, 4))
        self.assertEqual(found["pass_ms"][-1][0], 512)
        self.assertLess(found["pass_ms"][-1][1], doc["alone_ms"][0][1])
        for g in found["graphs"]:
            self.assertTrue((folder / g["file"]).is_dir())
        self.assertEqual({g["kind"] for g in found["graphs"]}, {"product", "experts"})
        self.assertEqual((doc["weight_bits"], doc["context_ms"], found["context_ms"]), (8, 0, 0))


class Graph(unittest.TestCase):
    def test_blocks_are_one_matrix_below_the_other(self):
        whole = c.weightless.product_shapes(2560, 9216, 256)
        self.assertEqual(whole["w"], (1, 1, 2560, 9216))
        self.assertEqual((whole["x"], whole["y"]), ((1, 1, 9216, 256), (1, 1, 2560, 256)))
        cut = c.weightless.product_shapes(18432, 2560, 512, 2)
        self.assertEqual(cut["w"], (1, 2, 9216, 2560))
        self.assertEqual(cut["w_scale"], (1, 2, 9216, 1))
        self.assertEqual((cut["x"], cut["y"]), ((1, 2, 2560, 512), (1, 2, 9216, 512)))
        self.assertEqual(c.weightless.product_shapes(16385, 64, 64, 2)["y"], (1, 2, 8193, 64))


class Dense(unittest.TestCase):
    def test_a_model_without_experts_has_graphs_for_matrices_only(self):
        run = calibration()
        run.shapes = DENSE
        root = run.artifact("x", [Variant(256, 0, 0, 2)])
        doc = json.loads((root / "q4.schedule.json").read_text())["neural_engine"]
        found = doc["sets"][0]
        self.assertEqual({g["kind"] for g in found["graphs"]}, {"product"})
        self.assertEqual(found["experts_head"], 0)

    def measured(self, two_matrices: float, most_tokens: int = 1024,
                 for_one: int = 5) -> list[Variant]:  # fmt: skip
        """What is timed when one matrix takes a pass of two chunks 0.9 of the time of the GPU
        alone, two take `two_matrices`, 7/8 of the rows are best for it, but `for_one` eighths for
        one chunk, and there is memory for chunks of `most_tokens`."""
        run, timed = calibration(), []
        run.shapes = DENSE
        run.alone_runs, run.engine, run.ratios = [], SimpleNamespace(seconds=lambda *_: [{}]), {}

        def time(variants):
            timed.extend(variants)
            for v in variants:
                pair = 0.9 if v.products == 1 else two_matrices
                if v.tokens <= most_tokens:
                    run.ratios[v] = {v.tokens: 0.8 + 0.1 * abs(v.eighths - for_one),
                                     2 * v.tokens: pair + 0.1 * abs(v.eighths - 7)}  # fmt: skip

        run.time, run.choose = time, lambda *_: []
        run.measure([256, 512, 1024], [512], 0)
        return timed

    def test_what_to_hand_over_is_found_on_one_size(self):
        for two_matrices, best in ((0.6, 2), (1.2, 1), (0.895, 1)):  # the last: not worth a graph
            timed = self.measured(two_matrices)
            self.assertEqual({(v.calls, v.head) for v in timed}, {(0, 0)})
            found = [(v.products, v.eighths) for v in timed if v.tokens == 512]
            # How many matrices, then how much of them: less for one chunk, more for two.
            self.assertEqual(found, [(1, 6), (2, 6), (1, 4), (1, 5), (best, 7), (best, 8)])
            others = [(v.tokens, v.products, v.eighths) for v in timed if v.tokens != 512]
            self.assertEqual(others, [(256, 1, 5), (256, best, 7), (1024, 1, 5), (1024, best, 7)])

    def test_a_fast_gpu_keeps_most_of_a_matrix(self):
        timed = self.measured(0.6, for_one=2)
        self.assertEqual([v.eighths for v in timed if v.tokens == 512], [6, 6, 4, 5, 7, 8, 3, 2, 1])
        self.assertIn(Variant(1024, 0, 0, 1, 2), timed)

    def test_without_memory_for_a_size_another_one_tells(self):
        timed = self.measured(0.6, most_tokens=256)
        self.assertEqual([v.tokens for v in timed], [512] * 2 + [256] * 6 + [1024] * 2)
        self.assertEqual(len(self.measured(0.6, most_tokens=0)), 6)  # nowhere: no more is tried

    def test_a_model_with_nothing_to_hand_over_is_refused(self):
        with self.assertRaises(SystemExit):
            c.Shapes(fake_sdx.sdx(64, [{"mixer": {"kind": "gqa"}}], []))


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
