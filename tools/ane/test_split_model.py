"""python -m unittest discover -s tools/ane"""

import unittest

from calibrate import pays_from
from split_model import Ffn, Machine, Sample, SplitModel, choose, fit

MACHINE = Machine(
    gpu_flops=5.6e12,
    gpu_bandwidth=190e9,
    ane_flops=8.7e12,
    ane_bandwidth=59e9,
    shared_bandwidth=180e9,
    ane_call_s=50e-6,
    submit_s=140e-6,
)
FFN = Ffn(
    hidden=2048,
    inter=6144,
    layers=27,
    all_layers=28,
    tokens=256,
    gpu_bytes_per_weight=0.6,
    ane_bytes_per_weight=1.0,
)
CANDIDATES = list(range(256, 6144, 256))
LONG = (2048,)  # nothing but chunks that take turns
MIXED = (1187, 143, 612, 87, 331)


def machine_that_is(truth: SplitModel, prompts=LONG):
    """Stands in for the engine: answers with the times of `truth`."""

    def measure(units: int) -> Sample:
        measure.calls.append(units)
        total = truth.total_s(units, prompts)
        return Sample(units, truth.chunk_s(units), total, truth.ane_s(units))

    measure.calls = []
    return measure


class SplitModelTest(unittest.TestCase):
    def test_optimum_is_where_both_units_finish_together(self):
        model = SplitModel(MACHINE, FFN, gpu_efficiency=0.7, ane_efficiency=0.6)
        best = model.best_units(CANDIDATES, LONG)
        for neighbour in (best - 256, best + 256):
            self.assertGreaterEqual(model.chunk_s(neighbour), model.chunk_s(best))

    def test_attention_leaves_more_of_the_ffn_to_the_neural_engine(self):
        light = SplitModel(MACHINE, FFN, 0.0, gpu_efficiency=0.7, ane_efficiency=0.6)
        heavy = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.6)
        self.assertGreater(heavy.best_units(CANDIDATES, LONG), light.best_units(CANDIDATES, LONG))

    def test_a_pass_of_two_whole_chunks_takes_as_long_as_two_chunks(self):
        model = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.6)
        for units in (0, 2048, 4096):
            self.assertAlmostEqual(model.pass_s(units, 512), 2 * model.chunk_s(units))

    def test_short_passes_ask_for_fewer_units(self):
        model = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.6)
        self.assertLess(model.best_units(CANDIDATES, (256,)), model.best_units(CANDIDATES, LONG))

    def test_a_short_rest_costs_what_it_costs_the_gpu(self):
        model = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.6)
        rest = model.prompt_s(4096, 520) - model.prompt_s(4096, 512)
        self.assertAlmostEqual(rest, model.pass_s(0, 8))

    def test_fit_recovers_the_parameters(self):
        truth = SplitModel(MACHINE, FFN, 0.07, gpu_efficiency=0.75, ane_efficiency=0.85)
        samples = [Sample(u, truth.chunk_s(u), 0.0, truth.ane_s(u)) for u in (0, 2816, 4096)]
        model = fit(MACHINE, FFN, samples)
        self.assertAlmostEqual(model.gpu_efficiency, 0.75, places=2)
        self.assertAlmostEqual(model.ane_efficiency, 0.85, places=2)
        self.assertAlmostEqual(model.fixed_s, 0.07, places=3)

    def test_search_finds_the_optimum_far_from_the_prior(self):
        for gpu, ane in ((0.75, 0.9), (0.5, 0.9), (0.9, 0.2), (0.7, 0.4)):
            for prompts in (LONG, MIXED):
                with self.subTest(gpu=gpu, ane=ane, prompts=prompts):
                    truth = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=gpu, ane_efficiency=ane)
                    measure = machine_that_is(truth, prompts)
                    choice = choose(MACHINE, FFN, CANDIDATES, prompts, measure)
                    best = truth.total_s(truth.best_units(CANDIDATES, prompts), prompts)
                    self.assertLess(truth.total_s(choice.units, prompts), 1.03 * best)
                    self.assertLessEqual(len(measure.calls), 7)

    def test_nothing_is_split_when_it_does_not_pay(self):
        truth = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.01)
        choice = choose(MACHINE, FFN, CANDIDATES, LONG, machine_that_is(truth))
        self.assertEqual(choice.units, 0)


class PaysFrom(unittest.TestCase):
    SAVED = {32: -0.02, 64: 0.01, 128: -0.01, 256: 0.04, 512: 0.2}

    def test_smallest_prompt_from_which_on_sharing_always_pays(self):
        self.assertEqual(pays_from(self.SAVED, 0.0, 999), 256)
        self.assertEqual(pays_from(self.SAVED, 0.1, 999), 512)
        self.assertEqual(pays_from(self.SAVED, 0.3, 999), 999)


if __name__ == "__main__":
    unittest.main()
