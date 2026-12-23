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


def machine_that_is(truth: SplitModel):
    """Stands in for the engine: answers with the times of `truth`."""

    def measure(units: int) -> Sample:
        measure.calls.append(units)
        return Sample(units, truth.chunk_s(units), truth.ane_s(units))

    measure.calls = []
    return measure


class SplitModelTest(unittest.TestCase):
    def test_optimum_is_where_both_units_finish_together(self):
        model = SplitModel(MACHINE, FFN, gpu_efficiency=0.7, ane_efficiency=0.6)
        best = model.best_units(CANDIDATES)
        for neighbour in (best - 256, best + 256):
            self.assertGreaterEqual(model.chunk_s(neighbour), model.chunk_s(best))

    def test_attention_leaves_more_of_the_ffn_to_the_neural_engine(self):
        light = SplitModel(MACHINE, FFN, 0.0, gpu_efficiency=0.7, ane_efficiency=0.6)
        heavy = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.6)
        self.assertGreater(heavy.best_units(CANDIDATES), light.best_units(CANDIDATES))

    def test_fit_recovers_the_parameters(self):
        truth = SplitModel(MACHINE, FFN, 0.07, gpu_efficiency=0.75, ane_efficiency=0.85)
        samples = [Sample(u, truth.chunk_s(u), truth.ane_s(u)) for u in (0, 2816, 4096)]
        model = fit(MACHINE, FFN, samples)
        self.assertAlmostEqual(model.gpu_efficiency, 0.75, places=2)
        self.assertAlmostEqual(model.ane_efficiency, 0.85, places=2)
        self.assertAlmostEqual(model.fixed_s, 0.07, places=3)

    def test_search_finds_the_optimum_far_from_the_prior(self):
        for gpu, ane in ((0.75, 0.9), (0.5, 0.9), (0.9, 0.2), (0.7, 0.4)):
            with self.subTest(gpu=gpu, ane=ane):
                truth = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=gpu, ane_efficiency=ane)
                measure = machine_that_is(truth)
                choice = choose(MACHINE, FFN, CANDIDATES, measure, lambda _: True)
                best = truth.chunk_s(truth.best_units(CANDIDATES))
                self.assertLess(truth.chunk_s(choice.units), 1.03 * best)
                self.assertLessEqual(len(measure.calls), 7)

    def test_nothing_is_split_when_it_does_not_pay(self):
        truth = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.01)
        choice = choose(MACHINE, FFN, CANDIDATES, machine_that_is(truth), lambda _: True)
        self.assertEqual(choice.units, 0)

    def test_an_inaccurate_share_gives_way_to_the_largest_accurate_one(self):
        truth = SplitModel(MACHINE, FFN, 0.05, gpu_efficiency=0.7, ane_efficiency=0.9)
        fastest = choose(MACHINE, FFN, CANDIDATES, machine_that_is(truth), lambda _: True).units
        limit = fastest - 700
        measure = machine_that_is(truth)
        choice = choose(MACHINE, FFN, CANDIDATES, measure, lambda units: units <= limit)
        self.assertLessEqual(choice.units, limit)
        self.assertGreater(choice.units, limit - 512)  # one step of the search
        self.assertIn(choice.units, measure.calls)  # never installed without being timed
        none = choose(MACHINE, FFN, CANDIDATES, machine_that_is(truth), lambda _: False)
        self.assertEqual(none.units, 0)


class PaysFrom(unittest.TestCase):
    SAVED = {32: -0.02, 64: 0.01, 128: -0.01, 256: 0.04, 512: 0.2}

    def test_smallest_prompt_from_which_on_sharing_always_pays(self):
        self.assertEqual(pays_from(self.SAVED, 0.0, 999), 256)
        self.assertEqual(pays_from(self.SAVED, 0.1, 999), 512)
        self.assertEqual(pays_from(self.SAVED, 0.3, 999), 999)


if __name__ == "__main__":
    unittest.main()
