import itertools
import unittest
from dataclasses import replace

from pass_plan import Plans, Timed, Variant, around, at, choose, paired

ALONE = {100: 130.0, 500: 610.0, 1000: 1210.0}


def timed(tokens: int, fixed: float, calls: int = 2) -> Timed:
    return Timed(Variant(tokens, calls, 6, 2), {n: fixed + 0.4 * n for n in (tokens, 2 * tokens)})


SETS = [timed(128, 100), timed(256, 180), timed(512, 330)]


class Curves(unittest.TestCase):
    def test_lines_between_and_beyond_the_measurements(self):
        self.assertAlmostEqual(at(ALONE, 300), 370.0)
        self.assertAlmostEqual(at(ALONE, 1500), 1810.0)
        self.assertAlmostEqual(at({200: 100.0}, 300), 150.0)
        self.assertEqual(at({100: 10.0, 200: 200.0}, 1), 0.0)  # never negative

    def test_a_slow_spell_of_the_machine_does_not_count(self):
        self.assertAlmostEqual(paired([1.0, 2.0, 1.0], [0.5, 1.0, 0.5]), 0.5)


class Planned(unittest.TestCase):
    def test_no_plan_is_better(self):
        plans = Plans(ALONE, SETS)
        for n in (60, 250, 700, 1187):
            best = at(ALONE, n)
            for count in (1, 2, 3):
                for sets in itertools.product(SETS, repeat=count):
                    reach = [range(s.variant.tokens, 2 * s.variant.tokens + 1, 64) for s in sets]
                    for passes in itertools.product(*reach):
                        rest = n - sum(passes)
                        spent = sum(at(s.ms, p) for s, p in zip(sets, passes, strict=True))
                        if rest >= 0:
                            best = min(best, spent + (at(ALONE, rest) if rest else 0.0))
                        last = n - sum(passes[:-1])
                        if min(sets[-1].ms) <= last <= max(sets[-1].ms):
                            spent += at(sets[-1].ms, last) - at(sets[-1].ms, passes[-1])
                            best = min(best, spent)
            self.assertAlmostEqual(plans.ms(n), best, msg=str(n))

    def test_a_longer_context_costs_the_later_passes_more(self):
        deep = [replace(s, context_ms=100.0) for s in SETS]
        plans = Plans(ALONE, deep, context_ms=40.0)
        self.assertAlmostEqual(plans.ms(250), 200.0)  # shared
        self.assertAlmostEqual(plans.ms(250, 9000), at(ALONE, 250) + 90.0)  # alone
        both = 2 * (330 + 0.4 * 1024) + 100e-6 * 1024 * (3000 + 4024)
        self.assertAlmostEqual(plans.ms(2048, 3000), both)
        self.assertEqual(plans.ms(2048, 3000), plans.ms(2048, 3000))

    def test_without_sets_the_gpu_does_it_all(self):
        self.assertEqual(Plans(ALONE, []).ms(700), at(ALONE, 700))


class Choose(unittest.TestCase):
    prompts = around([60, 250, 700, 1187])

    def pick(self, memory: int, worth: float = 0.0, candidates=SETS):
        return choose(ALONE, candidates, self.prompts, lambda v: 10 * len(v), memory, worth)

    def test_everything_that_helps_when_nothing_is_scarce(self):
        self.assertEqual([s.variant.tokens for s in self.pick(1000)], [128, 256, 512])

    def test_as_good_as_the_best_subset_that_fits(self):
        def total(sets):
            return sum(Plans(ALONE, sets).ms(n) for n in self.prompts)

        for count in (1, 2):
            best = min(total(s) for s in itertools.combinations(SETS, count))
            self.assertAlmostEqual(total(self.pick(10 * count)), best)

    def test_sets_that_are_not_worth_it_are_left_out(self):
        self.assertEqual(self.pick(1000, worth=1.0), [])
        self.assertEqual(self.pick(1000, candidates=[timed(512, 5000)]), [])
        twin = timed(512, 330.5, calls=1)
        self.assertNotIn(twin, self.pick(1000, 0.001, [*SETS, twin]))


if __name__ == "__main__":
    unittest.main()
