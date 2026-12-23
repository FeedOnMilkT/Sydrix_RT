import itertools
import random
import unittest

from build_graphs import Want
from plan import Candidate, Option, choose, evenly, fixed_and_factor


def candidate(layer: int, saved: float, cost: float, size: int = 10) -> Candidate:
    exact = Option((8, 4), saved * 0.8, size * 3 // 2, cost / 7)
    return Candidate(Want("qkv", layer), (Option((8,), saved, size, cost), exact))


def totals(choices):
    return (
        sum(c.option.saved_s for c in choices),
        sum(c.option.size for c in choices),
        sum(c.option.cost for c in choices),
    )


class Locked(unittest.TestCase):
    def test_a_line_through_two_measurements(self):
        fixed, factor = fixed_and_factor((100, 800), (300, 1200))
        self.assertEqual((fixed, factor), (600, 2.0))

    def test_noise_never_makes_graphs_smaller_than_their_weights(self):
        self.assertEqual(fixed_and_factor((100, 130), (300, 310)), (10, 1.0))
        self.assertEqual(fixed_and_factor((100, 90), (100, 90)), (0, 1.0))

    def test_a_sample_comes_from_all_over(self):
        self.assertEqual(evenly(list(range(9)), 3), [1, 4, 7])
        self.assertEqual(evenly([1, 2], 5), [1, 2])


class Choose(unittest.TestCase):
    def test_everything_in_8_bits_when_nothing_is_scarce(self):
        chosen = choose([candidate(i, 1.0, 0.01) for i in range(5)], 1000, 1.0)
        self.assertEqual([c.option.bits for c in chosen], [(8,)] * 5)

    def test_sensitive_graphs_get_the_second_table_and_the_worst_are_left_out(self):
        costs = {0: 9.0, 1: 0.9, 2: 0.05, 3: 0.01}
        chosen = choose([candidate(i, 1.0, c) for i, c in costs.items()], 1000, 0.3)
        bits = {c.candidate.want.layer: c.option.bits for c in chosen}
        self.assertEqual(bits, {1: (8, 4), 2: (8,), 3: (8,)})

    def test_graphs_that_save_nothing_are_never_taken(self):
        self.assertEqual(choose([candidate(0, 0.0, 0.0), candidate(1, -1.0, 0.0)], 1000, 1.0), [])

    def test_limits_hold_and_the_result_is_close_to_the_best_possible(self):
        rng = random.Random(0)
        for _ in range(20):
            graphs = [
                candidate(i, rng.uniform(0.2, 1.0), rng.uniform(0, 1) ** 3, rng.choice((6, 12)))
                for i in range(8)
            ]
            memory, accuracy = rng.randint(30, 80), rng.uniform(0.05, 0.6)
            best = 0.0
            for picks in itertools.product((None, 0, 1), repeat=len(graphs)):
                taken = [
                    (g, g.options[p]) for g, p in zip(graphs, picks, strict=True) if p is not None
                ]
                if (
                    sum(o.size for _, o in taken) <= memory
                    and sum(o.cost for _, o in taken) <= accuracy
                ):
                    best = max(best, sum(o.saved_s for _, o in taken))
            saved, size, cost = totals(choose(graphs, memory, accuracy))
            self.assertLessEqual(size, memory)
            self.assertLessEqual(cost, accuracy)
            self.assertGreaterEqual(saved, 0.8 * best)  # one graph of eight is a lot

    def test_the_most_valuable_come_first(self):
        chosen = choose([candidate(0, 1.0, 0.0), candidate(1, 3.0, 0.0), candidate(2, 2.0, 0.0)],
                        1000, 1.0)  # fmt: skip
        self.assertEqual([c.candidate.want.layer for c in chosen], [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
