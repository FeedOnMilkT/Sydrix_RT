"""python -m unittest discover -s tools/ane"""

import unittest

import numpy as np
from weight_table import GROUP, fit_table, tabulate


def decode(tables: np.ndarray, indices: np.ndarray) -> np.ndarray:
    group = np.arange(len(indices)) // GROUP
    return tables[group[:, None], indices].astype(np.float32)


def relative_error(w: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(q - w) / np.linalg.norm(w))


class WeightTable(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_normal_weights_come_close_to_the_best_possible_error(self):
        # Panter-Dite: the smallest error of n levels for a normal distribution is 1.65 / n.
        w = self.rng.normal(size=(GROUP, 4096)).astype(np.float32) * 0.03
        self.assertLess(relative_error(w, decode(*tabulate(w, 8))), 1.1 * 1.65 / 256)

    def test_outliers_cost_little(self):
        w = self.rng.normal(size=(2 * GROUP, 4096)).astype(np.float32) * 0.03
        w[::7, 5] = 1.0
        linear = np.abs(w).max(axis=1, keepdims=True) / 127
        self.assertLess(
            3 * relative_error(w, decode(*tabulate(w, 8))),
            relative_error(w, np.round(w / linear) * linear),
        )

    def test_few_distinct_values_are_exact(self):
        w = self.rng.choice(np.array([-0.5, 0.0, 0.25, 1.0], np.float32), size=(GROUP, 512))
        np.testing.assert_array_equal(decode(*tabulate(w, 4)), w)

    def test_constant(self):
        np.testing.assert_array_equal(fit_table(np.zeros(100), 16), np.zeros(16))

    def test_four_bits_use_sixteen_values(self):
        tables, indices = tabulate(self.rng.normal(size=(GROUP, 512)).astype(np.float32), 4)
        self.assertEqual(tables.shape, (1, 16))
        self.assertLess(indices.max(), 16)


if __name__ == "__main__":
    unittest.main()
