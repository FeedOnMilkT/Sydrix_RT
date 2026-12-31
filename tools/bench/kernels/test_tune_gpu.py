"""tune_gpu.py on an engine that is made up, with a module that the tool has never heard of."""

from __future__ import annotations

import contextlib
import copy
import io
import random
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

import tune_gpu
from tune_gpu import Bench, Change


class FakeBench(Bench):
    """A model whose times follow from its numbers: 4 lanes are the fastest, and the wide way of
    doing the work wins from 6 rows and from 1500 tokens of context on."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.sections: dict[str, Any] = {
            "toy": [
                {"cols": 64, "rows": 1, "lanes": 2, "sgs": 1, "wide_from": 3},
                {"cols": 64, "rows": 2, "lanes": 2, "sgs": 1, "wide_from": 3},
                {"cols": 32, "rows": 2, "lanes": 2, "sgs": 1, "wide_from": 3},
            ],
            "plain": {"far_from": 1, "untried": 7},
        }

    def decode_ms(self, depth: int, change: Change | None = None, rows: int = 1) -> float:
        sections = self.with_change(change)
        far = depth >= sections["plain"]["far_from"]
        # More tokens in a pass: fewer lanes are the best, as the weights are read once for all.
        best = 4 if rows == 1 else 2
        lanes = sum(abs(e["lanes"] - best) + e["sgs"] for e in sections["toy"])
        return 10 + lanes + (depth / 1000 if not far else 1.5)

    def prefill_ms(self, rows: int, change: Change | None = None) -> float:
        wide = [rows >= e["wide_from"] for e in self.with_change(change)["toy"]]
        return sum(5.5 if w else rows for w in wide)


def trial(section: str, where: dict[str, int], find: str, names: list[str], candidates: list[Any],
          **timed: Any) -> dict[str, Any]:  # fmt: skip
    return {"section": section, "where": where, "find": find, "names": names,
            "candidates": candidates} | timed  # fmt: skip


class Trials(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = FakeBench()
        self.before = copy.deepcopy(self.bench.sections)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_the_fastest_goes_to_all_that_are_alike(self) -> None:
        tune_gpu.find_fastest(self.bench, trial("toy", {"cols": 64}, "fastest", ["lanes", "sgs"],
                                                [[2, 2], [4, 1], [8, 1]], context=64))  # fmt: skip
        toy = self.bench.sections["toy"]
        self.assertEqual([(e["lanes"], e["sgs"]) for e in toy], [(4, 1), (4, 1), (2, 1)])
        self.assertEqual(self.bench.sections["plain"], self.before["plain"])

    def test_a_pass_of_several_tokens_is_timed_as_such(self) -> None:
        many = trial("toy", {"cols": 64}, "fastest", ["lanes", "sgs"], [[2, 1], [4, 1]],
                     context=64, rows=4)  # fmt: skip
        tune_gpu.find_fastest(self.bench, many)
        self.assertEqual({e["lanes"] for e in self.bench.sections["toy"] if e["cols"] == 64}, {2})
        # The same trial for one token at a time takes the other.
        self.bench.sections = copy.deepcopy(self.before)
        tune_gpu.find_fastest(self.bench, trial("toy", {"cols": 64}, "fastest", ["lanes", "sgs"],
                                                [[2, 1], [4, 1]], context=64))  # fmt: skip
        self.assertEqual({e["lanes"] for e in self.bench.sections["toy"] if e["cols"] == 64}, {4})

    def test_no_change_without_a_gain(self) -> None:
        tune_gpu.find_fastest(self.bench, trial("toy", {"cols": 64}, "fastest", ["lanes"],
                                                [[1], [2]], context=64))  # fmt: skip
        self.assertEqual(self.bench.sections, self.before)

    def sweep_with(self, gain: float, noise: float, seed: int = 1) -> tuple[int, int]:
        """What 2 lanes are changed to when 4 are faster by `gain` and every run is off by up to
        `noise`, and how many runs that took."""
        self.bench.sections = copy.deepcopy(self.before)
        runs = 0
        luck = random.Random(seed)

        def decode_ms(depth: int, change: Change | None = None) -> float:
            nonlocal runs
            runs += 1
            fast = self.bench.with_change(change)["toy"][2]["lanes"] == 4
            return 18.3 * (1 - gain * fast) * (1 + luck.uniform(-noise, noise))

        self.bench.decode_ms = decode_ms  # type: ignore[method-assign]
        tune_gpu.find_fastest(self.bench, trial("toy", {"cols": 32}, "fastest", ["lanes"],
                                                [[2], [4]], context=64))  # fmt: skip
        return self.bench.sections["toy"][2]["lanes"], runs

    def test_a_small_gain_counts_when_the_runs_agree(self) -> None:
        """Qwen3.5-4B: side by side is 0.97% faster and the same run differs by 0.1%."""
        self.assertEqual(self.sweep_with(gain=0.0097, noise=0.001), (4, 2 + 2 * 4))

    def test_noise_alone_changes_nothing(self) -> None:
        for noise in (0.001, 0.01, 0.03):
            found = [self.sweep_with(gain=0, noise=noise, seed=seed) for seed in range(300)]
            self.assertLessEqual(sum(lanes != 2 for lanes, _ in found), 3, noise)
            self.assertLessEqual(max(runs for _, runs in found), 2 + 2 * 12)

    def test_a_gain_too_small_to_matter_does_not(self) -> None:
        self.assertEqual(self.sweep_with(gain=0.002, noise=0.0002)[0], 2)

    def test_a_fast_model_decodes_more_tokens_at_a_time(self) -> None:
        self.assertEqual([tune_gpu.tokens_for(ms) for ms in (7.1, 18.3, 60)], [127, 50, 24])

    def test_small_matrices_are_tried_as_well(self) -> None:
        self.bench.model = Path("m.sdx")
        self.bench.trials = [trial("toy", {"cols": cols, "dtype": "a"}, "fastest", ["lanes"], [[4]],
                                   context=64) for cols in (32, 64)]  # fmt: skip
        for entry in self.bench.sections["toy"]:
            entry["dtype"] = "a"
        sizes = {("a", 64): 999, ("a", 32): 1}
        with unittest.mock.patch.object(tune_gpu, "matrix_bytes", lambda _: sizes):
            tune_gpu.tune(self.bench, set())
        self.assertEqual({e["lanes"] for e in self.bench.sections["toy"]}, {4})

    def test_what_we_have_is_no_candidate(self) -> None:
        self.bench.decode_ms = unittest.mock.Mock()  # type: ignore[method-assign]
        tune_gpu.find_fastest(self.bench, trial("toy", {"cols": 32}, "fastest", ["lanes"],
                                                [[2]], context=64))  # fmt: skip
        self.bench.decode_ms.assert_not_called()

    def test_threshold_by_rows_and_by_context(self) -> None:
        tune_gpu.find_threshold(self.bench, trial("toy", {"cols": 32}, "threshold", ["wide_from"],
                                                  [2, 3, 4, 5, 6, 7, 8], size="rows"))  # fmt: skip
        self.assertEqual([e["wide_from"] for e in self.bench.sections["toy"]], [3, 3, 6])
        tune_gpu.find_threshold(self.bench, trial("plain", {}, "threshold", ["far_from"],
                                                  [512, 1024, 2048], size="context"))  # fmt: skip
        self.assertEqual(self.bench.sections["plain"], {"far_from": 2048, "untried": 7})

    def test_a_threshold_that_wins_by_luck_stays(self) -> None:
        """The first time of every size is 5% off, for or against the wide way."""
        seen: dict[tuple[int, bool], int] = {}
        real = self.bench.decode_ms

        def decode_ms(depth: int, change: Change | None = None) -> float:
            far = depth >= self.bench.with_change(change)["plain"]["far_from"]
            seen[depth, far] = seen.get((depth, far), 0) + 1
            return real(64) * (0.95 if far and seen[depth, far] == 1 else 1)

        self.bench.decode_ms = decode_ms  # type: ignore[method-assign]
        self.bench.sections["plain"]["far_from"] = 2048
        self.before = copy.deepcopy(self.bench.sections)
        tune_gpu.find_threshold(self.bench, trial("plain", {}, "threshold", ["far_from"],
                                                  [512, 1024, 2048], size="context"))  # fmt: skip
        self.assertEqual((self.bench.sections, self.bench.log), (self.before, []))

    def test_only_these_numbers_start_anew(self) -> None:
        rest = tune_gpu.without(self.bench.sections, {"lanes", "far_from"})
        self.assertEqual(rest["plain"], {"untried": 7})
        self.assertEqual(rest["toy"][0], {"cols": 64, "rows": 1, "sgs": 1, "wide_from": 3})
        self.assertEqual(self.bench.sections, self.before)

    def test_passes_are_timed_with_the_numbers_that_were_found(self) -> None:
        table = trial("plain", {}, "times", ["ms"], [2, 8], size="rows")
        wide = trial("toy", {}, "threshold", ["wide_from"], [2, 3, 4, 5, 6, 7, 8], size="rows")
        self.bench.sections["plain"]["ms"] = []
        self.bench.trials = [table, wide]
        with unittest.mock.patch.object(tune_gpu, "matrix_bytes", lambda _: {}):
            self.bench.model = Path("m.sdx")
            tune_gpu.tune(self.bench, {"ms"})
            self.assertEqual(self.bench.sections["plain"]["ms"], [[2, 6], [8, 16.5]])
            self.assertEqual(self.bench.sections["toy"], self.before["toy"])  # --only ms
            tune_gpu.tune(self.bench, set())
        self.assertEqual({e["wide_from"] for e in self.bench.sections["toy"]}, {6})
        self.assertEqual(self.bench.sections["plain"]["ms"], [[2, 6], [8, 16.5]])

    def test_a_threshold_stays_when_both_ways_are_as_good(self) -> None:
        self.bench.prefill_ms = lambda rows, change=None: 10.0  # type: ignore[method-assign]
        tune_gpu.find_threshold(self.bench, trial("toy", {"cols": 32}, "threshold", ["wide_from"],
                                                  [2, 3, 4, 5, 6, 7, 8], size="rows"))  # fmt: skip
        self.assertEqual(self.bench.sections, self.before)
        self.assertEqual(self.bench.log, [])

    def test_a_threshold_is_tried_as_it_would_be_used(self) -> None:
        """Half of the layers only attend 1024 tokens, and the other way is bad for those."""

        def decode_ms(depth: int, change: Change | None = None) -> float:
            start = self.bench.with_change(change)["plain"]["far_from"]
            return (3 if min(depth, 1024) >= start else 1) + (1 if depth >= start else depth / 1000)

        self.bench.decode_ms = decode_ms  # type: ignore[method-assign]
        sizes = [512, 1024, 1536, 2048]
        far = trial("plain", {}, "threshold", ["far_from"], sizes, size="context")
        tune_gpu.find_threshold(self.bench, far)
        self.assertEqual(self.bench.sections["plain"]["far_from"], 1536)

    def test_a_threshold_that_is_never_reached(self) -> None:
        tune_gpu.find_threshold(self.bench, trial("toy", {"cols": 64}, "threshold", ["wide_from"],
                                                  [2, 3, 4], size="rows"))  # fmt: skip
        self.assertEqual([e["wide_from"] for e in self.bench.sections["toy"]], [5, 5, 3])


if __name__ == "__main__":
    unittest.main()
