"""guard.py without a model: what is suspicious, and what makes it ask for a run."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import guard


class Guard(unittest.TestCase):
    def test_every_phase_is_judged_by_itself(self) -> None:
        change = guard.judge({"prompts": 0.5, "answers": 4.0}, {"prompts": 0.45, "answers": 4.08})
        self.assertAlmostEqual(change["prompts"], -0.1)
        self.assertAlmostEqual(change["answers"], 0.02)
        self.assertGreater(max(change.values()), guard.SUSPICIOUS)

    def test_an_update_keeps_models_that_are_not_installed(self) -> None:
        kept = guard.keep_absent({"a": 1, "b": 1}, {"b": 2, "c": 2})
        self.assertEqual(kept, {"a": 1, "b": 2, "c": 2})

    def run_guard(self, *options: str, seconds: float, really: bool) -> tuple[int, dict, int]:
        """main() with one model that took 1 s and now takes `seconds`. `really`: what the
        alternating runs say. Returns the exit code, the baseline and the number of comparisons."""
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            (home / "calib/chip").mkdir(parents=True)
            (home / "calib/chip/roofline.json").write_text("{}")
            baseline = home / "guard-chip.json"
            old = {
                "revision": "old",
                "source": "old",
                "models": {"m/q": {"prompts": 1, "answers": 1}},
            }
            baseline.write_text(json.dumps(old))
            now = {"prompts": seconds, "answers": 1.0}
            with (
                mock.patch.multiple(guard, sydrix_home=lambda: home, BASELINES=home,
                                    REPO_ROOT=home, OUT_DIR=home / "out",
                                    git_revision=lambda: ("new", False),
                                    fingerprint=lambda: "new",
                                    guarded=lambda _: [home / "models/m/q.sdx"],
                                    measure=lambda *_: now),
                mock.patch.multiple(guard.ab, main_report=lambda _: "",
                                    slower=lambda _: really),
                mock.patch.object(guard.ab, "run_ab", return_value={"result": {}}) as compare,
                mock.patch.object(sys, "argv", ["guard.py", *options]),
                contextlib.redirect_stdout(io.StringIO()),
            ):  # fmt: skip
                code = guard.main()
            return code, json.loads(baseline.read_text()), compare.call_count

    def test_an_update_looks_closer_at_what_seems_slower(self) -> None:
        code, baseline, compared = self.run_guard("--update", seconds=1.05, really=False)
        self.assertEqual((code, compared, baseline["revision"]), (0, 1, "new"))
        self.assertEqual(baseline["models"]["m/q"]["prompts"], 1.05)

    def test_an_update_does_not_write_down_a_model_that_got_slower(self) -> None:
        code, baseline, compared = self.run_guard("--update", seconds=1.05, really=True)
        self.assertEqual((code, compared, baseline["revision"]), (1, 1, "old"))
        # Unless that is what was asked for.
        code, baseline, compared = self.run_guard("--update", "--no-ab", seconds=1.05, really=True)
        self.assertEqual((code, compared, baseline["revision"]), (0, 0, "new"))

    def test_without_update_the_baseline_stays(self) -> None:
        for options, really, expected in (((), False, (0, 1)), ((), True, (1, 1)),
                                          (("--no-ab",), False, (1, 0))):  # fmt: skip
            code, baseline, compared = self.run_guard(*options, seconds=1.05, really=really)
            self.assertEqual((code, compared, baseline["revision"]), (*expected, "old"))
        self.assertEqual(self.run_guard(seconds=1.005, really=True)[::2], (0, 0))  # not suspicious

    def test_the_fingerprint_sees_content_and_names(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "engine").mkdir()
            file = root / "engine" / "a.cpp"
            file.write_text("1")
            first = guard.fingerprint(root, ["engine"])
            self.assertEqual(first, guard.fingerprint(root, ["engine"]))
            file.write_text("2")
            self.assertNotEqual(first, guard.fingerprint(root, ["engine"]))
            file.write_text("1")
            file.rename(root / "engine" / "b.cpp")
            self.assertNotEqual(first, guard.fingerprint(root, ["engine"]))

    def test_lint_reminds_only_after_a_change(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            baseline = Path(folder) / "guard.json"
            self.assertEqual(guard.reminder(baseline), "")  # nobody measures on this chip
            with mock.patch.object(guard, "fingerprint", return_value="new"):
                baseline.write_text(json.dumps({"source": "new"}))
                self.assertEqual(guard.reminder(baseline), "")
                baseline.write_text(json.dumps({"source": "old"}))
                self.assertIn("scripts/dev guard", guard.reminder(baseline))

    def test_only_calibrated_models_that_are_installed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for name in ("a", "b"):
                (home / "calib/chip" / name).mkdir(parents=True)
                (home / "calib/chip" / name / "q4_k_m.schedule.json").write_text("{}")
            for name in ("a", "c"):
                (home / "models" / name).mkdir(parents=True)
                (home / "models" / name / "q4_k_m.sdx").write_text("")
            with mock.patch.object(guard, "sydrix_home", return_value=home):
                self.assertEqual(guard.guarded("chip"), [home / "models/a/q4_k_m.sdx"])


if __name__ == "__main__":
    unittest.main()
