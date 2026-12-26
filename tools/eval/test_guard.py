"""guard.py without a model: what is suspicious, and what makes it ask for a run."""

from __future__ import annotations

import json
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
