"""Two tools write one file, and old calibrations keep their worth."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench

import schedule_file as sf  # noqa: E402

PLAN = {"framework": "coreml", "alone_ms": [[64, 1.0]], "sets": [{"tokens": 256}]}


class ScheduleFile(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.calib = Path(scratch.name) / "m"
        self.path = sf.path_of(self.calib, "q4_k_m")

    def found(self, bits: int = 8) -> dict | None:
        return sf.neural_engine(self.calib, "q4_k_m", "coreml", bits)

    def test_each_tool_keeps_the_part_of_the_other(self) -> None:
        plan = PLAN | {"weight_bits": 8}
        sf.write(self.path, {"sections": {"moe": {"sort_min_rows": 9}}, "for": {"model": "m"}})
        sf.write(self.path, {"neural_engine": plan})
        sf.write(self.path, {"sections": {"moe": {"sort_min_rows": 8}}})
        self.assertEqual(
            sf.read(self.path),
            {"format": "sydrix-schedule", "version": 1, "for": {"model": "m"},
             "sections": {"moe": {"sort_min_rows": 8}}, "neural_engine": plan},
        )  # fmt: skip
        self.assertEqual((self.found(), self.found(4)), (plan, None))
        sf.write(self.path, {"neural_engine": None})
        self.assertNotIn("neural_engine", sf.read(self.path))
        self.assertEqual([p.name for p in self.calib.iterdir()], ["q4_k_m.schedule.json"])

    def test_an_old_plan_counts_until_it_is_moved(self) -> None:
        self.assertIsNone(self.found())
        old = sf.old_plan(self.calib, "q4_k_m")
        old.parent.mkdir(parents=True)
        old.write_text(json.dumps(PLAN | {"format": "sydrix-ane-products", "version": 5}))
        found = self.found()
        assert found is not None
        self.assertEqual(found["sets"], PLAN["sets"])
        sf.write(self.path, {"sections": {"passes": {"side_by_side": 1}}})
        self.assertTrue(sf.adopt(self.calib, "q4_k_m"))
        self.assertFalse(old.exists())
        self.assertEqual(self.found(), PLAN | {"weight_bits": 8})
        self.assertEqual(sf.read(self.path)["sections"], {"passes": {"side_by_side": 1}})
        self.assertFalse(sf.adopt(self.calib, "q4_k_m"))  # nothing left to move


if __name__ == "__main__":
    unittest.main()
