"""Every tool runs a model with what its card says (common.engine_command)."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import tune_gpu  # noqa: F401  (puts tools/bench on the path)
from common import CARD_OPTIONS, REPO_ROOT, engine_command, model_file

TOOL = Path("sydrix_eval_probe")


class EngineCommand(unittest.TestCase):
    def setUp(self) -> None:
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        env = unittest.mock.patch.dict(os.environ, {"SYDRIX_HOME": home.name})
        env.start()
        self.addCleanup(env.stop)

    def test_the_file_that_sydrix_opens(self) -> None:
        model = "mellum2.1-12b-thinking"
        folder = self.home / "models" / model
        folder.mkdir(parents=True)
        self.assertEqual(model_file(model).stem, "q4_k_m_d5")  # nothing there: the card's default
        (folder / "q4_k_m.sdx").touch()
        self.assertEqual(model_file(model).stem, "q4_k_m")  # the only one
        self.assertEqual(model_file(model, "q8_0").stem, "q8_0")  # one that was asked for
        (folder / "q4_k_m_d5.sdx").touch()
        self.assertEqual(model_file(model).stem, "q4_k_m_d5")
        self.assertEqual(model_file("no-such-model").stem, "q4_k_m")

    def test_what_the_card_says_about_memory(self) -> None:
        for model, squeeze in (("mellum2.1-12b-instruct", "3584"),
                               ("mellum2.1-12b-thinking", "3584"),
                               ("ling-3.0-tiny", "2048")):  # fmt: skip
            sdx = self.home / "models" / model / "q4_k_m.sdx"
            self.assertEqual(engine_command(TOOL, sdx, "--reps", "1"),
                             [str(TOOL), str(sdx), "--min-headroom-mib", "256",
                              "--squeeze-mib", squeeze, "--reps", "1"])  # fmt: skip

    def test_the_tools_have_these_options_and_old_ones_are_not_given_them(self) -> None:
        for source in ("tools/eval/eval_probe.cpp", "tools/bench/kernels/kernel_profile.cpp"):
            text = (REPO_ROOT / source).read_text()
            for option in CARD_OPTIONS.values():
                self.assertIn(f'"{option}"', text)
        sdx = self.home / "models" / "ling-3.0-tiny" / "q4_k_m.sdx"
        old = engine_command(TOOL, sdx, knows=lambda option: option == "--min-headroom-mib")
        self.assertEqual(old[2:], ["--min-headroom-mib", "256"])
        self.assertEqual(engine_command(TOOL, sdx, knows=lambda _: False)[2:], [])

    def test_a_card_next_to_the_model_comes_first_and_none_is_needed(self) -> None:
        sdx = self.home / "models" / "ling-3.0-tiny" / "q4_k_m.sdx"
        sdx.parent.mkdir(parents=True)
        (sdx.parent / "card.toml").write_text("[profiles.dedicated]\nmin_headroom_mib = 512\n")
        self.assertEqual(engine_command(TOOL, sdx)[2:], ["--min-headroom-mib", "512"])
        self.assertEqual(engine_command(TOOL, self.home / "models/new/q4_k_m.sdx")[2:], [])

    def test_no_tool_starts_the_engine_past_it(self) -> None:
        """A list that begins with one of the binaries that run models."""
        past = re.compile(r"\[\s*str\((PROBE|PROFILER|ab\.PROBE)\)")
        found = [path.name for path in (REPO_ROOT / "tools").rglob("*.py")
                 if ".venv" not in path.parts and past.search(path.read_text())]  # fmt: skip
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
