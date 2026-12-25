"""Every tool runs a model with what its card says (common.engine_command)."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import tune_gpu  # noqa: F401  (puts tools/bench on the path)
from common import REPO_ROOT, engine_command

TOOL = Path("sydrix_eval_probe")


class EngineCommand(unittest.TestCase):
    def setUp(self) -> None:
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        env = unittest.mock.patch.dict(os.environ, {"SYDRIX_HOME": home.name})
        env.start()
        self.addCleanup(env.stop)

    def test_the_memory_that_the_card_leaves_to_the_system(self) -> None:
        for model in ("mellum2.1-12b-instruct", "mellum2.1-12b-thinking", "ling-3.0-tiny"):
            sdx = self.home / "models" / model / "q4_k_m.sdx"
            self.assertEqual(engine_command(TOOL, sdx, "--reps", "1"),
                             [str(TOOL), str(sdx), "--min-headroom-mib", "256",
                              "--reps", "1"])  # fmt: skip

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
