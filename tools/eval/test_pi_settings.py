"""The settings for pi in configs/pi fit every model: a new one must not be left to pi's defaults,
which compact when less than 16384 tokens are free, that is at every turn of a 16K context."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
import unittest
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# For pi's instructions with its tools, the summary of what was dropped, and some work after it.
ROOM = 3500
# Prints the bytes that are left of 50 KB: of three results in one turn, of a read, and of a result
# for a model of somebody else.
TRY_EXTENSION = """
const { default: install } = await import(process.argv[1]);
const on = {};
install({ on: (name, f) => (on[name] = f) });
const left = (toolName, provider = "sydrix", text = "a line of output\\n".repeat(3000)) => {
  const ctx = { model: { provider, contextWindow: 16384 } };
  const r = on.tool_result({ toolName, content: [{ type: "text", text }] }, ctx);
  return Buffer.byteLength(r?.content[0].text ?? text);
};
const turn = [left("bash"), left("bash"), left("bash")];
on.turn_start();
console.log(JSON.stringify([turn, left("read", "sydrix", "中文".repeat(9000)), left("bash", "x")]));
"""


class PiSettings(unittest.TestCase):
    def setUp(self) -> None:
        models = json.loads((CONFIGS / "pi" / "models.json").read_text(encoding="utf-8"))
        settings = json.loads((CONFIGS / "pi" / "settings.json").read_text(encoding="utf-8"))
        self.models = {m["id"]: m for m in models["providers"]["sydrix"]["models"]}
        self.compaction = settings["compaction"]["modelOverrides"]

    def test_every_model_is_there(self) -> None:
        cards = {p.stem for p in (CONFIGS / "models").glob("*.toml")}
        self.assertEqual(set(self.models), cards)
        self.assertEqual(set(self.compaction), {f"sydrix/{m}" for m in cards})

    def test_the_context_is_the_one_that_serve_gives(self) -> None:
        for name in self.models:
            with self.subTest(name):
                text = (CONFIGS / "models" / f"{name}.toml").read_text(encoding="utf-8")
                card = tomllib.loads(text)["profiles"]["dedicated"]["max_context"]
                self.assertEqual(self.models[name]["contextWindow"], card)

    def test_a_whole_reply_fits_and_compacting_is_worth_it(self) -> None:
        for name, model in self.models.items():
            with self.subTest(name):
                budget = self.compaction[f"sydrix/{name}"]
                self.assertGreater(budget["reserveTokens"], model["maxTokens"])
                starts_at = model["contextWindow"] - budget["reserveTokens"]
                self.assertGreaterEqual(starts_at - budget["keepRecentTokens"], ROOM)

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_the_extension_keeps_results_small(self) -> None:
        extension = (CONFIGS / "pi" / "extensions" / "sydrix-tool-output.ts").as_uri()
        cmd = ["node", "--no-warnings", "--input-type=module", "-e", TRY_EXTENSION, extension]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        turn, read, other = json.loads(run.stdout)
        quarter = 16384 * 3 // 4
        self.assertTrue(quarter <= turn[0] <= quarter + 200, turn)
        self.assertLess(sum(turn), 16384 * 3 // 2)  # half of the context, for a whole turn
        self.assertTrue(quarter - 3 <= read <= quarter + 200, read)
        self.assertEqual(other, 51000)


if __name__ == "__main__":
    unittest.main()
