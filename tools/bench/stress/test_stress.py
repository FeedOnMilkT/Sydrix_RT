"""Unit tests of the stress scenarios that need no machine: the balloon's page fill, what
`sydrix mem` says, the squeeze target, the card text, the temporary home and the squeeze verdict.

Run: tools/.venv/bin/python -m unittest discover -s tools/bench/stress
"""

from __future__ import annotations

import io
import os
import tempfile
import tomllib
import unittest
import zlib
from pathlib import Path
from typing import Any
from unittest import mock

import balloon
import run_stress
from observe import StampedLines

# Real output of `sydrix --profile dedicated mem qwen3.5-4b --ctx 4096` on the development Mac
# (exit status 1: the model does not fit). Only the home directory is replaced.
MEM_OUTPUT = """profile            dedicated
profile budget     10.66 GiB
system reclaimable 1.06 GiB
headroom floor     2.00 GiB
available now      0.00 GiB
swap used          1.76 GiB
pressure           normal

model              qwen3.5-4b:q4_k_m (<home>/.sydrix/models/qwen3.5-4b/q4_k_m.sdx)
weights            2.54 GiB
activations        160.9 MiB
state (KV)         0.33 GiB (4096 ctx, 32.0 KiB/tok)
total needed       3.03 GiB
left to the system 1.00 GiB
max fitting ctx    0 / 262144 tokens
verdict            DOES NOT FIT, short by 2.96 GiB
Error: model qwen3.5-4b:q4_k_m at ctx 4096 does not fit "
"(needs 3.03 GiB, available 0.06 GiB, at most 0 tokens fit)
"""

CARD = """# A card with two profiles.
[model]
id = "qwen3.5-4b"
chat_format = "function_xml"

[profiles.dedicated]
max_context = 32768
# The squeeze, for the test.
squeeze_mib = 3584

[profiles.companion]
max_context = 8192
squeeze_mib = 0
"""


class FillBlockTest(unittest.TestCase):
    def test_every_page_is_the_share_of_random_data_then_zeros(self) -> None:
        share = 0.4
        block = balloon.fill_block(share)
        random_bytes = round(balloon.PAGE_BYTES * share)
        self.assertEqual(len(block), balloon.FILL_BLOCK_BYTES)
        for start in range(0, len(block), balloon.PAGE_BYTES):
            page = block[start : start + balloon.PAGE_BYTES]
            self.assertEqual(page[random_bytes:], bytes(balloon.PAGE_BYTES - random_bytes))
            self.assertGreater(random_bytes - page[:random_bytes].count(0), random_bytes * 0.9)

    def test_a_partly_random_block_compresses_to_about_its_share(self) -> None:
        # The compressor works on one page at a time, so each page is compressed alone.
        block = balloon.fill_block(0.4)
        pages = [
            block[i : i + balloon.PAGE_BYTES] for i in range(0, len(block), balloon.PAGE_BYTES)
        ]
        ratio = sum(len(zlib.compress(page, 6)) for page in pages) / len(block)
        self.assertTrue(0.38 < ratio < 0.46, ratio)

    def test_all_random_data_does_not_compress(self) -> None:
        block = balloon.fill_block(1.0)
        self.assertEqual(len(block), balloon.FILL_BLOCK_BYTES)
        self.assertGreater(len(zlib.compress(block, 6)) / len(block), 0.99)

    def test_share_must_be_above_zero_and_at_most_one(self) -> None:
        for share in (0.0, -0.1, 1.5):
            with self.subTest(share=share), self.assertRaises(ValueError):
                balloon.fill_block(share)


class MemOutputTest(unittest.TestCase):
    def test_a_short_model_is_short_by_what_the_verdict_says(self) -> None:
        self.assertEqual(run_stress.mem_shortage_gib(MEM_OUTPUT), 2.96)

    def test_a_squeezable_shortage_is_read_from_its_verdict(self) -> None:
        text = MEM_OUTPUT.replace(
            "DOES NOT FIT, short by 2.96 GiB",
            "SHORT BY 0.30 GiB; serve and run first try to squeeze that out of idle programs",
        )
        self.assertEqual(run_stress.mem_shortage_gib(text), 0.3)

    def test_a_model_that_fits_is_zero_short(self) -> None:
        text = MEM_OUTPUT.replace("DOES NOT FIT, short by 2.96 GiB", "FITS")
        self.assertEqual(run_stress.mem_shortage_gib(text), 0.0)

    def test_no_verdict_is_unknown(self) -> None:
        self.assertIsNone(run_stress.mem_shortage_gib("profile dedicated\n"))

    def test_target_is_what_the_model_needs_plus_the_headroom_less_the_shortage(self) -> None:
        # 3.03 + 1.00 - 0.3 GiB, in MiB.
        target = run_stress.squeeze_target_mib(MEM_OUTPUT, 0.3, 1024)
        self.assertIsNotNone(target)
        self.assertAlmostEqual(target, (3.03 + 1.00 - 0.3) * 1024, places=6)

    def test_the_neural_engine_is_left_out_of_what_the_model_needs(self) -> None:
        text = MEM_OUTPUT.replace(
            "total needed       3.03 GiB\n",
            "total needed       3.03 GiB\nneural engine      120.0 MiB\n",
        )
        target = run_stress.squeeze_target_mib(text, 0.1, 1024)
        self.assertIsNotNone(target)
        self.assertAlmostEqual(target, (3.03 - 120 / 1024 + 1.00 - 0.1) * 1024, places=6)

    def test_the_headroom_shown_for_a_model_that_fits_does_not_count(self) -> None:
        text = MEM_OUTPUT.replace("left to the system 1.00 GiB", "left to the system 2.00 GiB")
        self.assertEqual(
            run_stress.squeeze_target_mib(text, 0.3, 1024),
            run_stress.squeeze_target_mib(MEM_OUTPUT, 0.3, 1024),
        )

    def test_a_card_may_lower_the_least_headroom_but_not_raise_it(self) -> None:
        def least(line: str) -> int:
            return run_stress.card_least_headroom_mib("[profiles.dedicated]\n" + line)

        default = least("")
        self.assertGreaterEqual(default, 1024)
        self.assertEqual(least("min_headroom_mib = 256\n"), 256)
        self.assertEqual(least(f"min_headroom_mib = {default * 4}\n"), default)

    def test_no_target_without_the_total(self) -> None:
        self.assertIsNone(run_stress.squeeze_target_mib("verdict FITS\n", 0.1, 1024))

    def test_the_engine_log_says_how_much_it_squeezed(self) -> None:
        log = (
            "[sydrix warn] memory is short by 0.30 GiB: having the system compress what idle\n"
            "[sydrix warn] reclaimable memory went from 1.06 GiB to 1.36 GiB "
            "(that is as much as was asked for)\n"
        )
        squeeze = run_stress.squeeze_log(log)
        self.assertTrue(squeeze["squeezed"])
        self.assertAlmostEqual(squeeze["before_mib"], 1.06 * 1024)
        self.assertAlmostEqual(squeeze["after_mib"], 1.36 * 1024)
        self.assertEqual(squeeze["end"], "that is as much as was asked for")

    def test_a_run_without_the_log_line_did_not_squeeze(self) -> None:
        self.assertFalse(run_stress.squeeze_log("ready    context 4096 tokens on gpu")["squeezed"])


class CardTest(unittest.TestCase):
    def test_the_value_is_set_and_the_rest_is_the_same(self) -> None:
        text = run_stress.card_with_squeeze(CARD, 2048)
        expected = tomllib.loads(CARD)
        expected["profiles"]["dedicated"]["squeeze_mib"] = 2048
        self.assertEqual(tomllib.loads(text), expected)
        self.assertEqual(text.count("# The squeeze, for the test."), 1)

    def test_the_value_is_removed_and_the_companion_keeps_its_own(self) -> None:
        text = run_stress.card_with_squeeze(CARD, None)
        expected = tomllib.loads(CARD)
        del expected["profiles"]["dedicated"]["squeeze_mib"]
        self.assertEqual(tomllib.loads(text), expected)
        self.assertEqual(tomllib.loads(text)["profiles"]["companion"]["squeeze_mib"], 0)

    def test_a_missing_value_is_added_to_the_dedicated_table(self) -> None:
        card = CARD.replace("squeeze_mib = 3584\n", "")
        text = run_stress.card_with_squeeze(card, 2048)
        expected = tomllib.loads(card)
        expected["profiles"]["dedicated"]["squeeze_mib"] = 2048
        self.assertEqual(tomllib.loads(text), expected)

    def test_a_value_is_added_to_a_table_that_ends_the_file_without_a_newline(self) -> None:
        card = '[model]\nid = "x"\n\n[profiles.dedicated]\nmax_context = 1'
        expected = tomllib.loads(card)
        expected["profiles"]["dedicated"]["squeeze_mib"] = 512
        self.assertEqual(tomllib.loads(run_stress.card_with_squeeze(card, 512)), expected)

    def test_the_built_in_cards_keep_everything_but_the_value(self) -> None:
        for model in ("qwen3.5-4b", "mellum2.1-12b-thinking"):
            with self.subTest(model=model):
                path = run_stress.REPO_ROOT / "configs" / "models" / f"{model}.toml"
                text = path.read_text()
                original = tomllib.loads(text)
                without = tomllib.loads(run_stress.card_with_squeeze(text, None))
                self.assertNotIn("squeeze_mib", without["profiles"]["dedicated"])
                for key in original:
                    if key != "profiles":
                        self.assertEqual(without[key], original[key])
                self.assertEqual(
                    without["profiles"]["companion"], original["profiles"]["companion"]
                )

    def test_a_card_without_the_dedicated_table_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            run_stress.card_with_squeeze("[profiles.companion]\nmax_context = 1\n", 1)

    def test_the_card_value_is_read(self) -> None:
        self.assertEqual(run_stress.card_squeeze_mib(CARD), 3584)
        self.assertIsNone(run_stress.card_squeeze_mib(CARD.replace("squeeze_mib = 3584\n", "")))


class HomeTest(unittest.TestCase):
    def test_the_temporary_home_links_to_the_real_one_except_the_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real"
            model_dir = real / "models" / "qwen3.5-4b"
            model_dir.mkdir(parents=True)
            (model_dir / "q4_k_m.sdx").write_bytes(b"weights")
            (model_dir / "tokenizer.json").write_text("tokens")
            (model_dir / "card.toml").write_text("real card")
            (real / "models" / "qwen3-0.6b").mkdir()
            (real / "models" / "qwen3-0.6b" / "q8_0.sdx").write_bytes(b"other")
            (real / "run").mkdir()
            (real / "calib").mkdir()
            with mock.patch.dict(os.environ, {"SYDRIX_HOME": str(real)}):
                with run_stress.squeeze_home("qwen3.5-4b", "squeezed card") as home:
                    self.assertTrue((home / "run").is_symlink())
                    self.assertEqual((home / "run").resolve(), (real / "run").resolve())
                    self.assertTrue((home / "calib").is_symlink())
                    self.assertTrue((home / "models" / "qwen3-0.6b").is_symlink())
                    own = home / "models" / "qwen3.5-4b"
                    self.assertTrue(own.is_dir() and not own.is_symlink())
                    self.assertTrue((own / "q4_k_m.sdx").is_symlink())
                    self.assertEqual((own / "q4_k_m.sdx").read_bytes(), b"weights")
                    self.assertEqual((own / "tokenizer.json").read_text(), "tokens")
                    self.assertEqual((own / "card.toml").read_text(), "squeezed card")
                    temporary = home
                self.assertFalse(temporary.exists())
            # Removing the temporary home removes the links and not what they point to.
            self.assertEqual((model_dir / "card.toml").read_text(), "real card")
            self.assertEqual((model_dir / "q4_k_m.sdx").read_bytes(), b"weights")
            self.assertTrue((real / "run").is_dir())


class VerdictTest(unittest.TestCase):
    SHORTS = (0.1, 0.3)

    def run_of(self, arm: str, short: float | None, **changes: Any) -> dict[str, Any]:
        run: dict[str, Any] = {
            "arm": arm,
            "short_by_wanted_gib": short,
            "short_by_measured_gib": short,
            "invalid_reason": None,
            "loaded": True,
            "answered_paris": True,
            "ready_s": 3.0,
            "exit_s": 4.0,
            "squeezed": arm == "with" and short is not None,
            "reclaimable_before_mib": None,
            "reclaimable_after_mib": None,
            "lowest_reclaimable_mib": None,
            "swap_growth_mb": 10.0,
            "swapouts_mb": 0.0,
            "max_pressure": "normal",
            "probe_p99_ms": 10.0,
            "probe_max_ms": 50.0,
        }
        run.update(changes)
        return run

    def passing_runs(self) -> list[dict[str, Any]]:
        runs = []
        for short in self.SHORTS:
            runs += [self.run_of("with", short), self.run_of("without", short)]
            runs += [self.run_of("with", short), self.run_of("without", short)]
        runs += [self.run_of("with", None, squeezed=False), self.run_of("without", None)]
        return runs

    def verdict(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        return run_stress.squeeze_verdict(runs, self.SHORTS)

    def test_the_good_runs_pass(self) -> None:
        verdict = self.verdict(self.passing_runs())
        self.assertEqual(verdict["verdict"], "passed")
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["reasons"], [])

    def test_a_squeezed_run_that_does_not_answer_fails(self) -> None:
        runs = self.passing_runs()
        runs[0] = self.run_of("with", 0.1, answered_paris=False)
        verdict = self.verdict(runs)
        self.assertEqual(verdict["verdict"], "failed")
        self.assertFalse(verdict["passed"])
        self.assertIn("short by 0.1 GiB: the answer has no Paris", verdict["reasons"])

    def test_a_squeezed_run_that_does_not_load_fails(self) -> None:
        runs = self.passing_runs()
        runs[2] = self.run_of("with", 0.1, loaded=False, ready_s=None)
        self.assertEqual(self.verdict(runs)["verdict"], "failed")

    def test_the_swap_and_probe_limits_are_strict(self) -> None:
        cases = (
            ({"swap_growth_mb": 99.9}, "passed"),
            ({"swap_growth_mb": 100.0}, "failed"),
            ({"probe_p99_ms": 49.9}, "passed"),
            ({"probe_p99_ms": 50.0}, "failed"),
            ({"probe_max_ms": 199.9}, "passed"),
            ({"probe_max_ms": 200.0}, "failed"),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                runs = self.passing_runs()
                runs[0] = self.run_of("with", 0.1, **changes)
                self.assertEqual(self.verdict(runs)["verdict"], expected)

    def test_time_to_ready_may_be_five_seconds_above_the_baseline(self) -> None:
        def slow(ready_s: float) -> list[dict[str, Any]]:
            runs = self.passing_runs()
            for run in runs:
                if run["arm"] == "with" and run["short_by_wanted_gib"] == 0.1:
                    run["ready_s"] = ready_s
            return runs

        self.assertEqual(self.verdict(slow(8.0))["verdict"], "passed")
        verdict = self.verdict(slow(8.5))
        self.assertEqual(verdict["verdict"], "failed")
        self.assertIn("median time to ready", verdict["reasons"][0])

    def test_the_arm_without_squeezing_never_fails(self) -> None:
        runs = self.passing_runs()
        for run in runs:
            if run["arm"] == "without":
                run.update(loaded=False, answered_paris=False, swap_growth_mb=9999.0)
        self.assertEqual(self.verdict(runs)["verdict"], "passed")

    def test_an_invalid_run_is_neither_passed_nor_failed(self) -> None:
        runs = [r for r in self.passing_runs() if r["short_by_wanted_gib"] != 0.3]
        runs.append(self.run_of("with", 0.3, invalid_reason="the holder let go", loaded=False))
        verdict = self.verdict(runs)
        self.assertEqual(verdict["verdict"], "invalid")
        self.assertFalse(verdict["passed"])
        self.assertTrue(any("0.3 GiB" in reason for reason in verdict["reasons"]))

    def test_every_run_of_the_squeezing_arm_must_be_valid(self) -> None:
        for short, reason in (
            (0.1, "short by 0.1 GiB: 2 of 3 runs of arm with are valid"),
            (None, "enough memory: 1 of 2 runs of arm with are valid"),
        ):
            with self.subTest(short=short):
                runs = self.passing_runs()
                runs.append(self.run_of("with", short, invalid_reason="holder", loaded=False))
                verdict = self.verdict(runs)
                self.assertEqual(verdict["verdict"], "invalid")
                self.assertEqual(verdict["reasons"], [reason])

    def test_an_invalid_run_without_squeezing_does_not_matter(self) -> None:
        runs = self.passing_runs()
        runs.append(self.run_of("without", 0.1, invalid_reason="holder", loaded=False))
        self.assertEqual(self.verdict(runs)["verdict"], "passed")

    def test_a_failure_wins_over_an_invalid_shortage(self) -> None:
        runs = [r for r in self.passing_runs() if r["short_by_wanted_gib"] != 0.3]
        runs[0] = self.run_of("with", 0.1, answered_paris=False)
        runs.append(self.run_of("with", 0.3, invalid_reason="holder"))
        self.assertEqual(self.verdict(runs)["verdict"], "failed")

    def test_no_valid_baseline_is_invalid(self) -> None:
        runs = [r for r in self.passing_runs() if r["short_by_wanted_gib"] is not None]
        verdict = self.verdict(runs)
        self.assertEqual(verdict["verdict"], "invalid")
        self.assertIn("no valid run with enough memory loaded the model", verdict["reasons"])

    def test_a_shortage_without_a_valid_run_of_the_squeezing_arm_is_invalid(self) -> None:
        runs = [r for r in self.passing_runs() if r["short_by_wanted_gib"] != 0.1]
        self.assertEqual(self.verdict(runs)["verdict"], "invalid")

    def test_the_table_has_one_line_per_run(self) -> None:
        runs = self.passing_runs()
        runs[0]["invalid_reason"] = "the holder let go"
        table = run_stress.format_squeeze_runs(runs).splitlines()
        self.assertEqual(len(table), len(runs) + 1)
        self.assertIn("the holder let go", table[1])


class FirstLineStampTest(unittest.TestCase):
    def test_the_stamp_of_the_first_matching_line(self) -> None:
        text = "loading x\nready    context 4096 tokens on gpu, 1.0 s\nready again\n"
        lines = StampedLines(io.StringIO(text))
        lines.join()
        stamp = run_stress.first_line_stamp(lines, run_stress.READY_RE)
        self.assertIsNotNone(stamp)
        self.assertLessEqual(lines.snapshot()[0][0], stamp)
        self.assertIsNone(run_stress.first_line_stamp(lines, run_stress.L3_RE))


if __name__ == "__main__":
    unittest.main()
