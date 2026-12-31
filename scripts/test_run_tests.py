"""Tests of run_tests.py: the parsers on realistic output, and the runner on fake commands."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import run_tests as rt


def lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


# Output of `ctest --preset dev --verbose` around the C++ test binary (ctest adds "N: ").
ENGINE_OK = lines(
    "Test project /Users/x/Sydrix_RT/build/dev",
    "    Start 1: sydrix_engine_tests",
    "1: [ RUN  ] gemm_q4_matches_reference",
    "1: [  OK  ] gemm_q4_matches_reference",
    "1: [ RUN  ] metal_gemv_fp32",
    "1:   SKIP (hardware): GPU runtime / metallib unavailable",
    "1: [ SKIP ] metal_gemv_fp32",
    "1: [ RUN  ] qwen3_golden",
    "1:   SKIP (not installed): .scratch/golden/qwen3/expected.json absent",
    "1: [ SKIP ] qwen3_golden",
    "1: 3 test case(s), 0 failed, 2 skipped",
    "1/1 Test #1: sydrix_engine_tests ...............***Failed    0.52 sec",
    "",
    "0% tests passed, 1 tests failed out of 1",
)
ENGINE_FAILED_AFTER_SKIP = lines(
    "1: [ RUN  ] broken",
    "1:   SKIP (hardware): no GPU",
    "1:   CHECK failed: x == y (a.cpp:3)",
    "1:   FAIL (SYDRIX_REQUIRE_GPU=1): would skip: no GPU",
    "1: [ FAIL ] broken",
    "1: 1 test case(s), 1 failed, 0 skipped",
)
ENGINE_CRASH = lines(
    "1: [ RUN  ] gemm_q4_matches_reference",
    "1: [  OK  ] gemm_q4_matches_reference",
    "1: [ RUN  ] attention_long_context",
    "1: Segmentation fault: 11",
)

# Output of `cargo test --workspace --no-fail-fast -- --show-output` with two binaries that both
# have a test called `parses`, one skip inside a passing test and one failing test.
RUST_MIXED = lines(
    "   Compiling sydrix-format v0.1.0 (/Users/x/Sydrix_RT/crates/sydrix-format)",
    "    Finished `test` profile [unoptimized + debuginfo] target(s) in 3.10s",
    "     Running unittests src/lib.rs (target/debug/deps/sydrix_format-9f2e1a)",
    "",
    "running 2 tests",
    "test header::parses ... ok",
    "test header::roundtrip ... FAILED",
    "",
    "successes:",
    "",
    "---- header::parses stdout ----",
    "hello from the header test",
    "",
    "successes:",
    "    header::parses",
    "",
    "failures:",
    "",
    "---- header::roundtrip stdout ----",
    "skip: this line belongs to a failing test",
    "thread 'header::roundtrip' panicked at crates/sydrix-format/src/lib.rs:10:5:",
    "assertion failed",
    "",
    "failures:",
    "    header::roundtrip",
    "",
    "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; "
    "finished in 0.01s",
    "",
    "     Running tests/smoke_models.rs (target/debug/deps/smoke_models-77ab01)",
    "",
    "running 2 tests",
    "test parses ... ok",
    "test converted_models_answer_the_smoke_questions ... ok",
    "",
    "successes:",
    "",
    "---- converted_models_answer_the_smoke_questions stdout ----",
    "skip: there is no card for qwen3-old",
    "skip: qwen3-0.6b q4_k_m is not converted",
    "smoke summary: 2 converted models, 1 ran, 1 skipped, 0 failed",
    "",
    "successes:",
    "    converted_models_answer_the_smoke_questions",
    "",
    "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.20s",
    "",
    "     Running tests/cross_language.rs (target/debug/deps/cross_language-0c4d)",
    "",
    "running 1 test",
    "test runtime_reports_units_and_runs_selftest ... ok",
    "",
    "successes:",
    "",
    "---- runtime_reports_units_and_runs_selftest stdout ----",
    "skip (hardware): selftest: unsupported: no metallib",
    "",
    "successes:",
    "    runtime_reports_units_and_runs_selftest",
    "",
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.40s",
    "",
    "   Doc-tests sydrix_format",
    "",
    "running 0 tests",
    "",
    "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s",
)

# unittest -v for two modules: one test skipped, one error.
PY_SKIP = lines(
    "test_lines_between (test_pass_plan.Curves.test_lines_between) ... ok",
    "test_sdx_roundtrip (test_sdx_file.Roundtrip.test_sdx_roundtrip) ... "
    "skipped 'no converted model in SYDRIX_HOME'",
    "test_broken (test_guard.Guard.test_broken) ... ERROR",
    "",
    "======================================================================",
    "ERROR: test_broken (test_guard.Guard.test_broken)",
    "----------------------------------------------------------------------",
    "Traceback (most recent call last):",
    "",
    "----------------------------------------------------------------------",
    "Ran 3 tests in 0.012s",
    "",
    "FAILED (errors=1, skipped=1)",
)
PY_OK = lines(
    "test_a (m.A.test_a) ... ok",
    "test_b (m.A.test_b) ... expected failure",
    "",
    "----------------------------------------------------------------------",
    "Ran 2 tests in 0.001s",
    "",
    "OK",
)


class EngineParser(unittest.TestCase):
    def test_skips_are_listed_with_their_kind(self) -> None:
        parsed = rt.parse_engine(ENGINE_OK)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (1, 0, 2))
        self.assertEqual(
            [(s.test, s.kind, s.reason) for s in parsed.skips],
            [
                ("metal_gemv_fp32", "hardware", "GPU runtime / metallib unavailable"),
                (
                    "qwen3_golden",
                    "not installed",
                    ".scratch/golden/qwen3/expected.json absent",
                ),
            ],
        )

    def test_a_reason_that_a_case_repeats_is_listed_once(self) -> None:
        line = "1:   SKIP (hardware): GPU runtime / metallib unavailable\n"
        self.assertEqual(
            rt.parse_engine(ENGINE_OK.replace(line, line * 3)), rt.parse_engine(ENGINE_OK)
        )

    def test_a_failed_case_with_a_skip_line_is_not_a_skip(self) -> None:
        parsed = rt.parse_engine(ENGINE_FAILED_AFTER_SKIP)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (0, 1, 0))
        self.assertEqual(parsed.skips, [])

    def test_the_output_that_ctest_repeats_after_a_failure_counts_once(self) -> None:
        again = ENGINE_FAILED_AFTER_SKIP.replace("1: ", "")
        parsed = rt.parse_engine(ENGINE_FAILED_AFTER_SKIP + again)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (0, 1, 0))

    def test_a_crash_in_the_middle_has_no_count(self) -> None:
        with self.assertRaisesRegex(rt.ParseError, "attention_long_context"):
            rt.parse_engine(ENGINE_CRASH)

    def test_no_count_line_is_an_error(self) -> None:
        with self.assertRaisesRegex(rt.ParseError, "no 'test case"):
            rt.parse_engine(lines("1: [ RUN  ] a", "1: [  OK  ] a"))

    def test_count_line_must_agree_with_the_case_lines(self) -> None:
        text = ENGINE_OK.replace("3 test case(s)", "4 test case(s)")
        with self.assertRaisesRegex(rt.ParseError, "count line"):
            rt.parse_engine(text)

    def test_skip_reason_without_kind_is_not_read(self) -> None:
        text = lines("1: [ RUN  ] old", "1:   SKIP: an old-format reason", "1: [ SKIP ] old")
        with self.assertRaisesRegex(rt.ParseError, "without a reason"):
            rt.parse_engine(text)

    def test_empty_output_is_an_error(self) -> None:
        with self.assertRaises(rt.ParseError):
            rt.parse_engine("")


class RustParser(unittest.TestCase):
    def test_skips_in_passing_tests_are_partial_and_failing_output_is_not_counted(self) -> None:
        parsed = rt.parse_rust(RUST_MIXED)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (2, 1, 2))
        self.assertEqual(
            [(s.test, s.kind, s.reason) for s in parsed.skips],
            [
                (
                    "[tests/smoke_models.rs (smoke_models)] "
                    "converted_models_answer_the_smoke_questions",
                    "not installed",
                    "there is no card for qwen3-old",
                ),
                (
                    "[tests/smoke_models.rs (smoke_models)] "
                    "converted_models_answer_the_smoke_questions",
                    "not installed",
                    "qwen3-0.6b q4_k_m is not converted",
                ),
                (
                    "[tests/cross_language.rs (cross_language)] "
                    "runtime_reports_units_and_runs_selftest",
                    "hardware",
                    "selftest: unsupported: no metallib",
                ),
            ],
        )
        self.assertTrue(all(s.partial for s in parsed.skips))

    def test_the_same_test_name_in_two_binaries_is_two_tests(self) -> None:
        text = lines(
            "     Running unittests src/lib.rs (target/debug/deps/sydrix_chat-aa11)",
            "running 1 test",
            "test parses ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;",
            "     Running tests/parses.rs (target/debug/deps/parses-bb22)",
            "running 1 test",
            "test parses ... ignored",
            "test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out;",
        )
        parsed = rt.parse_rust(text)
        self.assertEqual((parsed.passed, parsed.failed, parsed.ignored), (1, 0, 1))

    def test_a_binary_without_result_line_is_a_crash(self) -> None:
        text = lines(
            "     Running tests/x.rs (target/debug/deps/x-1f)",
            "running 2 tests",
            "test a ... ok",
        )
        with self.assertRaisesRegex(rt.ParseError, "stopped before"):
            rt.parse_rust(text)

    def test_cargo_compile_error_has_no_count(self) -> None:
        text = lines(
            "   Compiling sydrix-format v0.1.0",
            "error[E0425]: cannot find value `x` in this scope",
            "error: could not compile `sydrix-format` (lib test) due to 1 previous error",
        )
        with self.assertRaisesRegex(rt.ParseError, "no test binary"):
            rt.parse_rust(text)

    def test_empty_output_is_an_error(self) -> None:
        with self.assertRaises(rt.ParseError):
            rt.parse_rust("")

    def test_a_log_line_in_the_middle_of_a_test_line_does_no_harm(self) -> None:
        text = lines(
            "     Running tests/x.rs (target/debug/deps/x-1f)",
            "running 2 tests",
            "test a ... [sydrix info] loaded tiny",
            "ok",
            "test b ... ok",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;",
        )
        self.assertEqual(rt.parse_rust(text).passed, 2)

    def test_a_model_that_did_not_fit_is_installed(self) -> None:
        text = lines(
            "     Running tests/x.rs (target/debug/deps/x-1f)",
            "running 1 test",
            "test a ... ok",
            "successes:",
            "---- a stdout ----",
            "skip (not enough memory): mellum refused by memory admission",
            "",
            "successes:",
            "    a",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;",
        )
        parsed = rt.parse_rust(text)
        self.assertEqual((parsed.passed, parsed.skipped), (0, 1))
        self.assertEqual(parsed.skips[0].kind, rt.MEMORY)
        self.assertEqual(parsed.skips[0].reason, "mellum refused by memory admission")


class PythonParser(unittest.TestCase):
    def test_skip_is_not_installed_and_the_reason_is_unquoted(self) -> None:
        parsed = rt.parse_python(PY_SKIP)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (1, 1, 1))
        self.assertEqual(
            parsed.skips,
            [
                rt.Skip(
                    "test_sdx_roundtrip (test_sdx_file.Roundtrip.test_sdx_roundtrip)",
                    "not installed",
                    "no converted model in SYDRIX_HOME",
                )
            ],
        )

    def test_expected_failure_counts_as_passed(self) -> None:
        parsed = rt.parse_python(PY_OK)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (2, 0, 0))

    def test_missing_ran_line_is_an_error(self) -> None:
        with self.assertRaisesRegex(rt.ParseError, "Ran"):
            rt.parse_python("test_a (m.A.test_a) ... ok\n")

    def test_docstrings_and_prints_break_the_test_lines_but_not_the_counts(self) -> None:
        text = lines(
            "test_a (m.A.test_a)",
            "What it is about. ... ok",
            "test_b (m.A.test_b) ... printed by the test",
            "ok",
            "test_c (m.A.test_c)",
            'Needs a model. ... skipped "isn\'t there"',
            "test_d (m.A.test_d) ... printed first",
            "skipped 'needs node'",
            "Ran 4 tests in 0.001s",
            "",
            "OK (skipped=2)",
        )
        parsed = rt.parse_python(text)
        self.assertEqual((parsed.passed, parsed.failed, parsed.skipped), (2, 0, 2))
        self.assertEqual(
            [(s.test, s.reason) for s in parsed.skips],
            [("test_c (m.A.test_c)", "isn't there"), ("test_d (m.A.test_d)", "needs node")],
        )

    def test_a_skip_without_its_reason_is_an_error(self) -> None:
        with self.assertRaisesRegex(rt.ParseError, "reasons"):
            rt.parse_python(lines("Ran 1 test in 0.001s", "", "OK (skipped=1)"))

    def test_no_tests_is_an_error(self) -> None:
        with self.assertRaises(rt.ParseError):
            rt.parse_python(lines("Ran 0 tests in 0.000s", "", "NO TESTS RAN"))


def fake(name: str, code: str, parse=rt.parse_python) -> rt.Suite:
    return rt.Suite(name, (sys.executable, "-c", code), parse)


PY_TWO_OK = "print('test_a (m.A.test_a) ... ok'); print('Ran 1 tests in 0.1s'); print('OK')"


class RunSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tmp.name) / "logs"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_one(self, suite: rt.Suite) -> rt.SuiteResult:
        with redirect_stdout(io.StringIO()):
            return rt.run_suite(suite, cwd=Path(self.tmp.name), log_dir=self.log_dir)

    def test_passing_suite_has_no_problems_and_a_full_log(self) -> None:
        code = (
            "import sys\n"
            "print('a', flush=True)\n"
            "print('b', file=sys.stderr, flush=True)\n"
            "print('c', flush=True)\n"
        )
        suite = rt.Suite("order", (sys.executable, "-c", code), lambda text: rt.Parsed(passed=1))
        result = self.run_one(suite)
        self.assertTrue(result.ok)
        self.assertEqual(result.problems, [])
        self.assertEqual((self.log_dir / "order.log").read_text(), result.output)
        self.assertEqual(result.output.splitlines(), ["a", "b", "c"])

    def test_nonzero_exit_fails_even_with_a_valid_count(self) -> None:
        code = PY_TWO_OK + "; import sys; sys.exit(3)"
        result = self.run_one(fake("exit3", code))
        self.assertFalse(result.ok)
        self.assertEqual(result.problems, ["exit code 3"])

    def test_silent_suite_has_no_count_and_fails(self) -> None:
        result = self.run_one(fake("silent", "pass"))
        self.assertFalse(result.ok)
        self.assertIn("no usable test count", result.problems[0])

    def test_crash_in_the_middle_fails(self) -> None:
        code = "import os; print('[ RUN  ] x', flush=True); os._exit(139)"
        result = self.run_one(fake("crash", code, rt.parse_engine))
        self.assertFalse(result.ok)
        self.assertIn("exit code 139", result.problems)
        self.assertIn("no usable test count", result.problems[1])

    def test_missing_command_fails_as_not_started(self) -> None:
        suite = rt.Suite("absent", ("no-such-command-for-run-tests",), rt.parse_python)
        result = self.run_one(suite)
        self.assertFalse(result.ok)
        self.assertIsNone(result.parsed)
        self.assertEqual(result.problems, ["could not start no-such-command-for-run-tests"])

    def test_a_failed_test_fails_the_suite(self) -> None:
        code = "print('Ran 1 test in 0.1s'); print('FAILED (failures=1)')"
        result = self.run_one(fake("red", code))
        self.assertFalse(result.ok)
        self.assertEqual(result.problems, ["1 failed"])


class Summary(unittest.TestCase):
    def results(self) -> list[rt.SuiteResult]:
        suite = rt.Suite("engine", ("x",), rt.parse_engine)
        rust = rt.Suite("rust", ("x",), rt.parse_rust)
        py = rt.Suite("python-ane", ("x",), rt.parse_python)
        return [
            rt.SuiteResult(
                suite,
                rt.parse_engine(ENGINE_OK),
                [],
                34.5,
                ENGINE_OK,
                Path("engine.log"),
            ),
            rt.SuiteResult(
                rust,
                rt.parse_rust(RUST_MIXED),
                ["1 failed"],
                120.0,
                RUST_MIXED,
                Path("rust.log"),
            ),
            rt.SuiteResult(py, None, ["exit code 1"], 2.0, "", Path("python-ane.log")),
        ]

    def test_text_summary_groups_by_kind_then_reason(self) -> None:
        text = "\n".join(rt.render_text(self.results()))
        self.assertIn("hardware: 2", text)
        self.assertIn("not installed: 3", text)
        self.assertIn("    engine: metal_gemv_fp32", text)
        self.assertIn(
            "    rust: [tests/cross_language.rs (cross_language)] "
            "runtime_reports_units_and_runs_selftest (skipped in full or in part)",
            text,
        )
        self.assertIn("Totals: 3 passed, 4 skipped, 1 failed; 2 of 3 suites failed", text)
        self.assertIn("counted as skipped, not as passed", text)

    def test_markdown_has_the_counts_table_and_the_list(self) -> None:
        md = rt.render_markdown(self.results())
        self.assertIn("| engine | 1 | 2 | 0 | 34.5 | passed |", md)
        self.assertIn("| rust | 2 | 2 | 1 | 120.0 | FAILED: 1 failed |", md)
        self.assertIn("| python-ane | - | - | - | 2.0 | FAILED: exit code 1 |", md)
        self.assertIn("**hardware**: 2", md)
        self.assertIn("  - engine: qwen3_golden", md)

    def test_no_skips_says_none(self) -> None:
        self.assertIn("  none", "\n".join(rt.render_text([])))


class Main(unittest.TestCase):
    def test_exit_status_and_step_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            summary = Path(tmp) / "summary.md"
            green = rt.Suite("green", (sys.executable, "-c", PY_TWO_OK), rt.parse_python)
            red = rt.Suite("red", (sys.executable, "-c", "print('nothing')"), rt.parse_python)
            env = {"GITHUB_STEP_SUMMARY": str(summary)}
            with mock.patch.dict(os.environ, env), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(rt.main([green], log_dir), 0)
                self.assertEqual(rt.main([green, red], log_dir), 1)
            self.assertIn("red: no test count", out.getvalue())
            self.assertIn("----- red log:", out.getvalue())
            self.assertIn("## Test summary", summary.read_text())
            self.assertEqual(summary.read_text().count("## Test summary"), 2)

    def test_default_suites_are_the_ones_the_task_lists(self) -> None:
        names = [s.name for s in rt.SUITES]
        self.assertEqual(
            names,
            [
                "engine",
                "rust",
                "python-ane",
                "python-eval",
                "python-kernels",
                "python-stress",
                "python-scripts",
            ],
        )


if __name__ == "__main__":
    unittest.main()
