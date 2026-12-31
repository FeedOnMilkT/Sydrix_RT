#!/usr/bin/env python3
"""Runs every test suite of Sydrix_RT and reports which tests did not really run.

Run by `scripts/dev test` after the C++ build. Exit status 1 if a suite failed, failed to start,
or printed no test count (a crash, or output this script does not understand). A skipped test is
not a pass: the harnesses print one reason line per skip, and the skips are listed at the end.
Each parser is a pure function from the output text to a `Parsed`, so the formats are tested
with samples in scripts/test_run_tests.py.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "build" / "test-logs"

HARDWARE = "hardware"
MEMORY = "not enough memory"  # for a model that is installed
NOT_INSTALLED = "not installed"
KINDS = (HARDWARE, MEMORY, NOT_INSTALLED)


class ParseError(Exception):
    """The output of a suite holds no test count, or skips without a reason."""


@dataclass(frozen=True)
class Skip:
    test: str
    kind: str
    reason: str
    # A Rust test that passed after printing a skip line may still have checked other cases.
    partial: bool = False


@dataclass
class Parsed:
    passed: int = 0
    failed: int = 0
    skipped: int = 0  # tests with at least one skip line
    ignored: int = 0
    skips: list[Skip] = field(default_factory=list)


@dataclass(frozen=True)
class Suite:
    name: str  # also the log file name: build/test-logs/<name>.log
    argv: tuple[str, ...]
    parse: Callable[[str], Parsed]


@dataclass
class SuiteResult:
    suite: Suite
    parsed: Parsed | None
    problems: list[str]
    seconds: float
    output: str
    log_path: Path

    @property
    def ok(self) -> bool:
        return not self.problems


# C++ test binary, run through `ctest --verbose`, which prefixes each line with "N: ". After a
# failure ctest prints everything once more without the prefix (outputOnFailure of the preset).
CTEST_PREFIX = re.compile(r"^\d+: ")
ENGINE_CASE = re.compile(r"^\[ *(RUN|OK|FAIL|SKIP) *\] (.+)$")
ENGINE_SKIP = re.compile(r"^  SKIP \((hardware|not installed)\): (.+)$")
ENGINE_COUNT = re.compile(r"^(\d+) test case\(s\), (\d+) failed, (\d+) skipped$")


def parse_engine(text: str) -> Parsed:
    """Parses the C++ test binary: one RUN, optional SKIP reasons, one result per case."""
    cases: list[tuple[str, str]] = []
    skips: list[Skip] = []
    current: str | None = None
    reasons: list[Skip] = []
    totals: tuple[int, int, int] | None = None
    for raw in text.splitlines():
        line, prefixed = CTEST_PREFIX.subn("", raw)
        if not prefixed:
            continue
        if m := ENGINE_CASE.match(line):
            status, name = m.groups()
            if status == "RUN":
                if current is not None:
                    raise ParseError(f"case {current} has no result before {name} starts")
                current, reasons = name, []
                continue
            if current != name:
                raise ParseError(f"result of {name} without its start")
            if status == "SKIP" and not reasons:
                raise ParseError(f"{name} is skipped without a reason line")
            if status == "OK" and reasons:
                raise ParseError(f"{name} printed a skip reason but reports OK")
            cases.append((name, status))
            if status == "SKIP":
                skips.extend(dict.fromkeys(reasons))  # once, however many models it tries
            current = None
        elif m := ENGINE_SKIP.match(line):
            if current is None:
                raise ParseError("skip reason outside a test case")
            kind, reason = m.groups()
            reasons.append(Skip(current, kind, reason))
        elif m := ENGINE_COUNT.match(line):
            totals = (int(m[1]), int(m[2]), int(m[3]))
    if current is not None:
        raise ParseError(f"output ends inside {current}: the binary stopped")
    if totals is None:
        raise ParseError("no 'test case(s)' count line")
    statuses = [status for _, status in cases]
    counted = (len(cases), statuses.count("FAIL"), statuses.count("SKIP"))
    if counted != totals:
        raise ParseError(f"count line says {totals}, the case lines say {counted}")
    return Parsed(
        passed=statuses.count("OK"),
        failed=statuses.count("FAIL"),
        skipped=statuses.count("SKIP"),
        skips=skips,
    )


# Rust: one `Running` or `Doc-tests` header per test binary, as printed by cargo.
CARGO_RUNNING = re.compile(r"^\s*Running (?P<what>.+?) \((?P<path>[^()]*)\)$")
CARGO_DOCTESTS = re.compile(r"^\s*Doc-tests (?P<crate>\S+)$")
RUST_RESULT = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored")
RUST_BLOCK = re.compile(r"^---- (.+) stdout ----$")
RUST_SKIP = re.compile(r"^skip(?: \((?P<kind>hardware|not enough memory)\))?: (?P<reason>.+)$")


@dataclass
class _Binary:
    label: str
    blocks: dict[str, list[str]] = field(default_factory=dict)  # output of the tests that passed
    in_successes: bool = False
    result: tuple[int, int, int] | None = None


def _binary_label(line: str) -> str | None:
    """`Running tests/x.rs (target/debug/deps/x-1f2e)` -> `tests/x.rs (x)`; same for doc-tests."""
    if m := CARGO_RUNNING.match(line):
        stem = Path(m["path"]).name.rsplit("-", 1)[0]
        return f"{m['what']} ({stem})"
    if m := CARGO_DOCTESTS.match(line):
        return f"doc-tests {m['crate']}"
    return None


def _split_binaries(text: str) -> list[_Binary]:
    """Cuts the cargo output into one part per test binary, each with its own result line."""
    done: list[_Binary] = []
    current: _Binary | None = None
    block: list[str] | None = None
    for line in text.splitlines():
        label = _binary_label(line)
        if label is not None:
            if current is not None:
                raise ParseError(f"{current.label} printed no 'test result' line")
            current, block = _Binary(label), None
            continue
        if current is None:
            continue  # compiler and progress output between the test binaries
        if line in ("successes:", "failures:"):
            current.in_successes, block = line == "successes:", None
            continue
        if m := RUST_RESULT.match(line):
            current.result = (int(m[1]), int(m[2]), int(m[3]))
            done.append(current)
            current, block = None, None
            continue
        if current.in_successes and (m := RUST_BLOCK.match(line)):
            block = current.blocks.setdefault(m[1], [])
        elif block is not None:
            block.append(line)
    if current is not None:
        raise ParseError(f"{current.label} stopped before its 'test result' line")
    return done


def parse_rust(text: str) -> Parsed:
    """Parses `cargo test --no-fail-fast -- --show-output`, binary by binary.

    Skip lines count only for a test that passed: a failing test's output is under `failures:`.
    The same test name may occur in several binaries, so every name carries its binary label.
    The counts are those of the result lines. The `test x ... ok` lines cannot be counted: the
    engine logs past libtest, into the middle of them.
    """
    binaries = _split_binaries(text)
    if not binaries:
        raise ParseError("no test binary and no 'test result' line")
    parsed = Parsed()
    for b in binaries:
        assert b.result is not None  # _split_binaries keeps only binaries with a result line
        passed, failed, ignored = b.result
        skipped = 0
        for name, block in b.blocks.items():
            if found := _rust_skips(block):
                skipped += 1
                test = f"[{b.label}] {name}"
                parsed.skips.extend(Skip(test, kind, why, partial=True) for kind, why in found)
        parsed.passed += passed - skipped
        parsed.skipped += skipped
        parsed.failed += failed
        parsed.ignored += ignored
    return parsed


def _rust_skips(lines: list[str]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for line in lines:
        if m := RUST_SKIP.match(line.strip()):
            found.append((m["kind"] or NOT_INSTALLED, m["reason"]))
    return found


# unittest -v: `test_x (module.Class.test_x) ... skipped 'reason'`. A test with a docstring has its
# first line on a line of its own before the dots, and what a test prints comes after them.
PY_RAN = re.compile(r"^Ran (\d+) tests? in ")
PY_END = re.compile(r"^(?:OK|FAILED)(?: \((.*)\))?$")
PY_NAME = re.compile(r"^(\w+ \([^()]*\))")
PY_SKIP = re.compile(r"(?:^|\.\.\. )skipped (['\"].*)$")


def parse_python(text: str) -> Parsed:
    """Parses `python -m unittest discover -v`. Every skip counts as not installed."""
    ran: int | None = None
    ended: dict[str, int] | None = None
    name = "?"
    parsed = Parsed()
    for line in text.splitlines():
        if m := PY_NAME.match(line):
            name = m[1]
        if m := PY_SKIP.search(line):
            parsed.skips.append(Skip(name, NOT_INSTALLED, _python_reason(m[1])))
        elif m := PY_RAN.match(line):
            ran = int(m[1])
        elif ran is not None and (m := PY_END.match(line)):
            parts = (part.split("=") for part in (m[1] or "").split(", ") if part)
            ended = {key: int(count) for key, count in parts}
    if ran is None or ended is None:
        raise ParseError("no 'Ran N tests' line, or none that says how it ended")
    parsed.skipped = ended.get("skipped", 0)
    parsed.failed = sum(ended.get(k, 0) for k in ("failures", "errors", "unexpected successes"))
    parsed.passed = max(0, ran - parsed.skipped - parsed.failed)
    if len(parsed.skips) != parsed.skipped:
        raise ParseError(f"{parsed.skipped} skipped, but {len(parsed.skips)} reasons")
    return parsed


def _python_reason(rest: str) -> str:
    """The reason is a Python string literal: `'no model'` -> `no model`."""
    text = rest.strip()
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text
    return value if isinstance(value, str) else text


PY = ("uv", "run", "--project", "tools", "python", "-m", "unittest", "discover", "-v", "-s")
SUITES = (
    Suite("engine", ("ctest", "--preset", "dev", "--verbose"), parse_engine),
    Suite(
        "rust",
        ("cargo", "test", "--workspace", "--no-fail-fast", "--", "--show-output"),
        parse_rust,
    ),
    Suite("python-ane", (*PY, "tools/ane"), parse_python),
    Suite("python-eval", (*PY, "tools/eval"), parse_python),
    Suite("python-kernels", (*PY, "tools/bench/kernels"), parse_python),
    Suite("python-stress", (*PY, "tools/bench/stress"), parse_python),
    Suite(
        "python-scripts",
        ("python3", "-m", "unittest", "discover", "-v", "-s", "scripts"),
        parse_python,
    ),
)


def run_suite(suite: Suite, cwd: Path = ROOT, log_dir: Path = LOG_DIR) -> SuiteResult:
    """Runs one suite, writes its whole output to a log file, and judges it.

    A suite has failed when its command cannot start, exits non-zero, prints no count the parser
    understands, or has a failed test. Ctrl-C stops the command and is raised to the caller.
    """
    print(f"==> {suite.name}: {shlex.join(suite.argv)}", flush=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{suite.name}.log"
    start = time.monotonic()
    chunks: list[str] = []
    problems: list[str] = []
    code: int | None = None
    with log_path.open("w", encoding="utf-8") as log:
        try:
            proc = subprocess.Popen(
                list(suite.argv),
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as err:
            message = f"could not start {suite.argv[0]}: {err}\n"
            log.write(message)
            chunks.append(message)
            problems.append(f"could not start {suite.argv[0]}")
        else:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    log.write(line)
                    chunks.append(line)
                code = proc.wait()
            except KeyboardInterrupt:
                _stop(proc)
                raise
            finally:
                proc.stdout.close()
    output = "".join(chunks)
    seconds = time.monotonic() - start
    parsed: Parsed | None = None
    if code is not None:
        if code != 0:
            problems.append(f"exit code {code}")
        try:
            parsed = suite.parse(output)
        except ParseError as err:
            problems.append(f"no usable test count ({err})")
    if parsed is not None and parsed.failed:
        problems.append(f"{parsed.failed} failed")
    return SuiteResult(suite, parsed, problems, seconds, output, log_path)


def _stop(proc: subprocess.Popen[str]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def report_line(result: SuiteResult) -> str:
    """`engine: 12 passed, 2 skipped, 0 failed (34.5 s)`, plus the reasons if it failed."""
    if result.parsed is None:
        counts = "no test count"
    else:
        p = result.parsed
        counts = f"{p.passed} passed, {p.skipped} skipped, {p.failed} failed"
        if p.ignored:
            counts += f", {p.ignored} ignored"
    line = f"{result.suite.name}: {counts} ({result.seconds:.1f} s)"
    if result.problems:
        line += " FAILED: " + "; ".join(result.problems)
    return line


def run_all(
    suites: Sequence[Suite] = SUITES, cwd: Path = ROOT, log_dir: Path = LOG_DIR
) -> list[SuiteResult]:
    """Runs every suite, even after one failed, and prints the log of each failed one."""
    results: list[SuiteResult] = []
    for suite in suites:
        result = run_suite(suite, cwd, log_dir)
        print(report_line(result), flush=True)
        if not result.ok:
            print(f"----- {suite.name} log: {result.log_path} -----")
            print(result.output, end="" if result.output.endswith("\n") else "\n")
            print("-----", flush=True)
        results.append(result)
    return results


@dataclass(frozen=True)
class SkipSection:
    kind: str
    count: int
    reasons: list[tuple[str, list[str]]]  # reason -> names of the tests with that reason


def skip_sections(results: Sequence[SuiteResult]) -> list[SkipSection]:
    """Groups the skips by kind of reason, then by reason, with the suite and test names."""
    sections: list[SkipSection] = []
    for kind in KINDS:
        by_reason: dict[str, list[str]] = {}
        for result in results:
            if result.parsed is None:
                continue
            for skip in result.parsed.skips:
                if skip.kind != kind:
                    continue
                mark = " (skipped in full or in part)" if skip.partial else ""
                name = f"{result.suite.name}: {skip.test}{mark}"
                by_reason.setdefault(skip.reason, []).append(name)
        if by_reason:
            count = sum(len(names) for names in by_reason.values())
            sections.append(SkipSection(kind, count, list(by_reason.items())))
    return sections


def _totals(results: Sequence[SuiteResult]) -> tuple[int, int, int]:
    parsed = [r.parsed for r in results if r.parsed is not None]
    return (
        sum(p.passed for p in parsed),
        sum(p.skipped for p in parsed),
        sum(p.failed for p in parsed),
    )


PARTIAL_NOTE = (
    "A Rust test that passed but printed a skip line may still have checked other cases. It is "
    "counted as skipped, not as passed."
)


def render_text(results: Sequence[SuiteResult]) -> list[str]:
    """The end-of-run summary for the console."""
    lines = ["Skipped tests (these did not run in full):"]
    sections = skip_sections(results)
    if not sections:
        lines.append("  none")
    for section in sections:
        lines.append(f"{section.kind}: {section.count}")
        for reason, names in section.reasons:
            lines.append(f"  {reason}")
            lines.extend(f"    {name}" for name in names)
    passed, skipped, failed = _totals(results)
    failed_suites = sum(not r.ok for r in results)
    lines.append("")
    lines.append(
        f"Totals: {passed} passed, {skipped} skipped, {failed} failed; "
        f"{failed_suites} of {len(results)} suites failed"
    )
    if any(s.partial for r in results if r.parsed for s in r.parsed.skips):
        lines.append(PARTIAL_NOTE)
    return lines


def render_markdown(results: Sequence[SuiteResult]) -> str:
    """The same summary as Markdown, for $GITHUB_STEP_SUMMARY."""
    lines = [
        "## Test summary",
        "",
        "| Suite | Passed | Skipped | Failed | Seconds | Result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        p = r.parsed
        cells = [str(p.passed), str(p.skipped), str(p.failed)] if p else ["-", "-", "-"]
        result = "passed" if r.ok else "FAILED: " + "; ".join(r.problems)
        lines.append(f"| {r.suite.name} | {' | '.join(cells)} | {r.seconds:.1f} | {result} |")
    passed, skipped, failed = _totals(results)
    lines.append(f"| **Total** | {passed} | {skipped} | {failed} | | |")
    lines += ["", "### Skipped tests", ""]
    sections = skip_sections(results)
    if not sections:
        lines.append("None.")
    for section in sections:
        lines.append(f"**{section.kind}**: {section.count}")
        lines.append("")
        for reason, names in section.reasons:
            lines.append(f"- {reason}")
            lines.extend(f"  - {name}" for name in names)
        lines.append("")
    if any(s.partial for r in results if r.parsed for s in r.parsed.skips):
        lines += [PARTIAL_NOTE, ""]
    return "\n".join(lines) + "\n"


def main(suites: Sequence[Suite] = SUITES, log_dir: Path = LOG_DIR) -> int:
    try:
        results = run_all(suites, log_dir=log_dir)
    except KeyboardInterrupt:
        print("\ninterrupted: the running test command was stopped", file=sys.stderr)
        return 130
    print()
    for line in render_text(results):
        print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(render_markdown(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
