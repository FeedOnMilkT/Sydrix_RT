"""Benchmark Sydrix against llama.cpp (and optionally MLX-LM) on the same model.

Steps:
  1. cargo build --release -p sydrix-cli, then `sydrix bench` (pp and tg tests, JSON out)
  2. llama-bench on the GGUF the .sdx was converted from, same -p/-n/-d/-r, -ngl 99, -fa 1
     (the pinned build from build_llama_cpp.sh; flash-attention setting is recorded)
  3. optional: mlx_lm.benchmark for an MLX model given with --mlx-model (pp and tg@d0 only;
     MLX-LM has no context-depth option). Never downloads anything: the model must exist.

Outputs:
  .scratch/bench/<YYYYMMDD>-<topic>/   raw JSON and logs of every tool, summary.json, summary.md
  --baseline   tools/bench/baselines/bench-<model>-<quant>-<chip>.json (our numbers, references,
               versions, commit); overwrites the previous baseline of that combination
  --check      compare with that baseline; exit 1 if tg128@d0 or pp512 dropped more than 5%

Usage: scripts/dev bench <model-id | path.sdx> [--quant q4_k_m] [-p 128,512] [-n 128]
                         [-d 0,1024] [-r 5] [--warmup 1] [--topic NAME] [--mlx-model REPO]
                         [--skip-llama] [--skip-build] [--baseline | --check]
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from gpu_slot import gpu_slot

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "tools" / "bench"
BUILD_LLAMA_SCRIPT = BENCH_DIR / "compare" / "build_llama_cpp.sh"
BASELINE_DIR = BENCH_DIR / "baselines"
SYDRIX_BIN = REPO_ROOT / "build" / "cargo" / "release" / "sydrix"
CHECKED_TESTS = ("tg128@d0", "pp512")
REGRESSION_LIMIT = 0.05
# Same toolchain prefix as scripts/dev (rust-toolchain.toml pins the version).
TOOL_PATH = ":".join(
    [
        "/opt/homebrew/opt/rustup/bin",
        str(Path.home() / ".cargo" / "bin"),
        os.environ.get("PATH", ""),
    ]
)


def sydrix_home() -> Path:
    return Path(os.environ.get("SYDRIX_HOME", Path.home() / ".sydrix"))


def pinned_llama() -> tuple[str, str]:
    """The llama.cpp tag and commit, read from the build script (their single source)."""
    text = BUILD_LLAMA_SCRIPT.read_text()
    tag = re.search(r'^LLAMA_CPP_TAG="([^"]+)"', text, re.MULTILINE)
    sha = re.search(r'^LLAMA_CPP_SHA="([0-9a-f]{40})"', text, re.MULTILINE)
    if tag is None or sha is None:
        raise SystemExit(f"cannot read the pinned llama.cpp tag and sha from {BUILD_LLAMA_SCRIPT}")
    return tag.group(1), sha.group(1)


def chip_id() -> str:
    """Same id as the roofline calibration (e.g. apple-m2-pro-16gc)."""
    sys.path.insert(0, str(BENCH_DIR / "roofline"))
    # Imported late: run_roofline is a script, not a package, and only --baseline/--check need it.
    from run_roofline import chip_metadata

    return str(chip_metadata()["id"])


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def run_logged(cmd: list[str], log_path: Path, stdout_path: Path | None = None) -> str:
    """Runs a tool, keeps its stderr in a log file and returns its stdout."""
    with log_path.open("w") as log:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env={**os.environ, "PATH": TOOL_PATH},
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            check=False,
        )
    if stdout_path is not None:
        stdout_path.write_text(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"{cmd[0]} failed with exit code {proc.returncode}; see {log_path}")
    return proc.stdout


def gguf_of_sdx(source: dict[str, Any]) -> Path:
    """The GGUF the .sdx was converted from, in the Hugging Face cache (sdx-format.md §2.2).

    Same layout as sydrix-convert's source::resolve: <hub>/models--<org>--<name>/snapshots/
    <commit>/<file>.
    """
    repo_id = source.get("id")
    revision = source.get("revision")
    filename = source.get("file")
    if not (repo_id and revision and filename):
        raise SystemExit(f"the .sdx source has no id/revision/file: {source}")
    hub = Path(os.environ.get("HF_HUB_CACHE", sydrix_home() / "hf-cache"))
    path = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision / filename
    if not path.is_file():
        raise SystemExit(f"{path} is missing; fetch the repo with scripts/dev hf-fetch {repo_id}")
    return path


def llama_bench_rows(
    binary: Path,
    gguf: Path,
    args: argparse.Namespace,
    pinned_sha: str,
    run_dir: Path,
) -> dict[str, dict[str, Any]]:
    """llama-bench results keyed by sydrix test name (pp<p> / tg<n>@d<d>).

    Two invocations, so pp is not repeated at every depth: pp at depth 0 only, tg at each
    depth. `-fa 1` is passed explicitly and the value used is recorded in the summary.
    """
    common = ["-m", str(gguf), "-r", str(args.reps), "-ngl", "99", "-fa", "1", "-o", "json"]
    runs = {
        "pp": [str(binary), *common, "-p", args.prompt, "-n", "0", "-d", "0"],
        "tg": [str(binary), *common, "-p", "0", "-n", args.gen, "-d", args.depth],
    }
    rows: dict[str, dict[str, Any]] = {}
    for kind, cmd in runs.items():
        out = run_logged(
            cmd,
            run_dir / f"llama-{kind}.err.log",
            stdout_path=run_dir / f"llama-{kind}.json",
        )
        for row in json.loads(out):
            if not row["build_commit"] or not pinned_sha.startswith(row["build_commit"]):
                raise SystemExit(
                    f"llama-bench reports build {row['build_commit']}, expected {pinned_sha[:7]}"
                )
            if row["n_gen"] == 0:
                name = f"pp{row['n_prompt']}"
            else:
                name = f"tg{row['n_gen']}@d{row['n_depth']}"
            rows[name] = {
                "tokens_per_second": row["avg_ts"],
                "stddev": row["stddev_ts"],
                "samples": row["samples_ts"],
                "flash_attn": row["flash_attn"],
                "n_gpu_layers": row["n_gpu_layers"],
            }
    return rows


def mlx_rows(model: str, args: argparse.Namespace, run_dir: Path) -> dict[str, dict[str, Any]]:
    """mlx_lm.benchmark results for pp<p> (prompt_tps) and tg<n>@d0 (generation_tps).

    The tool prints `Averages: prompt_tps=..., generation_tps=..., peak_memory=...` and draws
    its own random prompt ids, so its prompts are not the same ids as sydrix's.
    """
    average = re.compile(r"^Averages: (.*)$", re.MULTILINE)

    def averages(cmd: list[str], log: str) -> dict[str, float]:
        out = run_logged(cmd, run_dir / f"mlx-{log}.err.log")
        match = average.search(out)
        if match is None:
            raise SystemExit(f"no 'Averages:' line in mlx_lm.benchmark output ({log})")
        return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", match.group(1))}

    base = [sys.executable, "-m", "mlx_lm.benchmark", "--model", model, "-n", str(args.reps)]
    rows: dict[str, dict[str, Any]] = {}
    for p in parse_list(args.prompt):
        avg = averages([*base, "-p", str(p), "-g", "1"], f"pp{p}")
        rows[f"pp{p}"] = {"tokens_per_second": avg["prompt_tps"], "stddev": None}
    for n in parse_list(args.gen):
        avg = averages([*base, "-p", "1", "-g", str(n)], f"tg{n}")
        rows[f"tg{n}@d0"] = {"tokens_per_second": avg["generation_tps"], "stddev": None}
    return rows


def parse_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def mlx_version() -> str | None:
    try:
        return importlib.metadata.version("mlx-lm")
    except importlib.metadata.PackageNotFoundError:
        return None


def summarize(
    sydrix: dict[str, Any],
    llama: dict[str, dict[str, Any]],
    mlx: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for test in sydrix["tests"]:
        name = test["name"]
        ours = test["tokens_per_second"]
        ref = llama.get(name)
        mlx_ref = mlx.get(name)
        bandwidth = test["bandwidth_gb_s"]
        rows.append(
            {
                "test": name,
                "sydrix_tps": ours["mean"],
                "sydrix_stddev": ours["stddev"],
                "sydrix_gb_s": bandwidth["mean"] if bandwidth else None,
                "gpu_busy_fraction": test["gpu_busy_fraction"],
                "llama_tps": ref["tokens_per_second"] if ref else None,
                "llama_stddev": ref["stddev"] if ref else None,
                "mlx_tps": mlx_ref["tokens_per_second"] if mlx_ref else None,
                "ratio_sydrix_over_llama": ours["mean"] / ref["tokens_per_second"] if ref else None,
            }
        )
    return rows


def fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def markdown_table(model: str, quant: str, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"Model `{model}` quant `{quant}`",
        "",
        "| test | sydrix t/s | llama.cpp t/s | MLX t/s | sydrix/llama | sydrix GB/s | GPU busy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        busy = f"{r['gpu_busy_fraction'] * 100:.1f}%"
        lines.append(
            f"| {r['test']} | {fmt(r['sydrix_tps'])} ± {fmt(r['sydrix_stddev'])} "
            f"| {fmt(r['llama_tps'])} | {fmt(r['mlx_tps'])} "
            f"| {fmt(r['ratio_sydrix_over_llama'], 3)} | {fmt(r['sydrix_gb_s'], 1)} | {busy} |"
        )
    return "\n".join(lines) + "\n"


def baseline_path(model: str, quant: str, chip: str) -> Path:
    return BASELINE_DIR / f"bench-{model}-{quant}-{chip}.json"


def write_baseline(
    path: Path,
    sydrix: dict[str, Any],
    rows: list[dict[str, Any]],
    llama_meta: dict[str, Any],
    mlx: dict[str, dict[str, Any]],
    chip: str,
    commit: str,
) -> None:
    baseline = {
        "schema": 1,
        "model_id": sydrix["model_id"],
        "quant": sydrix["quant"],
        "chip": chip,
        "commit": commit,
        "timestamp": sydrix["timestamp"],
        "reps": sydrix["settings"]["reps"],
        "warmup": sydrix["settings"]["warmup"],
        "sydrix": {
            r["test"]: {
                "tok_s": r["sydrix_tps"],
                "stddev": r["sydrix_stddev"],
                "gb_s": r["sydrix_gb_s"],
            }
            for r in rows
        },
        "reference": {
            "llama_cpp": {
                r["test"]: {"tok_s": r["llama_tps"], "stddev": r["llama_stddev"]}
                for r in rows
                if r["llama_tps"] is not None
            },
            "mlx": {name: {"tok_s": v["tokens_per_second"]} for name, v in mlx.items()},
        },
        "versions": {
            "sydrix_engine": sydrix["engine"],
            # No local paths here: this file is committed.
            "llama_cpp": {k: v for k, v in llama_meta.items() if k != "gguf"},
            "mlx_lm": mlx_version(),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2) + "\n")


def check_against(path: Path, rows: list[dict[str, Any]]) -> int:
    if not path.is_file():
        print(f"no baseline {path}; run with --baseline first", file=sys.stderr)
        return 2
    baseline = json.loads(path.read_text())["sydrix"]
    current = {r["test"]: r["sydrix_tps"] for r in rows}
    failed = False
    for name in CHECKED_TESTS:
        if name not in current or name not in baseline:
            print(f"{name}: not measured in both runs", file=sys.stderr)
            return 2
        ref, now = baseline[name]["tok_s"], current[name]
        change = (now - ref) / ref
        verdict = "REGRESSION" if change < -REGRESSION_LIMIT else "ok"
        failed |= verdict == "REGRESSION"
        print(f"{name}: {now:.2f} tok/s vs baseline {ref:.2f} ({change:+.1%}) {verdict}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", help="model id (e.g. qwen3-0.6b) or a .sdx path")
    parser.add_argument("--quant", help="quant file under the model directory")
    parser.add_argument("-p", "--prompt", default="128,256,512,1024,2048")
    parser.add_argument("-n", "--gen", default="128")
    parser.add_argument("-d", "--depth", default="0,1024,4096")
    parser.add_argument("-r", "--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", choices=["dedicated", "companion"], default="dedicated")
    parser.add_argument("--topic", help="run directory suffix (default: model and quant)")
    parser.add_argument("--mlx-model", help="MLX model repo id or local path (not downloaded)")
    parser.add_argument("--skip-llama", action="store_true", help="do not run llama-bench")
    parser.add_argument("--skip-build", action="store_true", help="use the existing release binary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="write the baseline file")
    mode.add_argument("--check", action="store_true", help="fail on a regression vs baseline")
    args = parser.parse_args()

    llama_tag, llama_sha = pinned_llama()
    today = dt.datetime.now().strftime("%Y%m%d")
    topic = args.topic or f"{Path(args.model).name.removesuffix('.sdx')}-{args.quant or 'default'}"
    run_dir = REPO_ROOT / ".scratch" / "bench" / f"{today}-{topic}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        run_logged(["cargo", "build", "--release", "-p", "sydrix-cli"], run_dir / "cargo-build.log")
    sydrix_json = run_dir / "sydrix.json"
    sydrix_cmd = [
        str(SYDRIX_BIN),
        "--profile",
        args.profile,
        "bench",
        args.model,
        "-p",
        args.prompt,
        "-n",
        args.gen,
        "-d",
        args.depth,
        "-r",
        str(args.reps),
        "--warmup",
        str(args.warmup),
        "--out",
        str(sydrix_json),
    ]
    if args.quant:
        sydrix_cmd += ["--quant", args.quant]
    run_logged(sydrix_cmd, run_dir / "sydrix.log", stdout_path=run_dir / "sydrix.md")
    sydrix = json.loads(sydrix_json.read_text())
    model, quant = sydrix["model_id"], sydrix["quant"]

    llama: dict[str, dict[str, Any]] = {}
    llama_meta: dict[str, Any] = {"tag": llama_tag, "sha": llama_sha, "flash_attn": None}
    if not args.skip_llama:
        binary = sydrix_home() / "tools" / "llama.cpp" / llama_tag / "build" / "bin" / "llama-bench"
        if not binary.is_file():
            raise SystemExit(f"{binary} is missing; run scripts/dev bench-deps")
        gguf = gguf_of_sdx(sydrix["source"])
        with gpu_slot(f"llama-bench {model}", wait_seconds=600):
            llama = llama_bench_rows(binary, gguf, args, llama_sha, run_dir)
        flash = {row["flash_attn"] for row in llama.values()}
        llama_meta["flash_attn"] = "on" if flash == {1} else "off" if flash == {0} else "mixed"
        llama_meta["gguf"] = str(gguf)

    mlx: dict[str, dict[str, Any]] = {}
    if args.mlx_model:
        with gpu_slot(f"mlx-lm {args.mlx_model}", wait_seconds=600):
            mlx = mlx_rows(args.mlx_model, args, run_dir)

    rows = summarize(sydrix, llama, mlx)
    chip = chip_id()
    commit = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    summary = {
        "model_id": model,
        "quant": quant,
        "chip": chip,
        "git_commit": commit,
        "git_dirty": dirty,
        "timestamp": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sydrix": {k: v for k, v in sydrix.items() if k != "tests"},
        "llama_cpp": llama_meta,
        "mlx_lm": {"version": mlx_version(), "model": args.mlx_model} if args.mlx_model else None,
        "rows": rows,
        "raw_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = markdown_table(model, quant, rows)
    (run_dir / "summary.md").write_text(table)
    print(table, end="")
    print(f"summary  {run_dir / 'summary.json'}")

    if args.baseline:
        path = baseline_path(model, quant, chip)
        write_baseline(path, sydrix, rows, llama_meta, mlx, chip, commit)
        print(f"baseline {path}")
    if args.check:
        return check_against(baseline_path(model, quant, chip), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
