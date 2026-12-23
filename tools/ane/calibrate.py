"""Calibrates how prefill is split between GPU and Neural Engine for one model on this Mac.

Predicts the best split from the machine's roofline (split_model.py), builds its graphs
(build_ffn.py), times them in the engine, corrects the model with what was measured, and repeats
until it predicts nothing faster. The fastest split must also be accurate enough
(tools/eval/quality.py); a smaller one takes its place until one is. Only a measured winner is
installed; the engine just loads it.

Usage: scripts/dev ane-calibrate <model-id>[:<quant>] [--weights int8|int4] [--units N]
                                     [--framework coreml|coreai]
Needs $SYDRIX_HOME/calib/<chip-id>/roofline.json (scripts/dev roofline).
Writes under $SYDRIX_HOME/calib/<chip-id>/<model-id>/ane/<quant>/:
  <framework>-<bits>bit/ the graphs of the chosen split, instead of any other framework's; none
                         if the GPU alone is as fast
  split-<bits>bit.json   every measurement, the fitted model and the choice
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import build_ffn
from split_model import Ffn, Machine, Sample, choose

for tools in ("bench", "eval"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / tools))
import quality  # noqa: E402
from common import REPO_ROOT, SYDRIX_BIN, sydrix_home  # noqa: E402

PROBE = REPO_ROOT / "build/release/tools/eval/sydrix_eval_probe"

BITS = {"int8": 8, "int4": 4}
CHUNKS = 2  # chunks of one timed prompt
# Partly filled chunks to try, to find from which on sharing them pays.
PARTIAL = range(32, build_ffn.TOKENS, 32)
# Prompts to try, to find from which on it pays to wake a sleeping Neural Engine.
LONGER = (256, 384, 512, 768, 1024)
# Longer than the system waits before it lets the Neural Engine sleep (10 s).
PAUSE_S = 11.0
# Core ML keeps a compiled copy of every graph a program ever loaded, also of deleted candidates.
CORE_ML_CACHES = [
    Path.home() / "Library/Caches" / program / "com.apple.e5rt.e5bundlecache"
    for program in (SYDRIX_BIN.name, PROBE.name)
]


def chip_id() -> str:
    roofline = REPO_ROOT / "build/release/tools/bench/roofline/sydrix_roofline"
    cmd = [str(roofline), "chip-id"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


class Bench:
    """Times prefill chunks of one model in the engine."""

    def __init__(self, sdx_path: Path, layers: int, reps: int, scratch: Path) -> None:
        self.sdx_path, self.layers, self.reps, self.scratch = sdx_path, layers, reps, scratch

    def bench(self, prompts: list[int], what: str, weights: str, calib_dir: Path | None) -> dict:
        """Test results by prompt length."""
        out = self.scratch / "bench.json"
        cmd = [str(SYDRIX_BIN), "bench", str(self.sdx_path), "--reps", str(self.reps)]
        cmd += ["--prompt", ",".join(map(str, prompts)), "--gen", "0", "--out", str(out)]
        cmd += ["--ane", "off"] if calib_dir is None else ["--ane", weights]
        cmd += [] if calib_dir is None else ["--calib-dir", str(calib_dir)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr}")
        doc = json.loads(out.read_text())
        if doc["shared_layers"] != (0 if calib_dir is None else self.layers):
            raise SystemExit(f"the engine did not share every layer with {what}:\n{done.stderr}")
        return {t["n_prompt"]: t for t in doc["tests"]}

    def after_pause(self, prompt: int, weights: str, calib_dir: Path | None) -> float:
        """Median seconds of a prompt that comes after PAUSE_S without work."""
        turns = self.scratch / "pause.json"
        turns.write_text(
            json.dumps({"scenarios": {"pause": {"turns": 3 * [[prompt, 2, PAUSE_S]]}}})
        )
        out = self.scratch / "pause-out.json"
        cmd = [str(PROBE), str(self.sdx_path), "--out", str(out), "--scenarios", str(turns)]
        cmd += ["--seconds", "0", "--prefill", "0", "--depths", "0", "--gen", "2", "--reps", "1"]
        cmd += ["--ane-bits", str(0 if calib_dir is None else BITS[weights])]
        cmd += [] if calib_dir is None else ["--calib-dir", str(calib_dir)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr}")
        turns_s = json.loads(out.read_text())["scenarios"]["pause"][0]
        if calib_dir is not None and not all(t["ane_s"] > 0 for t in turns_s):
            raise SystemExit(f"the Neural Engine took no part:\n{done.stderr}")
        return statistics.median(t["prefill_s"] for t in turns_s)

    def run(self, units: int, weights: str, calib_dir: Path | None) -> Sample:
        prompt = CHUNKS * build_ffn.TOKENS
        test = self.bench([prompt], f"{units} units", weights, calib_dir)[prompt]
        chunk_s = build_ffn.TOKENS / test["tokens_per_second"]["mean"]
        return Sample(units, chunk_s, test["ane_busy_fraction"] * chunk_s / self.layers)


class Accuracy:
    """Judges a split against the GPU alone, or HF where it has run the model (ADR-010)."""

    def __init__(self, sdx_path: Path, tag: str, layers: int, scratch: Path) -> None:
        self.sdx_path, self.tag, self.layers, self.scratch = sdx_path, tag, layers, scratch
        self.texts = scratch / "texts.json"
        self.checked = quality.write_texts(self.texts)
        if not self.checked:
            print("warning: no texts (scripts/dev golden): the accuracy is not checked", flush=True)

    def ok(self, calib_dir: Path) -> bool:
        if not self.checked:
            return True
        out = self.scratch / "probe.json"
        cmd = [str(PROBE), str(self.sdx_path), "--out", str(out), "--texts", str(self.texts)]
        cmd += ["--calib-dir", str(calib_dir)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr}")
        probe = json.loads(out.read_text())
        if probe["shared_layers"] != self.layers or "quality" not in probe:
            raise SystemExit(f"the engine did not share every layer:\n{done.stderr}")
        q = quality.judge(probe["quality"], quality.hf_top1(self.tag))
        print(
            f"{'':>13}top-1 {q['top1']:.4f} vs {q['top1_reference']}, close tokens "
            f"{q['close']:.4f}: {'ok' if q['ok'] else 'not accurate enough'}",
            flush=True,
        )
        return q["ok"]


def note_min_tokens(bench: Bench, weights: str, calib_dir: Path, artifact: Path) -> tuple[int, int]:
    """Measures from how many tokens on sharing a prompt is faster than the GPU alone, while the
    Neural Engine is awake and after it fell asleep. Notes both in the manifest of `artifact`,
    which lies in `calib_dir`."""
    path = artifact / "manifest.json"
    manifest = json.loads(path.read_text())

    def note(awake: int, asleep: int) -> tuple[int, int]:
        found = {"min_tokens": awake, "min_tokens_asleep": asleep}
        path.write_text(json.dumps(manifest | found, indent=1) + "\n")
        return awake, asleep

    def seconds(root: Path | None) -> dict[int, float]:
        tests = bench.bench([*PARTIAL, *LONGER], "short prompts", weights, root)
        return {
            n: n / statistics.median(t["tokens_per_second"]["samples"]) for n, t in tests.items()
        }

    note(PARTIAL.start, PARTIAL.start)
    alone, shared = seconds(None), seconds(calib_dir)
    saved = {n: alone[n] - shared[n] for n in alone}
    n = LONGER[0]
    asleep = bench.after_pause(n, weights, None) - bench.after_pause(n, weights, calib_dir)
    wake_s = max(0.0, saved[n] - asleep)
    print(f"waking the Neural Engine up takes {wake_s * 1e3:.0f} ms", flush=True)
    awake_from = pays_from({n: saved[n] for n in PARTIAL}, 0.0, build_ffn.TOKENS)
    return note(awake_from, max(awake_from, pays_from(saved, wake_s, 2 * LONGER[-1])))


def pays_from(saved: dict[int, float], cost: float, otherwise: int) -> int:
    """The smallest prompt from which on sharing always saves more seconds than it costs."""
    found = otherwise
    for n in sorted(saved, reverse=True):
        if saved[n] <= cost:
            break
        found = n
    return found


def describe(s: Sample, alone: Sample) -> str:
    speed = build_ffn.TOKENS / s.chunk_s
    return f"{s.units:>6} units  {speed:8.1f} tok/s  {alone.chunk_s / s.chunk_s:.2f}x"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model", help="<model-id>[:<quant>] in the model store")
    parser.add_argument("--weights", choices=tuple(BITS), default="int8")
    parser.add_argument("--units", type=int, help="skip the search and install this split")
    parser.add_argument(
        "--framework",
        choices=tuple(build_ffn.FRAMEWORKS),
        default="coreml",
        help="what drives the Neural Engine; Core AI takes minutes to load a model the first time",
    )
    parser.add_argument("--reps", type=int, default=5, help="timed repetitions per split")
    args = parser.parse_args()

    model_id, _, quant = args.model.partition(":")
    sdx_path = sydrix_home() / "models" / model_id / f"{quant or 'q4_k_m'}.sdx"
    if not sdx_path.exists():
        sys.exit(f"{sdx_path} not found")
    chip_dir = sydrix_home() / "calib" / chip_id()
    roofline_path = chip_dir / "roofline.json"
    if not roofline_path.exists():
        sys.exit(f"{roofline_path} not found: run scripts/dev roofline first")

    sdx = build_ffn.Sdx(sdx_path)
    hidden, inter = build_ffn.ffn_shape(sdx)
    layers = len(build_ffn.split_layers(sdx))
    ffn_tensors = [t for n, t in sdx.tensors.items() if n.startswith("layers.0.ffn.")]
    ffn = Ffn(
        hidden=hidden,
        inter=inter,
        layers=layers,
        all_layers=sdx.header["arch"]["n_layers"],
        tokens=build_ffn.TOKENS,
        gpu_bytes_per_weight=sum(t["bytes"] for t in ffn_tensors) / (3 * hidden * inter),
        ane_bytes_per_weight=1.0,
    )
    machine = Machine.from_roofline(json.loads(roofline_path.read_text()), ffn.tokens)

    calib_dir = chip_dir / sdx.header["model_id"]
    calib_dir.mkdir(parents=True, exist_ok=True)
    bits = BITS[args.weights]
    installed = {
        name: build_ffn.artifact_dir(calib_dir, sdx_path, bits, name)
        for name in build_ffn.FRAMEWORKS
    }
    final = installed[args.framework]
    # Candidates live beside their final place, where the engine does not look.
    with tempfile.TemporaryDirectory(dir=calib_dir, prefix=".calibrating-") as tmp:
        scratch = Path(tmp)
        bench = Bench(sdx_path, layers, args.reps, scratch)

        def measure(units: int, weights: str = "int8") -> Sample:
            root = None
            if units != 0:
                root = scratch / f"{weights}-{units}"
                build_ffn.build(sdx_path, units, BITS[weights], root, args.framework)
            sample = bench.run(units, weights, root)
            print(describe(sample, samples[0] if samples else sample), flush=True)
            samples.append(sample)
            return sample

        accuracy = Accuracy(sdx_path, f"{model_id}-{sdx_path.stem}", layers, scratch)
        samples: list[Sample] = []
        if args.units is not None:
            measure(0)
            units, model = args.units, None
        else:
            # The width of the weights changes memory, not speed: one search serves both, and int4
            # is picked by users who know that it is less accurate.
            choice = choose(
                machine,
                ffn,
                build_ffn.candidate_units(inter),
                measure,
                lambda units: accuracy.ok(scratch / f"int8-{units}"),
            )
            units, model = choice.units, choice.model
        built = scratch / f"{args.weights}-{units}"
        if units != 0 and not built.exists():
            measure(units, args.weights)

        if units != 0:
            artifact = build_ffn.artifact_dir(built, sdx_path, bits, args.framework)
            awake, asleep = note_min_tokens(bench, args.weights, built, artifact)
            print(f"shared from {awake} tokens on, after a pause from {asleep}")

        for old in installed.values():
            shutil.rmtree(old, ignore_errors=True)
        final.parent.mkdir(parents=True, exist_ok=True)
        if units != 0:
            artifact.rename(final)
    # It is rebuilt when the installed graphs are loaded next.
    for cache in CORE_ML_CACHES:
        shutil.rmtree(cache, ignore_errors=True)
    record = {
        "units": units,
        "inter": inter,
        "searched": model is not None,
        "samples": [asdict(s) for s in samples],
        "model": None if model is None else asdict(model),
    }
    path = final.parent / f"split-{bits}bit.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    if units == 0:
        print("the GPU alone is as fast: no graphs installed")
        return
    size = (
        sum(f.stat().st_size for f in final.rglob(build_ffn.FRAMEWORKS[args.framework].weights))
        / 2**20
    )
    print(f"{final}: {units} of {inter} units ({units / inter:.0%}), {size:.0f} MiB")


if __name__ == "__main__":
    main()
