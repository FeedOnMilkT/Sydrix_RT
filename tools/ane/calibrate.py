"""Calibrates how prefill is split between GPU and Neural Engine for one model on this Mac.

Predicts the best split from the machine's roofline (split_model.py), builds its graphs
(build_ffn.py), times them in the engine, corrects the model with what was measured, and repeats
until it predicts nothing faster. Only a measured winner is installed; the engine just loads it.

Usage: scripts/dev ane-calibrate <model-id>[:<quant>] [--weights int8|int4] [--units N]
Needs $SYDRIX_HOME/calib/<chip-id>/roofline.json (scripts/dev roofline).
Writes under $SYDRIX_HOME/calib/<chip-id>/<model-id>/ane/<quant>/:
  coreml-<bits>bit/      the graphs of the chosen split; none if the GPU alone is as fast
  split-<bits>bit.json   every measurement, the fitted model and the choice
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import build_ffn
from split_model import Ffn, Machine, Sample, choose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from common import REPO_ROOT, SYDRIX_BIN, sydrix_home  # noqa: E402

BITS = {"int8": 8, "int4": 4}
CHUNKS = 2  # chunks of one timed prompt
# Core ML keeps a compiled copy of every graph `sydrix` ever loaded, also of deleted candidates.
CORE_ML_CACHE = Path.home() / "Library/Caches" / SYDRIX_BIN.name / "com.apple.e5rt.e5bundlecache"


def chip_id() -> str:
    roofline = REPO_ROOT / "build/release/tools/bench/roofline/sydrix_roofline"
    cmd = [str(roofline), "chip-id"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


class Bench:
    """Times prefill chunks of one model in the engine."""

    def __init__(self, sdx_path: Path, layers: int, reps: int, scratch: Path) -> None:
        self.sdx_path, self.layers, self.reps, self.scratch = sdx_path, layers, reps, scratch

    def run(self, units: int, weights: str, calib_dir: Path | None) -> Sample:
        out = self.scratch / "bench.json"
        prompt = CHUNKS * build_ffn.TOKENS
        cmd = [str(SYDRIX_BIN), "bench", str(self.sdx_path), "--reps", str(self.reps)]
        cmd += ["--prompt", str(prompt), "--gen", "1", "--depth", "0", "--out", str(out)]
        cmd += ["--ane", "off"] if calib_dir is None else ["--ane", weights]
        cmd += [] if calib_dir is None else ["--calib-dir", str(calib_dir)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr}")
        doc = json.loads(out.read_text())
        if (doc["prefill_units"] == "gpu+ane") != (calib_dir is not None):
            raise SystemExit(
                f"the engine did not keep the split with {units} units:\n{done.stderr}"
            )
        test = next(t for t in doc["tests"] if t["name"] == f"pp{prompt}")
        chunk_s = build_ffn.TOKENS / test["tokens_per_second"]["mean"]
        return Sample(units, chunk_s, test["ane_busy_fraction"] * chunk_s / self.layers)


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
        tokens=build_ffn.TOKENS,
        gpu_bytes_per_weight=sum(t["bytes"] for t in ffn_tensors) / (3 * hidden * inter),
        ane_bytes_per_weight=1.0,
    )
    machine = Machine.from_roofline(json.loads(roofline_path.read_text()), ffn.tokens)

    calib_dir = chip_dir / sdx.header["model_id"]
    calib_dir.mkdir(parents=True, exist_ok=True)
    bits = BITS[args.weights]
    final = build_ffn.artifact_dir(calib_dir, sdx_path, bits)
    # Candidates live beside their final place, where the engine does not look.
    with tempfile.TemporaryDirectory(dir=calib_dir, prefix=".calibrating-") as tmp:
        scratch = Path(tmp)
        bench = Bench(sdx_path, layers, args.reps, scratch)

        def measure(units: int, weights: str = "int8") -> Sample:
            root = None
            if units != 0:
                root = scratch / f"{weights}-{units}"
                build_ffn.build(sdx_path, units, BITS[weights], root)
            sample = bench.run(units, weights, root)
            print(describe(sample, samples[0] if samples else sample), flush=True)
            samples.append(sample)
            return sample

        samples: list[Sample] = []
        if args.units is not None:
            measure(0)
            units, model = args.units, None
        else:
            # The width of the weights changes memory, not speed: one search serves both.
            choice = choose(machine, ffn, build_ffn.candidate_units(inter), measure)
            units, model = choice.units, choice.model
        built = scratch / f"{args.weights}-{units}"
        if units != 0 and not built.exists():
            measure(units, args.weights)

        if final.exists():
            shutil.rmtree(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        if units != 0:
            build_ffn.artifact_dir(built, sdx_path, bits).rename(final)
    # It is rebuilt when the installed graphs are loaded next.
    shutil.rmtree(CORE_ML_CACHE, ignore_errors=True)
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
    size = sum(f.stat().st_size for f in final.rglob("weight.bin")) / 2**20
    print(f"{final}: {units} of {inter} units ({units / inter:.0%}), {size:.0f} MiB")


if __name__ == "__main__":
    main()
