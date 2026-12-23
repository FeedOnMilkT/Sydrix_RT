"""The FFN graph of build_ffn.py for Core AI: written as MLIR text, built with `coreai-build`.

Core AI has no Python converter here (its package, coreai-core, is not used). The compiler takes
the textual MLIR of its own dialect: one `coreai.graph` of 1x1 `coreai.conv2d` over lookup-table
weights (`coreai.lut_to_dense`), f16 throughout. `compile` places the graph on the Neural Engine
for one chip architecture; `fully_on_neural_engine` reads that placement back from the result.
"""

from __future__ import annotations

import functools
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from weight_table import GROUP, tabulate

INPUT, OUTPUT = "x", "y"


def _blob(a: np.ndarray) -> str:
    return '"0x' + np.ascontiguousarray(a).tobytes().hex() + '"'


def _weight(name: str, w: np.ndarray, bits: int) -> tuple[list[str], str]:
    """The lines that make `w` [rows, cols] as f16 [rows, cols, 1, 1], a table per GROUP rows."""
    rows, cols = w.shape
    tables, indices = tabulate(w, bits)
    # One byte per index whatever its width: that is how the MLIR text holds sub-byte integers.
    lines = [
        f"%{name}_i = coreai.constant dense<{_blob(indices)}> : tensor<{rows}x{cols}x1x1xui{bits}>",
        f"%{name}_t = coreai.constant dense<{_blob(tables.astype(np.float16))}>"
        f" : tensor<{rows // GROUP}x1x1x1x{1 << bits}x1xf16>",
        f"%{name} = coreai.lut_to_dense %{name}_i, %{name}_t, %axis"
        f" : (tensor<{rows}x{cols}x1x1xui{bits}>, tensor<{rows // GROUP}x1x1x1x{1 << bits}x1xf16>,"
        f" tensor<si16>) -> tensor<{rows}x{cols}x1x1xf16>",
    ]
    return lines, f"tensor<{rows}x{cols}x1x1xf16>"


def mlir(gate: np.ndarray, up: np.ndarray, down: np.ndarray, bits: int, scale: float, tokens: int):
    """The graph of build_ffn.convert_coreml, as the text that coreai-build takes."""
    units, hidden = gate.shape
    x, y = f"tensor<1x{hidden}x1x{tokens}xf16>", f"tensor<1x{hidden}x1x{tokens}xf16>"
    mid = f"tensor<1x{units}x1x{tokens}xf16>"
    body = [
        "%axis = coreai.constant dense<0> : tensor<si16>",
        "%stride = coreai.constant dense<1> : tensor<2xui32>",
        "%dilation = coreai.constant dense<1> : tensor<2xui32>",
        "%groups = coreai.constant dense<1> : tensor<ui32>",
    ]
    weights = {}
    for name, w in (("wg", gate), ("wu", up * scale), ("wd", down / scale)):
        lines, weights[name] = _weight(name, w, bits)
        body += lines

    def conv(out, src, w, src_t, out_t):
        return (
            f"%{out} = coreai.conv2d %{src}, %{w}, %stride, %dilation, %groups"
            f" : ({src_t}, {weights[w]}, tensor<2xui32>, tensor<2xui32>, tensor<ui32>) -> {out_t}"
        )

    body += [
        conv("g", "x", "wg", x, mid),
        f"%a = coreai.silu %g : ({mid}) -> {mid}",
        conv("u", "x", "wu", x, mid),
        f"%m = coreai.mul %a, %u : ({mid}, {mid}) -> {mid}",
        conv("o", "m", "wd", mid, y),
        f"coreai.output %o : {y}",
    ]
    text = "\n    ".join(body)
    return (
        "module {\n"
        f'  coreai.graph @main(%x: {x} {{coreai.name = "{INPUT}"}})'
        f' -> ({y} {{coreai.name = "{OUTPUT}"}}) {{\n'
        f"    {text}\n  }}\n}}\n"
    )


@functools.cache
def architecture() -> str:
    """The chip architecture Core AI names for this Mac, e.g. h14s."""
    probe = "import CoreAI; if #available(macOS 27, *) { print(AIModel.deviceArchitectureName) }"
    out = subprocess.run(["swift", "-e", probe], capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def _run(*cmd: str) -> None:
    done = subprocess.run(["xcrun", "coreai-build", *cmd], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"coreai-build {cmd[0]} failed:\n{done.stdout}{done.stderr}"[-2000:])


def compile(text: str, out: Path, arch: str) -> Path:
    """Builds `text` into the compiled model directory `out` (.aimodelc) for the Neural Engine."""
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        src, source, build = Path(tmp) / "g.mlir", Path(tmp) / "g.aimodel", Path(tmp) / "build"
        src.write_text(text)
        _run("package", str(src), "-o", str(source))
        _run(
            "compile",
            str(source),
            "--output",
            str(build),
            "--preferred-compute",
            "neural-engine",
            "--architecture",
            arch,
        )
        (made,) = build.glob("*.aimodelc")
        if out.exists():
            shutil.rmtree(out)
        made.rename(out)
    return out


def fully_on_neural_engine(model: Path) -> bool:
    """True when the compiled model's graphs are one or more Neural Engine regions and nothing else.

    The specialized MPSGraph names its regions and marks a graph that the engine runs alone.
    """
    graphs = list(model.rglob("specialized_model_*.mpsgraph"))
    if not graphs:
        return False
    for g in graphs:
        names = set(re.findall(rb"_(ANE|GPU|CPU)_region_\d+", g.read_bytes()))
        if names != {b"ANE"} or b"mps.fullyPlacedOnANE" not in g.read_bytes():
            return False
    return True


def write(gate, up, down, bits: int, scale: float, tokens: int, out: Path) -> None:
    """The compiled graph of one layer at `out`, as build_ffn.write_coreml."""
    compile(mlir(gate, up, down, bits, scale, tokens), out, architecture())
    if not fully_on_neural_engine(out):
        raise RuntimeError(f"Core AI would not run {out.name} on the Neural Engine alone")
