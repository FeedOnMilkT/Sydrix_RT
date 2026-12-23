"""The FFN graph of graphs.py for Core AI: written as MLIR text, built with `coreai-build`.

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
from graphs import Swiglu, encode, input_scale
from weight_table import GROUP

INPUT, OUTPUT = "x", "y"


def _blob(a: np.ndarray) -> str:
    return '"0x' + np.ascontiguousarray(a).tobytes().hex() + '"'


def _weight(name: str, tables: np.ndarray, indices: np.ndarray, bits: int) -> list[str]:
    """The lines that make the f16 matrix %<name>, a table per GROUP rows."""
    rows, cols = indices.shape
    index_t = f"tensor<{rows}x{cols}x1x1xui{bits}>"
    table_t = f"tensor<{rows // GROUP}x1x1x1x{1 << bits}x1xf16>"
    # One byte per index whatever its width: that is how the MLIR text holds sub-byte integers.
    return [
        f"%{name}_i = coreai.constant dense<{_blob(indices)}> : {index_t}",
        f"%{name}_t = coreai.constant dense<{_blob(tables)}> : {table_t}",
        f"%{name} = coreai.lut_to_dense %{name}_i, %{name}_t, %axis"
        f" : ({index_t}, {table_t}, tensor<si16>) -> tensor<{rows}x{cols}x1x1xf16>",
    ]


def mlir(graph: Swiglu, bits: tuple[int, ...], tokens: int) -> str:
    """What graphs.Swiglu computes, without experts, as the text that coreai-build takes."""
    if graph.experts:
        raise SystemExit("Core AI has no graphs for experts")
    units, hidden = graph.gate.shape
    outer, inner = (f"tensor<1x{n}x1x{tokens}xf16>" for n in (hidden, units))
    body = [
        "%axis = coreai.constant dense<0> : tensor<si16>",
        "%stride = coreai.constant dense<1> : tensor<2xui32>",
        "%dilation = coreai.constant dense<1> : tensor<2xui32>",
        "%groups = coreai.constant dense<1> : tensor<ui32>",
    ]

    def times(out: str, x: str, factor: float, t: str) -> None:
        body.append(f"%{out}_f = coreai.constant dense<{float(np.float16(factor))}> : {t}")
        body.append(f"%{out} = coreai.mul %{x}, %{out}_f : ({t}, {t}) -> {t}")

    def product(out: str, x: str, w: np.ndarray, x_t: str, out_t: str) -> None:
        encoded = list(zip(bits, encode(w, bits), strict=True))
        for i, (b, (tables, indices)) in enumerate(encoded):
            name = f"{out}_w{i}"
            body.extend(_weight(name, tables, indices, b))
            part = out if len(encoded) == 1 else f"{out}_{i}"
            weight_t = f"tensor<{w.shape[0]}x{w.shape[1]}x1x1xf16>"
            body.append(
                f"%{part} = coreai.conv2d %{x}, %{name}, %stride, %dilation, %groups : ({x_t},"
                f" {weight_t}, tensor<2xui32>, tensor<2xui32>, tensor<ui32>) -> {out_t}"
            )
        if len(encoded) == 2:
            body.append(f"%{out} = coreai.add %{out}_0, %{out}_1 : ({out_t}, {out_t}) -> {out_t}")

    scale = input_scale(graph.norm, [graph.gate, graph.up])
    act_scale, out_scale = graph.scales()
    times("xs", "x", scale, outer)
    product("g", "xs", graph.gate, outer, inner)
    times("half", "g", 0.5 / scale, inner)
    product("u", "xs", graph.up, outer, inner)
    times("us", "u", act_scale / scale, inner)
    binary = f"({inner}, {inner}) -> {inner}"
    body += [
        f"%one = coreai.constant dense<1.0> : {inner}",
        f"%t = coreai.tanh %half : {inner} -> {inner}",
        f"%t1 = coreai.add %t, %one : {binary}",
        f"%hu = coreai.mul %half, %us : {binary}",
        f"%a = coreai.mul %hu, %t1 : {binary}",
    ]
    product("ys", "a", graph.down * (out_scale / act_scale), inner, outer)
    times("o", "ys", 1 / out_scale, outer)
    body.append(f"coreai.output %o : {outer}")
    text = "\n    ".join(body)
    return (
        "module {\n"
        f'  coreai.graph @main(%x: {outer} {{coreai.name = "{INPUT}"}})'
        f' -> ({outer} {{coreai.name = "{OUTPUT}"}}) {{\n'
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


def write(graph: Swiglu, bits: tuple[int, ...], tokens: int, out: Path) -> None:
    """The compiled graph at `out`, as graphs.write_coreml."""
    compile(mlir(graph, bits, tokens), out, architecture())
    if not fully_on_neural_engine(out):
        raise RuntimeError(f"Core AI would not run {out.name} on the Neural Engine alone")
