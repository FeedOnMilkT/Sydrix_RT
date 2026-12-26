"""Neural Engine graphs without weights (ADR-015): matrix products whose matrices are inputs.

The engine unpacks the quantized weights of the .sdx to int8 with one scale per row right before a
call, w ~ q / 256 * scale. A graph therefore depends on nothing but shapes: one serves every layer,
is a few KB on disk and locks little beyond its inputs and outputs. Activations are f16, one row per
channel.

The Neural Engine's product with int8 weights that are inputs is silently wrong for a whole column
of x as soon as one of its values reaches 4096 or a sum of products about 8192 (M2 Pro, macOS 27.3).
Every token is therefore divided by its largest value first and multiplied by it at the end, which
bounds the sums by half the number of columns. What still overflows then is infinite and noticed.

Dividing the weights by 256 keeps those sums small, and the row scale is applied last. The Neural
Engine's own SiLU is a table that is off by several 1e-3 around 0, where most activations are;
x/2 (1 + tanh(x/2)) is the same function.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

# From the largest result of an FFN that was seen to the largest f16 number: other texts reach
# further, and one expert's result may be larger than the sum of all.
MARGIN = 16


def quiet() -> None:
    warnings.filterwarnings("ignore")
    logging.getLogger("coremltools").setLevel(logging.ERROR)
    os.environ["TQDM_DISABLE"] = "1"


def shrink_for(largest: float) -> int:
    """By what the experts' results are divided, a power of two. No more than it takes: the smallest
    ones lose digits."""
    return max(1, 2 ** math.ceil(math.log2(max(largest, 1.0) * MARGIN / 65504)))


def _times(q, x, scale, **name):
    """(q / 256 * scale) x, in range for every x."""
    from coremltools.converters.mil import Builder as mb

    largest = mb.reduce_max(x=mb.abs(x=x), axes=[2], keep_dims=True)
    largest = mb.maximum(x=largest, y=np.float16(1e-3))
    weights = mb.dequantize(input=q, scale=np.float16(1 / 256))
    y = mb.matmul(x=weights, y=mb.real_div(x=x, y=largest))
    return mb.mul(x=mb.mul(x=y, y=scale), y=largest, **name)


def product_shapes(rows: int, cols: int, tokens: int, groups: int = 1) -> dict[str, tuple]:
    """The shapes of a product graph's inputs and output. One tensor of the Neural Engine has at
    most 16384 channels; a matrix with more rows is `groups` blocks of ceil(rows / groups) rows,
    one below the other, that each multiply their own copy of x. What the matrix lacks of the last
    block is rows of zeros, which the engine never writes."""
    block = -(-rows // groups)
    return {
        "x": (1, groups, cols, tokens),
        "w": (1, groups, block, cols),
        "w_scale": (1, groups, block, 1),
        "y": (1, groups, block, tokens),
    }


def product_graph(rows: int, cols: int, tokens: int, groups: int = 1):
    """y [rows, tokens] = w x, or with `groups` blocks of rows, y [groups, block, tokens]."""
    from coremltools.converters.mil.mil import types

    shape = product_shapes(rows, cols, tokens, groups)
    inputs = {
        "x": (shape["x"], types.fp16),
        "w": (shape["w"], types.int8),
        "w_scale": (shape["w_scale"], types.fp16),
    }

    def build(x, w, w_scale):
        return _times(w, x, w_scale, name="y")

    return inputs, build


def experts_graph(experts: int, hidden: int, inter: int, tokens: int, shrink: int):
    """y [experts, hidden, tokens] = down (silu(gate x) * up x) / shrink, every expert on tokens of
    its own. Some models have results beyond 65504, the largest f16 number.
    """
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    inputs = {
        "x": ((1, experts, hidden, tokens), types.fp16),
        "gate_up": ((1, experts, 2 * inter, hidden), types.int8),
        "gate_up_scale": ((1, experts, 2 * inter, 1), types.fp16),
        "down": ((1, experts, hidden, inter), types.int8),
        "down_scale": ((1, experts, hidden, 1), types.fp16),
    }

    def build(x, gate_up, gate_up_scale, down, down_scale):
        gate, up = mb.split(x=_times(gate_up, x, gate_up_scale), num_splits=2, axis=2)
        half = mb.mul(x=gate, y=np.float16(0.5))
        small = mb.mul(x=half, y=np.float16(1 / shrink))
        act = mb.mul(x=mb.mul(x=small, y=up), y=mb.add(x=mb.tanh(x=half), y=np.float16(1)))
        return _times(down, act, down_scale, name="y")

    return inputs, build


def write(graph, out: Path) -> None:
    """The compiled graph at `out`."""
    quiet()
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb

    inputs, build = graph
    specs = [mb.TensorSpec(shape, dtype) for shape, dtype in inputs.values()]
    # The program's inputs take the names of the function's parameters, in this order.
    program = mb.program(input_specs=specs, opset_version=ct.target.iOS26)(build)
    model = ct.convert(
        program,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS26,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=None,
        skip_model_load=True,
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        package = Path(tmp) / f"{out.stem}.mlpackage"
        model.save(str(package))
        ct.models.utils.compile_model(str(package), str(out))
