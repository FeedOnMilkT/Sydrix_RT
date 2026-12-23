"""What the Neural Engine graphs compute (ADR-010, docs/specs/ane-artifacts.md), for Core ML.

All arithmetic is f16. Three things keep its error down to 1e-3 to 2e-3 per graph (it was 1e-2):

Tables.  A weight matrix is a sum of lookup tables (weight_table.py): the second one encodes what
         the first one missed. That is more work for the Neural Engine, but seldom more time for a
         prompt, because it is mostly the GPU that has more to do.
Scales.  In the first layers hidden states and activations are small, and products with a weight
         that are below 6e-5, the smallest normal f16, lose their digits. (That costs 1e-2 there,
         whatever the weights; random inputs do not show it.) Inputs and activations are therefore
         scaled up by powers of two. For inputs, as far as no prompt whatsoever can overflow: a
         hidden state after RMSNorm is `norm` times a vector v no longer than sqrt(hidden). For
         activations and outputs such a bound is 1000 times what text comes to, and what is typical
         says nothing either: the first token of a prompt excites a few units thousands of times
         more than any other. So they get HEADROOM times the most that real text needs. Should a
         prompt need more, the output is not finite (the Neural Engine never saturates, and adds up
         in a wider format than f16); the engine sees that and computes the prompt on the GPU.
SiLU.    The Neural Engine's own one is a table that is off by several 1e-3 around 0, where most
         activations are. x/2 (1 + tanh(x/2)) is the same function, and nearly as fast.
"""

from __future__ import annotations

import logging
import os
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from weight_table import GROUP, tabulate

# The largest magnitude the graphs may form: half of what f16 holds.
LIMIT = 32768.0
# No scale above this one, so that its inverse is a normal f16 number as well.
LARGEST_SCALE = 4096.0
HEADROOM = 64.0


def power_below(value: float) -> float:
    return min(LARGEST_SCALE, float(2.0 ** np.floor(np.log2(value))))


def input_scale(norm: np.ndarray, matrices: list[np.ndarray]) -> float:
    """How far the input of products with `matrices` can be scaled up. Neither the input nor any
    partial sum of a product w.x exceeds |w * norm| sqrt(hidden)."""
    longest = max(float(np.linalg.norm(w * norm, axis=1).max()) for w in matrices)
    largest = max(longest, float(np.abs(norm).max()))
    return power_below(LIMIT / (np.sqrt(norm.size) * largest))


def normalized(states: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """RMSNorm of hidden states [tokens, hidden]: what a graph gets to read."""
    return states / np.sqrt((states**2).mean(axis=1, keepdims=True) + 1e-6) * norm


def encode(w: np.ndarray, bits: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(tables, indices)] whose sum approximates `w`."""
    out = []
    for b in bits:
        tables, indices = tabulate(w, b)
        out.append((tables, indices))
        values = np.repeat(tables.astype(np.float32), GROUP, axis=0)[: len(w)]
        w = w - np.take_along_axis(values, indices.astype(np.int64), axis=1)
    return out


@dataclass(frozen=True)
class Projection:
    """y = w x"""

    w: np.ndarray
    norm: np.ndarray

    @property
    def channels(self) -> int:
        return self.norm.size

    def build(self, mb, x, product: Callable):
        scale = input_scale(self.norm, [self.w])
        y = product(mb.mul(x=x, y=np.float16(scale)), self.w)
        return mb.mul(x=y, y=np.float16(1 / scale), name="y")

    def reference(self, x: np.ndarray) -> np.ndarray:
        """f32, [tokens, channels] -> [tokens, outputs]"""
        return x @ self.w.T


@dataclass(frozen=True)
class Swiglu:
    """y = down(silu(gate(x)) * up(x)); of several experts side by side if `experts` != 0. Then the
    channels after the hidden state are the tokens' probabilities for them, `max_experts` in all."""

    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray
    norm: np.ndarray
    states: np.ndarray  # [tokens, hidden] of real text before the norm, prompts' starts included
    experts: int = 0
    max_experts: int = 0

    @property
    def channels(self) -> int:
        return self.norm.size + self.max_experts

    def scales(self) -> tuple[float, float]:
        """Of the activations and of the output. The weights make up for the difference: activations
        that come close to overflowing are scaled down, but the output is not."""
        x = normalized(self.states, self.norm)
        act = self.activations(x)
        # The probabilities of experts add up to 1 at most: the largest output decides.
        units = self.gate.shape[0] // max(self.experts, 1)
        parts = [slice(i, i + units) for i in range(0, self.gate.shape[0], units)]
        largest = max(float(np.abs(act[:, p] @ self.down[:, p].T).max()) for p in parts)
        out = power_below(LIMIT / HEADROOM / largest)
        act = power_below(LIMIT / HEADROOM / float(np.abs(act).max()))
        both = max(1.0, min(act, out))
        return min(act, both), both

    def build(self, mb, x, product: Callable):
        hidden, n = self.norm.size, self.experts
        shares = []
        if n != 0:
            shares = [
                mb.slice_by_size(x=x, begin=[0, hidden + i, 0, 0], size=[1, 1, 1, -1])
                for i in range(n)
            ]
            x = mb.slice_by_size(x=x, begin=[0, 0, 0, 0], size=[1, hidden, 1, -1])
        scale = input_scale(self.norm, [self.gate, self.up])
        act_scale, out_scale = self.scales()
        x = mb.mul(x=x, y=np.float16(scale))
        half = mb.mul(x=product(x, self.gate), y=np.float16(0.5 / scale))
        up = mb.mul(x=product(x, self.up), y=np.float16(act_scale / scale))
        act = mb.mul(x=mb.mul(x=half, y=up), y=mb.add(x=mb.tanh(x=half), y=np.float16(1)))
        if n == 1:
            act = mb.mul(x=act, y=shares[0])
        elif n > 1:
            parts = mb.split(x=act, num_splits=n, axis=1)
            scaled = [mb.mul(x=a, y=p) for a, p in zip(parts, shares, strict=True)]
            act = mb.concat(values=scaled, axis=1)
        y = product(act, self.down * (out_scale / act_scale))
        return mb.mul(x=y, y=np.float16(1 / out_scale), name="y")

    def activations(self, x: np.ndarray) -> np.ndarray:
        gate = x @ self.gate.T
        return gate / (1 + np.exp(-np.clip(gate, -80, 80))) * (x @ self.up.T)

    def reference(self, x: np.ndarray) -> np.ndarray:
        hidden = self.norm.size
        act = self.activations(x[:, :hidden])
        if self.experts:
            shares = x[:, hidden : hidden + self.experts]
            act = act * np.repeat(shares, self.gate.shape[0] // self.experts, axis=1)
        return act @ self.down.T


def convert(graph: Projection | Swiglu, bits: tuple[int, ...], tokens: int, **options):
    """The Core ML model over [1, channels, 1, tokens] f16."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.converters.mil.mil.types.type_mapping import np_uint4_dtype

    def product(x, w: np.ndarray):
        y = None
        for b, (tables, indices) in zip(bits, encode(w, bits), strict=True):
            weight = mb.constexpr_lut_to_dense(
                indices=(indices.astype(np_uint4_dtype) if b == 4 else indices)[:, :, None, None],
                lut=tables[:, None, None, None, :, None],
            )
            part = mb.conv(x=x, weight=weight)
            y = part if y is None else mb.add(x=y, y=part)
        return y

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, graph.channels, 1, tokens), dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def program(x):
        return graph.build(mb, x, product)

    return ct.convert(
        program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        **options,
    )


def quiet() -> None:
    warnings.filterwarnings("ignore")
    logging.getLogger("coremltools").setLevel(logging.ERROR)
    os.environ["TQDM_DISABLE"] = "1"


def write_coreml(graph: Projection | Swiglu, bits: tuple[int, ...], tokens: int, out: Path) -> None:
    """The compiled graph at `out`."""
    quiet()
    from coremltools.models.utils import compile_model

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        package = Path(tmp) / f"{out.stem}.mlpackage"
        convert(graph, bits, tokens, skip_model_load=True).save(str(package))
        compile_model(str(package), str(out))
