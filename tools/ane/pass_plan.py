"""Which sets of Neural Engine graphs to install, from measured times (ADR-014). No engine in here.

A prefill goes through in passes: each shared with the Neural Engine by one set of graphs, the last
one possibly on the GPU alone. The engine plans them the same way (runtime/pass_planner.cpp).
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

STEP = 64  # tokens; shared passes are a multiple of this unless they are the last one
Curve = dict[int, float]  # tokens -> ms


@dataclass(frozen=True)
class Variant:
    """What a set of graphs hands over: chunks of up to `tokens`, the `products` largest matrices
    of the Blocks and, for a mixture of experts, the busiest experts in `calls` calls and `head`
    eighths of the others' first product before the GPU turns to the other chunk (a model without
    experts has 0 of both). Of the matrices it hands over the first `eighths` of the rows, and the
    GPU multiplies with the others meanwhile."""

    tokens: int
    calls: int
    head: int
    products: int
    eighths: int = 8


@dataclass(frozen=True)
class Timed:
    variant: Variant
    ms: Curve = field(hash=False)  # at the start of a context
    # What a pass takes on top per 1000 tokens of its own and 1000 before them.
    context_ms: float = 0.0


def at(curve: Curve, tokens: int) -> float:
    """Between the measurements a straight line, beyond them the line through the nearest two."""
    known = sorted(curve)
    if len(known) == 1:
        return curve[known[0]] * tokens / known[0]
    i = next((i for i, n in enumerate(known[1:-1], 1) if n >= tokens), len(known) - 1)
    a, b = known[i - 1], known[i]
    return max(0.0, curve[a] + (tokens - a) / (b - a) * (curve[b] - curve[a]))


def paired(alone_s: Sequence[float], shared_s: Sequence[float]) -> float:
    """Shared / alone, of rounds that ran right after one another: whatever slows the machine down
    for a while slows both."""
    return statistics.median(s / a for a, s in zip(alone_s, shared_s, strict=True))


def behind(context_ms: float, tokens: int, context: int) -> float:
    return context_ms * tokens * context * 1e-6


class Plans:
    """The least time of a prefill with these sets."""

    def __init__(self, alone: Curve, sets: Iterable[Timed], context_ms: float = 0.0) -> None:
        self.alone, self.sets, self.context_ms = alone, tuple(sets), context_ms
        self.known: dict[int, float] = {0: 0.0}
        self.grows = context_ms != 0 or any(s.context_ms != 0 for s in self.sets)

    @cached_property
    def reach(self) -> list[tuple[int, int, Timed]]:
        return [(min(s.ms), max(s.ms), s) for s in self.sets]

    def ms(self, tokens: int, context: int = 0) -> float:
        """Of `tokens` behind `context` others."""
        # From the shortest rest on, not recursively: prompts can be long. If the context counts,
        # what a rest takes depends on where it lies.
        known = {0: 0.0} if self.grows else self.known
        end = context + tokens
        for n in range(tokens % STEP or STEP, tokens + 1, STEP):
            if n not in known:
                alone = at(self.alone, n) + behind(self.context_ms, n, end - n)
                known[n] = min([alone, *self._shared(n, end - n, known)])
        return known[tokens]

    def _shared(self, n: int, context: int, known: dict[int, float]) -> Iterable[float]:
        for least, most, s in self.reach:
            if least <= n <= most:
                yield at(s.ms, n) + behind(s.context_ms, n, context)
            for tokens in range(-(-least // STEP) * STEP, min(most, n - 1) + 1, STEP):
                yield at(s.ms, tokens) + behind(s.context_ms, tokens, context) + known[n - tokens]


def around(prompts: Iterable[int]) -> list[int]:
    """The prompts and some a little shorter and longer: no real prompt has the length of an
    example."""
    return [max(1, round(n * f)) for n in prompts for f in (0.8, 1.0, 1.25)]


def choose(
    alone: Curve,
    candidates: Sequence[Timed],
    prompts: Sequence[int],
    size: Callable[[Sequence[Variant]], int],
    memory: int,
    worth: float,
) -> list[Timed]:
    """The sets with the least total time of the prompts that fit into the memory. A set has to save
    the share `worth` of it to be taken: each one takes memory and time to load."""

    def total(sets: Sequence[Timed]) -> float:
        plans = Plans(alone, sets)
        return sum(plans.ms(n) for n in prompts)

    def fits(sets: Sequence[Timed]) -> bool:
        return size([s.variant for s in sets]) <= memory

    chosen: list[Timed] = []
    now = nothing = total([])
    while True:
        # One more, or one in place of another.
        moves = [[*chosen, c] for c in candidates if c not in chosen]
        swaps = [
            [*(s for s in chosen if s is not old), c]
            for old in chosen for c in candidates if c not in chosen
        ]  # fmt: skip
        found = [(total(sets) + worth * nothing * len(sets), i, sets)
                 for i, sets in enumerate([*moves, *swaps]) if fits(sets)]  # fmt: skip
        if not found:
            break
        best = min(found)
        if best[0] >= now - 1e-9:
            break
        now, _, chosen = best
    for s in list(chosen):  # the first ones may have become superfluous
        rest = [c for c in chosen if c is not s]
        if total(rest) + worth * nothing * len(rest) <= now:
            chosen, now = rest, total(rest) + worth * nothing * len(rest)
    return sorted(chosen, key=lambda s: (s.variant.tokens, s.variant.calls))
