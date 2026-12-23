"""Which graphs are worth their memory and their loss of accuracy (ADR-010).

Every way to build a graph is measured: the seconds it saves in a conversation, its size and what
it costs in accuracy. This picks the graphs, and for each how exactly its weights are stored, that
save the most within what memory and accuracy allow.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from build_graphs import Want


@dataclass(frozen=True)
class Option:
    """One way to build a graph."""

    bits: tuple[int, ...]
    saved_s: float  # per conversation
    size: int  # bytes
    cost: float  # accuracy, in the unit of the limit; the costs of several graphs add up at most


@dataclass(frozen=True)
class Candidate:
    want: Want
    options: tuple[Option, ...]


@dataclass(frozen=True)
class Choice:
    candidate: Candidate
    option: Option

    @property
    def value(self) -> float:
        return self.option.saved_s / self.option.size


def saved(choices: list[Choice]) -> float:
    return sum(c.option.saved_s for c in choices)


def evenly(items: list, count: int) -> list:
    """`count` of them, from all over the list."""
    count = min(count, len(items))
    return [items[(2 * i + 1) * len(items) // (2 * count)] for i in range(count)]


def fixed_and_factor(few: tuple[int, int], many: tuple[int, int]) -> tuple[int, float]:
    """What graphs lock, from two measurements (bytes of weights, bytes locked): so much for any,
    and so many times their weights. At least the weights themselves."""
    factor = max(1.0, (many[1] - few[1]) / (many[0] - few[0])) if many[0] > few[0] else 1.0
    return max(0, round(many[1] - factor * many[0])), factor


def _totals(choices: list[Choice]) -> tuple[int, float]:
    return sum(c.option.size for c in choices), sum(c.option.cost for c in choices)


def _lowest(ok: Callable[[float], bool], high: float) -> float:
    """The lowest price >= 0 at which `ok` holds, which it does at `high`."""
    if ok(0.0):
        return 0.0
    low = high * 1e-9
    for _ in range(60):
        mid = (low * high) ** 0.5
        low, high = (low, mid) if ok(mid) else (mid, high)
    return high


def choose(candidates: list[Candidate], memory: int, accuracy: float) -> list[Choice]:
    """The most valuable first: the engine loads as many as fit when it starts.

    Memory and accuracy get a price each, in seconds. At given prices every graph takes the option
    with the largest gain on its own, or none; the prices are the lowest that keep to the limits.
    With many small graphs that is as good as the exact solution but for a graph or so. What is
    left over then goes to the graphs that still fit, and accuracy that nobody needs is traded for
    smaller graphs that are no slower, since their memory is also the context's.
    """
    candidates = [c for c in candidates if max(o.saved_s for o in c.options) > 0]
    if not candidates:
        return []

    def pick(per_byte: float, per_cost: float) -> list[Choice]:
        out = []
        for c in candidates:
            gain, option = max(
                ((o.saved_s - per_byte * o.size - per_cost * o.cost, o) for o in c.options),
                key=lambda pair: (pair[0], -pair[1].size),
            )
            if gain > 0:
                out.append(Choice(c, option))
        return out

    top = max(o.saved_s for c in candidates for o in c.options)
    dearest_cost = 2 * top / max(min(o.cost for c in candidates for o in c.options), 1e-9)
    dearest_byte = 2 * top / min(o.size for c in candidates for o in c.options)

    def accurate(per_byte: float) -> list[Choice]:
        def ok(price: float) -> bool:
            return _totals(pick(per_byte, price))[1] <= accuracy

        return pick(per_byte, _lowest(ok, dearest_cost))

    chosen = accurate(_lowest(lambda p: _totals(accurate(p))[0] <= memory, dearest_byte))
    size, cost = _totals(chosen)
    taken = {c.candidate for c in chosen}
    rest = [Choice(c, o) for c in candidates if c not in taken for o in c.options]
    for c in sorted(rest, key=lambda c: -c.option.saved_s):
        fits = size + c.option.size <= memory and cost + c.option.cost <= accuracy
        if fits and c.candidate not in taken:
            chosen.append(c)
            taken.add(c.candidate)
            size, cost = size + c.option.size, cost + c.option.cost
    smaller = [(i, o) for i, c in enumerate(chosen) for o in c.candidate.options]
    for i, o in sorted(smaller, key=lambda x: x[1].cost - chosen[x[0]].option.cost):
        now = chosen[i].option
        better = o.size < now.size and o.saved_s >= now.saved_s
        if better and cost - now.cost + o.cost <= accuracy:
            chosen[i] = Choice(chosen[i].candidate, o)
            cost += o.cost - now.cost
    return sorted(chosen, key=lambda c: -c.value)
