"""How many FFN units the Neural Engine should take: an extended roofline fitted to this machine.

After HeteroMosaic (docs/kb/thesis/notes/heterogeneous-papers.md §2). Two chunks of a prompt take
turns in every layer: while the GPU computes the attention of one, the Neural Engine has the FFN of
the other. Neither unit waits as long as it has less to do than the other one, so a chunk with `n`
of an FFN's `inter` units on the Neural Engine takes as long as the busier unit:

    max(fixed + layers * gpu(inter - n),
        unsplit + layers * max(ane(n), bytes(n) / shared bandwidth))

where a unit's time is overhead + max(flops / (efficiency * peak), bytes / bandwidth), `fixed` is
the rest of the GPU's work and `unsplit` the part of it in the layers that are not split. What does
not fill two chunks is cut into two halves: the GPU then has less to do, but the graphs always
compute whole chunks. What counts is the time of all prompts of a conversation.

Peaks, bandwidths and overheads come from the machine's roofline.json; the two efficiencies and
`fixed` are fitted to chunks timed in the engine. Nothing here touches hardware or names a chip.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

# Efficiencies to start from, before anything is measured (HeteroMosaic's iGPU and NPU).
PRIOR_GPU_EFFICIENCY = 0.7
PRIOR_ANE_EFFICIENCY = 0.4


@dataclass(frozen=True)
class Machine:
    gpu_flops: float
    gpu_bandwidth: float
    ane_flops: float
    ane_bandwidth: float
    shared_bandwidth: float
    ane_call_s: float
    submit_s: float  # one extra command buffer: every hand-over ends one

    @staticmethod
    def from_roofline(r: dict, tokens: int) -> Machine:
        gpu, ane = r["units"]["gpu"], r["units"]["ane"]
        return Machine(
            gpu_flops=gpu["peak_flops"]["f32_matrix"],
            gpu_bandwidth=gpu["bandwidth"]["read"],
            # The Neural Engine's rate depends on how many tokens one call has.
            ane_flops=ane["flops_by_tokens"].get(str(tokens), ane["peak_flops"]["f16"]),
            ane_bandwidth=ane["bandwidth"]["weight_stream"],
            shared_bandwidth=r["shared_bandwidth"]["gpu+ane"]["total"],
            ane_call_s=ane["call_overhead_s"],
            submit_s=r["sync"]["gpu_dispatch_roundtrip_s"],
        )


@dataclass(frozen=True)
class Ffn:
    """The FFNs of a model: SwiGLU over chunks of `tokens`, split in `layers` of `all_layers`."""

    hidden: int
    inter: int
    layers: int
    all_layers: int
    tokens: int
    gpu_bytes_per_weight: float
    ane_bytes_per_weight: float

    def flops(self, units: int) -> float:
        return 2.0 * 3 * self.hidden * units * self.tokens

    def weights(self, units: int) -> float:
        return 3.0 * self.hidden * units


@dataclass(frozen=True)
class Sample:
    """The engine with `units` on the Neural Engine."""

    units: int
    chunk_s: float  # one of two chunks that take turns
    total_s: float  # all prompts of the conversation
    ane_call_s: float = 0.0  # mean time of one layer's call; 0 when units == 0


@dataclass(frozen=True)
class SplitModel:
    machine: Machine
    ffn: Ffn
    fixed_s: float = 0.0
    gpu_efficiency: float = PRIOR_GPU_EFFICIENCY
    ane_efficiency: float = PRIOR_ANE_EFFICIENCY

    def gpu_s(self, units: int) -> float:
        m, f = self.machine, self.ffn
        compute = f.flops(units) / (self.gpu_efficiency * m.gpu_flops)
        return max(compute, f.weights(units) * f.gpu_bytes_per_weight / m.gpu_bandwidth)

    def ane_s(self, units: int) -> float:
        m, f = self.machine, self.ffn
        if units == 0:
            return 0.0
        compute = f.flops(units) / (self.ane_efficiency * m.ane_flops)
        read = f.weights(units) * f.ane_bytes_per_weight / m.ane_bandwidth
        return m.ane_call_s + max(compute, read)

    def handover_s(self) -> float:
        """The command buffer, and the conversions between f32 rows and the shared f16 surfaces."""
        moved = self.ffn.tokens * self.ffn.hidden * (4 + 2 + 2 + 4 + 4)
        return self.machine.submit_s + moved / self.machine.gpu_bandwidth

    def gpu_total_s(self, units: int) -> float:
        """All the GPU has to do for one chunk."""
        f = self.ffn
        handover = self.handover_s() if units != 0 else 0.0
        return self.fixed_s + f.layers * (self.gpu_s(f.inter - units) + handover)

    def ane_total_s(self, units: int) -> float:
        """The graphs of one chunk, after the layers in which the Neural Engine has no part."""
        f = self.ffn
        read = (
            f.weights(f.inter - units) * f.gpu_bytes_per_weight
            + f.weights(units) * f.ane_bytes_per_weight
        )
        graphs = f.layers * max(self.ane_s(units), read / self.machine.shared_bandwidth)
        return self.gpu_total_s(0) * (1 - f.layers / f.all_layers) + graphs

    def chunk_s(self, units: int) -> float:
        if units == 0:
            return self.gpu_total_s(0)
        return max(self.gpu_total_s(units), self.ane_total_s(units))

    def pass_s(self, units: int, tokens: int) -> float:
        """Up to two chunks, in two halves."""
        part = tokens / self.ffn.tokens
        if units == 0:
            return part * self.gpu_total_s(0)
        handovers = 2 * self.ffn.layers * self.handover_s()
        gpu = part * (self.gpu_total_s(units) - handovers / 2) + handovers
        return max(gpu, 2 * self.ane_total_s(units))

    def prompt_s(self, units: int, tokens: int) -> float:
        """The engine leaves to the GPU what sharing slows down."""
        pairs, rest = divmod(tokens, 2 * self.ffn.tokens)
        return sum(
            count * min(self.pass_s(0, n), self.pass_s(units, n))
            for count, n in ((pairs, 2 * self.ffn.tokens), (1, rest))
        )

    def total_s(self, units: int, prompts: Sequence[int]) -> float:
        return sum(self.prompt_s(units, n) for n in prompts)

    def best_units(self, candidates: list[int], prompts: Sequence[int]) -> int:
        return min(candidates, key=lambda units: self.total_s(units, prompts))


def fit(machine: Machine, ffn: Ffn, samples: list[Sample]) -> SplitModel:
    """Fits the efficiencies and `fixed`; `samples` must hold units == 0."""
    model = SplitModel(machine, ffn)
    split = sorted((s for s in samples if s.units != 0), key=lambda s: s.units)
    if split:
        # The largest share has the least overhead in it.
        s = split[-1]
        busy = max(s.ane_call_s - machine.ane_call_s, 1e-9)
        ane = ffn.flops(s.units) / busy / machine.ane_flops
        model = replace(model, ane_efficiency=min(ane, 1.0))
    alone = next(s for s in samples if s.units == 0)

    def with_gpu(efficiency: float) -> SplitModel:
        m = replace(model, gpu_efficiency=efficiency, fixed_s=0.0)
        return replace(m, fixed_s=alone.chunk_s - m.chunk_s(0))

    if not split:
        return with_gpu(PRIOR_GPU_EFFICIENCY)
    # One free parameter left, and the error in it has one minimum per bound of max(): scan it.
    grid = [e / 200 for e in range(40, 201)]

    def error(efficiency: float) -> float:
        m = with_gpu(efficiency)
        if m.fixed_s < 0:
            return float("inf")
        return sum((m.chunk_s(s.units) / s.chunk_s - 1) ** 2 for s in split)

    return with_gpu(min(grid, key=error))


@dataclass(frozen=True)
class Choice:
    units: int  # 0 = leave everything on the GPU
    model: SplitModel
    samples: list[Sample]


def neighbour_step(candidates: list[int]) -> int:
    return max(1, round(len(candidates) / 16))


def next_to(fastest: Sample, model: SplitModel, candidates: list[int]) -> list[int]:
    """The shares on both sides of the fastest one; first the one that relieves the slower unit."""
    if fastest.units == 0:
        return candidates[:1]
    step = neighbour_step(candidates)
    waits_for_gpu = model.gpu_total_s(fastest.units) > model.ane_total_s(fastest.units)
    here = candidates.index(fastest.units)
    sides = [here + step, here - step] if waits_for_gpu else [here - step, here + step]
    return [candidates[i] for i in sides if 0 <= i < len(candidates)]


def choose(
    machine: Machine,
    ffn: Ffn,
    candidates: list[int],
    prompts: Sequence[int],
    measure: Callable[[int], Sample],
    max_builds: int = 6,
) -> Choice:
    """Measures where the model predicts the optimum, refits, and repeats until it has nothing
    better to offer; then steps from the fastest share to its neighbours until neither is faster,
    because the Neural Engine's efficiency is not quite the same for every shape. Only
    measured speeds decide: the result is the smallest share (least memory)
    within 2% of the fastest, and 0 unless that beats the GPU alone by 3%."""
    samples = [measure(0)]
    model = fit(machine, ffn, samples)
    while len(samples) <= max_builds:
        fastest = min(samples, key=lambda s: s.total_s)
        measured = {s.units for s in samples}
        units = model.best_units(candidates, prompts)
        if units in measured or (
            len(samples) > 1 and model.total_s(units, prompts) > 0.99 * fastest.total_s
        ):
            untried = [u for u in next_to(fastest, model, candidates) if u not in measured]
            if not untried:
                break
            units = untried[0]
        samples.append(measure(units))
        model = fit(machine, ffn, samples)
    fastest = min(s.total_s for s in samples)
    good = min((s for s in samples if s.total_s <= 1.02 * fastest), key=lambda s: s.units)
    pays = good.total_s < 0.97 * samples[0].total_s
    return Choice(good.units if pays else 0, model, samples)
