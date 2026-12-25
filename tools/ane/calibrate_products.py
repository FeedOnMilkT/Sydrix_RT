"""Calibrates which matrix products of prefill the Neural Engine takes, for any model on this Mac
(ADR-014, ADR-015).

  1. Candidates: graphs without weights for chunks of several sizes, for the largest matrices that
     the model's Blocks hand over (found in the .sdx header, whatever the architecture) and, for a
     mixture of experts, for its busiest experts. Everything but the size is tried out in the
     engine on real text: how many calls the busiest experts get, and how much of the other experts
     the GPU computes before it turns to the second chunk.
  2. Every candidate is timed on the prompts it is for, in turn with the GPU alone.
  3. pass_plan.py picks the sets of graphs with which the prompts of the evaluation's conversations
     (tools/eval/scenarios.json) take the least time within the memory.
  4. What waking the Neural Engine up costs, what a longer context adds, and the memory that the
     system locks, are measured.
  5. The verdict: whole conversations, prefill and decode, with the graphs and by the GPU alone in
     turn. Only what makes them faster is installed; no figure above decides that.

What the engine reads, "neural_engine" in the model's schedule (docs/specs/schedule.md), holds these
measurements: it plans every prefill from them. The rest of the schedule, how the GPU works, is
tune_gpu.py's; everything here is measured with it, so that comes first.

Usage: scripts/dev ane-calibrate <model-id>[:<quant>] [--memory MIB] [--sizes 256,512] [--keep DIR],
which calls this for every model.
Writes under $SYDRIX_HOME/calib/<chip-id>/<model-id>/:
  <quant>.schedule.json                   the chosen sets, unless the GPU alone is as fast
  ane/<quant>/coreml-8bit/*.mlmodelc      their graphs
  ane/<quant>/plan-products.json          every measurement and the choice
"""

from __future__ import annotations

import datetime
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

import weightless
from engine import CORE_ML_CACHE, SCENARIOS, Engine, NoMemory, chip_id
from pass_plan import Plans, Timed, Variant, around, choose, paired
from sdx_file import Sdx

for tools in ("bench", "eval"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / tools))
import quality  # noqa: E402
import schedule_file  # noqa: E402
import texts  # noqa: E402
from common import REPO_ROOT, sydrix_home  # noqa: E402

Json = dict

SIZES = (128, 192, 256, 384, 512, 640, 768, 1024)  # tokens of a chunk
CALLS = (1, 2, 3)  # of the experts; a model without a mixture has none (Variant.calls = 0)
# Channels in one tensor of the Neural Engine. A matrix with more rows is cut into blocks.
MAX_CHANNELS = 16384
HEAD = 6  # eighths
ROWS_TILE = 64  # of a matrix: what the two units get of one is a multiple of this
OTHER_HEADS = (4, 8)
EIGHTHS = 6  # of the matrices' rows, while it is found out how many matrices are best
LEAST = 4  # eighths that are tried in any case
EXPERTS = 4  # in one call
ROWS_STEP = 64  # of the tokens that each of them gets
SHARES = (1.0, 1.5, 2.0)  # of a chunk: the passes that a set is timed on
PRODUCT_SHARE = 0.1  # of the mixers' multiplications: less is not worth the graph's memory
SHORT = (32, 64, 96)  # prompts that are likely none of the Neural Engine's business
ROUNDS = 3
# A set of graphs has to save this share of the prompts' time.
WORTH = 0.004
NOISE = 0.01  # of a time; a smaller gain is none
CONVERSATION_ROUNDS = 2
DEEP = 4096  # tokens before the passes that show what a longer context adds
FIRST = 8  # tokens of a context that the GPU computes alone, as every later one attends to them
# Until it is measured: what the system locks for a graph besides its surfaces.
GRAPH_BYTES = 20 * 2**20
JUDGED = 3  # texts
PAGE, ROW_ALIGN = 16384, 64


class Shapes:
    """Of the matrices that the graphs are for."""

    def __init__(self, sdx: Sdx) -> None:
        self.hidden = sdx.arch["hidden"]
        ffn = sdx.mixture()
        # (hidden, intermediate units of one expert), or None: no experts' graph.
        self.experts = (self.hidden, ffn["expert_intermediate"]) if ffn else None
        self.calls = CALLS if self.experts else (0,)
        self.products = big_products(sdx)
        if not self.products and not self.experts:
            raise SystemExit("no matrix of this model is large enough for a graph")
        # What learn() finds:
        self.busiest: dict[int, list[float]] = {}  # by tokens of a chunk: shares of the experts
        self.side: dict[int, int] = {}  # bytes for a second chunk, by its tokens
        self.shrink = 1

    def learn(self, seen: Json) -> None:
        """From what the model does with real text (`sydrix_eval_probe --routes`)."""
        self.busiest = {int(n): shares for n, shares in seen["busiest"].items()}
        self.side = dict(seen["side_bytes"])
        self.shrink = weightless.shrink_for(seen["largest"])


def expert_rows(busiest: dict[int, list[float]], tokens: int, experts: int) -> int:
    """Tokens for each of the `experts` busiest ones of a chunk: what they get on average. With
    more, most of a graph would be empty; what is too much for it, the GPU computes."""
    shares = busiest[min(busiest, key=lambda n: abs(n - tokens))][:experts]
    mean = tokens * sum(shares) / len(shares)
    return min(tokens, max(1, round(mean / ROWS_STEP)) * ROWS_STEP)


def rows_for(rows: int, eighths: int) -> int:
    """How many of a matrix's `rows` the Neural Engine gets."""
    return min(rows, -(-rows * eighths // (8 * ROWS_TILE)) * ROWS_TILE)


def groups_of(rows: int) -> int:
    """The blocks that a matrix of `rows` rows is cut into: a graph has no tensor with more rows
    than the Neural Engine has channels."""
    return -(-rows // MAX_CHANNELS)


def big_products(sdx: Sdx) -> list[tuple[int, int]]:
    """[rows, cols] of the matrices that are worth a graph, the most work first. Which matrices a
    Block has is up to its kind, so they are found by their size (Sdx.products): a prefill
    multiplies every token with each of them once. One graph serves all matrices of a shape."""
    work: dict[tuple[int, int], int] = {}
    for rows, cols in sdx.products().values():
        if cols <= MAX_CHANNELS:  # the columns are the channels of x
            work[rows, cols] = work.get((rows, cols), 0) + rows * cols
    least = PRODUCT_SHARE * sum(work.values())
    return sorted((s for s, w in work.items() if w >= least), key=lambda s: -work[s])


def graphs_of(v: Variant, shapes: Shapes, graph_bytes: int = GRAPH_BYTES) -> list[Json]:
    """The manifest's entries for a set of graphs."""
    out: list[Json] = []
    for of, cols in shapes.products[: v.products]:
        rows = rows_for(of, v.eighths)
        groups = groups_of(rows)
        out.append(
            {"kind": "product", "rows": rows, "cols": cols, "tokens": v.tokens,
             "bytes": graph_bytes, "file": f"product-{rows}x{cols}x{v.tokens}.mlmodelc",
             **({"of": of} if rows < of else {}), **({"groups": groups} if groups > 1 else {})}
        )  # fmt: skip
    if shapes.experts:
        hidden, inter = shapes.experts
        tokens = expert_rows(shapes.busiest, v.tokens, EXPERTS * v.calls)
        out.append(
            {"kind": "experts", "experts": EXPERTS, "hidden": hidden, "inter": inter,
             "tokens": tokens, "calls": v.calls, "shrink": shapes.shrink, "bytes": graph_bytes,
             "file": f"experts-{EXPERTS}x{hidden}x{inter}x{tokens}.mlmodelc"}
        )  # fmt: skip
    return out


def surface(matrices: int, rows: int, cols: int, element: int) -> int:
    row = -(-cols * element // ROW_ALIGN) * ROW_ALIGN
    return -(-matrices * rows * row // PAGE) * PAGE


def surfaces_of(g: Json) -> tuple[int, int]:
    """Bytes of a graph's weights for one call, and of its other inputs and outputs."""
    t = g["tokens"]
    if g["kind"] == "product":
        groups = g.get("groups", 1)
        rows = -(-g["rows"] // groups)  # of a block
        weights = surface(groups, rows, g["cols"], 1) + surface(groups, rows, 1, 2)
        return weights, surface(groups, g["cols"], t, 2) + surface(groups, rows, t, 2)
    n, hidden, inter = g["experts"], g["hidden"], g["inter"]
    weights = sum(
        surface(n, rows, cols, 1) + surface(n, rows, 1, 2)
        for rows, cols in ((2 * inter, hidden), (hidden, inter))
    )
    return weights, 2 * surface(n, hidden, t, 2)


def manifest(sets: Sequence[Json], alone: dict[int, float], context_ms: float, wake_ms: float,
             about: Json) -> Json:  # fmt: skip
    return {
        "framework": "coreml",
        "weight_bits": 8,
        "about": about,
        "alone_ms": [[n, round(ms, 3)] for n, ms in sorted(alone.items())],
        "context_ms": round(context_ms, 3),
        "wake_ms": round(wake_ms, 3),
        "exact_first_tokens": FIRST,
        "sets": list(sets),
    }


def set_entry(s: Timed, graphs: list[Json]) -> Json:
    v = s.variant
    return {
        "tokens": v.tokens,
        "experts_head": v.head,
        "pass_ms": [[n, round(t, 3)] for n, t in sorted(s.ms.items())],
        "context_ms": round(s.context_ms, 3),
        "graphs": graphs,
    }


def always(v: Variant) -> Timed:
    """Made up times with which the engine shares every pass that the set can take."""
    return Timed(v, {1: 0.001, 2 * v.tokens: 0.002})


def matrices_of(v: Variant) -> str:
    return f"{v.products} matrices" + (f" ({v.eighths}/8 of the rows)" if v.eighths < 8 else "")


def prompts_of(scenarios: Json) -> list[int]:
    return [turn[0] for s in scenarios["scenarios"].values() for turn in s["turns"]]


def context_of(scenario: Json) -> int:
    return sum(t[0] + t[1] for t in scenario["turns"])


def merged_alone(runs: Iterable[dict[int, dict]]) -> dict[int, float]:
    """The GPU's times of all runs, in ms."""
    found: dict[int, list[float]] = {}
    for run in runs:
        for n, t in run.items():
            found.setdefault(n, []).extend(t["all_s"])
    return {n: 1e3 * statistics.median(s) for n, s in sorted(found.items())}


def slope(rounds: Sequence[list[Json]]) -> float:
    """What a pass takes on top, in ms per 1000 tokens of its own and 1000 before them, from turns
    of one length: the first of them at the start of a context, the others deep in it."""
    found = []
    for start, *deep in rounds:
        found += [
            1e9 * (t["prefill_s"] - start["prefill_s"])
            / (t["prompt"] * (t["context"] - start["context"]))
            for t in deep
        ]  # fmt: skip
    return max(0.0, statistics.median(found))


def wall_s(turns: Sequence[Json], key: str = "wall_s") -> float:
    return sum(t[key] for t in turns)


def verdict(rounds: dict[str, list[list[list[Json]]]]) -> Json:
    """Of whole conversations by the GPU alone and shared: rounds[name][0 or 1] = [turns, ...]."""
    out: Json = {"conversations": {}}
    for name, (alone, shared) in rounds.items():
        out["conversations"][name] = {
            key: {
                "alone": statistics.median(wall_s(r, key) for r in alone),
                "shared": statistics.median(wall_s(r, key) for r in shared),
            }
            for key in ("wall_s", "prefill_s")
        }
    walls = [c["wall_s"] for c in out["conversations"].values()]
    out["saved"] = 1 - sum(w["shared"] for w in walls) / sum(w["alone"] for w in walls)
    out["faster"] = out["saved"] > NOISE and all(
        w["shared"] < (1 + 2 * NOISE) * w["alone"] for w in walls
    )
    return out


class Calibration:
    def __init__(self, sdx_path: Path, scratch: Path) -> None:
        self.sdx = Sdx(sdx_path)
        self.shapes = Shapes(self.sdx)
        self.sdx_path, self.scratch = sdx_path, scratch
        self.engine = Engine(sdx_path, 8, "coreml", scratch)
        self.graphs = scratch / "graphs"
        self.graphs.mkdir()
        self.graph_bytes = GRAPH_BYTES
        self.sections: Json = {}  # of the model's schedule: how the GPU works
        self.record: Json = {"model": self.sdx.header["model_id"], "timed": []}
        self.alone_runs: list[dict[int, dict]] = []
        self.ratios: dict[Variant, dict[int, float]] = {}  # shared / alone by tokens
        self.started = time.monotonic()

    def say(self, text: str) -> None:
        print(f"[{time.monotonic() - self.started:4.0f} s] {text}", flush=True)

    def build(self, g: Json) -> None:
        out = self.graphs / g["file"]
        if out.exists():
            return
        if g["kind"] == "product":
            graph = weightless.product_graph(g["rows"], g["cols"], g["tokens"], g.get("groups", 1))
        else:
            graph = weightless.experts_graph(g["experts"], g["hidden"], g["inter"], g["tokens"],
                                             g["shrink"])  # fmt: skip
        weightless.write(graph, out)

    def bytes_of(self, variants: Sequence[Variant]) -> int:
        """What the engine reserves for them (AneProducts::bytes_of), with the buffers for a second
        chunk. Sets share graphs, and a graph the surfaces for weights of one that was loaded before
        it and has as many calls. A matrix is unpacked once for the two chunks of a pass, but each
        of them has its own experts."""
        if not variants:
            return 0
        total = self.shapes.side[max(v.tokens for v in variants)]
        loaded: list[tuple[str, tuple, int]] = []  # file, shape of the weights, calls
        for v in sorted(variants, key=lambda v: (v.tokens, v.calls), reverse=True):
            for g in graphs_of(v, self.shapes):
                calls = g.get("calls", 1)
                shape = (g["kind"], g.get("rows"), g.get("cols"), g.get("of"))
                # The same graph, as the engine's covers(): a file is also made for rows that are
                # `of` another matrix's, and then it is loaded again, with weights of its own.
                if any(f == g["file"] and s == shape and c >= calls for f, s, c in loaded):
                    continue
                weights, rest = surfaces_of(g)
                total += self.graph_bytes + 2 * calls * rest  # two chunks
                if not any(s == shape and c >= calls for _, s, c in loaded):
                    total += weights * (2 * calls if g["kind"] == "experts" else 1)
                loaded.append((g["file"], shape, calls))
        return total

    def learn(self) -> None:
        """What the graphs' shapes depend on besides the model's own."""
        path = texts.write(self.scratch / "familiar.json", texts.familiar(self.sdx_path))
        seen = self.engine.run(["--routes", str(path)], None)["routes"]
        self.shapes.learn(seen)
        self.record["seen"] = {k: seen[k] for k in ("busiest", "largest")}
        if not self.shapes.experts:
            return
        rows = {n: expert_rows(self.shapes.busiest, n, 2 * EXPERTS) for n in self.shapes.busiest}
        self.say(f"the {2 * EXPERTS} busiest experts get {rows} tokens each; results of up to "
                 f"{seen['largest']:.3g} are divided by {self.shapes.shrink}")  # fmt: skip

    def artifact(self, name: str, sets: Sequence[Timed] | Sequence[Variant],
                 alone: dict[int, float] | None = None, context_ms: float = 0.0,
                 wake_ms: float = 0.0) -> Path:  # fmt: skip
        """A calibration directory with these sets; without `alone` they take every pass."""
        folder = self.scratch / name
        target = folder / "ane" / self.sdx_path.stem / "coreml-8bit"
        shutil.rmtree(folder, ignore_errors=True)
        target.mkdir(parents=True)
        entries = []
        for s in sets:
            timed = s if isinstance(s, Timed) else always(s)
            graphs = graphs_of(timed.variant, self.shapes, self.graph_bytes)
            for g in graphs:
                self.build(g)
                link = target / g["file"]
                if not link.exists():
                    link.symlink_to(self.graphs / g["file"])
            entries.append(set_entry(timed, graphs))
        plan = manifest(entries, alone or {1: 1e4, 2: 2e4}, context_ms, wake_ms, self.about())
        schedule_file.write(schedule_file.path_of(folder, self.sdx_path.stem),
                            {"sections": self.sections, "neural_engine": plan})  # fmt: skip
        return folder

    def about(self) -> Json:
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=REPO_ROOT,
                                capture_output=True, text=True).stdout.strip()  # fmt: skip
        return {
            "model": self.record["model"],
            "chip": self.record.get("chip"),
            "macos": platform.mac_ver()[0],
            "engine": commit,
            "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        }

    def time(self, variants: Sequence[Variant]) -> None:
        """Candidates for chunks of one size, in turn with the GPU alone. If there is no memory for
        all of them in one process, in several."""
        size = variants[0].tokens
        prompts = [int(share * size) for share in SHARES]
        root = self.artifact("candidates", variants)
        try:
            sets = [[], *([i] for i in range(len(variants)))]
            alone, *each = self.engine.seconds(prompts, sets, root, ROUNDS)
        except NoMemory:
            if len(variants) == 1:
                self.say(f"no memory for chunks of {size} tokens")
                return
            for v in variants:
                self.time([v])
            return
        self.alone_runs.append(alone)
        for v, shared in zip(variants, each, strict=True):
            ratios = {n: paired(alone[n]["all_s"], shared[n]["all_s"]) for n in prompts}
            self.ratios[v] = ratios
            self.record["timed"].append({"variant": asdict(v), "alone": alone, "shared": shared})
            experts = f", {v.calls} calls, head {v.head}" if self.shapes.experts else ""
            self.say(f"{size} tokens, {matrices_of(v)}{experts}: "
                     + ", ".join(f"{n}: {alone[n]['s'] * 1e3:.0f} -> {alone[n]['s'] * r * 1e3:.0f}"
                                 for n, r in ratios.items()) + " ms")  # fmt: skip

    def timed(self) -> tuple[dict[int, float], list[Timed]]:
        alone = merged_alone(self.alone_runs)
        return alone, [
            Timed(v, {n: r * alone[n] for n, r in ratios.items()})
            for v, ratios in self.ratios.items()
        ]

    def choose(self, prompts: list[int], memory: int) -> list[Timed]:
        alone, candidates = self.timed()
        chosen = choose(alone, candidates, around(prompts), self.bytes_of, memory, WORTH)
        plans, nothing = Plans(alone, chosen), Plans(alone, [])
        self.say("best: " + (", ".join(f"{s.variant.tokens} tokens x{s.variant.calls} head "
                                       f"{s.variant.head}, {matrices_of(s.variant)}"
                                       for s in chosen) or "the GPU alone")
                 + f"; {self.bytes_of([s.variant for s in chosen]) / 2**20:.0f} MiB; the prompts "
                 f"in {sum(map(plans.ms, prompts)):.0f} instead of "
                 f"{sum(map(nothing.ms, prompts)):.0f} ms")  # fmt: skip
        return chosen

    def balance(self, size: int) -> list[Variant]:
        """How many matrices of a model without experts to hand over, and how much of them: what is
        best for a pass of one chunk and what is best for one of two. The GPU waits for the Neural
        Engine if that has more, and in a pass of one chunk it has nothing to do meanwhile but the
        other rows. The best hardly depends on the chunk's size, while a size that is only tried
        with too much never looks worth it. Empty: no memory."""

        def best(chunks: int) -> Variant | None:
            ratio = {v: r[chunks * size] for v, r in self.ratios.items() if v.tokens == size}
            # The least of those that are as fast: a graph takes memory for every row.
            return min((v for v, r in ratio.items() if r <= min(ratio.values()) + NOISE),
                       key=lambda v: (v.products, v.eighths), default=None)  # fmt: skip

        matrices = range(1, len(self.shapes.products) + 1)
        self.time([Variant(size, 0, 0, n, EIGHTHS) for n in matrices])
        one, two = best(1), best(2)
        if one is None or two is None:
            return []
        self.time([replace(one, eighths=n) for n in range(LEAST, EIGHTHS)]
                  + [replace(two, eighths=n) for n in range(EIGHTHS + 1, 9)])  # fmt: skip
        # A GPU that is much faster than the Neural Engine is better off with even more.
        for n in range(LEAST - 1, 0, -1):
            if best(1) != replace(one, eighths=n + 1):
                break
            self.time([replace(one, eighths=n)])
        return list(dict.fromkeys(v for v in (best(1), best(2)) if v is not None))

    def measure(self, sizes: Sequence[int], prompts: list[int], memory: int) -> list[Timed]:
        long = 2 * max(sizes)
        self.alone_runs.append(self.engine.seconds([*SHORT, long, 2 * long], [[]], None, ROUNDS)[0])
        if not self.shapes.experts:
            left = list(sizes)
            at, best = len(left) // 2, []
            while left and not best:  # smaller chunks need less memory
                best = self.balance(left.pop(at))
                at = max(0, at - 1)
            for size in left if best else ():
                self.time([replace(v, tokens=size) for v in best])
            return self.choose(prompts, memory)
        for size in sizes:
            self.time([Variant(size, calls, HEAD, len(self.shapes.products))
                       for calls in self.shapes.calls])  # fmt: skip
        # Once the Neural Engine is what the GPU waits for, a smaller matrix is better off with it.
        for s in self.choose(prompts, memory):
            if fewer := [replace(s.variant, products=n) for n in range(1, s.variant.products)]:
                self.time(fewer)
        for s in self.choose(prompts, memory):
            self.time([replace(s.variant, head=other) for other in OTHER_HEADS])
        return self.choose(prompts, memory)

    def lock(self, chosen: list[Timed], memory: int) -> bool:
        """Measures what the system locks while the graphs are in use, and whether it has it."""
        variants = [s.variant for s in chosen]
        root = self.artifact("locks", variants)
        locked = self.engine.locked(max(v.tokens for v in variants), len(variants), root)
        graphs = {g["file"] for v in variants for g in graphs_of(v, self.shapes)}
        surfaces = self.bytes_of(variants) - len(graphs) * self.graph_bytes
        self.graph_bytes = max(2**20, (locked - surfaces) // len(graphs))
        self.record["locked"] = {"bytes": locked, "surfaces": surfaces, "graphs": len(graphs)}
        self.say(f"locks {locked / 2**20:.0f} MiB: surfaces of {surfaces / 2**20:.0f} MiB and "
                 f"{self.graph_bytes / 2**20:.0f} MiB per graph")  # fmt: skip
        fits = locked <= memory
        self.record["locked"]["fits"] = fits
        if not fits:
            self.say(f"that is more than the {memory / 2**20:.0f} MiB there are: what follows only "
                     "says what the graphs would bring")  # fmt: skip
            self.graph_bytes = GRAPH_BYTES
        return fits

    def wake(self, chosen: list[Timed]) -> float:
        """ms on top of the first pass after a pause. The GPU alone is slower then, too."""
        v = max((s.variant for s in chosen), key=lambda v: v.tokens)
        n = 2 * v.tokens
        root = self.artifact("wake", [v])
        found = self.engine.after_pause(n, root, [[], [0]])
        awake = self.engine.seconds([n], [[], [0]], root, ROUNDS)
        slower = [1e3 * (p - a[n]["s"]) for p, a in zip(found, awake, strict=True)]
        self.record["wake"] = {"tokens": n, "paused_s": found, "slower_ms": slower}
        ms = max(0.0, slower[1] - slower[0])
        self.say(f"after a pause {n} tokens take {slower[1]:.0f} ms longer, on the GPU alone "
                 f"{slower[0]:.0f}: waking up takes {ms:.0f} ms")  # fmt: skip
        return ms

    def deepen(self, chosen: list[Timed], longest: int) -> tuple[float, list[Timed]]:
        """What a longer context adds to the passes of the GPU alone and of every set. `longest`:
        tokens that there is memory for."""
        n = 2 * max(s.variant.tokens for s in chosen)
        depth = min(DEEP, longest - 2 * n - 2 * FIRST)
        if depth < 2 * n:
            self.say("no memory to see what a longer context adds")
            return 0.0, chosen
        path = self.scratch / "deep.json"
        turns = [[FIRST, 2], [n, 2], [depth - n, 2], [n, 2], [n, 2]]
        path.write_text(json.dumps({"scenarios": {"deep": {"turns": turns}}}))
        root = self.artifact("deep", [s.variant for s in chosen])
        sets = [[], *([i] for i in range(len(chosen)))]
        found = self.engine.conversations(path, root, sets, CONVERSATION_ROUNDS)["deep"]
        alone, *each = [slope([[r[1], *r[3:]] for r in rounds]) for rounds in found]
        self.record["context_ms"] = {"alone": alone, "sets": each}
        self.say(f"behind 1000 tokens, 1000 take {alone:.0f} ms longer on the GPU alone, shared "
                 + ", ".join(f"{ms:.0f}" for ms in each))  # fmt: skip
        return alone, [replace(s, context_ms=ms) for s, ms in zip(chosen, each, strict=True)]

    def check(self, chosen: list[Timed]) -> None:
        """That every set computes what the GPU does, and takes the memory that was planned for."""
        variants = [s.variant for s in chosen]
        judged = dict(list(texts.judged(self.sdx_path).items())[:JUDGED])
        root = self.artifact("check", variants)
        doc = self.engine.judge(judged, root, len(variants), alone=True)
        found = [t for of_set in doc["sets"] for t in of_set]
        self.record["quality"] = [{k: t[k] for k in t if k != "split_top1"} for t in found]
        worst = max(t["nll_split"] - t["nll_gpu"] for t in found)
        same = sum(t["same_top1"] for t in found) / sum(t["tokens"] for t in found)
        self.say(f"predicts the texts with at most {worst:+.4f} nats per token; {same:.1%} of the "
                 "likeliest tokens are the same (for information)")  # fmt: skip
        if worst > quality.BROKEN_NLL:  # whether answers are as good, the evaluation says
            raise SystemExit("the graphs compute something else than the GPU: not installed")
        planned = self.bytes_of(variants)
        if doc["ane"]["bytes"] != planned:
            self.say(f"warning: the engine reserves {doc['ane']['bytes']} bytes, not {planned}")

    def fitting(self, scenarios: Json) -> tuple[Json, int]:
        """The conversations that there is memory for at all, and what is left for graphs next to
        the longest of them."""
        fit = dict(sorted(scenarios["scenarios"].items(), key=lambda s: context_of(s[1])))
        while fit:
            name, longest = list(fit.items())[-1]
            try:
                return {"scenarios": fit}, self.engine.room(context_of(longest), headroom=True)
            except NoMemory as e:
                self.say(f"{name} is left out: {e}")
                self.record.setdefault("left_out", []).append(name)
                del fit[name]
        raise NoMemory("no memory for any conversation")

    def judge(self, scenarios: Json, root: Path, plans: Plans) -> Json:
        path = self.scratch / "scenarios.json"
        path.write_text(json.dumps(scenarios))
        both = [[], list(range(len(plans.sets)))]
        rounds = self.engine.conversations(path, root, both, CONVERSATION_ROUNDS)
        found = verdict(rounds)
        for name, c in found["conversations"].items():
            wall, prefill = c["wall_s"], c["prefill_s"]
            planned = sum(plans.ms(t["prompt"], t["context"]) for t in rounds[name][1][0]) / 1e3
            c["planned_prefill_s"] = planned
            self.say(f"{name}: the whole conversation {wall['alone']:.2f} -> {wall['shared']:.2f} s"
                     f" ({wall['shared'] / wall['alone'] - 1:+.1%}), prefill {prefill['alone']:.2f}"
                     f" -> {prefill['shared']:.2f} s (planned {planned:.2f})")  # fmt: skip
        return found


def calibrate(sdx_path: Path, calib_dir: Path, memory: int | None, sizes: Sequence[int]) -> None:
    """`memory`: bytes for all graphs; None: what is free next to the model."""
    chip = chip_id()
    scenarios = json.loads(SCENARIOS.read_text())
    with tempfile.TemporaryDirectory(dir=calib_dir, prefix=".calibrating-") as tmp:
        run = Calibration(sdx_path, Path(tmp))
        run.record["chip"] = chip
        # The one that the engine finds by itself, also if the graphs go elsewhere: the GPU alone,
        # which they are compared with, runs by it.
        used = sydrix_home() / "calib" / chip / run.record["model"]
        run.sections = schedule_file.read(schedule_file.path_of(used, sdx_path.stem))["sections"]
        if not run.sections:
            run.say("the GPU works by the engine's defaults: scripts/dev tune-gpu comes first")
        schedule = schedule_file.path_of(calib_dir, sdx_path.stem)
        installed = calib_dir / "ane" / sdx_path.stem / "coreml-8bit"
        installed.parent.mkdir(parents=True, exist_ok=True)
        found: Json = {"faster": False}
        chosen: list[Timed] = []
        fits = True
        try:
            scenarios, room = run.fitting(scenarios)
            memory = memory or room
            prompts = prompts_of(scenarios)
            run.say(f"{memory / 2**20:.0f} MiB for graphs")
            run.learn()
            run.record["memory"] = memory
            chosen = run.measure(sorted(sizes), prompts, memory)
            alone, _ = run.timed()
            run.record["alone_ms"] = alone
            run.record["chosen"] = [{"variant": asdict(s.variant), "ms": s.ms} for s in chosen]
            longest = max(map(context_of, scenarios["scenarios"].values()))
            if chosen:
                fits = run.lock(chosen, memory)
                wake_ms = run.wake(chosen)
                context_ms, chosen = run.deepen(chosen, longest)
                run.check(chosen)
                root = run.artifact("whole", chosen, alone, context_ms, wake_ms)
                found = run.judge(scenarios, root, Plans(alone, chosen, context_ms))
                run.record["verdict"] = found
        except NoMemory as e:
            sys.exit(f"{e}: close other programs, then calibrate again")
        finally:  # whatever was measured is worth keeping
            run.record["seconds"] = time.monotonic() - run.started
            plan = installed.parent / "plan-products.json"
            plan.write_text(json.dumps(run.record | {"about": run.about()}, indent=1))
            shutil.rmtree(CORE_ML_CACHE, ignore_errors=True)
        if schedule.exists():
            schedule_file.write(schedule, {"neural_engine": None})
        if installed.exists():
            for old in [installed / "products.json", *installed.glob("*x*.mlmodelc")]:
                shutil.rmtree(old) if old.is_dir() else old.unlink(missing_ok=True)
        if not fits:
            run.say("no graphs installed: the system locks more memory for them than there is")
            return
        if not run.ratios:
            run.say("no graphs installed: there was no memory to try any")
            return
        if not found["faster"]:
            run.say("the GPU alone is as fast: no graphs installed")
            return
        installed.mkdir(exist_ok=True)
        source = root / "ane" / sdx_path.stem / "coreml-8bit"
        for link in source.glob("*.mlmodelc"):
            shutil.move(link.resolve(), installed / link.name)
        # By this the evaluation sees whether the measurements still hold.
        plan = schedule_file.read(schedule_file.path_of(root, sdx_path.stem))["neural_engine"]
        plan["about"]["prefill_s"] = {
            name: c["prefill_s"]["shared"] for name, c in found["conversations"].items()
        }
        # Last: it is what the engine looks for.
        schedule_file.write(schedule, {"sections": run.sections, "neural_engine": plan})
        run.say(f"installed in {installed}: whole conversations take {found['saved']:.1%} less")
