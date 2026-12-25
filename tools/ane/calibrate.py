"""Calibrates what prefill hands to the Neural Engine, for one model on this Mac.

Every model gets graphs without weights (calibrate_products.py, ADR-015): they need nothing from
the architecture but the shapes of the matrices in the .sdx header. What follows, graphs with the
weights baked in (ADR-010, ADR-014), is still made with --baked-in, for models in which every layer
has a mixer and an FFN; the engine reads what it made before.

  1. Candidates. Every layer's QKV projection. Of dense FFNs the share of units that the roofline
     model finds fastest (split_model.py); of mixtures the experts that real text is sent to most.
  2. Each part, and all of them together, are timed in the engine on the prompts of a conversation
     (tools/eval/scenarios.json): parts get in each other's way, and all may be slower than one.
     Every single graph of the fastest combination is then judged on real text: how far it moves
     the predictions (KL). These divergences add up, because the errors of different graphs have
     nothing to do with each other; the number of altered tokens does not, because the same
     undecided tokens tip over every time.
  3. plan.py picks the graphs, and how exactly each stores its weights, that save the most time
     within the memory and a total divergence. How large that may be is found by trying: the most
     with which all texts are still accurate enough (tools/eval/quality.py).
  4. The whole is timed again, and installed if it is faster than the GPU alone.

Usage: scripts/dev ane-calibrate <model-id>[:<quant>] [--memory MIB] [--sizes 256,512]
       scripts/dev ane-calibrate <model-id>[:<quant>] --baked-in [--weights int8|int4]
                                     [--framework coreml|coreai]
--baked-in needs $SYDRIX_HOME/calib/<chip-id>/roofline.json (scripts/dev roofline) for a dense
model.
Writes under $SYDRIX_HOME/calib/<chip-id>/<model-id>/ane/<quant>/:
  <framework>-<bits>bit/  the chosen graphs, instead of any other framework's; none if the GPU
                          alone is as fast
  plan-<bits>bit.json     every measurement and the choice
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import build_graphs
import calibrate_products
from build_graphs import Spec, Want, Workshop
from engine import CORE_ML_CACHE, SCENARIOS, Engine, NoMemory, chip_id
from plan import Candidate, Choice, Option, choose, evenly, fixed_and_factor, saved
from sdx_file import Sdx
from split_model import Ffn, Machine, Sample
from split_model import choose as choose_units

for tools in ("bench", "eval"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / tools))
import quality  # noqa: E402
import schedule_file  # noqa: E402
import texts  # noqa: E402
from common import sydrix_home  # noqa: E402

BITS = {"int8": 8, "int4": 4}
# Tokens of one call. The GPU computes a mixture's experts in tiles, which only long chunks fill.
TOKENS = {"dense_swiglu": 256, "moe": 512}
# Every single graph is judged on these, the whole on all texts.
JUDGED_ALONE = ("tf-devplan", "tf-en")
# So many graphs of a part, the worst ones, tell what the second table leaves of a divergence.
SECOND_TABLES_TRIED = 3
# The search for the largest total divergence ends after so many plans, or this close to it.
PLANS_TRIED = 7
CLOSE_ENOUGH = 1.2
# Passes of up to two chunks, as shares of one: every prompt consists of such passes.
PASSES = (1 / 8, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1, 3 / 2, 2)
# Weights, as a share of the memory for graphs, with which it is measured what they lock: that was
# up to 7 times as much.
LOCK_TRIED = 1 / 4
ANY = 32  # the least min_tokens, for measurements
NOISE = 0.01  # of a time; a smaller gain is none


def conversation() -> list[int]:
    """The prompts of the conversation that is calibrated for."""
    turns = json.loads(SCENARIOS.read_text())["scenarios"]["agent"]["turns"]
    return [turn[0] for turn in turns]


def total(seconds: dict[int, dict]) -> float:
    return sum(seconds[n]["s"] for n in conversation())


def pays_from(saved_s: dict[int, float], cost: float, otherwise: int) -> int:
    """The smallest prompt from which on sharing always saves more seconds than it costs."""
    found = otherwise
    for n in sorted(saved_s, reverse=True):
        if saved_s[n] <= cost:
            break
        found = n
    return found


def time_conversation(
    engine: Engine, shop: Workshop, name: str, wants: list[Want]
) -> tuple[Spec, dict[int, dict], dict[int, dict], dict]:
    """The prompts of the conversation on the GPU alone and shared, where every part gets the passes
    that it speeds up; which those are is measured first, and returned in the spec."""
    parts = {w.part: [i for i, v in enumerate(wants) if v.part == w.part] for w in wants}
    spec = shop.spec
    passes = sorted({max(ANY, int(p * spec.tokens)) for p in PASSES})
    root = shop.artifact(name, wants)
    alone, *each = engine.seconds(passes, [[], *parts.values()], root)
    awake = {}
    for part, shared in zip(parts, each, strict=True):
        gain = {n: (1 - NOISE) * alone[n]["s"] - shared[n]["s"] for n in passes}
        awake[part] = pays_from(gain, 0.0, passes[-1])
    spec = replace(spec, min_tokens=spec.min_tokens | awake, min_tokens_asleep=min(awake.values()))
    root = shop.artifact(name, wants, spec)
    # Longer prompts for the choice of min_tokens_asleep.
    prompts = sorted({*conversation(), *(k * passes[-1] for k in (1, 2))})
    passes_s = {"alone": alone} | dict(zip(parts, each, strict=True))
    alone, shared = engine.seconds(prompts, [[], list(range(len(wants)))], root)
    return spec, alone, shared, passes_s


def busiest_experts(routes: dict[str, list[float]], count: int, last: int) -> list[Want]:
    """The `count` experts that get the most tokens, one graph per layer. Of the last layer only
    the final token goes through the FFN: nothing to share there."""
    ranked = sorted(
        ((share, int(layer), e) for layer, shares in routes.items() if int(layer) != last
         for e, share in enumerate(shares)),
        reverse=True,
    )  # fmt: skip
    by_layer = defaultdict(list)
    for _, layer, e in ranked[:count]:
        by_layer[layer].append(e)
    return [Want("experts", i, experts=tuple(sorted(e))) for i, e in sorted(by_layer.items())]


def fastest_units(
    sdx: Sdx, engine: Engine, states: Path, folder: Path, spec: Spec, machine: Machine
) -> dict:
    """The units of every dense FFN that the Neural Engine should take."""
    layers = range(sdx.arch["n_layers"] - 1)
    tensors = [t for n, t in sdx.tensors.items() if n.startswith("layers.0.ffn.")]
    hidden, inter = sdx.arch["hidden"], build_graphs.ffn_units(sdx)
    ffn = Ffn(
        hidden=hidden,
        inter=inter,
        layers=len(layers),
        all_layers=sdx.arch["n_layers"],
        tokens=spec.tokens,
        gpu_bytes_per_weight=sum(t["bytes"] for t in tensors) / (3 * hidden * inter),
        ane_bytes_per_weight=1.0,
    )
    pair = 2 * spec.tokens  # two chunks take turns

    def measure(units: int) -> Sample:
        if units == 0:
            t = engine.seconds([*conversation(), pair], [[]], None)[0]
            return Sample(0, t[pair]["s"] / 2, total(t))
        shop = Workshop(engine.sdx_path, states, folder / f"units-{units}", spec)
        wants = [Want("ffn", i, units=units, bits=(engine.bits,)) for i in layers]
        _, alone, t, _ = time_conversation(engine, shop, "all", wants)
        shutil.rmtree(shop.folder)
        print(f"  {units:5} units: the conversation's prompts in {total(t) * 1e3:.0f} ms "
              f"({total(alone) * 1e3:.0f} on the GPU alone)", flush=True)  # fmt: skip
        return Sample(units, t[pair]["s"] / 2, total(t), t[pair]["ane_s"] / 2 / len(layers))

    units = build_graphs.candidate_units(inter)
    found = choose_units(machine, ffn, units, conversation(), measure)
    return {"units": found.units, "samples": [asdict(s) for s in found.samples]}


class Calibration:
    def __init__(self, args: argparse.Namespace, sdx_path: Path, scratch: Path) -> None:
        self.args, self.sdx_path, self.scratch = args, sdx_path, scratch
        self.sdx = Sdx(sdx_path)
        self.bits = BITS[args.weights]
        self.engine = Engine(sdx_path, self.bits, args.framework, scratch)
        self.moe = self.sdx.mixture() is not None
        parts = build_graphs.FRAMEWORKS[args.framework].parts
        self.spec = Spec(
            TOKENS["moe" if self.moe else "dense_swiglu"],
            args.framework,
            min_tokens=dict.fromkeys(parts, ANY),
            min_tokens_asleep=ANY,
        )
        self.parts = parts
        self.weight: dict[int, float] = {}  # by layer: the share of tokens that its experts get
        self.states = scratch / "states.f32"
        self.record: dict = {"model": self.sdx.header["model_id"], "tokens": self.spec.tokens}

    def note(self, key: str, value: object) -> None:
        self.record[key] = value

    def busiest(self, memory: int, locked: float = 1.0) -> list[Want]:
        """The experts that memory is best spent on."""
        hidden, units = self.sdx.arch["hidden"], build_graphs.ffn_units(self.sdx)
        size = 3 * hidden * units * self.bits / 8 * locked
        routes = self.record["routes"]
        wants = busiest_experts(routes, int(memory / size), self.sdx.arch["n_layers"] - 1)
        self.weight = {w.layer: sum(routes[str(w.layer)][e] for e in w.experts) for w in wants}
        return [replace(w, bits=(self.bits,)) for w in wants]

    def candidates(self, memory: int, machine: Machine | None) -> dict[str, list[Want]]:
        out: dict[str, list[Want]] = {}
        n_layers = self.sdx.arch["n_layers"]
        path = texts.write(self.scratch / "familiar.json", texts.familiar(self.sdx_path))
        options = ["--routes", str(path), "--states", str(self.states)]
        routes = self.engine.run(options, None)["routes"]["share"]
        if self.moe:
            self.note("routes", routes)
            out["experts"] = self.busiest(memory)
        else:
            found = fastest_units(
                self.sdx, self.engine, self.states, self.scratch, self.spec, machine
            )
            self.note("units", found)
            if found["units"] != 0:
                out["ffn"] = [Want("ffn", i, units=found["units"]) for i in range(n_layers - 1)]
        if "qkv" in self.parts and self.bits == 8:
            out["qkv"] = [Want("qkv", i) for i in range(n_layers)]
        return {p: [replace(w, bits=(self.bits,)) for w in wants] for p, wants in out.items()}

    def locks(self, shop: Workshop, candidates: dict[str, list[Want]], memory: int) -> int:
        """Measures what graphs lock, tells the workshop, and returns what is left for graphs."""
        fixed, factors = 0, {}
        for part, wants in candidates.items():
            # Not all are built for this: the system keeps a copy of every graph it ever ran.
            shop.build(wants[:1])
            pieces = [max(1, len(w.experts)) for w in wants]
            share = LOCK_TRIED * memory / (shop.size(wants[0]) * sum(pieces) / pieces[0])
            many = evenly(wants, max(2, int(len(wants) * min(1.0, share))))
            found = []
            for some in (evenly(wants, max(1, len(many) // 3)), many):
                root = shop.artifact(f"locks-{part}", some)
                locked = self.engine.locked(shop.spec.tokens, len(some), root)
                found.append((sum(shop.size(w) for w in some), locked))
            always, factors[part] = fixed_and_factor(*found)
            fixed = max(fixed, always)
            print(f"{part}: locks {always / 2**20:.0f} MiB and {factors[part]:.2f} times its "
                  f"weights", flush=True)  # fmt: skip
            self.note(f"locked-{part}", found)
        shop.spec = replace(shop.spec, fixed_bytes=fixed, locked=factors)
        return max(0, memory - fixed)

    def that_fit(self, shop: Workshop, wants: list[Want], memory: int) -> list[Want]:
        shop.build(wants[:1])
        pieces = [max(1, len(w.experts)) for w in wants]
        share = memory / (shop.size(wants[0]) * sum(pieces) / pieces[0])
        some = evenly(wants, max(1, int(len(wants) * share)))
        shop.build(some)
        while some and sum(shop.size(w) for w in some) > memory:
            some.pop()
        return some

    def divergences(self, shop: Workshop, name: str, wants: list[Want], memory: int) -> list[float]:
        """Of every graph on its own."""
        judged = {k: v for k, v in texts.judged(self.sdx_path).items() if k in JUDGED_ALONE}
        shop.build(wants)
        batches: list[list[Want]] = [[]]
        for w in wants:
            if batches[-1] and sum(shop.size(v) for v in [*batches[-1], w]) > memory:
                batches.append([])
            batches[-1].append(w)
        out = []
        for some in batches:
            root = shop.artifact(name, some)
            found = self.engine.judge(judged, root, len(some), alone=True)["sets"]
            out += [quality.mean(s, "kl") for s in found]
        return out

    def measure(
        self, shop: Workshop, candidates: dict[str, list[Want]], memory: int
    ) -> list[Candidate]:
        """What every graph of the fastest combination of parts saves and costs. Not all of a part
        need fit into memory: the others save as much as those that were measured."""
        out: dict[str, list[Candidate]] = {}
        for part, wants in candidates.items():
            some = self.that_fit(shop, wants, memory)
            if not some:
                continue
            try:
                _, alone, shared, passes = time_conversation(self.engine, shop, part, some)
            except NoMemory as e:
                print(f"{part}: {e}", flush=True)
                continue
            self.note(f"seconds-{part}", {"alone": alone, "shared": shared, "passes": passes})
            gain_s = total(alone) - total(shared)
            print(f"{part}: {len(some)} graphs save {gain_s * 1e3:.0f} of "
                  f"{total(alone) * 1e3:.0f} ms", flush=True)  # fmt: skip
            if gain_s < NOISE * total(alone):
                continue

            def weight(w: Want, part: str = part) -> float:
                return self.weight.get(w.layer, 1.0) if part == "experts" else 1.0

            shop.build(wants)
            each_s = gain_s / sum(map(weight, some))
            out[part] = [
                Candidate(w, (Option(w.bits, each_s * weight(w), shop.size(w), 0.0),))
                for w in wants
            ]
        if not out:
            return []

        def saves(graphs: list[Candidate]) -> float:
            return saved(choose(graphs, memory, float("inf")))

        best = max(out.values(), key=saves)
        if len(out) > 1:
            every = [c for graphs in out.values() for c in graphs]
            wants = wants_of(choose(every, memory, float("inf")))
            _, alone, shared, passes = time_conversation(self.engine, shop, "all", wants)
            self.note("seconds-all", {"alone": alone, "shared": shared, "passes": passes})
            gain_s = total(alone) - total(shared)
            print(f"together: {len(wants)} graphs save {gain_s * 1e3:.0f} ms", flush=True)
            if gain_s > saves(best) + NOISE * total(alone):
                best = every
        return best if self.bits != 8 else self.with_costs(shop, best, memory)

    def with_costs(
        self, shop: Workshop, candidates: list[Candidate], memory: int
    ) -> list[Candidate]:
        """With the divergence of every graph, and the same graphs with a second table."""
        out = []
        for part in dict.fromkeys(c.want.part for c in candidates):
            graphs = [c for c in candidates if c.want.part == part]
            wants = [c.want for c in graphs]
            costs = self.divergences(shop, part, wants, memory)
            worst = sorted(range(len(wants)), key=lambda i: -costs[i])[:SECOND_TABLES_TRIED]
            exact = [replace(wants[i], bits=(8, 4)) for i in worst]
            after = self.divergences(shop, f"{part}-exact", exact, memory)
            left = min(1.0, sum(after) / sum(costs[i] for i in worst))
            pace = self.pace_of_exact(shop, part, graphs, memory)
            print(f"{part}: divergence {sum(costs):.1e}; a second table leaves {left:.0%} of it, "
                  f"and {pace:.0%} of the time saved", flush=True)  # fmt: skip
            self.note(f"second-table-{part}", {"divergence": left, "saved": pace})
            for c, cost in zip(graphs, costs, strict=True):
                one = replace(c.options[0], cost=cost)
                two = Option((8, 4), one.saved_s * pace, one.size * 3 // 2, cost * left)
                out.append(replace(c, options=(one, two)))
        return out

    def pace_of_exact(
        self, shop: Workshop, part: str, graphs: list[Candidate], memory: int
    ) -> float:
        """What is left of the saved time with a second table in every graph: it is more work for
        the Neural Engine, which matters wherever the GPU waits for it."""
        fit, size = [], 0
        for c in graphs:
            size += c.options[0].size * 3 // 2
            if size <= memory:
                fit.append(c)

        def gain_s(bits: tuple[int, ...]) -> float:
            wants = [replace(c.want, bits=bits) for c in fit]
            _, alone, shared, _ = time_conversation(self.engine, shop, f"pace-{len(bits)}", wants)
            return total(alone) - total(shared)

        one = sum(c.options[0].saved_s for c in fit) if len(fit) == len(graphs) else gain_s((8,))
        return min(1.0, max(0.0, gain_s((8, 4)) / one))

    def pick(self, shop: Workshop, candidates: list[Candidate], memory: int) -> list[Choice]:
        """The plan with the largest total divergence that all texts still allow."""
        if self.bits != 8 or not candidates:
            return choose(candidates, memory, float("inf"))
        judged = texts.judged(self.sdx_path)
        limit = sum(max(o.cost for o in c.options) for c in candidates)  # no limit
        fine, bad, best, most = 0.0, float("inf"), [], 0.0
        tried: set[tuple[Want, ...]] = set()
        self.record["tries"] = []
        while len(tried) < PLANS_TRIED:
            chosen = choose(candidates, memory, limit)
            wants = wants_of(chosen)
            if not wants or tuple(wants) in tried:
                break
            tried.add(tuple(wants))
            root = shop.artifact(f"plan-{len(tried)}", wants)
            found = self.engine.judge(judged, root, len(wants))
            q = quality.judge(found["quality"], {}, found["decode"])
            q = {k: v for k, v in q.items() if k not in ("texts", "limits")}
            harm = quality.damage(
                found["quality"], found["decode"] if self.args.like_decode else None
            )
            q["ok"] = harm <= 1
            planned = sum(c.option.cost for c in chosen)
            self.record["tries"].append(
                {"limit": limit, "graphs": len(chosen), "planned_kl": planned} | q
            )
            print(f"{describe(chosen)}: top-1 {q['top1']:.4f}, close tokens {q['close']:.4f}, KL "
                  f"{q['kl']:.1e} (planned {planned:.1e}, GPU's own decode {q['kl_decode']:.1e}): "
                  f"{'ok' if q['ok'] else 'not accurate enough'}", flush=True)  # fmt: skip
            if q["ok"]:
                fine, best = limit, chosen
                if bad == float("inf"):
                    break
            else:
                bad, most = limit, saved(chosen)
            # Nothing left to find, or nothing but smaller graphs.
            if bad < CLOSE_ENOUGH * fine or saved(best) > (1 - NOISE) * most:
                break
            # Altered tokens grow with the size of the errors, a divergence with its square.
            limit = planned / max(harm, 0.1) ** 2
            if not CLOSE_ENOUGH * fine < limit < bad / CLOSE_ENOUGH:
                limit = (fine * bad) ** 0.5 if fine > 0 else bad / 2
        return best

    def thresholds(self, shop: Workshop, chosen: list[Choice]) -> Spec | None:
        """From how many tokens on each part pays; None if the whole does not."""
        wants = wants_of(chosen)
        spec, alone, shared, passes = time_conversation(self.engine, shop, "whole", wants)
        self.note("seconds", {"alone": alone, "shared": shared, "passes": passes})
        all_s, saved_s = total(alone), total(alone) - total(shared)
        print(f"{describe(chosen)}: save {saved_s * 1e3:.0f} of {all_s * 1e3:.0f} ms "
              f"({saved_s / all_s:.0%})")  # fmt: skip
        if saved_s < 2 * NOISE * all_s:
            return None
        n = 2 * spec.tokens
        root = shop.artifact("whole", wants, spec)
        paused = self.engine.after_pause(n, root, [[], list(range(len(wants)))])
        slower = paused[1] - paused[0]
        gain = {n: alone[n]["s"] - shared[n]["s"] for n in alone}
        wake_s = max(0.0, slower + gain[n])
        awake = {part: spec.min_tokens[part] for part in dict.fromkeys(w.part for w in wants)}
        asleep = max(spec.min_tokens_asleep, pays_from(gain, wake_s, 2 * max(gain)))
        print(f"shared from {awake} tokens on, after a pause from {asleep}: waking the Neural "
              f"Engine takes {wake_s * 1e3:.0f} ms")  # fmt: skip
        return replace(spec, min_tokens_asleep=asleep)


def wants_of(chosen: list[Choice]) -> list[Want]:
    return [replace(c.candidate.want, bits=c.option.bits) for c in chosen]


def describe(chosen: list[Choice]) -> str:
    size = sum(c.option.size for c in chosen) / 2**20
    parts = [c.candidate.want.part for c in chosen]
    counts = ", ".join(f"{parts.count(p)} {p}" for p in dict.fromkeys(parts))
    exact = sum(len(c.option.bits) > 1 for c in chosen)
    return f"{counts} ({size:.0f} MiB, {exact} with a second table)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model", help="<model-id>[:<quant>] in the model store")
    parser.add_argument("--weights", choices=tuple(BITS), default="int8",
                        help="int4: less memory, and its accuracy is not checked")  # fmt: skip
    parser.add_argument("--memory", type=int, metavar="MIB",
                        help="for all graphs; default: what is free next to the model")  # fmt: skip
    parser.add_argument(
        "--framework",
        choices=tuple(build_graphs.FRAMEWORKS),
        default="coreml",
        help="what drives the Neural Engine; Core AI takes minutes to load a model the first time",
    )
    parser.add_argument("--like-decode", action="store_true",
                        help="also accept what is as close to the GPU's prefill as the GPU's own\n"
                             "decode, instead of ADR-010's 99%% close tokens")  # fmt: skip
    parser.add_argument("--baked-in", action="store_true",
                        help="graphs with the weights in them (ADR-010, ADR-014) instead of\n"
                             "graphs without; --weights, --framework: for these only")  # fmt: skip
    parser.add_argument("--sizes", type=lambda s: [int(n) for n in s.split(",")],
                        default=calibrate_products.SIZES,
                        help="tokens of the chunks to try")  # fmt: skip
    parser.add_argument("--adopt", action="store_true",
                        help="measure nothing: move what was calibrated before a schedule had\n"
                             "room for it (products.json) into the model's schedule")  # fmt: skip
    parser.add_argument("--keep", type=Path, help="write the graphs here instead of installing")
    args = parser.parse_args()

    started = time.monotonic()
    model_id, _, quant = args.model.partition(":")
    sdx_path = sydrix_home() / "models" / model_id / f"{quant or 'q4_k_m'}.sdx"
    if not sdx_path.exists():
        sys.exit(f"{sdx_path} not found")
    chip_dir = sydrix_home() / "calib" / chip_id()
    calib_dir = args.keep or chip_dir / Sdx(sdx_path).header["model_id"]
    calib_dir.mkdir(parents=True, exist_ok=True)
    if args.adopt:
        moved = schedule_file.adopt(calib_dir, sdx_path.stem)
        print("moved into the schedule" if moved else "nothing to move")
        return
    if not args.baked_in:
        memory = args.memory * 2**20 if args.memory else None
        calibrate_products.calibrate(sdx_path, calib_dir, memory, args.sizes)
        return
    sdx = Sdx(sdx_path)
    if any(not (sdx.layer(i).get("mixer") and sdx.layer(i).get("ffn"))
           for i in range(sdx.arch["n_layers"])):  # fmt: skip
        sys.exit("graphs with weights in them need a mixer and an FFN in every layer: "
                 "calibrate without --baked-in")  # fmt: skip
    # Candidates live beside their final place, where the engine does not look.
    with tempfile.TemporaryDirectory(dir=calib_dir, prefix=".calibrating-") as tmp:
        run = Calibration(args, sdx_path, Path(tmp))
        machine = None
        if not run.moe:
            roofline = chip_dir / "roofline.json"
            if not roofline.exists():
                sys.exit(f"{roofline} not found: run scripts/dev roofline first")
            machine = Machine.from_roofline(json.loads(roofline.read_text()), run.spec.tokens)
        memory = args.memory * 2**20 if args.memory else run.engine.room()
        run.note("memory", memory)
        print(f"{memory / 2**20:.0f} MiB for graphs", flush=True)

        candidates = run.candidates(memory, machine)
        largest = max((len(w.experts) for w in candidates.get("experts", [])), default=0)
        shop = Workshop(sdx_path, run.states, run.scratch / "shop", run.spec, largest)
        memory = run.locks(shop, candidates, memory)
        if "experts" in candidates:
            candidates["experts"] = run.busiest(memory, shop.spec.locked["experts"])
        candidates = {part: wants for part, wants in candidates.items() if wants}
        measured = run.measure(shop, candidates, memory)
        run.note("candidates", [asdict(c) for c in measured])
        chosen = run.pick(shop, measured, memory)
        spec = run.thresholds(shop, chosen) if chosen else None
        run.note("chosen", [asdict(w) for w in wants_of(chosen)] if spec else [])
        if spec is not None:
            root = shop.artifact("final", wants_of(chosen), spec)
            final = build_graphs.install(root, sdx_path, run.bits, args.framework, calib_dir)
    # It is rebuilt when the installed graphs are loaded next.
    shutil.rmtree(CORE_ML_CACHE, ignore_errors=True)
    folder = build_graphs.artifact_dir(calib_dir, sdx_path, run.bits).parent
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"plan-{run.bits}bit.json").write_text(json.dumps(run.record) + "\n")
    print(f"{final if spec else 'the GPU alone is as fast: no graphs installed'} "
          f"({time.monotonic() - started:.0f} s)")  # fmt: skip


if __name__ == "__main__":
    try:
        main()
    except NoMemory as e:
        sys.exit(f"{e}: close other programs and calibrate again")
