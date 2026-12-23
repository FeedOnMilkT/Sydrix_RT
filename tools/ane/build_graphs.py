"""Builds the Neural Engine graphs of a model (ADR-010, docs/specs/ane-artifacts.md).

A graph computes one part of one layer: the QKV projection, the last units of the FFN, or some
experts of a mixture; the engine computes the rest on the GPU at the same time. The weights are read
from the .sdx, so the graphs belong to exactly that file. Which graphs are worth their memory:
calibrate.py.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import coreai_ffn
import graphs
import numpy as np
from sdx_file import Sdx

VERSION = 3
UNIT_STEP = 256  # a K-quant super-block: the GPU's share of an FFN must end on one
PARTS = ("qkv", "ffn", "experts")
STATE_TOKENS = 128  # of every text, as sydrix_eval_probe --states writes them


@dataclass(frozen=True)
class Want:
    """One graph to build."""

    part: str
    layer: int
    units: int = 0  # ffn: the last ones
    experts: tuple[int, ...] = ()  # ascending
    bits: tuple[int, ...] = (8,)  # of the tables that add up to a matrix

    @property
    def name(self) -> str:
        size = f"-{self.units}" if self.units else "".join(f"-{e}" for e in self.experts)
        return f"{self.part}{self.layer}{size}-{'+'.join(map(str, self.bits))}bit"


@dataclass(frozen=True)
class Spec:
    """What all graphs of one artifact have in common."""

    tokens: int
    framework: str = "coreml"
    # Per part, how many tokens a pass needs for sharing to pay; the engine's default is `tokens`.
    min_tokens: dict[str, int] = field(default_factory=dict)
    min_tokens_asleep: int = 0
    # What the system locks while graphs are in use: so much for any, and per part so many times the
    # bytes of its weights.
    fixed_bytes: int = 0
    locked: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Framework:
    """What differs between the ways to reach the Neural Engine; the graphs compute the same."""

    suffix: str  # of a compiled graph
    weights: str  # the files in it that hold the weights
    parts: tuple[str, ...]
    write: Callable[..., None]  # (graph, bits, tokens, out)


FRAMEWORKS = {
    "coreml": Framework("mlmodelc", "weight.bin", PARTS, graphs.write_coreml),
    "coreai": Framework("aimodelc", "*.weights", ("ffn",), coreai_ffn.write),
}


def ffn_units(sdx: Sdx, layer: int = 0) -> int:
    """Intermediate units of a dense FFN, or of one expert."""
    ffn = sdx.layer(layer)["ffn"]
    return ffn["expert_intermediate"] if ffn["kind"] == "moe" else ffn["intermediate"]


def load_graph(sdx: Sdx, want: Want, max_experts: int, states: Path) -> tuple[object, list[dict]]:
    """The arithmetic of a graph, and the tensors it was made from. `states`: f32 [text][layer]
    [tokens][hidden], from `sydrix_eval_probe --states`."""
    prefix = f"layers.{want.layer}."
    if want.part == "qkv":
        norm = sdx.tensors[prefix + "attn_norm"]
        graph = graphs.Projection(sdx.matrix(prefix + "attn.qkv"), sdx.vector(norm["name"]))
        return graph, [*sdx.parts(prefix + "attn.qkv"), norm]
    norm, hidden = sdx.tensors[prefix + "ffn_norm"], sdx.arch["hidden"]
    seen = np.memmap(states, np.float32, "r").reshape(
        -1, sdx.arch["n_layers"], STATE_TOKENS, hidden
    )
    seen = seen[:, want.layer].reshape(-1, hidden)
    if want.part == "ffn":
        names = [prefix + "ffn.gate_up", prefix + "ffn.down"]
        gate_up, down = (sdx.matrix(n) for n in names)
        inter, units = down.shape[1], want.units
        graph = graphs.Swiglu(
            gate_up[inter - units : inter],
            gate_up[-units:],
            down[:, inter - units :],
            sdx.vector(norm["name"]),
            seen,
        )
        return graph, [*sdx.parts(names[0]), *sdx.parts(names[1]), norm]
    gate_up, down = (sdx.tensors[prefix + f"ffn.experts.{n}"] for n in ("gate_up", "down"))
    n = ffn_units(sdx, want.layer)
    pairs = [sdx.rows(gate_up, 2 * n * e, 2 * n * (e + 1)) for e in want.experts]
    graph = graphs.Swiglu(
        np.concatenate([p[:n] for p in pairs]),
        np.concatenate([p[n:] for p in pairs]),
        np.concatenate([sdx.rows(down, hidden * e, hidden * (e + 1)) for e in want.experts], 1),
        sdx.vector(norm["name"]),
        seen,
        experts=len(want.experts),
        max_experts=max_experts,
    )
    return graph, [gate_up, down, norm]


def build_graph(
    sdx_path: Path, states: Path, out: Path, want: Want, spec: Spec, max_experts: int
) -> dict:
    """Writes one graph into `out` and returns its manifest entry."""
    fw = FRAMEWORKS[spec.framework]
    graph, sources = load_graph(Sdx(sdx_path), want, max_experts, states)
    path = out / f"{want.name}.{fw.suffix}"
    fw.write(graph, want.bits, spec.tokens, path)
    entry = {
        "part": want.part,
        "layer": want.layer,
        "file": path.name,
        "tables": list(want.bits),
        "bytes": sum(f.stat().st_size for f in path.rglob(fw.weights)),
        "sources": {t["name"]: t["xxh64"] for t in sources},
    }
    return entry | ({"experts": list(want.experts)} if want.experts else {})


def split_units(wants: list[Want]) -> int:
    """The units per FFN, which are the same in every layer."""
    units = {w.units for w in wants if w.part == "ffn"}
    if len(units) > 1:
        raise SystemExit("every layer has to share as many units")
    return units.pop() if units else 0


def main_bits(wants: list[Want]) -> int:
    """The width of the first tables, by which users choose graphs."""
    (bits,) = {w.bits[0] for w in wants}
    return bits


def manifest(
    sdx: Sdx, spec: Spec, wants: list[Want], entries: list[dict], max_experts: int = 0
) -> dict:
    """docs/specs/ane-artifacts.md §2; `entries` in the order in which memory goes to them."""
    shares: dict[str, dict] = {}
    for part in PARTS:
        chosen = [w for w in wants if w.part == part]
        if not chosen:
            continue
        shares[part] = {"min_tokens": spec.min_tokens.get(part, spec.tokens)}
        if part == "qkv":
            qkv = sdx.parts(f"layers.{chosen[0].layer}.attn.qkv")
            shares[part]["outputs"] = sum(t["shape"][0] for t in qkv)
        elif part == "ffn":
            shares[part]["units"] = split_units(wants)
        else:
            shares[part] |= {"units": ffn_units(sdx), "max_experts": max_experts}
    doc = {
        "format": "sydrix-ane",
        "version": VERSION,
        "framework": spec.framework,
        "weight_bits": main_bits(wants),
        "hidden": sdx.arch["hidden"],
        "tokens": spec.tokens,
        "shares": shares,
        "graphs": entries,
    }
    known = {"min_tokens_asleep": spec.min_tokens_asleep, "fixed_bytes": spec.fixed_bytes}
    return doc | {k: v for k, v in known.items() if v}


def candidate_units(inter: int) -> list[int]:
    """Shares of an FFN that leave the GPU whole super-blocks, or nothing."""
    return list(range(inter % UNIT_STEP or UNIT_STEP, inter + 1, UNIT_STEP))


def artifact_dir(calib_dir: Path, sdx_path: Path, bits: int, framework: str = "coreml") -> Path:
    """Where the engine looks for the graphs."""
    return calib_dir / "ane" / sdx_path.stem / f"{framework}-{bits}bit"


class Workshop:
    """Builds every graph at most once, and puts artifacts together from them."""

    def __init__(
        self,
        sdx_path: Path,
        states: Path,
        folder: Path,
        spec: Spec,
        max_experts: int = 0,
        jobs: int = 4,
    ) -> None:
        self.sdx_path, self.states, self.folder, self.spec = sdx_path, states, folder, spec
        self.max_experts, self.jobs = max_experts, jobs
        self.sdx = Sdx(sdx_path)
        self.entries: dict[Want, dict] = {}
        self.store = folder / "graphs"
        self.store.mkdir(parents=True)

    def build(self, wants: Iterable[Want]) -> None:
        missing = [w for w in wants if w not in self.entries]
        unknown = {w.part for w in missing} - set(FRAMEWORKS[self.spec.framework].parts)
        if unknown:
            raise SystemExit(f"{self.spec.framework} has no graphs for {', '.join(unknown)}")
        with ProcessPoolExecutor(self.jobs, mp_context=get_context("spawn")) as pool:
            tasks = {
                w: pool.submit(
                    build_graph,
                    self.sdx_path,
                    self.states,
                    self.store,
                    w,
                    self.spec,
                    self.max_experts,
                )
                for w in missing
            }
            for w, task in tasks.items():
                self.entries[w] = task.result()

    def size(self, want: Want) -> int:
        """Bytes that the system locks for a graph, as far as `spec` knows."""
        return int(self.entries[want]["bytes"] * self.spec.locked.get(want.part, 1.0))

    def artifact(self, name: str, wants: list[Want], spec: Spec | None = None) -> Path:
        """A calibration directory whose graphs are links into the store. `wants`: the most
        valuable first, for that is the order in which memory goes to them."""
        spec = spec or self.spec
        self.build(wants)
        root = self.folder / name
        out = artifact_dir(root, self.sdx_path, main_bits(wants), spec.framework)
        shutil.rmtree(out, ignore_errors=True)  # links, from an earlier call with this name
        out.mkdir(parents=True)
        entries = [self.entries[w] | {"bytes": self.size(w)} for w in wants]
        for e in entries:
            (out / e["file"]).symlink_to(self.store / e["file"])
        doc = manifest(self.sdx, spec, wants, entries, self.max_experts)
        (out / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
        return root


def install(root: Path, sdx_path: Path, bits: int, framework: str, calib_dir: Path) -> Path:
    """Moves an artifact with its graphs to where the engine looks, instead of any other
    framework's."""
    source = artifact_dir(root, sdx_path, bits, framework)
    for name in FRAMEWORKS:
        shutil.rmtree(artifact_dir(calib_dir, sdx_path, bits, name), ignore_errors=True)
    out = artifact_dir(calib_dir, sdx_path, bits, framework)
    out.mkdir(parents=True)
    for path in source.iterdir():
        path.resolve().rename(out / path.name)
    return out
