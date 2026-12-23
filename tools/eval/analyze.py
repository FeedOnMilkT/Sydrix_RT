"""Turns the observations of sydrix_eval_probe and `sydrix bench` into metrics (ADR-011, ADR-013).

A metric is {"value", "samples", "unit", "better"}: `better` is "higher", "lower" or "info"
(reported, never judged). Per conversation there are three answers:
  - seconds and how the time of the turns went (`scenario_metrics`),
  - utilisation: a few numbers with one definition each (`utilisation`),
  - the ranking of losses: the wall time as the roofline allows it plus the seconds that every
    cause takes on top, adding up to the wall time (`loss_ranking`).
"""

from __future__ import annotations

import statistics
from typing import Any

Json = dict[str, Any]
Span = tuple[float, float]

# Two records differ in a metric when the change exceeds both this and twice the run-to-run spread.
NOISE_FLOOR = 0.02
# The time of a whole conversation decides whether the engine got slower, and nothing else does
# (ADR-011 ⑥). It is also the steadiest metric: runs of one version differ by 0.3% (one sigma).
CONVERSATION_FLOOR = 0.015
# Shares of the time of a conversation are compared by their difference, in fractions of it.
SHARE_FLOOR = 0.01
SHARE_PARTS = (".idle.", ".busy.", ".loss.", ".slowdown")
# Encoders and graphs of one pass: a gap between GPU events is a hand-over when the next event is
# one of these.
HANDOVER = ("add_channel_rows", "from_channel_rows")
# Ops that only bring weights and activations to the Neural Engine and its results back.
FOR_THE_NEURAL_ENGINE = ("unpack", "to_channel_rows", "from_channel_rows", "add_channel_rows",
                         "moe_gather", "moe_add_picked", "zero_channels")  # fmt: skip
# How much of the unexplained time may stay before the ranking is called untrustworthy.
UNEXPLAINED_LIMIT = 0.05


def metric(samples: list[float], unit: str, better: str) -> Json:
    return {
        "value": statistics.median(samples),
        "samples": samples,
        "unit": unit,
        "better": better,
    }


def union(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def overlap(span: Span, spans: list[Span]) -> float:
    return sum(max(0.0, min(span[1], e) - max(span[0], s)) for s, e in spans)


def gaps(spans: list[Span], wall: float) -> list[Span]:
    """What `spans` (disjoint, sorted) leave of [0, wall]."""
    edges = [0.0, *(t for span in spans for t in span), wall]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b > a]


def spans_of(events: list[Json], unit: str) -> list[Span]:
    return [(e["start_us"], e["end_us"]) for e in events if e["unit"] == unit]


def busy_by_op(events: list[Json]) -> dict[str, Json]:
    """Per kernel of a trace: seconds, bytes, flops and count. Ops of two chunks run at the same
    time; while n of them do, each gets 1/n of the time, so that the seconds add up to the time in
    which the GPU ran anything."""
    gpu = [e for e in events if e["unit"] == "gpu"]
    out: dict[str, Json] = {}
    for e in gpu:
        t = out.setdefault(e["name"], dict.fromkeys(("seconds", "bytes", "flops", "count"), 0))
        t["bytes"] += e["bytes"]
        t["flops"] += e["flops"]
        t["count"] += 1
    edges = sorted(
        [(e["start_us"], 1, i) for i, e in enumerate(gpu)]
        + [(e["end_us"], 0, i) for i, e in enumerate(gpu)]
    )
    running: set[int] = set()
    before = 0.0
    for at, starts, i in edges:
        for j in running:
            out[gpu[j]["name"]]["seconds"] += (at - before) * 1e-6 / len(running)
        before = at
        if starts:
            running.add(i)
        else:
            running.discard(i)
    return out


def prefill_gaps(trace: Json) -> Json:
    """Seconds in which the GPU runs nothing in one traced prefill, by cause, and the seconds of
    the Neural Engine's first graph that the GPU waited for (the wake-up of a sleeping engine)."""
    wall, events = trace["wall_us"], trace["events"]
    ane = union(spans_of(events, "ane"))
    free = gaps(union(spans_of(events, "gpu")), wall)
    starts = {e["start_us"]: e["name"] for e in events if e["unit"] == "gpu"}
    out = dict.fromkeys(("wait_ane", "handover", "start", "finish", "between"), 0.0)
    for gap in free:
        waiting = overlap(gap, ane)
        rest = gap[1] - gap[0] - waiting
        out["wait_ane"] += waiting
        if gap[0] <= 0.0:
            out["start"] += rest
        elif gap[1] >= wall:
            out["finish"] += rest
        elif starts.get(gap[1]) in HANDOVER:
            out["handover"] += rest
        else:
            out["between"] += rest
    first = min(
        (e for e in events if e["unit"] == "ane"), key=lambda e: e["start_us"], default=None
    )
    out["first_graph_wait"] = (
        overlap((first["start_us"], first["end_us"]), free) if first is not None else 0.0
    )
    return {k: v * 1e-6 for k, v in out.items()}


def decode_gaps(trace: Json) -> Json:
    """The same for the pipeline of generate(): seconds the GPU runs nothing, by cause."""
    wall, events = trace["wall_us"], trace["events"]
    encode = union([(e["start_us"], e["end_us"]) for e in events if e["name"] == "encode"])
    out = dict.fromkeys(("start", "wait_encode", "between_steps", "finish"), 0.0)
    for gap in gaps(union(spans_of(events, "gpu")), wall):
        if gap[0] <= 0.0 or gap[1] >= wall:
            out["start" if gap[0] <= 0.0 else "finish"] += gap[1] - gap[0]
            continue
        encoding = overlap(gap, encode)
        out["wait_encode"] += encoding
        out["between_steps"] += gap[1] - gap[0] - encoding
    return {k: v * 1e-6 for k, v in out.items()}


def scenario_metrics(name: str, rounds: list[list[Json]]) -> dict[str, Json]:
    """A conversation as its user sees it, and what the units did during all of it."""
    walls = [sum(t["wall_s"] for t in r) for r in rounds]
    prefix = f"session.{name}"
    tokens = [sorted(ms for t in r for ms in t["token_ms"]) for r in rounds]
    out = {
        f"{prefix}.seconds": metric(walls, "s", "lower"),
        f"{prefix}.ttft_ms.median": metric(
            [statistics.median(t["ttft_s"] * 1e3 for t in r) for r in rounds], "ms", "lower"
        ),
        f"{prefix}.ttft_ms.worst": metric(
            [max(t["ttft_s"] * 1e3 for t in r) for r in rounds], "ms", "lower"
        ),
        f"{prefix}.token_ms.median": metric([statistics.median(t) for t in tokens], "ms", "lower"),
        # Hiccups of the system land here, so it informs only.
        f"{prefix}.token_ms.p99": metric([t[int(0.99 * (len(t) - 1))] for t in tokens], "ms",
                                         "info"),
    }  # fmt: skip
    shares: dict[str, list[float]] = {"both": [], "gpu_only": [], "wait_ane": [], "nothing": []}
    for r, wall in zip(rounds, walls, strict=True):
        gpu, wait, ane = (sum(t[k] for t in r) for k in ("gpu_s", "gpu_wait_s", "ane_s"))
        both = max(0.0, ane - wait)
        shares["both"].append(both / wall)
        shares["gpu_only"].append((gpu - both) / wall)
        shares["wait_ane"].append(wait / wall)
        shares["nothing"].append(1 - (gpu + wait) / wall)
    for state in ("both", "gpu_only"):
        out[f"{prefix}.busy.{state}"] = metric(shares[state], "fraction", "info")
    for state in ("wait_ane", "nothing"):
        out[f"{prefix}.idle.{state}"] = metric(shares[state], "fraction", "lower")
    third = len(walls) // 3
    if third:
        slowdown = statistics.median(walls[-third:]) / statistics.median(walls[:third]) - 1
        out[f"{prefix}.slowdown"] = metric([slowdown], "fraction", "lower")
    return out


def medians(rounds: list[list[Json]]) -> Json:
    """Totals of a round, as the median over the rounds; prefill and decode apart."""

    def total(r: list[Json], key: str, phase: str = "all") -> float:
        if phase == "decode":
            return sum(t[key] - t[f"prefill_{key}"] for t in r)
        return sum(t[f"prefill_{key}" if phase == "prefill" else key] for t in r)

    def med(f: Any) -> float:
        return statistics.median(f(r) for r in rounds)

    return {
        "wall": med(lambda r: total(r, "wall_s")),
        "wall_prefill": med(lambda r: total(r, "s", "prefill")),
        "gpu_prefill": med(lambda r: total(r, "gpu_s", "prefill")),
        "gpu_decode": med(lambda r: total(r, "gpu_s", "decode")),
        "wait": med(lambda r: total(r, "gpu_wait_s")),
        "ane": med(lambda r: total(r, "ane_s")),
        "cb_gap_prefill": med(lambda r: total(r, "cb_gap_s", "prefill")),
        "cb_gap_decode": med(lambda r: total(r, "cb_gap_s", "decode")),
        "prompt": sum(t["prompt"] for t in rounds[0]),
        "generated": sum(t["generated"] for t in rounds[0]),
    }


def phase_ops(turns: list[Json], key: str) -> dict[str, Json]:
    """Per kernel: seconds, bytes, flops and count over the turns of one phase."""
    out: dict[str, Json] = {}
    for turn in turns:
        ops = {op["name"]: op for op in turn.get(key, [])}
        trace = turn.get(f"trace_{key.removeprefix('ops_')}")
        if trace is not None and len(spans_of(trace["events"], "gpu")) == sum(
            op["count"] for op in ops.values()
        ):
            ops = busy_by_op(trace["events"])
        for name, op in ops.items():
            t = out.setdefault(name, dict.fromkeys(("seconds", "bytes", "flops", "count"), 0))
            for k in t:
                t[k] += op[k]
    return out


def graphs_used(scenarios: Json) -> bool:
    """Whether the installed graphs were in use to the end, and took part in some conversation. Not
    in every one: the engine leaves short prompts to the GPU, because it is faster."""
    convs = list(scenarios.values())
    turns = (t for c in convs for r in c["rounds"] for t in r["turns"])
    return all(c["ane"]["route"] != "none" for c in convs) and any(t["ane_s"] > 0 for t in turns)


def neural_engine(conv: Json, roofline: Json) -> Json:
    """What the Neural Engine did in the prefills of a conversation; empty if nothing.

    fill         flops for tokens over the flops of the graphs, whose shapes are fixed
    padding_s    seconds that it spent on nothing: (1 - fill) of its time
    of_peak      flops for tokens over its busy time, over its peak
    work_share   its share of the flops of all matrix products of the prefills
    for_it       GPU seconds of the ops that exist only because it takes part, by kernel
    """
    m = medians([r["turns"] for r in conv["rounds"]])
    profile = conv["deep"].get("profile", [])
    events = [e for t in profile for e in t["trace_prefill"]["events"] if e["unit"] == "ane"]
    if not m["ane"] or not events:
        return {}
    ops = phase_ops(profile, "ops_prefill")
    graphs: dict[str, Json] = {}
    for e in events:
        g = graphs.setdefault(e["name"], {"seconds": 0.0, "flops": 0, "padded": 0, "count": 0})
        g["seconds"] += (e["end_us"] - e["start_us"]) * 1e-6
        g["flops"] += e["flops"]
        g["padded"] += e.get("padded_flops", e["flops"])
        g["count"] += 1
    used, padded = (sum(g[k] for g in graphs.values()) for k in ("flops", "padded"))
    by_gpu = sum(o["flops"] for o in ops.values())
    return {
        "seconds": m["ane"],
        "gpu_waits_s": m["wait"],
        "fill": used / padded,
        "padding_s": m["ane"] * (1 - used / padded),
        "of_peak": used / m["ane"] / roofline["units"]["ane"]["peak_flops"]["f16"],
        "work_share": used / (used + by_gpu),
        "for_it": {n: o["seconds"] for n, o in ops.items() if n.startswith(FOR_THE_NEURAL_ENGINE)},
        "graphs": graphs,
    }


def kernel_losses(
    ops: dict[str, Json], real_gpu: float, bandwidth: float, flops: float
) -> list[Json]:
    """The GPU busy time of a phase, as the profile splits it, against what each kernel's own
    bytes and flops allow at the roofline. The profile times every op in an encoder of its own and
    so runs longer than the real thing, by a few microseconds per op: that is taken off every op,
    and what is left is made to add up to the real busy time."""
    profiled = sum(o["seconds"] for o in ops.values())
    count = sum(o["count"] for o in ops.values())
    per_op = max(0.0, (profiled - real_gpu) / count) if count else 0.0
    shown = {n: max(0.0, o["seconds"] - per_op * o["count"]) for n, o in ops.items()}
    scale = real_gpu / sum(shown.values()) if sum(shown.values()) else 0.0
    out = []
    for name, o in ops.items():
        real = shown[name] * scale
        wanted = max(o["bytes"] / bandwidth, o["flops"] / flops)
        allowed = min(real, wanted)
        out.append(
            {
                "kernel": name,
                "real": real,
                "allowed": allowed,
                "loss": real - allowed,
                # More bytes or flops than the time could carry: the account of the kernel is
                # too generous, and its loss reads as zero.
                "above_roofline": wanted > real * 1.02,
                # Norms, adds and the like: no byte or flop account, so all of the time is loss.
                "unaccounted": o["bytes"] == 0 and o["flops"] == 0,
                "count": o["count"],
                "bytes": o["bytes"],
                "flops": o["flops"],
                "flops_fraction": o["flops"] / real / flops if real else 0.0,
                "bandwidth_fraction": o["bytes"] / real / bandwidth if real else 0.0,
                "profile_overhead_us": per_op * 1e6,
            }
        )
    return sorted(out, key=lambda k: -k["loss"])


def after_pauses(rounds: list[Json], gaps_p: list[Json]) -> float:
    """Seconds that prompts wait for the GPU to begin when nothing ran for a while before them,
    as the median over the rounds. The system no longer keeps the weights locked in memory then,
    and locks them again before the first kernel runs."""
    usual = [0.0] * len(rounds[0]["turns"])
    for i, g in enumerate(gaps_p):  # what the same prompt spends without the GPU at other places
        usual[i] = g["handover"] + g["finish"]
    return statistics.median(
        sum(
            max(0.0, t["prefill_s"] - t["prefill_gpu_s"] - t["gpu_wait_s"]
                - t["prefill_cb_gap_s"] - usual[i])
            for i, t in enumerate(r["turns"]) if t.get("pause_s")
        )
        for r in rounds
    )  # fmt: skip


def loss_ranking(conv: Json, roofline: Json) -> Json:
    """Where the wall time of a conversation goes, as the median over its rounds.

    wall = roofline time of the GPU work + sum of the losses + unexplained, in seconds.
    The GPU runs the kernels and, in split layers, waits for the Neural Engine; every other second
    it runs nothing. Real seconds come from the engine's counters of the timed rounds; the profile
    round only says how the GPU busy time divides over kernels and which gaps the GPU had.
    """
    gpu = roofline["units"]["gpu"]
    bandwidth = gpu["bandwidth"]["read"]
    flops = max(gpu["peak_flops"]["f16_matrix"], gpu["peak_flops"]["f32_matrix"])
    m = medians([r["turns"] for r in conv["rounds"]])
    profile = conv["deep"].get("profile", [])
    counters = conv["deep"].get("counters", [])
    losses: list[Json] = []
    roofline_s = 0.0
    kernels: dict[str, list[Json]] = {}
    for phase in ("prefill", "decode"):
        table = kernel_losses(
            phase_ops(profile, f"ops_{phase}"), m[f"gpu_{phase}"], bandwidth, flops
        )
        kernels[phase] = table
        roofline_s += sum(k["allowed"] for k in table)
        for k in table:
            note = ", no bytes or flops accounted" if k["unaccounted"] else ""
            losses.append(
                {"cause": f"kernel {k['kernel']} ({phase}{note})", "kind": "kernel",
                 "seconds": k["loss"], "phase": phase, "detail": k}
            )  # fmt: skip
    if not profile:  # no profile: the GPU busy time is one block
        roofline_s = 0.0
        losses.append({"cause": "GPU busy (no profile)", "kind": "kernel",
                       "seconds": m["gpu_prefill"] + m["gpu_decode"], "phase": "all"})  # fmt: skip

    gaps_p = [prefill_gaps(t["trace_prefill"]) for t in profile]
    first_wait = sum(g["first_graph_wait"] for g in gaps_p)
    losses.append({"cause": "GPU waits for the Neural Engine", "kind": "wait_ane",
                   "seconds": m["wait"], "phase": "prefill",
                   "detail": {"first_graph_of_turn_profiled": first_wait}})  # fmt: skip
    paused = [bool(t.get("pause_s")) for t in profile]
    idle = {
        "pause": ("after a pause: GPU starts late", after_pauses(conv["rounds"], gaps_p)),
        "cb_gap": ("GPU idle between command buffers", m["cb_gap_prefill"] + m["cb_gap_decode"]),
        "start": ("start of a prompt: CPU before the first GPU work",
                  sum(g["start"] for g, p in zip(gaps_p, paused, strict=True) if not p)),
        "handover": ("hand-over between GPU and Neural Engine", sum(g["handover"] for g in gaps_p)),
        "finish": ("end of a prompt: logits and sampling", sum(g["finish"] for g in gaps_p)),
    }  # fmt: skip
    steps = [decode_gaps(t["pipeline"]) for t in counters if "pipeline" in t]
    if steps:
        idle["decode_encode"] = (
            "decode: GPU waits for encoding",
            sum(g["wait_encode"] for g in steps),
        )
        idle["decode_between"] = (
            "decode: between steps (CPU, sampling)",
            sum(g["between_steps"] + g["start"] + g["finish"] for g in steps),
        )
    for key, (text, seconds) in idle.items():
        losses.append({"cause": text, "kind": key, "seconds": seconds, "phase": "idle"})
    explained = roofline_s + sum(item["seconds"] for item in losses)
    losses.append({"cause": "not attributed", "kind": "unexplained",
                   "seconds": m["wall"] - explained, "phase": "all"})  # fmt: skip
    ranked = sorted(losses, key=lambda item: -item["seconds"])
    for item in ranked:
        item["share"] = item["seconds"] / m["wall"]
        item["without"] = m["wall"] - item["seconds"]
    # Capacity, not a loss on the wall: the Neural Engine idles while the GPU works in split layers.
    both = max(0.0, m["ane"] - m["wait"])
    return {
        "wall": m["wall"],
        "roofline": roofline_s,
        "ranking": ranked,
        "kernels": kernels,
        "ane_idle_while_gpu_works": max(0.0, m["gpu_prefill"] - both) if m["ane"] else 0.0,
        "unexplained_share": (m["wall"] - explained) / m["wall"],
    }


def dram(values: Json, unit: str) -> float:
    return values.get(f"dram_read_bytes.{unit}", 0.0) + values.get(f"dram_write_bytes.{unit}", 0.0)


def utilisation(conv: Json, roofline: Json, ranking: Json) -> Json:
    """The numbers of the use of the hardware; each is one fraction or one rate, defined here.

    bandwidth_use    DRAM bytes of the GPU and the Neural Engine, read and written, over the wall
                     time, over the measured read bandwidth of the GPU.
    compute_use      flops of all kernels and graphs over the wall time, over the peak of the GPU's
                     matrix units plus the Neural Engine's.
    prefill_compute_use  the same for the prefills alone: decode is a matter of bandwidth.
    both_busy        share of the wall time in which the Neural Engine computed while the GPU ran.
    gpu_idle         share in which the GPU ran nothing (waiting for the Neural Engine, or idle).
    amplification    DRAM bytes the GPU read over the bytes its kernels account for (weights and
                     KV): above 1 is waste or cache misses, below 1 are hits in caches.
    gpu_*_per_*      GPU energy over tokens: the energy of the GPU alone, the counter of the rest
                     does not move without root.
    """
    gpu = roofline["units"]["gpu"]
    ceiling = gpu["bandwidth"]["read"]
    peak = max(gpu["peak_flops"]["f16_matrix"], gpu["peak_flops"]["f32_matrix"])
    peak += roofline["units"]["ane"]["peak_flops"]["f16"]
    rounds = conv["rounds"]
    m = medians([r["turns"] for r in rounds])
    wall = m["wall"]
    out: Json = {}
    hw = [r["hw"] for r in rounds if "hw" in r]
    if hw and "dram_read_bytes.gpu" in hw[0]:
        med = {k: statistics.median(h.get(k, 0.0) for h in hw) for k in hw[0]}
        bytes_ = dram(med, "gpu") + dram(med, "ane")
        out["bandwidth_use"] = bytes_ / wall / ceiling
        out["dram_gb_s"] = {u: dram(med, u) / wall / 1e9 for u in ("gpu", "ane", "cpu", "other")}
        out["dram_gb"] = {u: dram(med, u) / 1e9 for u in ("gpu", "ane", "cpu", "other")}
        if "gpu_mean_mhz" in med:
            out["gpu_mean_mhz"] = med["gpu_mean_mhz"]
            out["gpu_top_state"] = med["gpu_top_state"]
        if "ane_powered" in med:
            out["ane_powered"] = med["ane_powered"]
        if "gpu_energy_j" in med:
            out["gpu_watts"] = med["gpu_energy_j"] / med["seconds"]
    profile = conv["deep"].get("profile", [])
    flops = sum(o["flops"] for t in profile for k in ("ops_prefill", "ops_decode") for o in t[k])
    ane_flops = sum(e["flops"] for t in profile for e in t["trace_prefill"]["events"]
                    if e["unit"] == "ane")  # fmt: skip
    if profile:
        out["compute_use"] = (flops + ane_flops) / wall / peak
        out["flops_gpu"], out["flops_ane"] = flops, ane_flops
        in_prefill = sum(o["flops"] for t in profile for o in t["ops_prefill"]) + ane_flops
        out["prefill_compute_use"] = in_prefill / m["wall_prefill"] / peak
    both = max(0.0, m["ane"] - m["wait"])
    out["both_busy"] = both / wall
    out["gpu_idle"] = (wall - m["gpu_prefill"] - m["gpu_decode"]) / wall
    counters = conv["deep"].get("counters", [])
    if (
        counters
        and "hw_prefill" in counters[0]
        and "dram_read_bytes.gpu" in counters[0]["hw_prefill"]
    ):
        for phase in ("prefill", "decode"):
            read = sum(t[f"hw_{phase}"]["dram_read_bytes.gpu"] for t in counters)
            accounted = sum(o["bytes"] for t in profile for o in t[f"ops_{phase}"])
            if accounted:
                out[f"amplification_{phase}"] = read / accounted
        energy = {p: sum(t[f"hw_{p}"].get("gpu_energy_j", 0.0) for t in counters)
                  for p in ("prefill", "decode")}  # fmt: skip
        if all(energy.values()):
            out["gpu_joules_per_prompt_token"] = energy["prefill"] / m["prompt"]
            out["gpu_joules_per_generated_token"] = energy["decode"] / m["generated"]
    out["roofline_share"] = ranking["roofline"] / wall
    return out


def conversation_metrics(name: str, conv: Json, roofline: Json) -> tuple[dict[str, Json], Json]:
    """All metrics of one conversation and its report (utilisation, losses)."""
    metrics = scenario_metrics(name, [r["turns"] for r in conv["rounds"]])
    prefix = f"session.{name}"
    report: Json = {}
    if conv["deep"].get("profile"):
        ranking = loss_ranking(conv, roofline)
        report = {"losses": ranking, "utilisation": utilisation(conv, roofline, ranking),
                  "neural_engine": neural_engine(conv, roofline)}  # fmt: skip
        for key, label in (("bandwidth_use", "higher"), ("compute_use", "higher"),
                           ("prefill_compute_use", "higher"),
                           ("gpu_joules_per_generated_token", "lower")):  # fmt: skip
            if key in report["utilisation"]:
                v = report["utilisation"][key]
                metrics[f"{prefix}.{key}"] = metric([v], "fraction" if "use" in key else "J", label)
        for item in ranking["ranking"]:
            if item["kind"] in (
                "wait_ane",
                "pause",
                "cb_gap",
                "handover",
                "start",
                "finish",
                "unexplained",
            ):
                metrics[f"{prefix}.loss.{item['kind']}"] = metric(
                    [item["share"]], "fraction", "lower"
                )
        kernels = sum(i["seconds"] for i in ranking["ranking"] if i["kind"] == "kernel")
        metrics[f"{prefix}.loss.kernels"] = metric([kernels / ranking["wall"]], "fraction", "lower")
    return metrics, report


def analyze(bench: Json | None, probe: Json, roofline: Json) -> Json:
    """Everything the record keeps about speed, use of the hardware and bubbles of one model.
    `bench`: isolated prefills and decodes, a diagnostic that not every run measures."""
    read_peak = roofline["units"]["gpu"]["bandwidth"]["read"]
    metrics: dict[str, Json] = {}
    for test in bench["tests"] if bench else []:
        samples = test["tokens_per_second"]["samples"]
        metrics[f"speed.{test['name']}"] = metric(samples, "tok/s", "higher")
        if test["n_gen"] == 0:
            ttft = [test["n_prompt"] / s * 1e3 for s in samples]
            metrics[f"ttft.{test['name']}"] = metric(ttft, "ms", "lower")
        elif test["bandwidth_gb_s"]:
            used = [s * 1e9 / read_peak for s in test["bandwidth_gb_s"]["samples"]]
            metrics[f"bandwidth.{test['name']}"] = metric(used, "fraction", "higher")
    conversations: Json = {}
    dropped = 0
    for name, conv in probe["scenarios"].items():
        found, report = conversation_metrics(name, conv, roofline)
        metrics |= found
        conversations[name] = report
        dropped += sum(t.get("dropped_ops", 0) for t in conv["deep"].get("profile", []))
    return {"metrics": metrics, "conversations": conversations, "dropped_ops": dropped,
            "counters": probe["counters"]}  # fmt: skip


def spread(m: Json) -> float:
    """Standard error of the samples, relative to the value."""
    s = m["samples"]
    if len(s) < 2 or m["value"] == 0:
        return 0.0
    return statistics.stdev(s) / len(s) ** 0.5 / abs(m["value"])


def decides(name: str) -> bool:
    return name.startswith("session.") and name.endswith(".seconds")


def compare(old: dict[str, Json], new: dict[str, Json]) -> list[Json]:
    """Metrics that got better or worse by more than the noise: those that decide first, then
    those that explain; the worst of each first. With this many metrics, some of the latter
    always move by chance."""
    out = []
    for name in old.keys() & new.keys():
        a, b = old[name], new[name]
        if a["better"] == "info":
            continue
        if any(part in name for part in SHARE_PARTS):
            change = b["value"] - a["value"]
            noise = max(SHARE_FLOOR, 2 * (spread(a) * a["value"] + spread(b) * b["value"]))
        else:
            change = b["value"] / a["value"] - 1
            floor = CONVERSATION_FLOOR if decides(name) else NOISE_FLOOR
            noise = max(floor, 2 * (spread(a) ** 2 + spread(b) ** 2) ** 0.5)
        if abs(change) > noise:
            worse = (change < 0) == (a["better"] == "higher")
            out.append(
                {
                    "name": name,
                    "old": a["value"],
                    "new": b["value"],
                    "change": change,
                    "noise": noise,
                    "worse": worse,
                    "decides": decides(name),
                }
            )
    return sorted(out, key=lambda c: (not c["decides"], not c["worse"], -abs(c["change"])))


def perfetto(trace: Json, title: str) -> Json:
    """Chrome trace event format, which ui.perfetto.dev and chrome://tracing open."""
    threads = {"cpu": 1, "gpu": 2, "ane": 3}
    events: list[Json] = [
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": tid, "args": {"name": unit.upper()}}
        for unit, tid in threads.items()
    ]
    events.append({"ph": "M", "name": "process_name", "pid": 1, "args": {"name": title}})
    for e in trace["events"]:
        args = {k: e[k] for k in ("bytes", "flops", "padded_flops") if e.get(k)}
        events.append(
            {
                "ph": "X",
                "name": e["name"],
                "pid": 1,
                "tid": threads[e["unit"]],
                "ts": e["start_us"],
                "dur": e["end_us"] - e["start_us"],
                "args": args,
            }
        )
    return {"traceEvents": events}
