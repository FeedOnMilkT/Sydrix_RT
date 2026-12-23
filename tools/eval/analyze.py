"""Turns the observations of sydrix_eval_probe and `sydrix bench` into metrics (ADR-011 ②, ③).

A metric is {"value", "samples", "unit", "better"}: `better` is "higher", "lower" or "info"
(reported, never judged). Idle time is attributed by cause; busy and idle of a unit cover the whole
pass.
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
# Idle causes are judged by their share of the pass: a cause of a few microseconds may well double.
IDLE_FLOOR = 0.01
# The wait for one graph, in milliseconds per pass: finds a single slow layer, which is lost in the
# share of the pass.
GRAPH_WAIT_FLOOR_MS = 0.3
# A share of time or of speed that is compared by its difference: its floor by the metric's name.
SHARE_FLOORS = {".idle.": IDLE_FLOOR, ".parallel.": IDLE_FLOOR, ".slowdown": NOISE_FLOOR}
# Encoders of one command buffer follow each other within this; more is a bubble.
ENCODER_GAP_US = 2.0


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


def attribute_prefill(trace: Json) -> Json:
    """Microseconds per unit and cause of one traced prefill."""
    wall, events = trace["wall_us"], trace["events"]
    ane = union(spans_of(events, "ane"))
    gpu = union(spans_of(events, "gpu"))
    starts = {e["start_us"]: e["name"] for e in events if e["unit"] == "gpu"}
    idle = dict.fromkeys(("wait_ane", "handover", "encoder", "cpu"), 0.0)
    for gap in gaps(gpu, wall):
        waiting = overlap(gap, ane)
        rest = gap[1] - gap[0] - waiting
        idle["wait_ane"] += waiting
        if starts.get(gap[1]) in ("add_channel_rows", "from_channel_rows"):
            idle["handover"] += rest
        elif gap[0] > 0.0 and gap[1] < wall and rest <= ENCODER_GAP_US:
            idle["encoder"] += rest
        else:
            idle["cpu"] += rest
    # Summed event by event, so overlapping or missing events show up in `covered`.
    out = {"gpu": {"busy": sum(e - s for s, e in spans_of(events, "gpu")), "idle": idle}}
    if ane:
        # The graphs run in the order in which their inputs were handed over.
        ready = sorted(e["end_us"] for e in events if e["name"] == "to_channel_rows")
        runs = sorted(e["start_us"] for e in events if e["unit"] == "ane")
        ready_of = dict(zip(runs, ready, strict=False))
        idle = dict.fromkeys(("no_work", "handover"), 0.0)
        for gap in gaps(ane, wall):
            late = max(0.0, gap[1] - max(gap[0], ready_of.get(gap[1], gap[1])))
            idle["handover"] += late
            idle["no_work"] += gap[1] - gap[0] - late
        out["ane"] = {"busy": sum(e - s for s, e in spans_of(events, "ane")), "idle": idle}
    for unit in out.values():
        unit["covered"] = (unit["busy"] + sum(unit["idle"].values())) / wall
    return out


def graph_waits(trace: Json) -> dict[str, float]:
    """Milliseconds the GPU stood still for each graph in one traced prefill."""
    free = gaps(union(spans_of(trace["events"], "gpu")), trace["wall_us"])
    out: dict[str, float] = {}
    for e in trace["events"]:
        if e["unit"] == "ane":
            waited = overlap((e["start_us"], e["end_us"]), free) / 1e3
            out[e["name"]] = out.get(e["name"], 0.0) + waited
    return out


def parallel_states(trace: Json) -> Json | None:
    """Microseconds of one traced prefill by which units computed; None without the ANE.

    The states cover the pass whatever the schedule: one chunk at a time or several side by side.
    """
    ane = union(spans_of(trace["events"], "ane"))
    if not ane:
        return None
    gpu = union(spans_of(trace["events"], "gpu"))
    both = sum(overlap(span, ane) for span in gpu)
    gpu_only = sum(e - s for s, e in gpu) - both
    ane_only = sum(e - s for s, e in ane) - both
    return {
        "both": both,
        "gpu_only": gpu_only,
        "ane_only": ane_only,
        "nothing": trace["wall_us"] - both - gpu_only - ane_only,
    }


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


def attribute_decode(trace: Json) -> Json:
    """The same for the pipeline of generate(): GPU only."""
    wall, events = trace["wall_us"], trace["events"]
    gpu = union(spans_of(events, "gpu"))
    encode = union([(e["start_us"], e["end_us"]) for e in events if e["name"] == "encode"])
    idle = dict.fromkeys(("start", "wait_encode", "between_steps", "finish"), 0.0)
    for gap in gaps(gpu, wall):
        if gap[0] == 0.0 or gap[1] == wall:
            idle["start" if gap[0] == 0.0 else "finish"] += gap[1] - gap[0]
            continue
        encoding = overlap(gap, encode)
        idle["wait_encode"] += encoding
        idle["between_steps"] += gap[1] - gap[0] - encoding
    busy = sum(e - s for s, e in spans_of(events, "gpu"))
    return {"gpu": {"busy": busy, "idle": idle, "covered": (busy + sum(idle.values())) / wall}}


def kernel_table(ops: list[Json], flops_peak: float, read_peak: float) -> list[Json]:
    """Per kernel: share of the time, FLOPS over the roofline and bytes/s over the bandwidth."""
    totals: dict[str, Json] = {}
    for op in ops:
        t = totals.setdefault(
            op["name"], {"name": op["name"], "seconds": 0.0, "bytes": 0, "flops": 0, "count": 0}
        )
        for key in ("seconds", "bytes", "flops", "count"):
            t[key] += op[key]
    total = sum(t["seconds"] for t in totals.values())
    for t in totals.values():
        t["share"] = t["seconds"] / total
        t["flops_fraction"] = t["flops"] / t["seconds"] / flops_peak
        t["bandwidth_fraction"] = t["bytes"] / t["seconds"] / read_peak
    return sorted(totals.values(), key=lambda t: -t["seconds"])


def trace_ops(trace: Json) -> list[Json]:
    return [
        {**e, "seconds": (e["end_us"] - e["start_us"]) * 1e-6, "count": 1}
        for e in trace["events"]
        if e["unit"] == "gpu"
    ]


def idle_metrics(prefix: str, passes: list[Json], walls: list[float]) -> dict[str, Json]:
    out: dict[str, Json] = {}
    for unit in passes[0]:
        out[f"{prefix}.{unit}.busy"] = metric(
            [p[unit]["busy"] / w for p, w in zip(passes, walls, strict=True)], "fraction", "info"
        )
        for cause in passes[0][unit]["idle"]:
            out[f"{prefix}.{unit}.idle.{cause}"] = metric(
                [p[unit]["idle"][cause] / w for p, w in zip(passes, walls, strict=True)],
                "fraction",
                # Work the planner gives to the GPU alone is a choice, not a fault.
                "info" if cause == "no_work" else "lower",
            )
    return out


def analyze(bench: Json, probe: Json, roofline: Json) -> Json:
    """Everything the record keeps about speed, use of the hardware and bubbles of one model."""
    gpu = roofline["units"]["gpu"]
    flops_peak = max(gpu["peak_flops"]["f16_matrix"], gpu["peak_flops"]["f32_matrix"])
    read_peak = gpu["bandwidth"]["read"]
    metrics: dict[str, Json] = {}
    for test in bench["tests"]:
        samples = test["tokens_per_second"]["samples"]
        metrics[f"speed.{test['name']}"] = metric(samples, "tok/s", "higher")
        if test["n_gen"] == 0:
            ttft = [test["n_prompt"] / s * 1e3 for s in samples]
            metrics[f"ttft.{test['name']}"] = metric(ttft, "ms", "lower")
        elif test["bandwidth_gb_s"]:
            used = [s * 1e9 / read_peak for s in test["bandwidth_gb_s"]["samples"]]
            metrics[f"bandwidth.{test['name']}"] = metric(used, "fraction", "higher")

    prefill = probe["prefill"]
    traced = prefill["traced"]
    walls = [t["wall_us"] for t in traced]
    passes = [attribute_prefill(t) for t in traced]
    name = f"pp{prefill['tokens']}"
    metrics |= idle_metrics(name, passes, walls)
    states = [s for t in traced if (s := parallel_states(t)) is not None]
    for state in states[0] if states else ():
        metrics[f"{name}.parallel.{state}"] = metric(
            [s[state] / w for s, w in zip(states, walls, strict=True)],
            "fraction",
            "lower" if state in ("ane_only", "nothing") else "info",
        )
    waits = [graph_waits(t) for t in traced]
    for graph in waits[0]:
        metrics[f"{name}.wait.{graph}"] = metric([w[graph] for w in waits], "ms", "lower")
    kernels = {name: kernel_table([o for t in traced for o in trace_ops(t)], flops_peak, read_peak)}
    matmul = [
        sum(o["flops"] for o in ops) / sum(o["seconds"] for o in ops) / flops_peak
        for ops in ([o for o in trace_ops(t) if o["flops"]] for t in traced)
    ]
    metrics[f"{name}.gpu.matmul_flops"] = metric(matmul, "fraction", "higher")

    covered = {f"{name}.{u}": [p[u]["covered"] for p in passes] for u in passes[0]}
    for d in probe["decode"]:
        name = f"tg{d['tokens']}@d{d['depth']}"
        pipeline = d["pipeline"]
        attributed = attribute_decode(pipeline)
        metrics |= idle_metrics(name, [attributed], [pipeline["wall_us"]])
        covered[f"{name}.gpu"] = [attributed["gpu"]["covered"]]
        ends = [e["end_us"] for e in pipeline["events"] if e["name"] == "callback"]
        steps = sorted((b - a) / 1e3 for a, b in zip(ends, ends[1:], strict=False))
        if steps:
            metrics[f"{name}.token_ms.p50"] = metric([statistics.median(steps)], "ms", "info")
            p95 = steps[min(len(steps) - 1, int(0.95 * len(steps)))]
            metrics[f"{name}.token_ms.p95"] = metric([p95], "ms", "info")
        kernels[name] = kernel_table(d["ops"], flops_peak, read_peak)
    for scenario, rounds in probe.get("scenarios", {}).items():
        metrics |= scenario_metrics(scenario, rounds)
    dropped = sum(t["dropped"] for t in [*traced, *(d["pipeline"] for d in probe["decode"])])
    return {"metrics": metrics, "kernels": kernels, "covered": covered, "dropped_events": dropped}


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
        if ".wait." in name:
            change = b["value"] - a["value"]
            noise = max(GRAPH_WAIT_FLOOR_MS, 2 * (spread(a) * a["value"] + spread(b) * b["value"]))
        elif floors := [f for part, f in SHARE_FLOORS.items() if part in name]:
            change = b["value"] - a["value"]
            noise = max(floors[0], 2 * (spread(a) * a["value"] + spread(b) * b["value"]))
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
                    "unit": "ms" if ".wait." in name else "fraction",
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
        args = {k: e[k] for k in ("bytes", "flops") if e[k]}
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
