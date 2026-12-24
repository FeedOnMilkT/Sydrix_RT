"""Evaluates the engine on real models: whole conversations as calibrated, use of the hardware,
losses, answers (ADR-011, ADR-013).

Per model, one process at a time:
  1. sydrix_eval_probe   whole conversations (scenarios.json) over some time, with the hardware
                         counters, one play with counters per phase, one with every kernel timed
  2. sydrix_eval_probe   predictions next to the GPU alone: for information
  3. `sydrix serve`      load time and the task set (tasks.json), as calibrated and by the GPU
                         alone; <model>-answers.md has the answers side by side, for reading
  4. `sydrix bench`      with --isolated only: tok/s on their own say nothing about the whole
What decides is the time of whole conversations on a calibrated engine, and what the answers say.
The report names whatever makes a run unfit for that: no or an old calibration, no memory for all
graphs.

Outputs in .scratch/eval/<YYYYMMDD-HHMMSS>[-<topic>]/: eval.json (schema sydrix.eval/3), summary.md,
answers, traces for https://ui.perfetto.dev, and the raw output and logs of every tool.

Usage: scripts/dev eval [--models mellum2.1-12b-instruct/q4_k_m] [--quick] [--topic NAME]
                        [--against last|<eval.json>] [--ane-bits 8|4|0] [--framework NAME]
                        [--isolated] [--skip-build] [--probe-args "--inject-delay-ms 1"] [--record]
       scripts/dev eval --history [MODEL]
       scripts/dev eval --ab <git-ref | probe:"ARGS"> [--models MODEL] [--ab-pairs 6]
Exit code 1 when sharing the prefill costs answers, or when --against finds a conversation that
takes longer or lost tasks. Everything else that moved is listed as an explanation only. --ab exits
1 when the candidate is slower.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

for tools in ("bench", "ane"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / tools))

import ab  # noqa: E402
import history  # noqa: E402
import quality  # noqa: E402
import texts  # noqa: E402
from analyze import UNEXPLAINED_LIMIT, analyze, compare, graphs_used, perfetto  # noqa: E402
from common import (  # noqa: E402
    REPO_ROOT,
    SYDRIX_BIN,
    build_sydrix,
    git_revision,
    gpu_lock,
    headroom_option,
    sydrix_home,
)
from pass_plan import at  # noqa: E402
from tasks import lost_and_won, run_tasks, side_by_side  # noqa: E402

Json = dict[str, Any]

SCHEMA = "sydrix.eval/3"
OUT_DIR = REPO_ROOT / ".scratch" / "eval"
SCENARIOS, PROBE = ab.SCENARIOS, ab.PROBE
# Tasks a record may lose against an older one before that counts as worse.
TASKS_LOST = 1
FULL = {"bench": ["-p", "64,512,2048", "-n", "128", "-d", "0,1024,4096", "-r", "5"],
        "probe": ["--seconds", "30", "--deep"]}  # fmt: skip
QUICK = {"bench": ["-p", "512", "-n", "64", "-d", "0,1024", "-r", "3"],
         "probe": ["--seconds", "5", "--deep"]}  # fmt: skip
# The prefills of a conversation take as long as when it was calibrated, give or take this much.
CALIBRATION_DRIFT = 0.05
# With fewer prefills on the Neural Engine, as good answers say little about it.
SHARED_REQUESTS = 8
ENVIRONMENT = ("chip", "macos", "xcode", "power")


def output_of(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()


def environment() -> Json:
    commit, dirty = git_revision()
    version, build = (output_of("sw_vers", f"-{k}") for k in ("productVersion", "buildVersion"))
    xcode = re.search(r"Xcode (\S+)\s+Build version (\S+)", output_of("xcodebuild", "-version"))
    return {
        "macos": f"{version} ({build})",
        "xcode": f"{xcode[1]} ({xcode[2]})" if xcode else "unknown",
        "commit": commit,
        "dirty": dirty,
        "power": "ac" if "AC Power" in output_of("pmset", "-g", "batt") else "battery",
        "load_average": os.getloadavg()[0],
    }  # fmt: skip


def busy_programs(listing: str, own: set[str]) -> dict[str, float]:
    """Cores that programs other than ours use, from `ps -Ao pcpu=,comm=`."""
    cores: dict[str, float] = {}
    for line in listing.splitlines():
        cpu, _, path = line.strip().partition(" ")
        name = Path(path.strip()).name
        if name and name not in own:
            cores[name] = cores.get(name, 0.0) + float(cpu.replace(",", ".")) / 100
    return cores


class Neighbours(threading.Thread):
    """Watches what else runs during a measurement. A program that takes CPU, GPU or Neural Engine
    time now and then moves a prefill that needs all three by 20%, but the GPU alone hardly."""

    OWN = {SYDRIX_BIN.name, PROBE.name, Path(sys.executable).name, "Python", "ps", "uv"}
    WORTH_SAYING = 0.25  # cores, on average

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._done = threading.Event()
        self._samples: list[dict[str, float]] = []

    def run(self) -> None:
        while not self._done.wait(5.0):
            self._samples.append(busy_programs(output_of("ps", "-Ao", "pcpu=,comm="), self.OWN))

    def stop(self) -> dict[str, float]:
        """Average cores of the programs worth saying."""
        self._done.set()
        self.join()
        total: dict[str, float] = {}
        for sample in self._samples:
            for name, cores in sample.items():
                total[name] = total.get(name, 0.0) + cores / len(self._samples)
        return {k: round(v, 2) for k, v in total.items() if v >= self.WORTH_SAYING}


def resolve(name: str) -> tuple[str, str, Path]:
    """(model id, quant, path) of "<id>[/<quant>]"."""
    model, _, quant = name.partition("/")
    quant = quant or "q4_k_m"
    path = sydrix_home() / "models" / model / f"{quant}.sdx"
    if not path.is_file():
        raise SystemExit(f"{path} is missing")
    return model, quant, path


def graphs_info(chip: str, model: str, quant: str, framework: str, bits: int) -> Json | None:
    """What the calibration has installed, of the kind that the engine takes first."""
    folder = sydrix_home() / "calib" / chip / model / "ane" / quant / f"{framework}-{bits}bit"
    if (path := folder / "products.json").is_file():
        doc = json.loads(path.read_text())
        return {
            "route": "products",
            "framework": doc["framework"],
            "version": doc["version"],
            "sets": [
                {"tokens": s["tokens"], "experts_head": s.get("experts_head"),
                 "calls": max((g.get("calls", 1) for g in s["graphs"]), default=1),
                 "part": min((g["rows"] / g.get("of", g["rows"]) for g in s["graphs"]
                              if g["kind"] == "product"), default=1.0)}
                for s in doc["sets"]
            ],
            "shares_from": shares_from(doc),
            "about": doc.get("about"),
        }  # fmt: skip
    if not (path := folder / "manifest.json").is_file():
        return None
    doc = json.loads(path.read_text())
    keys = ("framework", "version", "weight_bits", "tokens", "hidden", "shares")
    parts = [g["part"] for g in doc["graphs"]]
    return (
        {"route": "offload"}
        | {k: doc.get(k) for k in keys}
        | {
            "graphs": {part: parts.count(part) for part in doc["shares"]},
            "bytes": sum(g["bytes"] for g in doc["graphs"]),
        }
    )


def shares_from(products: Json) -> int | None:
    """The least new tokens of a prompt that a set of graphs computes faster than the GPU alone."""
    alone = {n: ms for n, ms in products["alone_ms"]}
    sets = [{n: ms for n, ms in s["pass_ms"]} for s in products["sets"]]
    lengths = range(1, max((max(s) for s in sets), default=0) + 1)
    faster = (
        n for n in lengths if any(min(s) <= n <= max(s) and at(s, n) < at(alone, n) for s in sets)
    )
    return next(faster, None)


def describe_graphs(g: Json | None, ane: Json) -> str:
    """`g`: what is installed; `ane`: what the engine had memory for."""
    if ane["route"] == "none" or g is None:
        return "GPU alone"
    if g["route"] == "products":
        # Sets for chunks of one size differ in how much of the matrices they take.
        chunks = ", ".join(
            f"{s['tokens']}" + (f" ({p:.0%} of the rows)" if (p := s.get("part", 1.0)) < 1 else "")
            for s in g["sets"]
        )
        room = "" if ane["sets"] == len(g["sets"]) else (
            f"; **memory for the first {ane['sets']} of {len(g['sets'])} sets only**")  # fmt: skip
        return (f"{g['framework']} on the ANE: matrix products of chunks of {chunks} tokens "
                f"({ane['bytes'] / 2**20:.0f} MiB){room}")  # fmt: skip
    names = {"qkv": "QKV projections", "ffn": "FFN shares", "experts": "groups of experts"}
    parts = ", ".join(f"{n} {names[part]}" for part, n in g["graphs"].items())
    total = sum(g["graphs"].values())
    room = "" if ane["graphs"] == total else (
        f"; **memory for the first {ane['graphs']} of {total} only**")  # fmt: skip
    return f"{g['framework']} on the ANE: {parts} ({g['bytes'] / 2**20:.0f} MiB){room}"


def calibration_problems(g: Json | None, ane: Json, macos: str, prefill_s: dict[str, float],
                         wants_ane: bool) -> list[str]:  # fmt: skip
    """Why the times of this run do not stand for the calibrated framework; empty if they do."""
    if not wants_ane:
        return ["the Neural Engine was left out on purpose"]
    if g is None:
        return ["never calibrated on this Mac (scripts/dev ane-calibrate)"]
    out = []
    wanted, loaded = (g["sets"], ane.get("sets")) if g["route"] == "products" else (
        range(sum(g["graphs"].values())), ane.get("graphs"))  # fmt: skip
    if loaded != len(wanted):
        out.append(f"memory for {loaded} of {len(wanted)} sets of graphs: close other programs")
    if g["route"] != "products":
        return out
    about = g["about"] or {}
    if not about.get("prefill_s"):
        return [*out, "the graphs were not installed by a calibration that ends with conversations"]
    if about.get("macos") != macos:
        out.append(f"calibrated on macOS {about.get('macos')}, this is {macos}")
    for name, then in about["prefill_s"].items():
        now = prefill_s.get(name)
        if now and abs(now / then - 1) > CALIBRATION_DRIFT:
            out.append(f"{name}: prefill takes {now:.2f} s, {then:.2f} s when it was calibrated: "
                       "calibrate again")  # fmt: skip
    return out


def run(cmd: list[str], log: Path) -> None:
    with log.open("w") as f, gpu_lock():
        code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=f, check=False).returncode
    if code != 0:
        tail = "\n".join(log.read_text().splitlines()[-8:])
        raise SystemExit(f"{Path(cmd[0]).name} failed with exit code {code}; see {log}\n{tail}")


@contextlib.contextmanager
def server(cmd: list[str], log: Path) -> Iterator[tuple[str, float]]:
    """A running `sydrix serve`: its URL and the seconds it took to become ready."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    started = time.monotonic()
    with log.open("w") as f, gpu_lock():
        # Another program may have the GPU right now: wait for it, as the probe does.
        env = {"SYDRIX_MEMORY_WAIT": "600", **os.environ}
        proc = subprocess.Popen([*cmd, "--host", "127.0.0.1", "--port", str(port)], cwd=REPO_ROOT,
                                env=env, stdout=f, stderr=f)  # fmt: skip
        try:
            while True:
                if proc.poll() is not None or time.monotonic() - started > 600:
                    raise SystemExit(f"sydrix serve did not start; see {log}")
                with contextlib.suppress(OSError):
                    urllib.request.urlopen(f"{url}/health", timeout=5).close()
                    break
                time.sleep(0.05)
            yield url, time.monotonic() - started
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def ask_tasks(name: str, ane: str, args: argparse.Namespace, log: Path) -> tuple[Json, float]:
    """The tasks through `sydrix serve`, and the seconds it took to load."""
    model, quant, _ = resolve(name)
    # The context is the model card's, as for everybody else.
    serve = [str(SYDRIX_BIN), "serve", model, "--quant", quant, "--ane", ane]
    with server(serve, log) as (url, load_seconds):
        found = run_tasks(url, args.quick)
    # The engine goes on without the graphs when memory is short, and only its log says so.
    alone = [line for line in log.read_text().splitlines() if "GPU alone" in line]
    found["ane"] = ane != "off" and not alone
    found["why_alone"] = alone[0].strip() if alone else None
    return found, load_seconds


def evaluate(name: str, args: argparse.Namespace, roofline: Json, macos: str, out: Path) -> Json:
    model, quant, path = resolve(name)
    tag = f"{model}-{quant}"
    plan = QUICK if args.quick else FULL
    started = time.monotonic()
    neighbours = Neighbours()
    neighbours.start()

    def run_probe(what: str, options: list[str]) -> Json:
        file = out / f"{tag}-{what}.json"
        cmd = [str(PROBE), str(path), "--out", str(file), "--ane-bits", str(args.ane_bits)]
        cmd += [*headroom_option(path), *options, *shlex.split(args.probe_args)]
        if args.framework:
            cmd += ["--framework", args.framework]
        run(cmd, out / f"{tag}-{what}.log")
        return json.loads(file.read_text())

    print(f"{tag}: conversations", flush=True)
    probe = run_probe("probe", ["--scenarios", str(SCENARIOS), *plan["probe"],
                                *texts.words_option(path, out)])  # fmt: skip
    chip = args.chip
    graphs = graphs_info(chip, model, quant, args.framework or "coreml", args.ane_bits)
    took_part = graphs_used(probe["scenarios"])
    if args.ane_bits and graphs and not took_part:
        # The engine goes on without them, only slower: that would look like a slower engine.
        log = (out / f"{tag}-probe.log").read_text().splitlines()
        why = next((line for line in log if "GPU alone" in line), "no reason in the log")
        raise SystemExit(f"{tag}: the installed Neural Engine graphs were not used: {why}")
    numeric = None  # without a split there is nothing to compare
    if took_part:
        print(f"{tag}: predictions next to the GPU alone", flush=True)
        judged = texts.write(out / f"{tag}-texts.json", texts.judged(path))
        found = run_probe("quality", ["--texts", str(judged)])
        numeric = quality.judge(found["quality"], quality.hf_top1(tag), found.get("decode"))

    ane = {0: "off", 4: "int4", 8: "int8"}[args.ane_bits]
    bench = None
    if args.isolated:
        print(f"{tag}: isolated speeds", flush=True)
        bench_out = out / f"{tag}-bench.json"
        run([str(SYDRIX_BIN), "bench", str(path), "--ane", ane, *plan["bench"], "--out",
             str(bench_out)], out / f"{tag}-bench.log")  # fmt: skip
        bench = json.loads(bench_out.read_text())

    print(f"{tag}: tasks", flush=True)
    tasks, load_seconds = ask_tasks(name, ane, args, out / f"{tag}-serve.log")
    alone = None
    if took_part:
        print(f"{tag}: the same tasks by the GPU alone", flush=True)
        alone, _ = ask_tasks(name, "off", args, out / f"{tag}-serve-gpu.log")
    (out / f"{tag}-answers.md").write_text(side_by_side(tasks, alone))
    judgement = judge_answers(tasks, alone, numeric, (graphs or {}).get("shares_from"))

    record = analyze(bench, probe, roofline)
    record["metrics"]["load"] = {"value": load_seconds, "samples": [load_seconds], "unit": "s",
                                 "better": "info"}  # fmt: skip
    for scenario, conv in probe["scenarios"].items():
        profile = conv["deep"].get("profile")
        if profile:  # the longest prefill of the conversation, and the decode pipeline of a turn
            big = max(profile, key=lambda t: t["trace_prefill"]["wall_us"])
            traces = {f"{scenario}-prefill": big["trace_prefill"]}
            counters = conv["deep"].get("counters") or []
            traces |= {f"{scenario}-decode": t["pipeline"] for t in counters[-1:]}
            for label, trace in traces.items():
                file = out / f"{tag}-{label}.trace.json"
                file.write_text(json.dumps(perfetto(trace, f"{tag} {label}")))
    prefill_s = {
        n: statistics.median(sum(t["prefill_s"] for t in r["turns"]) for r in c["rounds"])
        for n, c in probe["scenarios"].items()
    }
    return {
        "model": model,
        "quant": quant,
        "ane": probe["ane"],
        "graphs": graphs if took_part else None,
        "not_representative": [
            *calibration_problems(graphs, probe["ane"], macos, prefill_s, args.ane_bits != 0),
            *(f"{name} was not played: {why}" for name, why in probe["no_memory"].items()),
        ],
        "prefill_s": prefill_s,
        "chip": chip,
        "quality": {"numeric": numeric, "tasks": tasks, "tasks_gpu_alone": alone, **judgement},
        "neighbours": neighbours.stop(),
        "seconds": time.monotonic() - started,
        **record,
    }  # fmt: skip


def judge_answers(tasks: Json, alone: Json | None, numeric: Json | None,
                  shares_from: int | None = None) -> Json:  # fmt: skip
    """What the answers say decides: whether sharing the prefill costs more tasks than it wins, or
    predictions that became plainly worse. How similar the numbers are does not."""
    out: Json = {"ok": None, "problems": [], "warnings": []}
    if alone is None:
        return out
    lost, won, reworded = lost_and_won(alone, tasks)
    out |= {"lost": lost, "won": won, "reworded": reworded}
    if len(lost) - len(won) > TASKS_LOST:
        out["problems"].append(f"tasks that the GPU alone solves: {', '.join(lost)}")
    if numeric is not None and not numeric["ok"]:
        out["problems"].append(
            f"predictions are {numeric['nll_change']:+.3f} nats per token worse than the GPU's"
        )
    if not tasks["ane"]:
        out["warnings"].append(f"the tasks ran on the GPU alone: {tasks['why_alone']}")
    if shares_from is not None:
        prefills = [n for r in tasks["results"] for n in r["prefills"]]
        shared = sum(n >= shares_from for n in prefills)
        out |= {"requests": len(prefills), "shared_requests": shared}
        if shared < SHARED_REQUESTS:
            out["warnings"].append(f"only {shared} of {len(prefills)} requests had the "
                                   f"{shares_from} new tokens from which the Neural Engine takes "
                                   "part: the answers say little about it")  # fmt: skip
    out["ok"] = not out["problems"]
    return out


def describe_neighbours(busy: dict[str, float]) -> str:
    programs = ", ".join(f"{k} {v:.0%}" for k, v in sorted(busy.items(), key=lambda x: -x[1]))
    return f"other programs were busy: {programs} of a core"


def compare_records(old: Json, new: Json) -> Json:
    """Per model of both records: what changed, and whether anything is worse."""
    if old.get("schema") != new["schema"]:
        raise SystemExit(f"the record to compare with has schema {old.get('schema')}, this "
                         f"evaluation {new['schema']}: the numbers mean other things; run the "
                         "evaluation again on the older revision")  # fmt: skip
    out: Json = {"environment": [], "models": {}, "worse": False}
    for key in ENVIRONMENT:
        a, b = old["environment"].get(key), new["environment"].get(key)
        if a != b:
            out["environment"].append(f"{key}: {a} -> {b}")
    if old["settings"] != new["settings"]:
        out["environment"].append(f"settings: {old['settings']} -> {new['settings']}")
    before = {(m["model"], m["quant"]): m for m in old["models"]}
    for m in new["models"]:
        ref = before.get((m["model"], m["quant"]))
        if ref is None:
            continue
        changes = compare(ref["metrics"], m["metrics"])
        problems = []
        if ref["graphs"] != m["graphs"]:
            out["environment"].append(f"{m['model']} graphs: {ref['graphs']} -> {m['graphs']}")
        for when, side in (("before", ref), ("now", m)):
            if busy := side.get("neighbours"):
                out["environment"].append(f"{m['model']}: {describe_neighbours(busy)} ({when})")
        a, b = ref["quality"], m["quality"]
        if a["ok"] and b["ok"] is False:
            problems.append("the shared prefill now costs answers")
        if a["tasks"]["version"] == b["tasks"]["version"]:
            lost, won, changed = lost_and_won(a["tasks"], b["tasks"])
            if len(lost) - len(won) > TASKS_LOST:
                problems.append(f"tasks lost: {', '.join(lost)}")
        else:
            changed = None
        worse = bool(problems) or any(c["worse"] and c["decides"] for c in changes)
        out["worse"] |= worse
        out["models"][f"{m['model']}/{m['quant']}"] = {
            "changes": changes,
            "quality": problems,
            "answers_changed": changed,
            "worse": worse,
        }
    return out


def session_table(metrics: Json) -> list[str]:
    ours = [k for k in metrics if k.startswith("session.")]
    names = [k.split(".")[1] for k in ours if k.endswith(".seconds")]
    if not names:
        return []
    lines = [
        "",
        "| Conversation | Time | First token, median / worst | Token, median / p99 | Both units | "
        "GPU only | GPU waits for ANE | Nothing runs | Slows down |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        prefix = f"session.{name}."
        v = {k.removeprefix(prefix): metrics[k]["value"] for k in ours if k.startswith(prefix)}
        cells = (
            name,
            f"{v['seconds']:.2f} s",
            f"{v['ttft_ms.median']:.0f} / {v['ttft_ms.worst']:.0f} ms",
            f"{v['token_ms.median']:.2f} / {v['token_ms.p99']:.2f} ms",
            *(f"{v[k]:.1%}" for k in ("busy.both", "busy.gpu_only", "idle.wait_ane")),
            f"{v['idle.nothing']:.1%}",
            f"{v['slowdown']:+.1%}" if "slowdown" in v else "too short",
        )
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def utilisation_lines(u: Json) -> list[str]:
    """The utilisation of one conversation, each number with the name it is defined under."""
    parts = []
    if "bandwidth_use" in u:
        gb = u["dram_gb_s"]
        parts.append(f"DRAM bandwidth use {u['bandwidth_use']:.0%} of the measured ceiling (GPU "
                     f"{gb['gpu']:.0f} + Neural Engine {gb['ane']:.1f} GB/s; CPU {gb['cpu']:.1f}, "
                     f"others {gb['other']:.1f} not counted)")  # fmt: skip
    if "compute_use" in u:
        parts.append(f"compute use {u['compute_use']:.1%} of GPU + Neural Engine peak, "
                     f"{u['prefill_compute_use']:.1%} in prefill")  # fmt: skip
    parts.append(f"both units busy {u['both_busy']:.1%}, GPU runs nothing {u['gpu_idle']:.1%}")
    amp = [f"{p} {u[f'amplification_{p}']:.2f}" for p in ("prefill", "decode")
           if f"amplification_{p}" in u]  # fmt: skip
    if amp:
        parts.append("DRAM read by the GPU over what its kernels account for: " + ", ".join(amp))
    if "gpu_joules_per_generated_token" in u:
        prompt, generated = (u[f"gpu_joules_per_{k}_token"] * 1e3 for k in ("prompt", "generated"))
        parts.append(
            f"GPU energy {prompt:.1f} mJ per prompt token, {generated:.1f} mJ per "
            f"generated token ({u['gpu_watts']:.1f} W on average)"
        )
    if "gpu_mean_mhz" in u:
        parts.append(f"GPU clock {u['gpu_mean_mhz']:.0f} MHz on average, "
                     f"{u['gpu_top_state']:.0%} of the time at the top state")  # fmt: skip
    return [f"  - {p}" for p in parts]


def neural_engine_lines(u: Json) -> list[str]:
    """What sharing a conversation's prefills brings and costs."""
    if not u:
        return []
    for_it = sorted(u["for_it"].items(), key=lambda x: -x[1])
    total = sum(s for _, s in for_it)
    return [
        f"  - Neural Engine: {u['work_share']:.0%} of the matrix products of prefill in "
        f"{u['seconds']:.2f} s, {u['fill']:.0%} of its work is for tokens and "
        f"{u['padding_s']:.2f} s go into filling up its fixed shapes; {u['of_peak']:.0%} of its "
        "peak",
        f"  - what that costs the GPU: {total:.2f} s of "
        + ", ".join(f"{n} {s:.2f}" for n, s in for_it[:5])
        + f"; it waits {u['gpu_waits_s']:.2f} s",
    ]


def losses_lines(name: str, report: Json) -> list[str]:
    """The wall time of one conversation as the roofline allows it plus the ranked losses."""
    ranking = report["losses"]
    wall = ranking["wall"]
    lines = [
        "",
        f"{name}: {wall:.2f} s. The roofline allows {ranking['roofline']:.2f} s of it "
        f"({ranking['roofline'] / wall:.0%}); the rest, ranked:",
        "",
        "| # | Loss | Seconds | Of the time | Without it |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ]
    for n, item in enumerate(ranking["ranking"][:8], 1):
        lines.append(f"| {n} | {item['cause']} | {item['seconds']:.3f} | {item['share']:.1%} | "
                     f"{item['without']:.2f} s ({-item['share']:+.1%}) |")  # fmt: skip
    if ranking["ane_idle_while_gpu_works"]:
        lines += [
            "",
            f"Not a loss on the wall, but unused: the Neural Engine idles "
            f"{ranking['ane_idle_while_gpu_works']:.2f} s while the GPU works in prefill.",
        ]
    if abs(ranking["unexplained_share"]) > UNEXPLAINED_LIMIT:
        lines += [
            "",
            "**More than "
            f"{UNEXPLAINED_LIMIT:.0%} of the time is not attributed: read the ranking with care**",
        ]
    return lines


def summarize(doc: Json) -> str:
    env = doc["environment"]
    lines = [
        f"# Evaluation {doc['created']}",
        "",
        f"{env['chip']}, macOS {env['macos']}, Xcode {env['xcode']}, commit {env['commit']}"
        f"{' + local changes' if env['dirty'] else ''}, {env['power']} power, "
        f"load average {env['load_average']:.1f} at the start",
        *(f"\n**NOT EVALUATED** {b}" for b in doc["broken"]),
    ]
    for m in doc["models"]:
        metrics = m["metrics"]
        q = m["quality"]
        verdict = {True: "ok", False: "**FAILED: the speeds below are not valid**",
                   None: "not compared (GPU alone)"}[q["ok"]]  # fmt: skip
        lines += ["", f"## {m['model']} {m['quant']} ({m['seconds']:.0f} s)", ""]
        if m["not_representative"]:
            lines.append("- **These times do not stand for the calibrated framework**: "
                         + "; ".join(m["not_representative"]))  # fmt: skip
        lines.append(f"- Quality: {verdict}")
        lines += [f"  - **{p}**" for p in q["problems"]] + [f"  - {w}" for w in q["warnings"]]
        failed = [r["id"] for r in q["tasks"]["results"] if not r["ok"]]
        lines.append(f"  - tasks: {q['tasks']['passed']}/{q['tasks']['total']}"
                     + (f"; failed: {', '.join(failed)}" if failed else ""))  # fmt: skip
        if alone := q["tasks_gpu_alone"]:
            lines.append(
                f"  - by the GPU alone: {alone['passed']}/{alone['total']}; {q['reworded']} answers"
                f" are worded differently, side by side in {m['model']}-{m['quant']}-answers.md: "
                "read them. "
                f"All requests took {q['tasks']['seconds']:.1f} s, {alone['seconds']:.1f} s by the "
                "GPU alone"
                + (f". The Neural Engine took part in {q['shared_requests']} of {q['requests']} "
                   "prefills" if "requests" in q else "")
            )  # fmt: skip
        if q["numeric"]:
            n = q["numeric"]
            line = (f"  - for information, next to the GPU alone: NLL {n['nll_change']:+.4f}, "
                    f"likeliest token the same {n['top1_gpu']:.1%}")  # fmt: skip
            if n.get("kl_decode") is not None:
                line += (f", KL {n['kl']:.1e} (the GPU's own decode: {n['kl_decode']:.1e}, "
                         f"{n['top1_decode']:.1%})")  # fmt: skip
            lines.append(line)
        if busy := m.get("neighbours"):
            lines.append(f"- **Take the times with care**, {describe_neighbours(busy)}")
        g = m["graphs"]
        lines.append(
            f"- Loaded in {metrics['load']['value']:.1f} s; {describe_graphs(g, m['ane'])}"
        )
        if missing := m["counters"]["missing"]:
            lines.append("- Hardware counters not available: " + "; ".join(missing))
        lines += session_table(metrics)
        for name, report in m["conversations"].items():
            if report:
                lines += losses_lines(name, report) + utilisation_lines(report["utilisation"])
                lines += neural_engine_lines(report["neural_engine"])
        if any(key.startswith("speed.") for key in metrics):
            lines += [
                "",
                "Isolated prefills and decodes, for operators only (not goals):",
                "",
                "| Test | tok/s | Time | Bandwidth of peak |",
                "| :--- | ---: | ---: | ---: |",
            ]
        for key, v in metrics.items():
            if not key.startswith("speed."):
                continue
            test = key.removeprefix("speed.")
            s = v["samples"]
            pm = f" ± {(max(s) - min(s)) / 2:.1f}" if len(s) > 1 else ""
            ttft, bw = metrics.get(f"ttft.{test}"), metrics.get(f"bandwidth.{test}")
            time_ = (
                f"{ttft['value']:.0f} ms prefill" if ttft else f"{1e3 / v['value']:.2f} ms/token"
            )
            lines.append(f"| {test} | {v['value']:.1f}{pm} | {time_} | "
                         f"{format(bw['value'], '.0%') if bw else ''} |")  # fmt: skip
        for name, report in m["conversations"].items():
            for phase, table in (report.get("losses") or {}).get("kernels", {}).items():
                lines += [
                    "",
                    f"| {name} {phase} kernel | Real time | Roofline time | FLOPS of peak | "
                    "Bandwidth of peak |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
                for k in sorted(table, key=lambda k: -k["real"])[:5]:
                    flops = f"{k['flops_fraction']:.0%}" if k["flops"] else ""
                    read = f"{k['bandwidth_fraction']:.0%}" if k["bytes"] else ""
                    lines.append(f"| {k['kernel']} | {k['real']:.3f} s | {k['allowed']:.3f} s | "
                                 f"{flops} | {read} |")  # fmt: skip
        if m["dropped_ops"]:
            lines += [
                "",
                f"**{m['dropped_ops']} timed ops were lost: the kernel tables are short**",
            ]
    if "comparison" in doc:
        c = doc["comparison"]
        lines += ["", f"## Against {c['against']}", ""]
        lines += [f"- Different environment: {e}" for e in c["environment"]]
        for name, m in c["models"].items():
            changed = m["answers_changed"]
            note = "" if changed is None else f" ({changed} task answers differ in wording)"
            decisive = [ch for ch in m["changes"] if ch["decides"]]
            others = [ch for ch in m["changes"] if not ch["decides"]]
            verdict = "WORSE" if m["worse"] else "better" if decisive else "no change"
            lines.append(f"- {name}: {verdict}{note}")
            lines += [f"  - worse: {q}" for q in m["quality"]]
            lines += [f"  - {describe_change(ch)}" for ch in decisive]
            if others:
                lines.append("  - moved, but decides nothing:")
                lines += [f"    - {describe_change(ch)}" for ch in others]
    return "\n".join(lines) + "\n"


def describe_change(ch: Json) -> str:
    return (
        f"{'worse' if ch['worse'] else 'better'}: {ch['name']} "
        f"{ch['old']:.4g} -> {ch['new']:.4g} ({ch['change']:+.1%}, noise {ch['noise']:.1%})"
    )


def last_record(skip: Path) -> Path:
    records = [p for p in sorted(OUT_DIR.glob("*/eval.json")) if p.parent != skip]
    if not records:
        raise SystemExit(f"no earlier record in {OUT_DIR}")
    return records[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", help="one or more installed ones, separated by commas")
    ap.add_argument("--quick", action="store_true", help="about 90 seconds per model")
    ap.add_argument("--topic", default="")
    ap.add_argument("--against", help="'last' or the eval.json to compare with")
    ap.add_argument("--ane-bits", type=int, choices=(0, 4, 8), default=8)
    ap.add_argument("--framework", default="", help="graphs of this framework only (time lines)")
    ap.add_argument("--probe-args", default="", help="more arguments for sydrix_eval_probe")
    ap.add_argument(
        "--isolated",
        action="store_true",
        help="also prefills and decodes on their own (sydrix bench); they decide nothing",
    )
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument(
        "--record",
        action="store_true",
        help="append one line per model to tools/bench/baselines/eval-history.jsonl",
    )
    ap.add_argument("--history", nargs="?", const="", metavar="MODEL",
                    help="print the trend of the recorded runs (of MODEL) and stop")  # fmt: skip
    ap.add_argument("--ab", metavar="REF|probe:ARGS",
                    help="compare this tree with a git revision, or the probe with and without "
                    "ARGS, on interleaved runs of the conversations")  # fmt: skip
    ap.add_argument("--ab-pairs", type=int, default=6, help="pairs of runs of --ab (even)")
    ap.add_argument("--ab-rounds", type=int, default=2, help="conversation rounds per run of --ab")
    args = ap.parse_args()

    if args.history is not None:
        print(history.trend(history.load(), args.history or None))
        return 0
    if not args.models:
        here = sorted(p.parent.name for p in (sydrix_home() / "models").glob("*/*.sdx"))
        ap.error("--models is needed; installed are: " + ", ".join(dict.fromkeys(here)))
    if args.record and args.probe_args:
        raise SystemExit("--record with --probe-args would put a run with a fault in the history")
    created = dt.datetime.now().astimezone()
    out = OUT_DIR / (created.strftime("%Y%m%d-%H%M%S") + (f"-{args.topic}" if args.topic else ""))
    out.mkdir(parents=True)
    if not args.skip_build:
        with (out / "build.log").open("w") as log:
            if not args.ab:
                build_sydrix(log)
            subprocess.run(["cmake", "--preset", "release"], cwd=REPO_ROOT, stdout=log, check=True)
            build = ["cmake", "--build", "--preset", "release", "--target", PROBE.name]
            subprocess.run(build, cwd=REPO_ROOT, stdout=log, check=True)
    if args.ab:
        model = args.models.split(",")[0]
        print(f"A/B on {model}: {args.ab_pairs} pairs", flush=True)
        result = ab.run_ab(args.ab, model, args.ab_pairs, args.ab_rounds, out, args.probe_args)
        text = ab.main_report(result)
        (out / "ab.json").write_text(json.dumps(result, indent=1) + "\n")
        (out / "summary.md").write_text(text + "\n")
        print(f"\n{text}\nwrote {out}")
        return int(result["result"]["all"]["verdict"] == "slower")

    against = None
    if args.against:
        against = last_record(out) if args.against == "last" else Path(args.against)
        old = json.loads(against.read_text())

    env = environment()
    names = [n for n in args.models.split(",") if n]
    chips = list((sydrix_home() / "calib").glob("*/roofline.json"))
    if len(chips) != 1:
        raise SystemExit("run scripts/dev roofline first")
    roofline = json.loads(chips[0].read_text())
    args.chip = chips[0].parent.name
    macos = env["macos"].split(" ")[0]
    models, broken = [], []
    for name in names:
        try:
            models.append(evaluate(name, args, roofline, macos, out))
        except SystemExit as e:  # the others still count
            broken.append(f"{name}: {e}")
            print(broken[-1], flush=True)
    if not models:
        raise SystemExit("no model could be evaluated")
    env["chip"] = models[0]["chip"]
    doc: Json = {
        "schema": SCHEMA,
        "created": created.isoformat(timespec="seconds"),
        "environment": env,
        "roofline": {"created": roofline["created"], "os": roofline["chip"]["os"]},
        "settings": {"quick": args.quick, "ane_bits": args.ane_bits, "framework": args.framework},
        "models": models,
        "broken": broken,
    }
    if args.probe_args:
        doc["probe_args"] = args.probe_args
    failed = bool(broken) or any(m["quality"]["ok"] is False for m in models)
    if against is not None:
        doc["comparison"] = {"against": str(against), **compare_records(old, doc)}
        failed |= doc["comparison"]["worse"]
    (out / "eval.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    text = summarize(doc)
    (out / "summary.md").write_text(text)
    print(f"\n{text}\nwrote {out}")
    if args.record:
        if unfit := [m["model"] for m in models if m["not_representative"]]:
            raise SystemExit(f"not recorded, the times do not stand for the calibrated framework: "
                             f"{', '.join(unfit)}")  # fmt: skip
        for r in history.append(doc):
            print(f"recorded {r['model']}/{r['quant']} in {history.HISTORY.relative_to(REPO_ROOT)}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
