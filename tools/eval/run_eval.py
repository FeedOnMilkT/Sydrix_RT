"""Evaluates the engine on real models: speed, use of the hardware, bubbles, quality (ADR-011).

Per model, one process at a time:
  1. sydrix_eval_probe   whole conversations (scenarios.json) over some time: the first thing to
                         look at; time lines of prefill and decode, time per kernel
  2. sydrix_eval_probe   the split prefill against the GPU alone on the texts of the engine test
  3. `sydrix bench`      tok/s, time to the first token, bandwidth
  4. `sydrix serve`      load time and the task set (tasks.json)
Quality comes first in the verdict: a model that fails it has no valid speed.

Outputs in .scratch/eval/<YYYYMMDD-HHMMSS>[-<topic>]/: eval.json (schema sydrix.eval/1), summary.md,
one trace per time line for https://ui.perfetto.dev, and the raw output and logs of every tool.

Usage: scripts/dev eval [--models qwen3-0.6b,qwen3-4b/q4_k_m] [--quick] [--topic NAME]
                        [--against last|<eval.json>] [--ane-bits 8|4|0] [--framework NAME]
                        [--skip-build] [--probe-args "--inject-delay-ms 1"]
Exit code 1 when the quality of a model fails, or when --against finds a conversation that takes
longer or lost quality. Everything else that moved is listed as an explanation only.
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
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import quality  # noqa: E402
from analyze import analyze, compare, perfetto  # noqa: E402
from common import REPO_ROOT, SYDRIX_BIN, build_sydrix, git_revision, sydrix_home  # noqa: E402
from tasks import run_tasks  # noqa: E402

Json = dict[str, Any]

SCHEMA = "sydrix.eval/1"
OUT_DIR = REPO_ROOT / ".scratch" / "eval"
SCENARIOS = Path(__file__).resolve().parent / "scenarios.json"
PROBE = REPO_ROOT / "build" / "release" / "tools" / "eval" / "sydrix_eval_probe"
DEFAULT_MODELS = "qwen3-0.6b,qwen3-1.7b,qwen3-4b"
# Tasks a record may lose against an older one before that counts as worse.
TASKS_LOST = 1
FULL = {
    "bench": ["-p", "64,512,2048", "-n", "128", "-d", "0,1024,4096", "-r", "5"],
    "probe": [
        "--prefill",
        "512",
        "--depths",
        "0,1024",
        "--gen",
        "64",
        "--reps",
        "3",
        "--seconds",
        "30",
    ],
}
QUICK = {
    "bench": ["-p", "512", "-n", "64", "-d", "0,1024", "-r", "3"],
    "probe": ["--prefill", "512", "--depths", "0", "--gen", "32", "--reps", "1", "--seconds", "5"],
}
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
    path = (sydrix_home() / "calib" / chip / model / "ane" / quant
            / f"{framework}-{bits}bit" / "manifest.json")  # fmt: skip
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    return {k: doc.get(k) for k in ("framework", "version", "weight_bits", "tokens", "units",
                                    "hidden", "macos")}  # fmt: skip


def run(cmd: list[str], log: Path) -> None:
    with log.open("w") as f:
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
    with log.open("w") as f:
        proc = subprocess.Popen([*cmd, "--host", "127.0.0.1", "--port", str(port)], cwd=REPO_ROOT,
                                stdout=f, stderr=f)  # fmt: skip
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


def evaluate(name: str, args: argparse.Namespace, roofline: Json, out: Path) -> Json:
    model, quant, path = resolve(name)
    tag = f"{model}-{quant}"
    plan = QUICK if args.quick else FULL
    started = time.monotonic()
    neighbours = Neighbours()
    neighbours.start()
    texts = out / "texts.json"
    have_texts = args.ane_bits != 0 and (texts.is_file() or quality.write_texts(texts))

    def run_probe(what: str, options: list[str]) -> Json:
        file = out / f"{tag}-{what}.json"
        cmd = [str(PROBE), str(path), "--out", str(file), "--ane-bits", str(args.ane_bits)]
        cmd += [*options, *shlex.split(args.probe_args)]
        if args.framework:
            cmd += ["--framework", args.framework]
        run(cmd, out / f"{tag}-{what}.log")
        return json.loads(file.read_text())

    print(f"{tag}: conversations and time lines", flush=True)
    probe = run_probe("probe", ["--scenarios", str(SCENARIOS), *plan["probe"]])
    # No split, nothing to judge: the GPU path has its own tests (ADR-003).
    numeric = None
    if have_texts and probe["split"]:
        print(f"{tag}: split quality", flush=True)
        found = run_probe("quality", ["--texts", str(texts)])
        if found["shared_layers"] != probe["shared_layers"]:
            raise SystemExit(f"{tag}: {found['shared_layers']} layers judged, but "
                             f"{probe['shared_layers']} timed: free some memory")  # fmt: skip
        numeric = quality.judge(found["quality"], quality.hf_top1(tag))

    print(f"{tag}: speed", flush=True)
    ane = {0: "off", 4: "int4", 8: "int8"}[args.ane_bits]
    bench_out = out / f"{tag}-bench.json"
    run([str(SYDRIX_BIN), "bench", str(path), "--ane", ane, *plan["bench"], "--out",
         str(bench_out)], out / f"{tag}-bench.log")  # fmt: skip
    bench = json.loads(bench_out.read_text())

    print(f"{tag}: tasks", flush=True)
    serve = [str(SYDRIX_BIN), "serve", model, "--quant", quant, "--ctx", "8192", "--ane", ane]
    with server(serve, out / f"{tag}-serve.log") as (url, load_seconds):
        tasks = run_tasks(url, args.quick)

    record = analyze(bench, probe, roofline)
    record["metrics"]["load"] = {"value": load_seconds, "samples": [load_seconds], "unit": "s",
                                 "better": "info"}  # fmt: skip
    traces = {f"pp{probe['prefill']['tokens']}": probe["prefill"]["traced"][-1]}
    for d in probe["decode"]:
        traces[f"tg{d['tokens']}@d{d['depth']}"] = d["pipeline"]
    for label, trace in traces.items():
        file = out / f"{tag}-{label.replace('@', '-')}.trace.json"
        file.write_text(json.dumps(perfetto(trace, f"{tag} {label}")))
    return {
        "model": model,
        "quant": quant,
        "split": probe["split"],
        "graphs": graphs_info(bench["chip"], model, quant, args.framework or "coreml",
                              args.ane_bits) if probe["split"] else None,
        "chip": bench["chip"],
        "quality": {"numeric": numeric, "tasks": tasks,
                    "ok": numeric["ok"] if numeric is not None else None},
        "neighbours": neighbours.stop(),
        "seconds": time.monotonic() - started,
        **record,
    }  # fmt: skip


def describe_neighbours(busy: dict[str, float]) -> str:
    programs = ", ".join(f"{k} {v:.0%}" for k, v in sorted(busy.items(), key=lambda x: -x[1]))
    return f"other programs were busy: {programs} of a core"


def compare_records(old: Json, new: Json) -> Json:
    """Per model of both records: what changed, and whether anything is worse."""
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
            problems.append("the split no longer meets its limits")
        if a["tasks"]["version"] == b["tasks"]["version"]:
            was = {r["id"]: r for r in a["tasks"]["results"]}
            both = [(was[r["id"]], r) for r in b["tasks"]["results"] if r["id"] in was]
            lost = [r["id"] for p, r in both if p["ok"] and not r["ok"]]
            won = [r["id"] for p, r in both if r["ok"] and not p["ok"]]
            if len(lost) - len(won) > TASKS_LOST:
                problems.append(f"tasks lost: {', '.join(lost)}")
            changed = sum(p["answer"] != r["answer"] for p, r in both)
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


IDLE_NAMES = {
    "wait_ane": "waits for the ANE",
    "handover": "hand-over",
    "encoder": "between encoders",
    "cpu": "waits for the CPU",
    "no_work": "has no work",
    "start": "before the first step",
    "wait_encode": "waits for encoding",
    "between_steps": "between steps",
    "finish": "after the last step",
}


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
                   None: "not judged (no split)"}[q["ok"]]  # fmt: skip
        lines += ["", f"## {m['model']} {m['quant']} ({m['seconds']:.0f} s)", "",
                  f"- Quality: {verdict}"]  # fmt: skip
        if q["numeric"]:
            n = q["numeric"]
            lines.append(f"  - split: top-1 vs {n['top1_reference']} {n['top1']:.4f} "
                         f"(>= {n['limits']['top1']}), vs the GPU alone {n['top1_gpu']:.4f}, "
                         f"close tokens {n['close']:.4f} (>= {n['limits']['close']}), NLL "
                         f"{n['nll_change']:+.4f}")  # fmt: skip
        failed = [r["id"] for r in q["tasks"]["results"] if not r["ok"]]
        lines.append(f"  - tasks: {q['tasks']['passed']}/{q['tasks']['total']}"
                     + (f"; failed: {', '.join(failed)}" if failed else ""))  # fmt: skip
        if busy := m.get("neighbours"):
            lines.append(f"- **Take the times with care**, {describe_neighbours(busy)}")
        g = m["graphs"]
        lines.append(f"- Loaded in {metrics['load']['value']:.1f} s; " + (
            f"{g['framework']} v{g['version']} int{g['weight_bits']}, {g['units']} units on the ANE"
            if g else "GPU alone"))  # fmt: skip
        lines += session_table(metrics)
        lines += [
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
        lines += [
            "",
            "| Time line | Unit | Busy | Idle, by cause |",
            "| :--- | :--- | ---: | :--- |",
        ]
        for key in [k for k in metrics if k.endswith(".busy")]:
            where, unit = key.removesuffix(".busy").rsplit(".", 1)
            prefix = f"{where}.{unit}.idle."
            causes = sorted(((metrics[k]["value"], k.removeprefix(prefix)) for k in metrics
                             if k.startswith(prefix)), reverse=True)  # fmt: skip
            text = ", ".join(f"{IDLE_NAMES[c]} {v:.1%}" for v, c in causes if v >= 0.0005)
            lines.append(f"| {where} | {unit.upper()} | {metrics[key]['value']:.1%} | {text} |")
        for where in [k.removesuffix(".parallel.both") for k in metrics if ".parallel.both" in k]:
            state = {s: metrics[f"{where}.parallel.{s}"]["value"]
                     for s in ("both", "gpu_only", "ane_only", "nothing")}  # fmt: skip
            lines += ["", f"{where}, who computes: both units {state['both']:.1%}, only the GPU "
                      f"{state['gpu_only']:.1%}, only the ANE {state['ane_only']:.1%}, "
                      f"nobody {state['nothing']:.1%}"]  # fmt: skip
        for where, table in m["kernels"].items():
            lines += ["", f"| {where} kernel | Share | FLOPS of peak | Bandwidth of peak |",
                      "| :--- | ---: | ---: | ---: |"]  # fmt: skip
            for k in table[:6]:
                flops = f"{k['flops_fraction']:.0%}" if k["flops"] else ""
                read = f"{k['bandwidth_fraction']:.0%}" if k["bytes"] else ""
                lines.append(f"| {k['name']} | {k['share']:.1%} | {flops} | {read} |")
        off = {k: v for k, v in m["covered"].items() if any(abs(x - 1) > 0.03 for x in v)}
        if off or m["dropped_events"]:
            lines += ["", f"**Time lines do not add up**: {off}, {m['dropped_events']} events lost"]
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
    size, noise = (
        f"{x:{sign}.2f} ms" if ch["unit"] == "ms" else f"{x:{sign}.1%}"
        for x, sign in ((ch["change"], "+"), (ch["noise"], ""))
    )
    return (
        f"{'worse' if ch['worse'] else 'better'}: {ch['name']} "
        f"{ch['old']:.4g} -> {ch['new']:.4g} ({size}, noise {noise})"
    )


def last_record(skip: Path) -> Path:
    records = [p for p in sorted(OUT_DIR.glob("*/eval.json")) if p.parent != skip]
    if not records:
        raise SystemExit(f"no earlier record in {OUT_DIR}")
    return records[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--quick", action="store_true", help="about a minute per model")
    ap.add_argument("--topic", default="")
    ap.add_argument("--against", help="'last' or the eval.json to compare with")
    ap.add_argument("--ane-bits", type=int, choices=(0, 4, 8), default=8)
    ap.add_argument("--framework", default="", help="graphs of this framework only (time lines)")
    ap.add_argument("--probe-args", default="", help="more arguments for sydrix_eval_probe")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    created = dt.datetime.now().astimezone()
    out = OUT_DIR / (created.strftime("%Y%m%d-%H%M%S") + (f"-{args.topic}" if args.topic else ""))
    against = None
    if args.against:
        against = last_record(out) if args.against == "last" else Path(args.against)
        old = json.loads(against.read_text())
    out.mkdir(parents=True)
    if not args.skip_build:
        with (out / "build.log").open("w") as log:
            build_sydrix(log)
            subprocess.run(["cmake", "--preset", "release"], cwd=REPO_ROOT, stdout=log, check=True)
            build = ["cmake", "--build", "--preset", "release", "--target", PROBE.name]
            subprocess.run(build, cwd=REPO_ROOT, stdout=log, check=True)

    env = environment()
    names = [n for n in args.models.split(",") if n]
    chips = list((sydrix_home() / "calib").glob("*/roofline.json"))
    if len(chips) != 1:
        raise SystemExit("run scripts/dev roofline first")
    roofline = json.loads(chips[0].read_text())
    models, broken = [], []
    for name in names:
        try:
            models.append(evaluate(name, args, roofline, out))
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
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
