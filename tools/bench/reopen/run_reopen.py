"""What it takes to go on with a conversation that is no longer in memory (ADR-009).

A real `sydrix serve --session-cache` answers a conversation of about --tokens tokens and writes it
to disk. Then the next message of the user arrives, in one of three ways:

  kept       the state is still in memory: the best there is
  restarted  the server was stopped and started again in between
  switched   another conversation has taken the place of the first one in between

A round measures them one after another with the same stored conversation, from the request to the
first piece of the answer, with a server that has its model loaded. No server is idle for long
enough in between to store the message itself. Every round begins with an empty cache. Pass: the
answers are the same in all of them, letter by letter, and in the last two the first piece comes
within --limit seconds.

The files are in a temporary $SYDRIX_HOME, whose models, calibration and registry are links to the
real ones: conversations that the user has stored are neither read nor changed.

Usage: scripts/dev reopen [--model qwen3.5-4b] [--tokens 10000] [--repeats 3] [--bin PATH]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[1] / "stress"),
]

from common import REPO_ROOT, build_sydrix, git_revision, gpu_lock, sydrix_home  # noqa: E402
from observe import MemorySampler, stop_process  # noqa: E402

Json = dict[str, Any]

ARMS = ("kept", "restarted", "switched")
TEXTS = REPO_ROOT / "tests" / "golden" / "texts"
CORPUS = REPO_ROOT / "tools" / "eval" / "corpus"
START_TIMEOUT_S = 120.0
# The server writes a conversation after 2 s without a request.
STORED_TIMEOUT_S = 6.0
POLL_S = 0.05
CHARS_PER_TOKEN = 3.0  # of the texts below, roughly; the server says how many there really are
ASKS = "Name the main point of this text in one short sentence."
NEXT = "Now say in one short sentence which of all these texts was the longest."


def pieces(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def conversation(texts: list[str], tokens: int) -> list[Json]:
    """Turns of about 700 tokens each, with replies that are given, up to about `tokens`; the last
    message is the user's."""
    messages: list[Json] = [{"role": "system", "content": "You are a brief assistant."}]
    left = int(tokens * CHARS_PER_TOKEN)
    for part in pieces("\n\n".join(texts), 2000):
        messages.append({"role": "user", "content": f"{part}\n\n{ASKS}"})
        left -= len(part)
        if left <= 0:
            return messages
        messages.append({"role": "assistant", "content": "It explains one part of the project."})
    raise SystemExit(f"the texts are too short for {tokens} tokens")


@contextlib.contextmanager
def private_home() -> Iterator[Path]:
    """A temporary $SYDRIX_HOME with a cache of its own and links to everything else."""
    with tempfile.TemporaryDirectory(prefix="sydrix-reopen-") as tmp:
        home = Path(tmp)
        for entry in sydrix_home().iterdir():
            if entry.name != "cache":
                (home / entry.name).symlink_to(entry)
        yield home


def stored(home: Path) -> Json:
    """What the cache in `home` holds: conversations that an index names, and bytes of all files."""
    root = home / "cache" / "sessions"
    indexes = sorted(root.glob("s-*/index.json"))
    files = [p.stat() for p in root.glob("s-*/*") if p.is_file()]
    return {
        "conversations": len(indexes),
        "bytes": sum(s.st_size for s in files),
        "stamp": max((s.st_mtime_ns for s in files), default=0),
    }


class Server:
    """`sydrix serve` with its model loaded."""

    def __init__(self, binary: Path, home: Path, model: str, log: Path) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cmd = [str(binary), "serve", model, "--session-cache", "--port", str(self.port)]
        self._log = log.open("a")
        self._home = home
        env = {**os.environ, "SYDRIX_HOME": str(home)}
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log, stderr=self._log)

    def __enter__(self) -> Server:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline and self.proc.poll() is None:
            with contextlib.suppress(urllib.error.URLError, OSError):
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1).read()
                return self
            time.sleep(0.05)
        self.__exit__()
        raise SystemExit(f"the server did not start; see {self._log.name}")

    def __exit__(self, *_: object) -> None:
        stop_process(self.proc)
        self._log.close()

    def ask(self, messages: list[Json], max_tokens: int) -> Json:
        """The answer, the time to its first piece, and what of the prompt came from a cache."""
        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "enable_thinking": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        text, first, usage = "", None, {}
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise SystemExit(f"the server failed: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    if piece := choice["delta"].get("content"):
                        first = first or time.monotonic()
                        text += piece
        if first is None:
            raise SystemExit("the server gave an empty answer")
        return {
            "text": text,
            "first_s": round(first - started, 3),
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        }

    def wait_until_stored(self) -> Json:
        """Until a conversation is in the cache and nothing changes any more, or says that none is.
        With how much memory the process took for it, in MB."""
        sampler = MemorySampler(self.proc.pid)
        deadline = time.monotonic() + STORED_TIMEOUT_S
        last, since, began = stored(self._home), time.monotonic(), None
        while time.monotonic() < deadline:
            time.sleep(POLL_S)
            now = stored(self._home)
            if now != last:
                began = began or time.time()
                last, since = now, time.monotonic()
            elif now["conversations"] > 0 and time.monotonic() - since > 0.5:
                break
        sampler.stop()
        extra = None
        if began:
            # Not from the first sample on: after an answer the process gives memory back.
            before = [mb for t, mb, _ in sampler.samples if t < began - 2 * POLL_S]
            after = [mb for t, mb, _ in sampler.samples if t >= began - 2 * POLL_S]
            if before and after:
                extra = round(max(after) - before[-1], 1)
        return {"stored": began is not None, "bytes": last["bytes"], "extra_mb": extra}


def measure(binary: Path, model: str, tokens: int, max_tokens: int, log: Path) -> list[Json]:
    """One round: a run for every arm."""
    texts = [p.read_text() for p in sorted(TEXTS.glob("*.txt"))]
    other = [p.read_text() for p in sorted((CORPUS / "docs").rglob("*.md"))]
    first = conversation(texts, tokens)
    reopened: Json = {}
    with private_home() as home:
        with Server(binary, home, model, log) as server:
            begun = server.ask(first, max_tokens)
            saved = server.wait_until_stored()
            again = [*first, {"role": "assistant", "content": begun["text"]}]
            again.append({"role": "user", "content": NEXT})
            reopened["kept"] = server.ask(again, max_tokens)
        with Server(binary, home, model, log) as server:
            reopened["restarted"] = server.ask(again, max_tokens)
            server.ask(conversation(other, tokens // 3), max_tokens)
            reopened["switched"] = server.ask(again, max_tokens)
    return [{"arm": a, "begun": begun, "saved": saved, "reopened": reopened[a]} for a in ARMS]


def verdict(runs: list[Json], limit: float) -> Json:
    """Whether every run says the same, and those from disk are quick enough."""
    answers = {(r["begun"]["text"], r["reopened"]["text"]) for r in runs}
    slow = [
        r["reopened"]["first_s"]
        for r in runs
        if r["arm"] != "kept" and r["reopened"]["first_s"] > limit
    ]
    return {
        "same_answers": len(answers) == 1,
        "quick": not slow,
        "passed": len(answers) == 1 and not slow,
    }


def table(runs: list[Json]) -> str:
    lines = [f"{'':10} {'first piece, s':>24} {'from cache':>16} {'on disk':>10} {'extra':>9}"]
    for arm in ARMS:
        own = [r for r in runs if r["arm"] == arm]
        if not own:
            continue
        seconds = [r["reopened"]["first_s"] for r in own]
        spread = f"{statistics.median(seconds):.2f} ({min(seconds):.2f}-{max(seconds):.2f})"
        last = own[-1]
        cached = f"{last['reopened']['cached_tokens']} of {last['reopened']['prompt_tokens']}"
        size = f"{max(r['saved']['bytes'] for r in own) / 1e6:.0f} MB"
        extra = f"{max(r['saved']['extra_mb'] or 0 for r in own):.1f} MB"
        lines.append(f"{arm:10} {spread:>24} {cached:>16} {size:>10} {extra:>9}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--tokens", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--limit", type=float, default=1.0)
    parser.add_argument("--bin", type=Path, help="another sydrix than the one built from here")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / ".scratch" / "reopen")
    args = parser.parse_args()
    binary = args.bin or build_sydrix()
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "serve.log"
    log.unlink(missing_ok=True)
    runs: list[Json] = []
    with gpu_lock():
        for i in range(args.repeats):
            for run in measure(binary, args.model, args.tokens, args.max_tokens, log):
                runs.append(run)
                r = run["reopened"]
                print(
                    f"{i + 1} {run['arm']:10} {r['first_s']:.2f} s, {r['cached_tokens']} of "
                    f"{r['prompt_tokens']} tokens cached",
                    flush=True,
                )
    revision, dirty = git_revision()
    result = verdict(runs, args.limit)
    report = {
        "model": args.model,
        "binary": str(binary),
        "revision": revision,
        "dirty": dirty,
        "limit_s": args.limit,
        **result,
        "runs": runs,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\n{table(runs)}\n")
    print(f"answers {'the same' if result['same_answers'] else 'DIFFER'}; ", end="")
    print("PASS" if result["passed"] else "FAIL", f"({args.out / 'report.json'})")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
