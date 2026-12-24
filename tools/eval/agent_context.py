"""The conversation of an agent, shortened as pi 1.9 does it when it gets too long.

What came first is replaced by a summary that the model writes itself, the latest messages stay as
they are. The sizes are those of configs/pi, so that an evaluation meets a full context just when
the user of pi would.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

Json = dict[str, Any]
Ask = Callable[[Json], Json]

PI = Path(__file__).resolve().parents[2] / "configs" / "pi"
RESULT_CHARS = 2000  # of a tool's result, in what is to be summarized
SUMMARIZER = """You write summaries of conversations between a user and a coding assistant. Do not \
continue the conversation and do not answer anything in it. Reply with the summary alone."""
REQUEST = """That was the first part of a conversation that is still going on. The assistant will \
go on with your summary in its place, followed by the latest messages, which you do not see.

Write these three sections, short, and only what is said above:

## Original request
What the user wants, with every condition.

## Progress so far
- What was done and decided, with the paths of files.

## Needed to go on
- Facts, results and open problems that the later work depends on."""


def limits(model: str) -> Json:
    """The context, the longest reply, and when and how far to shorten, as pi has them."""
    models = json.loads((PI / "models.json").read_text(encoding="utf-8"))
    settings = json.loads((PI / "settings.json").read_text(encoding="utf-8"))
    entry = next(m for m in models["providers"]["sydrix"]["models"] if m["id"] == model)
    budget = settings["compaction"]["modelOverrides"][f"sydrix/{model}"]
    return {"context": entry["contextWindow"], "reply": entry["maxTokens"],
            "shorten_at": entry["contextWindow"] - budget["reserveTokens"],
            "keep": budget["keepRecentTokens"]}  # fmt: skip


def estimate(message: Json) -> int:
    """Tokens, roughly, as pi counts what the server has not counted yet."""
    text = message.get("content") or ""
    for call in message.get("tool_calls") or []:
        text += call["function"]["name"] + call["function"]["arguments"]
    return len(text + (message.get("reasoning_content") or "")) // 4 + 1


def as_text(messages: list[Json]) -> str:
    """The conversation as something to read, not to go on with."""
    out = []
    for m in messages:
        text = m.get("content") or ""
        if m["role"] == "tool" and len(text) > RESULT_CHARS:
            text = f"{text[:RESULT_CHARS]}\n[... {len(text) - RESULT_CHARS} more characters]"
        if text:
            out.append(f"[{m['role']}]: {text}")
        out += [f"[assistant calls]: {c['function']['name']}({c['function']['arguments']})"
                for c in m.get("tool_calls") or []]  # fmt: skip
    return "\n\n".join(out)


class Context:
    """What the model gets (`messages`), and everything that was said (`log`)."""

    def __init__(self, system: str, prompt: str) -> None:
        self.messages: list[Json] = [{"role": "system", "content": system},
                                     {"role": "user", "content": prompt}]  # fmt: skip
        self.log = list(self.messages)
        self._summary = ""
        self._counted = 0  # tokens that the server has counted, for the first `_known` messages
        self._known = 0

    def add(self, message: Json, usage: Json | None = None) -> None:
        self.messages.append(message)
        self.log.append(message)
        if usage:
            self._counted = usage["prompt_tokens"] + usage["completion_tokens"]
            self._known = len(self.messages)

    def drop_last(self) -> None:
        """Forgets the last message, which stays in the log."""
        self.messages.pop()
        self._counted = self._known = 0

    def size(self) -> int:
        return self._counted + sum(estimate(m) for m in self.messages[self._known :])

    def _cut(self, keep: int) -> int:
        """The first message to keep: an assistant's, so that no result is without its call."""
        starts = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"]
        size = 0
        for i in range(len(self.messages) - 1, 0, -1):
            size += estimate(self.messages[i])
            if size >= keep:
                return next((s for s in starts if s >= i), starts[-1] if starts else 0)
        return 0

    def shorten(self, ask: Ask, keep: int) -> Json | None:
        """Replaces what came before the latest `keep` tokens; None if that was nothing new or the
        summary failed. Otherwise the reply with the summary."""
        cut = self._cut(keep)
        early = self.messages[2 if self._summary else 1 : cut]
        if not any(m["role"] == "assistant" for m in early):
            return None
        reply = ask({"messages": [
            {"role": "system", "content": SUMMARIZER},
            {"role": "user", "content": f"# Conversation\n{as_text(early)}\n\n# Task\n{REQUEST}"},
        ]})  # fmt: skip
        text = (reply["message"].get("content") or "").strip()
        if not text or reply["finish"] == "length":
            return None
        self._summary = f"{self._summary}\n\n---\n\n{text}" if self._summary else text
        said = (
            f"The conversation up to here, as a summary:\n\n<summary>\n{self._summary}\n</summary>"
        )
        self.messages = [self.messages[0], {"role": "user", "content": said}, *self.messages[cut:]]
        self._counted = self._known = 0
        self.log.append({"role": "summary", "content": text})
        return reply
