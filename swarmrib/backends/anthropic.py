"""Anthropic Messages API with explicit prompt-cache breakpoints.

Each node becomes one content block, so a node is also a place a cache
breakpoint can sit. A request carries at most four breakpoints:

- the last block of the request itself, so a later fork of this context hits, and
- the deepest branch points on its path (nodes with two or more live children),
  so every sibling reads the shared trunk instead of writing its own copy.

Cache entries live for `ttl` ("5m" or "1h") and every hit restarts the timer,
so `keepalive()` keeps a trunk warm with one-token requests and `Tree.gc()`
lets dead subtrees expire.

An open assistant turn is sent as an assistant prefill. The API rejects
trailing whitespace in a prefill, so it is stripped from the sent text. A fork
sends that whitespace, so the span before the prefill gets a breakpoint too.
Some newer models do not accept prefills at all; the API error is surfaced.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from ..node import Node, Usage
from .base import Completion, HttpBackend

API = "https://api.anthropic.com/v1/messages"
MAX_BREAKPOINTS = 4


class AnthropicBackend(HttpBackend):
    name = "anthropic"
    min_warm_chars = 8000  # below ~2K tokens the API does not cache at all
    empty_turns = False

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        ttl: str = "5m",
        concurrency: int = 8,
        url: str = API,
        timeout: float = 600.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if ttl not in ("5m", "1h"):
            raise ValueError("ttl must be '5m' or '1h'")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("AnthropicBackend needs api_key= or ANTHROPIC_API_KEY")
        self.model = model
        self.ttl = ttl
        self.concurrency = concurrency
        self.url = url
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        super().__init__(headers=headers, timeout=timeout, transport=transport)

    @staticmethod
    def _spans(node: Node) -> list[Node]:
        spans = [n for n in node.path() if n.text]
        if node.open_turn:
            while spans and spans[-1].role == "assistant" and spans[-1].text.isspace():
                spans.pop()
        return spans

    def breakpoints(self, node: Node) -> set[str]:
        """Node ids that get `cache_control`: the request node plus the deepest branch points.

        An open turn that ends in whitespace adds the span before it."""
        return self._marks(self._spans(node))

    @staticmethod
    def _marks(path: list[Node]) -> set[str]:
        marks: list[str] = [path[-1].id] if path else []
        stripped = bool(path) and path[-1].partial and path[-1].text[-1:].isspace()
        for n in reversed(path[:-1]):
            if len(marks) >= MAX_BREAKPOINTS:
                break
            if len(n.children()) >= 2 or (stripped and n is path[-2]):
                marks.append(n.id)
        return set(marks)

    def payload(self, node: Node, *, max_tokens: int, temperature: float, stop: list[str] | None) -> dict[str, Any]:
        # empty text is not sent, and a turn without any would let the assistant's turns around it run together
        turns = [m for m in node.messages() if m["content"] or m["role"] == "user"]
        for turn, after in zip(turns, [*turns[1:], None]):
            if not turn["content"] and (after is None or after["role"] == "assistant"):
                raise ValueError(f"{node!r} has an empty user turn: Anthropic does not accept one, add text to it")
        spans = self._spans(node)
        marks = self._marks(spans)
        cc = {"type": "ephemeral", "ttl": self.ttl}
        system: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []
        leading = True
        for i, n in enumerate(spans):
            text = n.text
            last = i == len(spans) - 1
            if last and node.open_turn and n.role == "assistant":
                text = text.rstrip()
            block: dict[str, Any] = {"type": "text", "text": text}
            if n.id in marks:
                block["cache_control"] = cc
            if n.role == "system" and leading:
                system.append(block)
                continue
            leading = False
            role = n.role
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": role, "content": [block]})
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        # Claude 4.7 and later reject non-default sampling parameters.
        if not self.model.startswith(
            ("claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-haiku-5", "claude-sonnet-5", "claude-mythos-", "claude-fable-")
        ):
            body["temperature"] = temperature
        if system:
            body["system"] = system
        if stop:
            body["stop_sequences"] = stop
        return body

    async def generate(self, node: Node, *, max_tokens: int, temperature: float, stop: list[str] | None) -> Completion:
        body = self.payload(node, max_tokens=max_tokens, temperature=temperature, stop=stop)
        t0 = time.monotonic()
        r = await self._post(self.url, body)
        if not r.is_success:
            raise RuntimeError(f"Anthropic answered {r.status_code}: {r.text[:500]}")
        data = r.json()
        u = data.get("usage") or {}
        read = int(u.get("cache_read_input_tokens") or 0)
        write = int(u.get("cache_creation_input_tokens") or 0)
        usage = Usage(
            prompt_tokens=int(u.get("input_tokens") or 0) + read + write,
            cached_tokens=read,
            cache_write_tokens=write,
            output_tokens=int(u.get("output_tokens") or 0),
            seconds=time.monotonic() - t0,
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return Completion(text=text, usage=usage, finish=data.get("stop_reason") or "", raw=data)
