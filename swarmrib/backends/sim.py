"""A simulated prefix-cache server, for tests and for measuring schedules offline.

It behaves like a radix prefix cache (SGLang, llama.cpp, Strata): a request is
served from cache up to the longest prefix of an earlier *finished* request
still resident, and the cache evicts least-recently-used entries beyond
`capacity_chars`. Requests in flight at the same time do not share work, which
is the situation that makes warming a trunk before fanning out worth it.
Token counts are characters divided by `chars_per_token`.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable

from ..node import Node, Usage
from .base import Backend, Completion


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class SimBackend(Backend):
    name = "sim"

    def __init__(
        self,
        *,
        concurrency: int = 8,
        capacity_chars: int = 10_000_000,
        chars_per_token: int = 4,
        latency: float = 0.0,
        reply: Callable[[Node, int], str] | None = None,
        min_warm_chars: int = 0,
    ):
        self.concurrency = concurrency
        self.capacity_chars = capacity_chars
        self.chars_per_token = chars_per_token
        self.latency = latency
        self.min_warm_chars = min_warm_chars
        self._reply = reply
        self._cache: OrderedDict[str, None] = OrderedDict()
        self._calls = 0

    def _serialize(self, node: Node) -> str:
        return "".join(f"<{m['role']}>{m['content']}" for m in node.messages())

    def _lookup(self, prompt: str) -> int:
        best, key = 0, None
        for k in self._cache:
            n = _common_prefix(k, prompt)
            if n > best:
                best, key = n, k
        if key is not None:
            self._cache.move_to_end(key)
        return best

    def _insert(self, text: str) -> None:
        # a longer entry covers every prefix of it: keep that one, or drop the entries this one covers
        cover = next((k for k in self._cache if k.startswith(text)), None)
        if cover is not None:
            self._cache.move_to_end(cover)
            return
        for k in [k for k in self._cache if text.startswith(k)]:
            del self._cache[k]
        self._cache[text] = None
        while sum(len(k) for k in self._cache) > self.capacity_chars and len(self._cache) > 1:
            self._cache.popitem(last=False)

    async def generate(self, node: Node, *, max_tokens: int, temperature: float, stop: list[str] | None) -> Completion:
        prompt = self._serialize(node)
        cached = self._lookup(prompt)
        self._calls += 1
        seed = self._calls
        t0 = time.monotonic()
        if self.latency:
            await asyncio.sleep(self.latency)
        if self._reply is not None:
            text = self._reply(node, seed)
        else:
            digest = hashlib.sha256(f"{node.id}:{seed}".encode()).hexdigest()
            text = f"reply-{digest[:8]} " * max(1, min(max_tokens, 8) // 2)
        text = text[: max_tokens * self.chars_per_token]
        self._insert(prompt + (text if node.open_turn else f"<assistant>{text}"))
        cpt = self.chars_per_token
        usage = Usage(
            prompt_tokens=len(prompt) // cpt,
            cached_tokens=cached // cpt,
            output_tokens=len(text) // cpt,
            seconds=time.monotonic() - t0,
        )
        return Completion(text=text, usage=usage, finish="stop")
