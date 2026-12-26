from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..node import Node, Usage


@dataclass
class Completion:
    text: str
    usage: Usage
    finish: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class Backend:
    """An inference server seen through one question: send this context, get text back.

    `concurrency` is how many requests the scheduler may keep in flight. A serial
    server (one slot) gets requests in depth-first order so siblings reuse the
    prefix that is still resident; a parallel server gets each shared trunk
    prefilled once (`warm`) before its branches fan out together.
    """

    name = "backend"
    concurrency = 1
    #: rough prompt size (in characters) below which warming a trunk is not worth a request
    min_warm_chars = 4000

    async def generate(
        self,
        node: Node,
        *,
        max_tokens: int,
        temperature: float,
        stop: list[str] | None,
    ) -> Completion:
        raise NotImplementedError

    async def warm(self, node: Node) -> Usage:
        """Prefill `node`'s context into the cache and return the usage. Default: a 1-token generation."""
        c = await self.generate(node, max_tokens=1, temperature=0.0, stop=None)
        return c.usage

    async def aclose(self) -> None:
        pass


class HttpBackend(Backend):
    """A backend that talks HTTP. The keyword arguments go to `httpx.AsyncClient`."""

    def __init__(self, **options: Any):
        self._options = options
        self._http = httpx.AsyncClient(**options)
        self._loop: asyncio.AbstractEventLoop | None = None

    def _client(self) -> httpx.AsyncClient:
        # Open connections belong to the loop they were made in, and every asyncio.run() is a new loop.
        loop = asyncio.get_running_loop()
        if self._loop not in (None, loop):
            self._http = httpx.AsyncClient(**self._options)
        self._loop = loop
        return self._http

    async def _post(self, url: str, body: dict[str, Any]) -> httpx.Response:
        return await self._client().post(url, json=body)

    async def aclose(self) -> None:
        await self._client().aclose()
