from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ..node import Node, Usage

#: answers that mean "try again soon": rate limit, gateway errors, overloaded
TEMPORARY = (429, 502, 503, 504, 529)
RETRIES = 3
MAX_PAUSE = 60.0  # seconds; a server that asks for more has its error raised at once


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
    #: whether a request may end in an empty user turn; if not, a trunk that does is warmed from further up
    empty_turns = True
    #: output tokens a warm request asks for
    warm_tokens = 1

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
        """Prefill `node`'s context into the cache and return the usage. Default: a generation of `warm_tokens`."""
        c = await self.generate(node, max_tokens=self.warm_tokens, temperature=0.0, stop=None)
        return c.usage

    async def aclose(self) -> None:
        pass


def _retry_after(value: str) -> float:
    """Seconds a `retry-after` header asks for: it holds a number of seconds or a date, which is always GMT."""
    try:
        return float(value)  # some gateways send fractions
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(value).replace(tzinfo=timezone.utc).timestamp() - time.time()
    except ValueError:
        return 0.0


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
        """POST `body`; a temporary error or a refused connection is sent again up to RETRIES times."""
        http = self._client()
        for attempt in range(RETRIES):
            pause = 2**attempt * random.uniform(1, 1.5)  # random, so parallel branches do not come back together
            try:
                r = await http.post(url, json=body)
            except httpx.ConnectError:
                pass
            else:
                if r.status_code not in TEMPORARY:
                    return r
                pause = max(pause, _retry_after(r.headers.get("retry-after", "")))
                if pause > MAX_PAUSE:
                    return r
            await asyncio.sleep(pause)
        return await http.post(url, json=body)

    async def aclose(self) -> None:
        await self._client().aclose()
