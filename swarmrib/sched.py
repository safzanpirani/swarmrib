"""Cache-aware generation over many branches of one context tree.

`gen()` groups requests by the trunk they share and walks the groups depth
first. On a serial server that keeps siblings next to each other, so the
shared prefix is still resident when the next sibling runs. On a parallel
server it prefills each shared trunk once (`warm`) before its branches fan
out together; otherwise every concurrent branch misses the cache and pays for
the trunk itself, because servers do not share work between requests that
are in flight at the same time.
"""

from __future__ import annotations

import asyncio
import time
import warnings
from collections.abc import Coroutine, Iterable
from typing import Any

from .backends.base import Backend
from .node import Node

Request = tuple[Node, int]  # (node, output slot)


async def _parallel(jobs: Iterable[Coroutine[Any, Any, Any]]) -> None:
    # gather alone leaves siblings issuing requests after their caller fails.
    tasks = [asyncio.create_task(job) for job in jobs]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _backend(nodes: list[Node], backend: Backend | None) -> Backend:
    b = backend or nodes[0].tree.backend
    if b is None:
        raise ValueError("no backend: pass backend= or create the tree with ctx(..., backend=...)")
    return b


def _check(node: Node) -> None:
    last = node.messages()
    if not any(msg["role"] == "user" for msg in last):
        raise ValueError(f"{node!r}: add a user turn before generating")
    if last[-1]["role"] == "assistant" and not node.open_turn:
        raise ValueError(f"{node!r} ends in a finished assistant turn: add a user turn, or rewind() to reopen it")


def _warmable(node: Node, b: Backend) -> Node | None:
    """Nearest ancestor-or-self whose context is a valid request on its own."""
    n: Node | None = node
    while n is not None:
        msgs = n.messages()
        # not every server takes a user turn without text, but it is a place to fork from
        asks = n.role == "user" and (b.empty_turns or msgs[-1]["content"].strip())
        if asks or ((n.open_turn or n.role == "system") and any(msg["role"] == "user" for msg in msgs)):
            return n
        n = n.parent
    return None


async def warm(node: Node, *, backend: Backend | None = None, kind: str = "warm") -> Node | None:
    """Prefill `node`'s context (or its nearest valid ancestor) into the server's cache."""
    b = _backend([node], backend)
    target = _warmable(node, b)
    if target is None:
        return None
    log = target.tree.events
    rid = log.request_start(kind, target) if log is not None else 0
    try:
        usage = await b.warm(target)
    except BaseException as exc:
        if log is not None:
            log.request_end(rid, kind, target, usage=None, error=repr(exc))
        raise
    if log is not None:
        log.request_end(rid, kind, target, usage=usage)
    if target.tree.ledger is not None:
        target.tree.ledger.record(kind, target.id, usage)
    return target


async def gen(
    nodes: Node | Iterable[Node],
    *,
    n: int = 1,
    max_tokens: int = 512,
    temperature: float = 0.8,
    stop: list[str] | None = None,
    backend: Backend | None = None,
    concurrency: int | None = None,
    warm_trunks: bool = True,
) -> list[Node]:
    """Generate one assistant continuation per node (n per node), cache-aware.

    Returns the new nodes in input order: for each input node, its n results.
    A result is a child of its input node; for an open assistant turn it
    continues that turn, otherwise it is a new assistant turn.
    """
    inputs = [nodes] if isinstance(nodes, Node) else list(nodes)
    if not inputs:
        return []
    if n < 1:
        raise ValueError("n must be positive")
    for node in inputs:
        if node.tree is not inputs[0].tree:
            raise ValueError("gen requires nodes from one tree")
        _check(node)
    b = _backend(inputs, backend)
    limit = b.concurrency if concurrency is None else concurrency
    if limit < 1:
        raise ValueError("concurrency must be positive")
    sem = asyncio.Semaphore(limit)
    requests: list[Request] = [(node, slot) for i, node in enumerate(inputs) for slot in range(i * n, i * n + n)]
    out: list[Node | None] = [None] * len(requests)
    paths = {node.id: node.path() for node in dict.fromkeys(inputs)}
    live = {node.id for node in inputs if node.alive}

    log = inputs[0].tree.events

    async def one(node: Node, slot: int) -> None:
        async with sem:
            rid = log.request_start("gen", node) if log is not None else 0
            try:
                c = await b.generate(node, max_tokens=max_tokens, temperature=temperature, stop=stop)
                # appending revives the path; a node collected during the request stays collected
                dead = next((p for p in paths[node.id] if not p.alive), None) if node.id in live else None
                child = node.assistant(c.text)
                if dead is not None:
                    node.tree.gc([dead])
                child.usage = c.usage
                child.meta["finish"] = c.finish
            except BaseException as exc:
                if log is not None:
                    log.request_end(rid, "gen", node, usage=None, error=repr(exc))
                raise
        if log is not None:
            log.request_end(rid, "gen", node, usage=c.usage, child=child)
        if node.tree.ledger is not None:
            node.tree.ledger.record("gen", node.id, c.usage)
        out[slot] = child

    async def run(group: list[Request], depth: int, warmed: Node | None = None) -> None:
        # extend the shared trunk as far as every request in the group agrees
        first = paths[group[0][0].id]
        d = depth
        while d < len(first) and all(len(paths[r[0].id]) > d and paths[r[0].id][d] is first[d] for r in group):
            d += 1
        trunk = first[d - 1]
        if limit > 1 and warm_trunks and len(group) > 1:
            target = _warmable(trunk, b)
            if target is not None and target is not warmed and target.chars() >= b.min_warm_chars:
                async with sem:
                    warmed = await warm(target, backend=b)
        # requests ending exactly at the trunk run as single-request groups; the rest
        # split by the next node on their path, in first-seen order
        buckets: dict[str, list[Request]] = {}
        here: list[Request] = []
        for r in group:
            p = paths[r[0].id]
            if len(p) == d:
                here.append(r)
            else:
                buckets.setdefault(p[d].id, []).append(r)

        def jobs():
            for r in here:
                yield one(*r)
            for g in buckets.values():
                yield run(g, d + 1, warmed) if len(g) > 1 else one(*g[0])

        if limit == 1:
            for job in jobs():
                await job
        else:
            await _parallel(jobs())

    await run(requests, 0)
    return [n_ for n_ in out if n_ is not None]


def keepalive(nodes: Iterable[Node], *, every: float = 270.0, backend: Backend | None = None) -> asyncio.Task[None]:
    """Re-touch live nodes every `every` seconds so TTL caches (Anthropic) do not expire them.

    Collected nodes (`Tree.gc`) are skipped and the task ends once none are left.
    Cancel the returned task to stop. Each touch is a one-token request that reads the cache.
    A touch that fails is reported as a warning and tried again next time."""
    if every <= 0:
        raise ValueError("every must be positive")
    targets = list(dict.fromkeys(nodes))
    for t in targets:
        if _backend([t], backend).concurrency < 1:
            raise ValueError("concurrency must be positive")
    limits: dict[int, asyncio.Semaphore] = {}

    async def touch(node: Node) -> None:
        b = _backend([node], backend)
        if id(b) not in limits:
            limits[id(b)] = asyncio.Semaphore(b.concurrency)
        async with limits[id(b)]:
            if node.alive:
                try:
                    await warm(node, backend=b, kind="keepalive")
                except Exception as exc:  # noqa: BLE001 - one lost touch must not end the others
                    warnings.warn(f"keepalive of {node!r} failed, next try in {every:g} s: {exc!r}")

    async def loop() -> None:
        delay = every
        while any(t.alive for t in targets):
            await asyncio.sleep(delay)
            t0 = time.monotonic()
            # replies of one trunk share its cache entry: touch it once
            trunks = dict.fromkeys(_warmable(t, _backend([t], backend)) for t in targets if t.alive)
            await _parallel(touch(t) for t in trunks if t is not None)
            delay = max(0.0, every - (time.monotonic() - t0))

    return asyncio.create_task(loop())
