"""Pure state for viewers: fold a swarmrib event stream into nodes, requests and totals.

Servers report how many prompt tokens came from cache, not which ones. The model
maps that count onto the request's context path in proportion to characters:
ancestors that fall inside the cached share count as reused, the node that
straddles the boundary as partly reused, and the rest as recomputed. The split
is an estimate (tokenizers and chat templates are not uniform), and viewers
label it as one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NodeInfo:
    id: str
    parent: str | None
    role: str
    partial: bool
    chars: int
    text: str
    trunc: bool
    t: float
    children: list[str] = field(default_factory=list)
    alive: bool = True
    score: float | None = None
    made_by: int | None = None  # rid of the gen request that produced this node
    reused: int = 0  # requests that served this whole span from cache
    partly: int = 0  # requests whose cache boundary fell inside this span
    recomputed: int = 0  # requests that prefilled this span fresh
    in_flight: int = 0  # requests running with this node as their context


@dataclass
class Request:
    rid: int
    kind: str
    node: str
    t0: float
    t1: float | None = None
    child: str | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None
    #: per path node id: "reused" | "partly" | "fresh" (filled on req_end)
    split: dict[str, str] = field(default_factory=dict)

    @property
    def hit(self) -> float | None:
        if not self.usage or not self.usage.get("prompt_tokens"):
            return None
        return self.usage.get("cached_tokens", 0) / self.usage["prompt_tokens"]


@dataclass
class Totals:
    requests: int = 0
    errors: int = 0
    prompt: int = 0
    cached: int = 0
    written: int = 0
    output: int = 0
    seconds: float = 0.0

    @property
    def fresh(self) -> int:
        return self.prompt - self.cached

    @property
    def hit(self) -> float:
        return self.cached / self.prompt if self.prompt else 0.0


class RunModel:
    def __init__(self) -> None:
        self.backend: str | None = None
        self.model: str | None = None
        self.t0: float | None = None
        self.t_last: float | None = None
        self.nodes: dict[str, NodeInfo] = {}
        self.order: list[str] = []
        self.root: str | None = None
        self.requests: dict[int, Request] = {}
        self.finished: list[int] = []
        self.totals: dict[str, Totals] = {}
        #: node ids touched since the last `take_dirty()`
        self._dirty: set[str] = set()
        self.new_nodes: list[str] = []
        self._pending: dict[str, list[dict[str, Any]]] = {}

    # -- folding ------------------------------------------------------------

    def feed_lines(self, lines: list[str] | list[bytes]) -> int:
        n = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            self.apply(ev)
            n += 1
        return n

    def apply(self, ev: dict[str, Any]) -> None:
        kind = ev.get("ev")
        t = ev.get("t", 0.0)
        if kind == "run" and self.t0 is not None:
            # An append-only file can contain multiple runs with the same request ids.
            self.__init__()
        if self.t0 is None:
            self.t0 = t
        self.t_last = t
        if kind == "run":
            self.backend, self.model = ev.get("backend"), ev.get("model")
        elif kind == "node":
            self._node(ev, t)
        elif kind == "req_start":
            if ev["rid"] in self.requests:
                return
            r = Request(rid=ev["rid"], kind=ev["kind"], node=ev["node"], t0=t)
            self.requests[r.rid] = r
            self._on_node(r.node, ev)
        elif kind == "req_end":
            self._req_end(ev, t)
        elif kind in ("score", "revive"):
            self._on_node(ev["id"], ev)
        elif kind == "gc":
            for nid in ev["ids"]:
                self._on_node(nid, ev)

    def _on_node(self, nid: str, ev: dict[str, Any]) -> None:
        # Requests count immediately, even when their node or an ancestor arrives late.
        n = self.nodes.get(nid)
        if n is None:
            self._pending.setdefault(nid, []).append(ev)
            return
        kind = ev["ev"]
        if kind == "node":
            self._node(ev, ev.get("t", 0.0))
            return
        if kind == "req_start":
            if self.requests[ev["rid"]].t1 is None:
                n.in_flight += 1
        elif kind == "req_end":
            r = self.requests[ev["rid"]]
            if nid == r.node:
                self._attribute(r)
            else:
                n.made_by = r.rid
        elif kind == "score":
            n.score = ev["score"]
        else:
            n.alive = kind == "revive"
        self._dirty.add(nid)

    def _node(self, ev: dict[str, Any], t: float) -> None:
        if ev["id"] in self.nodes:
            return
        if ev.get("parent") is not None and ev["parent"] not in self.nodes:
            self._pending.setdefault(ev["parent"], []).append(ev)
            return
        n = NodeInfo(
            id=ev["id"],
            parent=ev.get("parent"),
            role=ev["role"],
            partial=ev.get("partial", False),
            chars=ev.get("chars", len(ev.get("text", ""))),
            text=ev.get("text", ""),
            trunc=ev.get("trunc", False),
            t=t,
        )
        self.nodes[n.id] = n
        self.order.append(n.id)
        self.new_nodes.append(n.id)
        if n.parent is None:
            self.root = n.id
        elif n.parent in self.nodes:
            self.nodes[n.parent].children.append(n.id)
        for waiting in self._pending.pop(n.id, ()):
            self._on_node(n.id, waiting)

    def _req_end(self, ev: dict[str, Any], t: float) -> None:
        r = self.requests.get(ev["rid"])
        if r is None:
            r = Request(rid=ev["rid"], kind=ev["kind"], node=ev["node"], t0=t)
            self.requests[r.rid] = r
        elif r.t1 is not None:
            return
        elif r.node in self.nodes:
            self.nodes[r.node].in_flight -= 1
            self._dirty.add(r.node)
        r.t1, r.child, r.usage, r.error = t, ev.get("child"), ev.get("usage"), ev.get("error")
        self.finished.append(r.rid)
        tot = self.totals.setdefault(r.kind, Totals())
        tot.requests += 1
        if r.error:
            tot.errors += 1
        if r.usage:
            tot.prompt += r.usage.get("prompt_tokens", 0)
            tot.cached += r.usage.get("cached_tokens", 0)
            tot.written += r.usage.get("cache_write_tokens", 0)
            tot.output += r.usage.get("output_tokens", 0)
            tot.seconds += r.usage.get("seconds", 0.0)
            self._on_node(r.node, ev)
        if r.child:
            self._on_node(r.child, ev)

    def _attribute(self, r: Request) -> None:
        if not r.usage or not r.usage.get("prompt_tokens"):
            return
        path = self.path(r.node)
        total = sum(self.nodes[i].chars for i in path)
        # Compare cross-products so an exact boundary never leaks into the next span.
        prompt = r.usage["prompt_tokens"]
        boundary = r.usage.get("cached_tokens", 0) * total
        pos = 0
        for i in path:
            n = self.nodes[i]
            end = pos + n.chars
            if n.chars == 0:
                state = "reused" if boundary and pos * prompt <= boundary else "fresh"
            elif end * prompt <= boundary:
                state = "reused"
            elif pos * prompt < boundary:
                state = "partly"
            else:
                state = "fresh"
            r.split[i] = state
            if state == "reused":
                n.reused += 1
            elif state == "partly":
                n.partly += 1
            else:
                n.recomputed += 1
            self._dirty.add(i)
            pos = end

    # -- reading ------------------------------------------------------------

    def path(self, node_id: str) -> list[str]:
        out: list[str] = []
        cur: str | None = node_id
        while cur is not None and cur in self.nodes:
            out.append(cur)
            cur = self.nodes[cur].parent
        out.reverse()
        return out

    def take_dirty(self) -> set[str]:
        d, self._dirty = self._dirty, set()
        return d

    def take_new(self) -> list[str]:
        n, self.new_nodes = self.new_nodes, []
        return n

    def total(self) -> Totals:
        out = Totals()
        for t in self.totals.values():
            out.requests += t.requests
            out.errors += t.errors
            out.prompt += t.prompt
            out.cached += t.cached
            out.written += t.written
            out.output += t.output
            out.seconds += t.seconds
        return out

    def in_flight(self) -> list[Request]:
        return [r for r in self.requests.values() if r.t1 is None]

    def context_chars(self, node_id: str) -> int:
        return sum(self.nodes[i].chars for i in self.path(node_id))

    def hottest(self, k: int = 5) -> list[NodeInfo]:
        """Spans served from cache most often (whole or partly), weighted by size: where the reuse is.

        Partly counts because block-granular caches (llama.cpp reuses 512-token blocks)
        recompute the tail of a trunk that was otherwise served from cache."""
        scored = [n for n in self.nodes.values() if n.chars and (n.reused or n.partly)]
        scored.sort(key=lambda n: (n.reused + n.partly) * n.chars, reverse=True)
        return scored[:k]


def load(path: str) -> RunModel:
    m = RunModel()
    with open(path, "rb") as f:  # bytes, because the log can end inside a character
        m.feed_lines(f.readlines())
    return m
