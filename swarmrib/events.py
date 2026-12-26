"""Run events: a JSONL stream of everything a tree does, for `swarmrib tui` and later analysis.

One JSON object per line, written and flushed as it happens, so a viewer can
tail the file while the run is live:

    {"ev": "run", "v": 1, "t": ..., "backend": "openai", "model": "..."}
    {"ev": "node", "t": ..., "id": ..., "parent": ..., "role": ..., "partial": ..., "chars": ..., "text": ..., "trunc": ...}
    {"ev": "req_start", "t": ..., "rid": 3, "kind": "gen", "node": ...}
    {"ev": "req_end", "t": ..., "rid": 3, "kind": "gen", "node": ..., "child": ..., "usage": {...}, "error": null}
    {"ev": "score", "t": ..., "id": ..., "score": 0.9}
    {"ev": "gc", "t": ..., "ids": [...]}
    {"ev": "revive", "t": ..., "id": ...}

`t` is Unix time in seconds. `node.text` is capped at TEXT_CAP characters; `chars` is
always the full length.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
import weakref
from dataclasses import asdict
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .node import Node, Usage

TEXT_CAP = 20_000
VERSION = 1


class EventLog:
    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._f: IO[str] = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
        self._close = weakref.finalize(self, self._f.close)
        self._lock = threading.RLock()
        self._rid = itertools.count(1)
        self._started = False

    def emit(self, ev: str, **fields: Any) -> None:
        line = json.dumps({"ev": ev, "t": round(time.time(), 4), **fields}, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def start(self, backend: Any) -> None:
        with self._lock:
            if not self._started:
                self.emit("run", v=VERSION, backend=getattr(backend, "name", None), model=getattr(backend, "model", None))
                self._started = True

    def node(self, n: Node) -> None:
        self.emit(
            "node",
            id=n.id,
            parent=n.parent.id if n.parent else None,
            role=n.role,
            partial=n.partial,
            chars=len(n.text),
            text=n.text[:TEXT_CAP],
            trunc=len(n.text) > TEXT_CAP,
        )

    def request_start(self, kind: str, node: Node) -> int:
        with self._lock:
            rid = next(self._rid)
            self.emit("req_start", rid=rid, kind=kind, node=node.id)
            return rid

    def request_end(self, rid: int, kind: str, node: Node, *, usage: Usage | None, child: Node | None = None, error: str | None = None) -> None:
        self.emit(
            "req_end",
            rid=rid,
            kind=kind,
            node=node.id,
            child=child.id if child else None,
            usage=asdict(usage) if usage else None,
            error=error,
        )

    def close(self) -> None:
        with self._lock:
            self._close()


def open_events(spec: str | EventLog | None) -> EventLog | None:
    """`spec` is a path, an EventLog, or None; None falls back to $SWARMRIB_EVENTS."""
    if isinstance(spec, EventLog):
        return spec
    path = spec or os.environ.get("SWARMRIB_EVENTS")
    if not path:
        return None
    path = os.path.expanduser(path)
    if path.endswith(os.sep) or os.path.isdir(path):
        path = os.path.join(path, f"events-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}.jsonl")
    return EventLog(path)
