"""Context nodes: an LLM context as an immutable, content-addressed tree.

A node is one span of text spoken by one role, plus a pointer to its parent.
The full context of a node is the path from the root to it. Consecutive nodes
with the same role merge into one message, so appending to a turn and
continuing a partial assistant turn are both just new child nodes.

Forking never copies anything: a child shares every ancestor with its
siblings, so every branch sends a byte-identical prefix and the inference
server's prefix cache keeps hitting.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backends.base import Backend
    from .events import EventLog
    from .ledger import Ledger

ROLES = ("system", "user", "assistant")


@dataclass
class Usage:
    """Token accounting for one request, normalised across backends."""

    prompt_tokens: int = 0  # every prompt token, cached or not
    cached_tokens: int = 0  # prompt tokens served from the prefix cache
    cache_write_tokens: int = 0  # prompt tokens written to an explicit cache (Anthropic)
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def fresh_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)


class Node:
    """One immutable span of context. Create nodes with `ctx()` and the methods below."""

    __slots__ = ("alive", "depth", "id", "meta", "parent", "partial", "role", "score", "text", "tree", "usage")
    _immutable = frozenset(("tree", "parent", "role", "text", "partial", "id", "depth"))

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._immutable and hasattr(self, name):
            raise AttributeError(f"{name} is immutable")
        if name == "score" and hasattr(self, "alive") and self.tree.events is not None and getattr(self, "score", None) != value:
            # JSON has no infinity or NaN: viewers get "no score". It has no NumPy numbers either.
            self.tree.events.emit("score", id=self.id, score=float(value) if value is not None and math.isfinite(value) else None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._immutable:
            raise AttributeError(f"{name} is immutable")
        object.__delattr__(self, name)

    def __init__(self, tree: Tree, parent: Node | None, role: str, text: str, *, partial: bool = False):
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        self.tree = tree
        self.parent = parent
        self.role = role
        self.text = text
        self.partial = partial
        h = hashlib.sha256()
        h.update((parent.id if parent else "").encode())
        h.update(b"\0" + role.encode() + b"\0" + (b"p" if partial else b"c") + b"\0")
        h.update(text.encode())
        self.id = h.hexdigest()[:16]
        self.depth = parent.depth + 1 if parent else 0
        self.meta: dict[str, Any] = {}
        self.score: float | None = None
        self.usage: Usage | None = None
        self.alive = True

    # -- building -----------------------------------------------------------

    def _child(self, role: str, text: str, *, partial: bool = False) -> Node:
        return self.tree._intern(Node(self.tree, self, role, text, partial=partial))

    def user(self, text: str) -> Node:
        """Append a user turn (or more text to the current user turn)."""
        return self._child("user", text)

    def assistant(self, text: str, *, partial: bool = False) -> Node:
        """Append assistant text. `partial=True` leaves the turn open for `gen()` to continue."""
        return self._child("assistant", text, partial=partial)

    def system(self, text: str) -> Node:
        return self._child("system", text)

    def add(self, text: str) -> Node:
        """Append text to the current turn, keeping this node's role."""
        return self._child(self.role, text, partial=self.partial)

    def fork(self, n: int, make: Callable[[int, Node], Node] | None = None) -> list[Node]:
        """Branch this context n ways. `make(i, node)` builds branch i; without it,
        returns n references to this node (use `gen(..., n=k)` to sample k continuations)."""
        if make is None:
            return [self] * n
        return [make(i, self) for i in range(n)]

    def rewind(self, at: int) -> Node:
        """Cut this node's own text at character `at` and return the cut node.

        The cut node is a sibling of this one (same parent). For an assistant node it
        is left open, so `gen()` continues the turn from exactly that point, and
        `.assistant(...)` can inject new text there first."""
        if not 0 <= at <= len(self.text):
            raise ValueError(f"rewind offset {at} outside 0..{len(self.text)}")
        if self.parent is None:
            raise ValueError("cannot rewind the root")
        return self.parent._child(self.role, self.text[:at], partial=self.role == "assistant")

    def find(self, pattern: str, *, flags: int = re.IGNORECASE) -> int | None:
        """Character offset of the first regex match in this node's own text, else None."""
        m = re.search(pattern, self.text, flags)
        return m.start() if m else None

    # -- reading ------------------------------------------------------------

    def path(self) -> list[Node]:
        out: list[Node] = []
        n: Node | None = self
        while n is not None:
            out.append(n)
            n = n.parent
        out.reverse()
        return out

    def messages(self) -> list[dict[str, str]]:
        """Chat messages for this context; consecutive same-role spans merge."""
        out: list[dict[str, str]] = []
        for n in self.path():
            if n.parent is None and not n.text:
                continue
            if out and out[-1]["role"] == n.role:
                out[-1]["content"] += n.text
            else:
                out.append({"role": n.role, "content": n.text})
        return out

    @property
    def open_turn(self) -> bool:
        """True when the context ends in an unfinished assistant turn."""
        return self.role == "assistant" and self.partial

    def transcript(self) -> str:
        return "".join(n.text for n in self.path())

    def turn_text(self) -> str:
        """Text of the final message (all trailing spans of this node's role)."""
        msgs = self.messages()
        return msgs[-1]["content"] if msgs else ""

    def children(self) -> list[Node]:
        return [c for c in self.tree._children.get(self.id, []) if c.alive]

    def descendants(self) -> Iterator[Node]:
        stack = list(self.children())
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children())

    def common_ancestor(self, other: Node) -> Node:
        if self.tree is not other.tree:
            raise ValueError("nodes belong to different trees")
        mine = {n.id for n in self.path()}
        for n in reversed(other.path()):
            if n.id in mine:
                return n
        raise ValueError("nodes belong to different trees")

    def chars(self) -> int:
        return sum(len(n.text) for n in self.path())

    def __repr__(self) -> str:
        preview = self.text[:40].replace("\n", " ")
        tail = "…" if len(self.text) > 40 else ""
        flags = ("open " if self.open_turn else "") + ("" if self.alive else "dead ")
        score = f" score={self.score:g}" if self.score is not None else ""
        return f"<Node {self.id} d={self.depth} {flags}{self.role}: {preview!r}{tail}{score}>"


@dataclass
class Tree:
    """Registry of every node built from one root, plus the default backend and ledger."""

    backend: Backend | None = None
    ledger: Ledger | None = None
    events: EventLog | None = None
    _nodes: dict[str, Node] = field(default_factory=dict)
    _children: dict[str, list[Node]] = field(default_factory=dict)
    root: Node | None = None

    def _intern(self, node: Node) -> Node:
        # A held reference may be extended after gc. Restore only its path.
        ancestor = node.parent
        while ancestor is not None and not ancestor.alive:
            ancestor.alive = True
            if self.events is not None:
                self.events.emit("revive", id=ancestor.id)
            ancestor = ancestor.parent
        found = self._nodes.get(node.id)
        if found is not None:
            if not found.alive:  # rebuilding a collected node revives it
                found.alive = True
                if self.events is not None:
                    self.events.emit("revive", id=found.id)
            return found
        self._nodes[node.id] = node
        if node.parent is not None:
            self._children.setdefault(node.parent.id, []).append(node)
        if self.events is not None:
            self.events.node(node)
        return node

    def __len__(self) -> int:
        return sum(1 for n in self._nodes.values() if n.alive)

    def nodes(self) -> list[Node]:
        return [n for n in self._nodes.values() if n.alive]

    def leaves(self) -> list[Node]:
        return [n for n in self.nodes() if not n.children()]

    def scored(self) -> list[Node]:
        return sorted((n for n in self.nodes() if n.score is not None), key=lambda n: n.score, reverse=True)  # type: ignore[arg-type,return-value]

    def best(self, k: int = 1, *, lower_is_better: bool = False) -> list[Node]:
        nodes = [n for n in self.nodes() if n.score is not None]
        nodes.sort(key=lambda n: n.score, reverse=not lower_is_better)  # type: ignore[arg-type,return-value]
        return nodes[:k]

    def branch_points(self) -> list[Node]:
        """Live nodes with two or more live children: the forks worth keeping warm."""
        return [n for n in self.nodes() if len(n.children()) >= 2]

    def gc(self, doomed: Callable[[Node], bool] | Iterable[Node]) -> int:
        """Drop every node `doomed` selects together with its whole subtree.

        Dropped nodes stop counting as branch points and are skipped by
        `keepalive()`, so their cache entries age out on the server."""
        targets = [n for n in self.nodes() if doomed(n)] if callable(doomed) else list(doomed)
        for t in targets:
            if t.tree is not self:
                raise ValueError("cannot collect nodes from another tree")
            if t is self.root:
                raise ValueError("cannot collect the root")
        dropped: list[str] = []
        for t in targets:
            for n in [t, *t.descendants()]:
                if n.alive:
                    n.alive = False
                    dropped.append(n.id)
        if dropped and self.events is not None:
            self.events.emit("gc", ids=dropped)
        return len(dropped)


def ctx(
    system: str = "",
    *,
    backend: Backend | None = None,
    ledger: Ledger | None = None,
    events: str | EventLog | None = None,
) -> Node:
    """Start a new context tree. Returns the root node (a system span, possibly empty).

    `events` is a JSONL path (or an EventLog) that records every node, request and
    score for `swarmrib tui`; it defaults to $SWARMRIB_EVENTS when that is set."""
    from .events import open_events
    from .ledger import Ledger as _Ledger

    log = open_events(events)
    tree = Tree(backend=backend, ledger=ledger or _Ledger(), events=log)
    if log is not None:
        log.start(backend)
    root = Node(tree, None, "system", system)
    tree.root = tree._intern(root)
    return tree.root
