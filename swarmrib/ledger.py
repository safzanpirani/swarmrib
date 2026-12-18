"""Cache ledger: what every request cost and how much of it the prefix cache served."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable

from .node import Usage


@dataclass
class Entry:
    kind: str  # "gen" | "warm" | "keepalive"
    node: str  # id of the node whose context was sent
    usage: Usage


class Ledger:
    def __init__(self) -> None:
        self.entries: list[Entry] = []

    def record(self, kind: str, node_id: str, usage: Usage) -> None:
        self.entries.append(Entry(kind, node_id, usage))

    def totals(self, kinds: Iterable[str] | None = None) -> dict[str, float]:
        selected = None if kinds is None else set(kinds)
        sel = self.entries if selected is None else [e for e in self.entries if e.kind in selected]
        prompt = sum(e.usage.prompt_tokens for e in sel)
        cached = sum(e.usage.cached_tokens for e in sel)
        return {
            "requests": len(sel),
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "fresh_tokens": prompt - cached,
            "cache_write_tokens": sum(e.usage.cache_write_tokens for e in sel),
            "output_tokens": sum(e.usage.output_tokens for e in sel),
            "hit_rate": round(cached / prompt, 4) if prompt else 0.0,
            "seconds": round(sum(e.usage.seconds for e in sel), 2),
        }

    def summary(self) -> str:
        rows = [("all", self.totals())] + [(k, self.totals([k])) for k in sorted({e.kind for e in self.entries})]
        head = f"{'kind':<10}{'reqs':>6}{'prompt':>10}{'cached':>10}{'fresh':>9}{'written':>9}{'output':>9}{'hit':>7}{'sec':>8}"
        lines = [head]
        for name, t in rows:
            lines.append(
                f"{name:<10}{t['requests']:>6}{t['prompt_tokens']:>10}{t['cached_tokens']:>10}{t['fresh_tokens']:>9}"
                f"{t['cache_write_tokens']:>9}{t['output_tokens']:>9}{t['hit_rate']:>7.1%}{t['seconds']:>8}"
            )
        return "\n".join(lines)

    def dump(self, path: str) -> None:
        with open(path, "w") as f:
            for e in self.entries:
                f.write(json.dumps({"kind": e.kind, "node": e.node, **asdict(e.usage)}) + "\n")

    def __repr__(self) -> str:
        return self.summary()
