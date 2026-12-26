"""A paced, offline run on the simulated backend, so the viewer can be tried without a server."""

from __future__ import annotations

import asyncio
import os
import random
import re
from contextlib import closing

from .. import SimBackend, ctx, gen, warm
from ..events import EventLog

LENSES = ["cancellation", "fairness", "latency", "failure isolation", "thread-safety", "backpressure", "testability", "memory growth"]
PREMISES = ["callbacks run on any thread", "the loop pauses for seconds", "most tasks are cancelled", "millions of tasks are alive"]


def _reply(node, seed: int) -> str:
    rnd = random.Random(seed)
    lens = re.search(r"Through the lens of (.+?),", node.text)
    if lens:
        start = f"The code is asyncio's event loop core, read for {lens[1]}.\nAssumption: {rnd.choice(PREMISES)}.\n"
    elif node.open_turn:  # the turn already ends in its assumption
        start = ""
    else:
        start = f"The theory holds in {rnd.randint(5, 9)} of 10 runs.\n"
    return (
        f"{start}"
        f"- Consequence: the ready queue grows by {rnd.randint(2, 40)}% under load.\n"
        f"- Consequence: cleanup is deferred to `_run_once` in {rnd.randint(1, 9)} of 10 cases.\n"
    )


def _corpus() -> str:
    base = os.path.dirname(asyncio.__file__)
    text = ""
    for f in ("base_events.py", "tasks.py"):
        with open(os.path.join(base, f), encoding="utf-8") as fh:
            text += f"\n### FILE {f}\n" + fh.read()
    return text[:60_000]


async def run_demo(events_path: str, *, latency: float = 0.6, seed: int = 7) -> None:
    backend = SimBackend(concurrency=4, latency=latency, reply=_reply, min_warm_chars=0)
    with closing(EventLog(events_path)) as log:
        root = ctx("You are a systems researcher.", backend=backend, events=log)
        await _play(root, random.Random(seed))


async def _play(root, rnd: random.Random) -> None:
    trunk = root.user(f"Here is a codebase.\n{_corpus()}\n\n")
    await warm(trunk)

    asks = trunk.fork(8, lambda i, n: n.add(f"Through the lens of {LENSES[i]}, state one design theory with an 'Assumption:' line."))
    first = await gen(asks, max_tokens=120, warm_trunks=False)
    for a in first:
        a.score = round(rnd.uniform(0.2, 0.9), 2)
    pick = max(first, key=lambda a: a.score or 0)
    cut = pick.find(r"Assumption:")
    rewound = pick.rewind(cut or 0)
    alts = rewound.fork(4, lambda i, n: n.assistant(f"Assumption: {PREMISES[i]}.\n", partial=True))
    second = await gen(alts, max_tokens=120)
    for a in second:
        a.score = round(rnd.uniform(0.3, 1.0), 2)
    root.tree.gc([a for a in asks if a is not pick.parent])  # each question with its reply

    best = max(second, key=lambda a: a.score or 0)
    follow = best.fork(3, lambda i, n: n.user(f"Test that theory against `{['call_soon', 'call_later', 'run_in_executor'][i]}`."))
    third = await gen(follow, max_tokens=120)
    for a in third:
        a.score = round(rnd.uniform(0.4, 1.0), 2)
    root.tree.gc([a for a in alts if a is not best.parent])
