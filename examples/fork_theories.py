"""Prefill a long corpus once, fork it N ways, rewind one branch to just before an
assumption it made, and fork again from there with different assumptions.

    SWARMRIB_URL=http://host:8080/v1 SWARMRIB_MODEL=my-model \
        python examples/fork_theories.py --width 8 --refork 6

The default corpus is CPython's own asyncio source (always installed). Pass
--corpus FILE... to use something else. Writes report.md, ledger.jsonl and
events.jsonl to runs/fork-theories-<stamp>/; SWARMRIB_EVENTS moves the last one.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import os
import re
import time

import swarmrib as sr

LENSES = [
    "cancellation and cleanup",
    "fairness between tasks",
    "latency under load",
    "failure isolation",
    "thread-safety",
    "backpressure",
    "testability",
    "memory growth in long-running servers",
    "portability across event-loop implementations",
    "debuggability",
]

ALTERNATIVES = [
    "callbacks may run on any thread",
    "the event loop can be paused for seconds at a time",
    "most tasks are cancelled before they finish",
    "there are millions of tasks alive at once",
    "every I/O call can fail spuriously",
    "the clock can jump backwards",
    "user code is hostile and blocks the loop on purpose",
    "the loop must be deterministic for replay",
]

SYSTEM = "You are a systems researcher. Be concrete and brief. Name the functions you rely on."


def read_text(path: str) -> str:
    with open(path) as fh:
        return fh.read()


def default_corpus(limit: int) -> str:
    base = os.path.dirname(asyncio.__file__)
    files = [os.path.join(base, f) for f in ("base_events.py", "tasks.py", "events.py", "futures.py", "queues.py")]
    parts, size = [], 0
    for path in files:
        text = read_text(path)
        chunk = f"\n\n### FILE {os.path.basename(path)}\n{text}"
        parts.append(chunk[: max(0, limit - size)])
        size += len(parts[-1])
        if size >= limit:
            break
    return "".join(parts)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", help="files to use as the shared trunk")
    ap.add_argument("--corpus-chars", type=int, default=120_000)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--refork", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=450)
    args = ap.parse_args()

    if args.corpus:
        paths = []
        for f in args.corpus:
            hits = [f] if os.path.exists(f) else glob.glob(f)  # a real name may contain [brackets]
            if not hits:
                raise SystemExit(f"--corpus: no file matches {f}")
            paths += hits
        corpus = "".join(f"\n\n### FILE {p}\n{read_text(p)}" for p in paths)[: args.corpus_chars]
    else:
        corpus = default_corpus(args.corpus_chars)

    backend = sr.from_env()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join("runs", f"fork-theories-{stamp}")
    events = os.environ.get("SWARMRIB_EVENTS") or os.path.join(out, "events.jsonl")
    root = sr.ctx(SYSTEM, backend=backend, events=events)  # watch: swarmrib tui
    trunk = root.user(f"Here is a codebase.\n{corpus}\n\n")
    t0 = time.monotonic()
    await sr.warm(trunk)
    print(f"prefilled trunk ({len(corpus):,} chars) in {time.monotonic() - t0:.1f}s")

    # 1. fork the warm trunk N ways, one lens per branch
    asks = trunk.fork(
        args.width,
        lambda i, n: n.add(
            f"Through the lens of {LENSES[i % len(LENSES)]}, state the one design theory that best explains this code. "
            "First say in two sentences which code you are looking at. Then write your key premise on its own line, "
            "starting with 'Assumption:', and derive two consequences from it."
        ),
    )
    first = await sr.gen(asks, max_tokens=args.max_tokens, temperature=0.7, warm_trunks=False)
    # score: did the branch state its premise after some grounding text?
    for a in first:
        cut = a.find(r"^\W*(?:\w+ )?Assumption[ *]*:", flags=re.MULTILINE | re.IGNORECASE)
        a.meta["cut"] = cut
        a.score = float(cut is not None and cut > 0)

    # 2. pick a branch that stated an assumption and rewind to the token before it
    pick = max(first, key=lambda a: (a.score, a.meta["cut"] is not None, len(a.text)))
    cut = pick.meta["cut"]
    if cut is None:
        raise SystemExit(
            f"no reply has a line starting with 'Assumption:'; read them in {root.tree.events.path}, or try a larger --max-tokens"
        )
    rewound = pick.rewind(cut)
    print(f"rewinding branch {first.index(pick)} at char {cut}: …{pick.text[max(0, cut - 80) : cut]!r}")

    # 3. fork again from inside that turn, each with a different boundary condition
    alts = rewound.fork(
        args.refork,
        lambda i, n: n.assistant(f"Assumption: {ALTERNATIVES[i % len(ALTERNATIVES)]}.\n", partial=True),
    )
    second, failed = [], ""
    try:
        second = await sr.gen(alts, max_tokens=args.max_tokens, temperature=0.7)
    except Exception as exc:  # noqa: BLE001 - round 1 is worth a report
        failed = f"round 2 failed: {exc!r}"

    # 4. drop the first-round branches nobody continued, each question with its reply
    dropped = root.tree.gc([a for a in asks if a is not pick.parent])
    print(f"collected {dropped} nodes from abandoned branches")

    root.tree.events.close()
    led = root.tree.ledger
    print(led.summary())
    os.makedirs(out, exist_ok=True)
    led.dump(os.path.join(out, "ledger.jsonl"))
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(f"# fork_theories {stamp}\n\nbackend: {backend.name} {getattr(backend, 'model', '')}\n")
        f.write(f"trunk: {len(corpus):,} chars\n\n```\n{led.summary()}\n```\n\n## Round 1\n")
        for i, a in enumerate(first):
            f.write(f"\n### branch {i}: {LENSES[i % len(LENSES)]}\n\n{a.text}\n")
        f.write(f"\n## Rewound branch {first.index(pick)} at char {cut}\n\n{rewound.text}\n\n## Round 2\n")
        if failed:
            f.write(f"\n{failed}\n")
        for i, a in enumerate(second):
            f.write(f"\n### alternative {i}: {ALTERNATIVES[i % len(ALTERNATIVES)]}\n\n{a.messages()[-1]['content'][len(rewound.text) :]}\n")
    print(f"report: {out}/report.md")
    await backend.aclose()
    if failed:
        raise SystemExit(failed)


if __name__ == "__main__":
    asyncio.run(main())
