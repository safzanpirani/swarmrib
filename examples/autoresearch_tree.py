"""Tree-search autoresearch: every branch is a context fork plus a workspace fork.

Each round forks the best context so far W ways (one direction hint per branch),
asks the model for a new version of one file, writes it into that branch's own
workspace copy, runs the harness, and parses `METRIC <name>=<value>`. The best
branch, with its result appended to its context, becomes the next round's trunk;
the losing branches are collected and their workspaces deleted.

    SWARMRIB_URL=http://host:8080/v1 SWARMRIB_MODEL=my-model \
        python examples/autoresearch_tree.py --repo examples/toy-primes --file primes.py

The harness contract is omp's /autoresearch one: `autoresearch.sh` exits 0 and
prints `METRIC <name>=<number>`.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import math
import os
import re
import signal
import time

import swarmrib as sr

DIRECTIONS = [
    "a better algorithm",
    "fewer Python-level operations in the hot loop",
    "precomputation or caching",
    "the standard library or builtins doing the heavy lifting",
    "a different data layout (bytes, bytearray, slices)",
    "removing work the result does not need",
]

SYSTEM = (
    "You optimise code against a benchmark. Keep behaviour identical. "
    "Reply with one line starting 'Idea:' and then the complete new file in a single fenced code block."
)


def direction(d: int, i: int, width: int) -> str:
    """The hint for branch i of round d. Two equal hints in one round would be one node in the tree."""
    hint = DIRECTIONS[(d * width + i) % len(DIRECTIONS)]
    again = i // len(DIRECTIONS)
    return f"{hint} (variant {again + 1})" if again else hint


FENCE = re.compile(r"```[\w+-]*\n(.*?)```", re.DOTALL)


def extract(text: str) -> str | None:
    blocks = FENCE.findall(text)
    return max(blocks, key=len) if blocks else None


def harness(ws: sr.Workspace, cmd: str) -> sr.RunResult:
    """Run the benchmark so that Ctrl-C ends it. Call it on the main thread: asyncio's own
    Ctrl-C only cancels the task, and `ws.run` stops the command on a KeyboardInterrupt."""
    before = signal.getsignal(signal.SIGINT)
    if before is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return ws.run(cmd)
    finally:
        signal.signal(signal.SIGINT, before)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--file", required=True, help="the one file branches may rewrite, relative to --repo")
    ap.add_argument("--cmd", default="bash autoresearch.sh")
    ap.add_argument("--metric", default="ms")
    ap.add_argument("--higher-is-better", action="store_true")
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--goal", default="Make the benchmark faster.")
    args = ap.parse_args()

    sign = -1.0 if args.higher_is_better else 1.0  # internal: lower is better
    stamp = time.strftime("%m%d%H%M%S")
    backend = sr.from_env()
    root_ws = sr.Workspace(args.repo)
    base_ws = root_ws.fork(f"sr{stamp}-base")
    try:
        base = harness(base_ws, args.cmd)
        if not base.ok or args.metric not in base.metrics:
            raise SystemExit(f"baseline harness failed or printed no METRIC {args.metric}=<number>:\n{base.output[-2000:]}")
        original = base_ws.read(args.file)
    except BaseException:
        base_ws.drop()
        raise
    print(f"baseline {args.metric}={base.metrics[args.metric]:g}")

    out_dir = os.path.join("runs", f"autoresearch-{stamp}")
    events = os.environ.get("SWARMRIB_EVENTS") or os.path.join(out_dir, "events.jsonl")
    root = sr.ctx(SYSTEM, backend=backend, events=events)  # watch: swarmrib tui
    trunk = root.user(
        f"Goal: {args.goal}\nHarness: `{args.cmd}` prints METRIC {args.metric}=<value> "
        f"({'higher' if args.higher_is_better else 'lower'} is better) and fails on wrong results.\n"
        f"Baseline: {args.metric}={base.metrics[args.metric]:g}\n\n"
        f"Current {args.file}:\n```\n{original}```\n"
    )
    best = {"node": trunk, "ws": base_ws, "score": sign * base.metrics[args.metric], "code": original}
    history = []
    stopped = ""

    for d in range(args.depth):
        asks = best["node"].fork(args.width, lambda i, n, d=d: n.add(f"\nThis attempt: try {direction(d, i, args.width)}."))
        try:
            outs = await sr.gen(asks, max_tokens=args.max_tokens, temperature=0.8)
        except asyncio.CancelledError:
            stopped = f"stopped in round {d} with Ctrl-C"
            break
        except Exception as exc:  # noqa: BLE001 - keep what the earlier rounds found
            stopped = f"stopped in round {d}, a request failed: {exc!r}"
            break

        async def evaluate(i: int, out: sr.Node, d=d, best=best) -> dict:
            code = extract(out.text)
            ws = best["ws"].fork(f"sr{stamp}-d{d}-{i}")
            try:
                if code is None:
                    res = sr.RunResult(code=1, output="no fenced code block in the reply")
                else:
                    ws.write(args.file, code)
                    res = harness(ws, args.cmd)
            except BaseException:
                ws.drop()
                raise
            value = res.metrics.get(args.metric) if res.ok else None
            out.score = -sign * value if value is not None else None
            note = f"METRIC {args.metric}={value:g}" if value is not None else "FAILED:\n" + res.output[-1500:]
            idea = next((ln for ln in out.text.splitlines() if ln.startswith("Idea:")), "Idea: (none)")
            return {
                "node": out,
                "ws": ws,
                "score": sign * value if value is not None else math.inf,
                "code": code,
                "note": note,
                "idea": idea,
            }

        # one at a time: parallel benchmark runs would skew each other's timings
        results = []
        try:
            for i, o in enumerate(outs):
                results.append(await evaluate(i, o))
        except KeyboardInterrupt:
            for r in results:
                r["ws"].drop()
            stopped = f"stopped in round {d} with Ctrl-C"
            break
        results.sort(key=lambda r: r["score"])
        for r in results:
            print(f"  depth {d} {r['note'].splitlines()[0]:<24} {r['idea'][:90]}")
            history.append((d, r["note"].splitlines()[0], r["idea"]))
        winner = results[0]
        if winner["score"] < best["score"]:
            previous_ws = best["ws"]
            fb = winner["node"].user(f"Harness result for that version: {winner['note']}. Improve on it further.")
            best = {**winner, "node": fb}
            if previous_ws is not base_ws:
                previous_ws.drop()
            losers = results[1:]
        else:
            print(f"  depth {d}: no branch beat {args.metric}={sign * best['score']:g}; forking the same trunk again")
            losers = results
        root.tree.gc([r["node"].parent for r in losers])  # the ask nodes, with their replies
        for r in losers:
            r["ws"].drop()

    root.tree.events.close()
    led = root.tree.ledger
    print(f"\nbest {args.metric}={sign * best['score']:g} (baseline {base.metrics[args.metric]:g})")
    print(led.summary())
    os.makedirs(out_dir, exist_ok=True)
    led.dump(os.path.join(out_dir, "ledger.jsonl"))
    diff = "".join(
        difflib.unified_diff(original.splitlines(True), (best["code"] or original).splitlines(True), "a/" + args.file, "b/" + args.file)
    )
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(f"# autoresearch_tree {stamp}\n\nbackend: {backend.name} {getattr(backend, 'model', '')}\n")
        f.write(f"baseline {args.metric}={base.metrics[args.metric]:g}, best {args.metric}={sign * best['score']:g}\n\n")
        if stopped:
            f.write(f"{stopped}\n\n")
        f.write("| depth | result | idea |\n|---|---|---|\n")
        for d, note, idea in history:
            f.write(f"| {d} | {note} | {idea.removeprefix('Idea:').strip()} |\n")
        f.write(f"\n```\n{led.summary()}\n```\n\n## Best diff\n\n```diff\n{diff}```\n")
    print(f"report: {out_dir}/report.md  best workspace: {best['ws'].path}")
    if best["ws"] is not base_ws:
        base_ws.drop()
    await backend.aclose()
    if stopped:
        raise SystemExit(stopped)


if __name__ == "__main__":
    asyncio.run(main())
