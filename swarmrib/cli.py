"""swarmrib command line: view runs.

    swarmrib tui [EVENTS]       watch a run (default: $SWARMRIB_EVENTS, then the newest
                                events*.jsonl under ./runs);
                                opens swarmrib-view (viewer/) when it is installed
    swarmrib summary [EVENTS]   print totals and the most reused spans
    swarmrib demo [--latency S] run a paced offline demo on the simulated backend and watch it
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile


def newest_events(root: str = "runs") -> str | None:
    found = glob.iglob(os.path.join(glob.escape(root), "**", "events*.jsonl"), recursive=True)
    return max((p for p in found if os.path.isfile(p)), key=os.path.getmtime, default=None)


def _resolve(path: str | None) -> str:
    path = os.path.expanduser(path or os.environ.get("SWARMRIB_EVENTS") or "")
    if not path:
        path = newest_events()
    elif path.endswith(os.sep) or os.path.isdir(path):
        path = newest_events(path)
    if not path:
        sys.exit("no events file: pass one, or run with events= / SWARMRIB_EVENTS set")
    return path


def _viewer(path: str):
    try:
        from .view.tui import SwarmView
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] not in ("textual", "rich"):
            raise
        sys.exit("the viewer needs textual: pip install 'textual>=1.0'")
    return SwarmView(path)


def cmd_summary(path: str) -> None:
    from .view.model import load

    try:
        m = load(path)
    except OSError as exc:
        sys.exit(str(exc))
    tot = m.total()
    print(f"{path}\nbackend {m.backend} {m.model or ''}")
    print(f"nodes {len(m.nodes)} ({sum(1 for n in m.nodes.values() if n.alive)} alive), requests {tot.requests}, errors {tot.errors}")
    for kind, t in sorted(m.totals.items()):
        print(f"  {kind:<10} {t.requests:>4} reqs  prompt {t.prompt:>9,}  cached {t.cached:>9,} ({t.hit:.1%})  out {t.output:>7,}  {t.seconds:7.1f}s")
    print(f"  {'all':<10} {tot.requests:>4} reqs  prompt {tot.prompt:>9,}  cached {tot.cached:>9,} ({tot.hit:.1%})  out {tot.output:>7,}  {tot.seconds:7.1f}s")
    print("most reused spans (estimated by characters):")
    for n in m.hottest(5):
        line = " ".join(n.text.split())[:60]
        print(f"  whole {n.reused:<3} partly {n.partly:<3} {n.role:<9} {n.chars:>8,} chars  {line}")


def cmd_demo(latency: float, out: str | None) -> None:
    from .view.demo import run_demo

    path = os.path.expanduser(out) if out else os.path.join(tempfile.mkdtemp(prefix="swarmrib-demo-"), "events.jsonl")
    app = _viewer(path)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "x"):
            pass
    except OSError as exc:
        sys.exit(str(exc))
    app.call_later(lambda: app.run_worker(run_demo(path, latency=latency)))
    app.run()
    print(f"events: {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="swarmrib")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tui", help="watch a run")
    p.add_argument("events", nargs="?")
    p = sub.add_parser("summary", help="print totals and the most reused spans")
    p.add_argument("events", nargs="?")
    p = sub.add_parser("demo", help="paced offline demo on the simulated backend")
    p.add_argument("--latency", type=float, default=0.6)
    p.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "tui":
        path = _resolve(args.events)
        if timeline := shutil.which("swarmrib-view"):
            sys.exit(subprocess.run([timeline, path], check=False).returncode)
        app = _viewer(path)
        app.run()
        sys.exit(app.return_code)
    elif args.cmd == "summary":
        cmd_summary(_resolve(args.events))
    elif args.cmd == "demo":
        cmd_demo(args.latency, args.out)


if __name__ == "__main__":
    main()
