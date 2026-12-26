"""`swarmrib tui`: watch a run's tree, its requests and where the cache is being reused.

Left: the context tree. Each row shows the span's role, its first line, its size,
how often requests served it whole from cache (green ⟲), partly (yellow ◑) or
recomputed it (red ↻), the cache bar of the request that produced it, and its score.
Right: the highlighted span's details, the cache split of its context path, and its text.
Bottom: the request log. The file is tailed, so a live run updates as it goes.
"""

from __future__ import annotations

import os
import time
from typing import ClassVar

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, RichLog, Static, Tree
from textual.widgets.tree import TreeNode

from .model import NodeInfo, Request, RunModel

ROLE_STYLE = {"system": ("S", "magenta"), "user": ("U", "cyan"), "assistant": ("A", "green")}
SPLIT_STYLE = {"reused": ("reused", "green"), "partly": ("partly", "yellow"), "fresh": ("fresh", "red")}


def fmt_tokens(n: float) -> str:
    if n >= 10_000:
        return f"{n / 1000:.0f}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return f"{n:.0f}"


def first_line(text: str, width: int) -> str:
    for line in text.splitlines():
        line = " ".join(line.split())
        if line:
            return line if len(line) <= width else line[: width - 1] + "…"
    return "(empty)"


def hit_bar(hit: float, cells: int = 8) -> Text:
    full = round(hit * cells)
    bar = Text()
    bar.append("█" * full, style="green")
    bar.append("█" * (cells - full), style="red")
    bar.append(f" {hit:>4.0%}", style="bold" if hit >= 0.9 else "")
    return bar


def node_label(m: RunModel, n: NodeInfo) -> Text:
    tag, color = ROLE_STYLE.get(n.role, ("?", "white"))
    t = Text()
    if n.in_flight:
        t.append("◐ ", style="bold yellow")
    elif not n.alive:
        t.append("✕ ", style="dim")
    else:
        t.append("  ")
    t.append(f"{tag}{'…' if n.partial else ' '} ", style=f"bold {color}")
    t.append(first_line(n.text, 48), style="dim strike" if not n.alive else "")
    t.append(f"  {fmt_tokens(n.chars / 4)}", style="dim")
    if n.reused:
        t.append(f"  ⟲{n.reused}", style="bold green")
    if n.partly:
        t.append(f"  ◑{n.partly}", style="yellow")
    if n.recomputed:
        t.append(f"  ↻{n.recomputed}", style="red")
    if n.made_by is not None:
        r = m.requests.get(n.made_by)
        if r is not None and r.hit is not None:
            t.append("  ")
            t.append_text(hit_bar(r.hit))
    if n.score is not None:
        t.append(f"  ★{n.score:.3g}", style="bold magenta")
    return t


def header_text(m: RunModel, path: str, follow: bool, hide_dead: bool) -> Text:
    tot = m.total()
    alive = sum(1 for n in m.nodes.values() if n.alive)
    elapsed = (m.t_last or 0) - (m.t0 or 0)
    t = Text()
    t.append(" swarmrib ", style="bold reverse")
    t.append(f" {m.backend or '?'} {m.model or ''}  ", style="bold")
    t.append(f"{os.path.basename(path)}  ", style="dim")
    t.append(f"nodes {alive}/{len(m.nodes)}  ")
    running = len(m.in_flight())
    t.append(f"requests {tot.requests}", style="")
    t.append(f" ({running} running)  " if running else "  ", style="bold yellow" if running else "")
    t.append(f"prompt {fmt_tokens(tot.prompt)}  ")
    t.append(f"cached {fmt_tokens(tot.cached)} ({tot.hit:.1%})  ", style="bold green")
    t.append(f"fresh {fmt_tokens(tot.fresh)}  ", style="red")
    if tot.written:
        t.append(f"written {fmt_tokens(tot.written)}  ", style="yellow")
    t.append(f"out {fmt_tokens(tot.output)}  {elapsed:.0f}s")
    if tot.errors:
        t.append(f"  errors {tot.errors}", style="bold red")
    t.append("\n")
    hot = m.hottest(3)
    t.append(" reused most: ", style="dim")
    if not hot:
        t.append("nothing yet", style="dim")
    for i, n in enumerate(hot):
        if i:
            t.append("  ·  ", style="dim")
        t.append(f"⟲{n.reused + n.partly} ", style="bold green")
        t.append(f"{first_line(n.text, 28)} ({fmt_tokens(n.chars / 4)})")
    flags = [x for x, on in (("follow", follow), ("hiding dead", hide_dead)) if on]
    if flags:
        t.append(f"   [{', '.join(flags)}]", style="dim")
    return t


def detail_text(m: RunModel, node_id: str) -> Text:
    n = m.nodes[node_id]
    color = ROLE_STYLE.get(n.role, ("?", "white"))[1]
    t = Text()
    t.append(f"{n.role}", style=f"bold {color}")
    t.append(f"  {n.id}  depth {len(m.path(node_id)) - 1}  ")
    t.append("alive" if n.alive else "collected", style="green" if n.alive else "dim")
    if n.partial:
        t.append("  open turn", style="yellow")
    if n.score is not None:
        t.append(f"  score {n.score:.4g}", style="bold magenta")
    t.append(f"\nspan {n.chars:,} chars (~{fmt_tokens(n.chars / 4)} tok), context {m.context_chars(node_id):,} chars\n")
    t.append(f"served from cache whole in {n.reused} requests, partly in {n.partly}, recomputed in {n.recomputed}\n")

    if n.made_by is not None and n.made_by in m.requests:
        r = m.requests[n.made_by]
        _request_line(t, "made by", r)

    sent = [r for r in m.requests.values() if r.node == node_id]
    for r in sent[-3:]:
        _request_line(t, "sent", r)

    show = next((r for r in reversed(sent) if r.split), None)
    if show is None and n.made_by is not None:
        show = m.requests.get(n.made_by)
    if show is not None and show.split:
        t.append(f"\ncontext of request #{show.rid} ({show.kind}), cache split estimated by characters:\n", style="bold")
        path = m.path(show.node)
        biggest = max(m.nodes[i].chars for i in path) or 1
        for i in path:
            p = m.nodes[i]
            label, style = SPLIT_STYLE[show.split.get(i, "fresh")]
            cells = max(1, round(12 * p.chars / biggest)) if p.chars else 0
            t.append(f"  {'█' * cells:<12} ", style=style)
            t.append(f"{label:<7}", style=style)
            ptag, pcolor = ROLE_STYLE.get(p.role, ("?", "white"))
            t.append(f" {ptag} ", style=f"bold {pcolor}")
            t.append(f"{fmt_tokens(p.chars / 4):>5} {first_line(p.text, 30)}\n", style="" if i != node_id else "bold")

    t.append("\ntext", style="bold")
    t.append(" (capped)" if n.trunc else "", style="dim")
    t.append(":\n")
    body = n.text[:3000]
    more = max(n.chars, len(n.text)) - len(body)
    if more > 0:
        body += f"\n… {more:,} more chars"
    t.append(body or "(empty)")
    return t


def _request_line(t: Text, what: str, r: Request) -> None:
    t.append(f"{what} #{r.rid} {r.kind}: ", style="bold")
    if r.t1 is None:
        t.append("running\n", style="yellow")
        return
    if r.error:
        t.append(f"error {r.error[:120]}\n", style="red")
        return
    u = r.usage or {}
    t.append(f"prompt {u.get('prompt_tokens', 0):,}  cached {u.get('cached_tokens', 0):,}  ")
    if u.get("cache_write_tokens"):
        t.append(f"written {u['cache_write_tokens']:,}  ", style="yellow")
    t.append(f"out {u.get('output_tokens', 0):,}  {u.get('seconds', 0.0):.1f}s  ")
    if r.hit is not None:
        t.append_text(hit_bar(r.hit))
    t.append("\n")


def log_line(m: RunModel, r: Request) -> Text:
    t = Text()
    t.append(f"{time.strftime('%H:%M:%S', time.localtime(r.t1 or r.t0))} ", style="dim")
    t.append(f"#{r.rid:<4}{r.kind[:5]:<6}", style="bold")
    n = m.nodes.get(r.node)
    t.append(f"{first_line(n.text, 20) if n else r.node[:20]:<21}", style="dim")
    if r.error:
        t.append(f" error {r.error[:60]}", style="red")
        return t
    u = r.usage or {}
    t.append(f"{fmt_tokens(u.get('prompt_tokens', 0)):>5} ")
    if r.hit is not None:
        t.append_text(hit_bar(r.hit, 6))
    t.append(f" →{fmt_tokens(u.get('output_tokens', 0)):>4} {u.get('seconds', 0.0):4.1f}s")
    return t


class SwarmView(App):
    CSS = """
    #head { height: 2; background: $boost; }
    #main { height: 1fr; }
    #tree { width: 3fr; border: round $primary 40%; }
    #side { width: 2fr; }
    #detail-box { height: 1fr; border: round $secondary 40%; }
    #log { height: 12; border: round $accent 40%; }
    """
    BINDINGS: ClassVar = [
        Binding("q", "quit", "quit"),
        Binding("f", "toggle_follow", "follow newest"),
        Binding("d", "toggle_dead", "hide collected"),
        Binding("e", "expand_all", "expand all"),
        Binding("c", "collapse_all", "collapse all"),
        Binding("b", "best", "best score"),
    ]

    def __init__(self, path: str, *, poll: float = 0.25, follow: bool = True):
        super().__init__()
        self.path = path
        self.poll = poll
        self.follow = follow
        self.hide_dead = False
        self.model = RunModel()
        self._at = 0
        self._tail = b""  # the last bytes read: they show whether the file was rewritten
        self._buf = b""
        self._tnodes: dict[str, TreeNode] = {}
        self._selected: str | None = None
        self._logged = 0

    def compose(self) -> ComposeResult:
        yield Static(id="head")
        with Horizontal(id="main"):
            tree: Tree[str] = Tree("(waiting for events)", id="tree")
            tree.show_root = True
            tree.guide_depth = 2
            yield tree
            with Vertical(id="side"):
                with VerticalScroll(id="detail-box"):
                    yield Static("select a node", id="detail")
                yield RichLog(id="log", wrap=False, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.title = "swarmrib"
        self.query_one("#tree", Tree).border_title = "context tree"
        self.query_one("#detail-box").border_title = "span"
        self.query_one("#log", RichLog).border_title = "requests"
        self.refresh_side()
        self.tick()
        self.set_interval(self.poll, self.tick)

    # -- data -----------------------------------------------------------------

    def read_new(self) -> int:
        try:
            # open by name on every poll, because the file can be replaced; bytes, because a write can split a character
            with open(self.path, "rb") as f:
                f.seek(self._at - len(self._tail))
                if f.read(len(self._tail)) != self._tail:
                    f.seek(0)
                    self._at, self._tail, self._buf = 0, b"", b""
                    self.model = RunModel()
                chunk = f.read()
        except FileNotFoundError:
            return 0
        except IsADirectoryError:  # it did not exist when the viewer started
            self.exit(return_code=1, message=f"{self.path} is a folder: start the viewer again to open its newest run")
            return 0
        if not chunk:
            return 0
        self._at += len(chunk)
        self._tail = (self._tail + chunk[-256:])[-256:]
        self._buf += chunk
        *lines, self._buf = self._buf.split(b"\n")
        return self.model.feed_lines(lines)

    def tick(self) -> None:
        nodes = self.model.nodes
        if not self.read_new() and nodes is self.model.nodes:
            return
        tree = self.query_one("#tree", Tree)
        new = self.model.take_new()
        dirty = self.model.take_dirty()
        dirty.difference_update(new)  # new labels already reflect the entire batch
        log = self.query_one("#log", RichLog)
        if nodes is not self.model.nodes:
            log.clear()
            self._logged = 0
            self._selected = None
            self._rebuild()
        elif self.hide_dead and any(self._visible(i) != (i in self._tnodes) for i in dirty):
            self._rebuild()
        else:
            for nid in new:
                self._add(tree, nid)
            for nid in dirty:
                if nid in self._tnodes:
                    self._tnodes[nid].set_label(node_label(self.model, self.model.nodes[nid]))
        for rid in self.model.finished[self._logged :]:
            log.write(log_line(self.model, self.model.requests[rid]))
        self._logged = len(self.model.finished)
        if self.follow and new:
            self._follow_newest(new)
        elif self._selected is None and tree.root.data:
            self._jump(tree.root)
        self.refresh_side()

    def _visible(self, nid: str) -> bool:
        return not (self.hide_dead and not self.model.nodes[nid].alive)

    def _add(self, tree: Tree, nid: str) -> None:
        n = self.model.nodes[nid]
        if not self._visible(nid):
            return
        if n.parent is None:
            tree.root.set_label(node_label(self.model, n))
            tree.root.data = nid
            tree.root.expand()
            self._tnodes[nid] = tree.root
            return
        parent = self._tnodes.get(n.parent)
        if parent is None:
            return
        self._tnodes[nid] = parent.add(node_label(self.model, n), data=nid, expand=True)

    def _jump(self, target: TreeNode) -> None:
        parent = target.parent
        while parent is not None:
            if not parent.is_expanded:
                parent.expand()
            parent = parent.parent
        tree = self.query_one("#tree", Tree)
        # Textual assigns line numbers lazily after add/expand, before move_cursor reads them.
        _ = tree.last_line
        tree.move_cursor(target)
        self._selected = target.data

    def _follow_newest(self, ids: list[str]) -> None:
        for nid in reversed(ids):
            if nid in self._tnodes:
                self._jump(self._tnodes[nid])
                break

    def _rebuild(self) -> None:
        tree = self.query_one("#tree", Tree)
        tree.reset("(waiting for events)")
        self._tnodes.clear()
        for nid in self.model.order:
            self._add(tree, nid)
        self._jump(self._tnodes.get(self._selected, tree.root))

    def refresh_side(self) -> None:
        self.query_one("#head", Static).update(header_text(self.model, self.path, self.follow, self.hide_dead))
        if self._selected and self._selected in self.model.nodes:
            self.query_one("#detail", Static).update(detail_text(self.model, self._selected))
        else:
            self.query_one("#detail", Static).update("select a node")

    # -- events -----------------------------------------------------------------

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        nid = event.node.data
        if nid and nid != self._selected and self._tnodes.get(nid) is event.node and event.node.tree.cursor_node is event.node:
            self._selected = nid  # picked by hand: _jump sets _selected itself
            self.follow = False
            self.refresh_side()

    def on_tree_node_selected(self) -> None:
        # a click or Enter on the span that follow has just picked highlights nothing new
        self.follow = False
        self.refresh_side()

    def action_toggle_follow(self) -> None:
        self.follow = not self.follow
        if self.follow:
            self._follow_newest(self.model.order)
        self.refresh_side()

    def action_toggle_dead(self) -> None:
        self.hide_dead = not self.hide_dead
        self._rebuild()
        self.refresh_side()

    def action_expand_all(self) -> None:
        self.query_one("#tree", Tree).root.expand_all()

    def action_collapse_all(self) -> None:
        tree = self.query_one("#tree", Tree)
        self._jump(tree.root)
        tree.root.collapse_all()
        tree.root.expand()
        self.refresh_side()

    def action_best(self) -> None:
        scored = [n for n in self.model.nodes.values() if n.score is not None and n.alive]
        if not scored:
            return
        best = max(scored, key=lambda n: n.score or 0.0)
        tn = self._tnodes.get(best.id)
        if tn is not None:
            self.follow = False
            self._jump(tn)
            self.refresh_side()
