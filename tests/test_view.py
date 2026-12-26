import asyncio
import json
import os

import pytest

import swarmrib as sr
from swarmrib.view.demo import run_demo
from swarmrib.view.model import RunModel, load

TRUNK = "lorem ipsum dolor sit amet " * 400


async def test_events_record_nodes_requests_scores_and_gc(tmp_path):
    path = tmp_path / "events.jsonl"
    b = sr.SimBackend(concurrency=4, min_warm_chars=0)
    root = sr.ctx("sys", backend=b, events=str(path))
    kids = root.user(TRUNK).fork(3, lambda i, n: n.add(f" q{i}"))
    outs = await sr.gen(kids, max_tokens=8)
    outs[0].score = 0.5
    outs[0].score = 0.5
    root.tree.gc([kids[1]])
    root.tree.gc([kids[1]])
    assert kids[1].assistant(outs[1].text) is outs[1]
    kids[1].assistant(outs[1].text)
    root.tree.events.close()
    evs = [json.loads(line) for line in path.read_text().splitlines()]
    kinds = [e["ev"] for e in evs]
    assert kinds[0] == "run" and evs[0]["backend"] == "sim"
    assert kinds.count("node") == len(root.tree._nodes)
    assert kinds.count("req_start") == kinds.count("req_end") == 4  # one warm + three gens
    ends = [e for e in evs if e["ev"] == "req_end" and e["kind"] == "gen"]
    assert {e["child"] for e in ends} == {o.id for o in outs}
    created = {e["id"]: i for i, e in enumerate(evs) if e["ev"] == "node"}
    assert all(created[e["child"]] < evs.index(e) for e in ends)
    assert kinds.count("score") == kinds.count("gc") == 1
    assert [e["id"] for e in evs if e["ev"] == "revive"] == [kids[1].id, outs[1].id]
    assert {"ev": "score", "id": outs[0].id, "score": 0.5}.items() <= next(e for e in evs if e["ev"] == "score").items()
    gc = next(e for e in evs if e["ev"] == "gc")
    assert set(gc["ids"]) == {kids[1].id, outs[1].id}


@pytest.mark.parametrize("request_fn", [sr.gen, sr.warm])
async def test_cancelled_request_has_one_end(tmp_path, request_fn):
    started = asyncio.Event()

    class Blocked(sr.Backend):
        async def generate(self, node, **kwargs):
            started.set()
            await asyncio.Future()

    path = tmp_path / "events.jsonl"
    node = sr.ctx(backend=Blocked(), events=str(path)).user("ask")
    task = asyncio.create_task(request_fn(node))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    node.tree.events.close()
    m = load(str(path))
    assert not m.in_flight() and m.total().errors == 1
    assert "CancelledError" in m.requests[1].error


async def test_bad_completion_ends_request(tmp_path):
    path = tmp_path / "events.jsonl"
    node = sr.ctx(backend=sr.SimBackend(reply=lambda *_: "\ud800"), events=str(path)).user("ask")
    with pytest.raises(UnicodeEncodeError):
        await sr.gen(node)
    node.tree.events.close()
    m = load(str(path))
    assert m.total().errors == 1 and not m.in_flight()


def test_load_skips_a_last_line_cut_inside_a_character(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes('{"ev":"node","id":"a","role":"user","text":"é"}\n{"ev":"node","id":"b","role":"user","text":"é'.encode()[:-1])
    m = load(str(path))
    assert m.order == ["a"] and m.nodes["a"].text == "é"


def test_late_nodes_and_replayed_requests():
    m = RunModel()
    start = {"ev": "req_start", "rid": 1, "kind": "gen", "node": "q"}
    end = {**start, "ev": "req_end", "child": "a", "usage": {"prompt_tokens": 3, "cached_tokens": 2}}
    m.apply(start)
    m.apply(start)
    m.apply({"ev": "score", "id": "a", "score": 1})
    m.apply({"ev": "node", "id": "a", "parent": "q", "role": "assistant"})
    m.apply({"ev": "node", "id": "q", "role": "user", "text": "x"})
    assert m.nodes["q"].in_flight == 1
    m.apply(end)
    m.apply(end)
    m.apply(start)
    assert m.total().requests == 1 and m.nodes["q"].in_flight == 0 and not m.in_flight()
    assert m.nodes["q"].children == ["a"] and m.nodes["q"].partly == 1
    assert m.nodes["a"].score == 1 and m.nodes["a"].made_by == 1
    m.apply({"ev": "run", "backend": "next"})
    m.apply({**end, "usage": {"prompt_tokens": 3}})
    m.apply(start)
    m.apply({"ev": "node", "id": "q", "role": "user", "text": "y"})
    assert m.order == ["q"] and not m.in_flight() and m.total().requests == 1
    assert m.nodes["q"].recomputed == 1 and not m.hottest()


def test_model_attributes_cached_share_to_the_trunk():
    m = RunModel()
    m.feed_lines(
        [
            json.dumps(e)
            for e in [
                {"ev": "node", "t": 1, "id": "r", "parent": None, "role": "system", "chars": 0, "text": ""},
                {"ev": "node", "t": 1, "id": "trunk", "parent": "r", "role": "user", "chars": 900, "text": "x" * 900},
                {"ev": "node", "t": 1, "id": "q", "parent": "trunk", "role": "user", "chars": 100, "text": "y" * 100},
                {"ev": "req_start", "t": 2, "rid": 1, "kind": "gen", "node": "q"},
                {"ev": "node", "t": 3, "id": "a", "parent": "q", "role": "assistant", "chars": 10, "text": "z" * 10},
                {
                    "ev": "req_end",
                    "t": 3,
                    "rid": 1,
                    "kind": "gen",
                    "node": "q",
                    "child": "a",
                    "usage": {"prompt_tokens": 250, "cached_tokens": 225, "output_tokens": 3, "seconds": 1.0},
                },
            ]
        ]
    )
    assert m.requests[1].split == {"r": "reused", "trunk": "reused", "q": "fresh"}
    assert m.nodes["trunk"].reused == 1 and m.nodes["q"].recomputed == 1
    assert m.nodes["a"].made_by == 1 and m.nodes["q"].in_flight == 0
    assert m.total().hit == pytest.approx(0.9)


async def test_demo_run_reuses_the_trunk(tmp_path):
    path = tmp_path / "events.jsonl"
    await run_demo(str(path), latency=0)
    m = load(str(path))
    assert not m.in_flight()
    assert m.totals["gen"].hit > 0.9
    hot = m.hottest(1)[0]
    assert hot.role == "user" and hot.chars > 50_000 and hot.reused >= 8
    # a collected branch goes with its question
    ends = [(m.nodes[r.node].alive, m.nodes[r.child].alive) for r in m.requests.values() if r.kind == "gen"]
    assert set(ends) == {(True, True), (False, False)}


async def test_demo_replies_answer_their_prompt(tmp_path):
    path = tmp_path / "events.jsonl"
    await run_demo(str(path), latency=0)
    m = load(str(path))
    replies = [(m.nodes[r.node], m.nodes[r.child]) for r in m.requests.values() if r.kind == "gen"]
    assert len(replies) == 15
    for ask, reply in replies:
        if ask.text.startswith("Through the lens of "):
            lens = ask.text.removeprefix("Through the lens of ").partition(",")[0]
            assert f"read for {lens}." in reply.text and reply.text.count("Assumption:") == 1
        else:
            assert "Assumption:" not in reply.text


def test_the_span_panel_counts_the_text_the_log_left_out():
    pytest.importorskip("textual")
    from swarmrib.view.tui import detail_text

    m = RunModel()
    m.apply({"ev": "node", "id": "a", "role": "user", "chars": 120_000, "text": "x" * 20_000, "trunc": True})
    assert "117,000 more chars" in detail_text(m, "a").plain
    m.apply({"ev": "node", "id": "b", "role": "user", "chars": 120_000, "text": "x" * 1_000, "trunc": True})
    assert "119,000 more chars" in detail_text(m, "b").plain


async def test_tui_shows_the_run_and_jumps_to_the_best_score(tmp_path):
    pytest.importorskip("textual")
    from textual.widgets import Static, Tree

    from swarmrib.view.tui import SwarmView

    path = tmp_path / "events.jsonl"
    await run_demo(str(path), latency=0)
    app = SwarmView(str(path))
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        tree = app.query_one("#tree", Tree)
        shown = []
        stack = [tree.root]
        while stack:
            node = stack.pop()
            shown.append(node.data)
            stack.extend(node.children)
        assert set(shown) == set(app.model.nodes)
        head = str(app.query_one("#head", Static).render())
        assert "cached" in head and "reused most" in head
        assert tree.cursor_node.data == app.model.order[-1]
        await pilot.press("c")
        await pilot.press("b")
        await pilot.pause()
        best = max((n for n in app.model.nodes.values() if n.score is not None and n.alive), key=lambda n: n.score)
        assert tree.cursor_node.data == best.id
        assert "score" in str(app.query_one("#detail", Static).render())
        assert "[follow]" not in str(app.query_one("#head", Static).render())
        await pilot.press("e", "f")
        assert tree.cursor_node.data == app.model.order[-1]
        await pilot.press("d")
        await pilot.pause()
        assert all(app.model.nodes[i].alive for i in app._tnodes)
        dead = next(n for n in app.model.nodes.values() if not n.alive and app.model.nodes[n.parent].alive)
        with path.open("a") as f:
            print(json.dumps({"ev": "revive", "id": dead.id}), file=f)
        app.tick()
        assert dead.id in app._tnodes
        with path.open("ab") as f:
            f.write(b'{"ev":"run","backend":"sim"}\n{"ev":"node","id":"new","role":"system","text":"\xc3')
            f.flush()
            app.tick()
            assert not app.model.nodes and not app._tnodes
            f.write(b'\xa9"}\n')
        app.tick()
        assert tree.cursor_node.data == "new" and app.model.nodes["new"].text == "é"


async def test_tui_starts_again_when_the_file_is_replaced(tmp_path):
    pytest.importorskip("textual")
    from textual.widgets import RichLog, Tree

    from swarmrib.view.tui import SwarmView

    def run(nid):
        events = [
            {"ev": "run", "backend": "sim"},
            {"ev": "node", "id": nid, "role": "user", "text": "x" * 300},
            {"ev": "req_start", "rid": 1, "kind": "gen", "node": nid},
            {"ev": "req_end", "rid": 1, "kind": "gen", "node": nid},
        ]
        return "".join(json.dumps(e) + "\n" for e in events)

    path, other = tmp_path / "events.jsonl", tmp_path / "other"
    path.write_text(run("a") + '{"ev":"no')
    app = SwarmView(str(path), poll=3600)
    async with app.run_test(size=(180, 50)):
        tree, log = app.query_one("#tree", Tree), app.query_one("#log", RichLog)
        assert tree.root.data == "a"
        other.write_text(run("b"))
        other.replace(path)
        app.tick()
        assert tree.root.data == "b" and app.model.order == ["b"]
        path.write_text('{"ev":"run"')
        app.tick()
        assert tree.root.data is None and not app._tnodes
        path.write_text('{"ev":"run"}\n' + run("c"))
        app.tick()
        assert tree.root.data == "c" and len(log.lines) == 1
        path.unlink()
        app.tick()
        assert tree.root.data == "c"


@pytest.mark.skipif(os.name == "nt", reason="opening a folder is a PermissionError on Windows")
async def test_tui_stops_when_its_path_becomes_a_folder(tmp_path):
    pytest.importorskip("textual")
    from swarmrib.view.tui import SwarmView

    app = SwarmView(str(tmp_path / "runs"), poll=3600)
    async with app.run_test():
        (tmp_path / "runs").mkdir()
        app.tick()
    assert app.return_code == 1


async def test_tui_stops_following_when_a_span_is_picked_by_hand(tmp_path):
    pytest.importorskip("textual")
    from textual.widgets import Static, Tree

    from swarmrib.view.tui import SwarmView

    path = tmp_path / "events.jsonl"

    def add(nid, parent):
        with path.open("a") as f:
            print(json.dumps({"ev": "node", "id": nid, "parent": parent, "role": "user", "text": f"text of {nid}"}), file=f)

    add("a", None)
    add("b", "a")
    app = SwarmView(str(path), poll=3600)
    async with app.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        tree, head, detail = app.query_one("#tree", Tree), app.query_one("#head", Static), app.query_one("#detail", Static)
        await pilot.press("c")
        await pilot.pause()
        assert "text of a" in str(detail.render()) and "[follow]" in str(head.render())
        add("c", "b")
        app.tick()
        await pilot.pause()
        assert tree.cursor_node.data == "c" and "[follow]" in str(head.render())
        await pilot.press("up")
        await pilot.pause()
        assert "text of b" in str(detail.render()) and "[follow]" not in str(head.render())
        add("d", "c")
        app.tick()
        await pilot.pause()
        assert tree.cursor_node.data == "b" and "text of b" in str(detail.render())
        await pilot.press("f", "enter")  # the span that follow stands on
        add("e", "d")
        app.tick()
        await pilot.pause()
        assert tree.cursor_node.data == "d" and "[follow]" not in str(head.render())
