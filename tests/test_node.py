import json
from fractions import Fraction

import pytest

import swarmrib as sr


def test_same_content_is_the_same_node():
    root = sr.ctx("sys")
    assert root.user("q") is root.user("q")
    assert root.user("q") is not root.user("q2")


def test_messages_merge_same_role_spans():
    root = sr.ctx("sys")
    n = root.user("corpus ").add("question").assistant("ans").user("more")
    assert n.messages() == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "corpus question"},
        {"role": "assistant", "content": "ans"},
        {"role": "user", "content": "more"},
    ]


def test_empty_system_root_is_omitted():
    assert sr.ctx().user("hi").messages() == [{"role": "user", "content": "hi"}]


def test_rewind_reopens_the_turn_at_the_cut():
    a = sr.ctx().user("q").assistant("First. We assume X holds. Then Y.")
    cut = a.find(r"we assume")
    r = a.rewind(cut)
    assert r.parent is a.parent and r.open_turn
    assert r.messages()[-1] == {"role": "assistant", "content": "First. "}
    injected = r.assistant("Suppose instead that X fails. ", partial=True)
    assert injected.messages()[-1]["content"] == "First. Suppose instead that X fails. "


def test_rewind_bounds():
    a = sr.ctx().user("q").assistant("abc")
    with pytest.raises(ValueError):
        a.rewind(4)
    assert a.find("zzz") is None


def test_gc_drops_whole_subtree_and_keeps_siblings():
    root = sr.ctx()
    trunk = root.user("trunk")
    keep, drop = trunk.add(" a"), trunk.add(" b")
    deep = drop.assistant("x").user("y")
    assert trunk in root.tree.branch_points()
    assert root.tree.gc([drop]) == 3
    assert not deep.alive and keep.alive
    assert trunk not in root.tree.branch_points()
    with pytest.raises(ValueError):
        root.tree.gc([root])


def test_best_by_score():
    root = sr.ctx()
    kids = root.user("t").fork(3, lambda i, n: n.add(f" {i}"))
    for k, s in zip(kids, [0.2, 0.9, 0.5]):
        k.score = s
    assert root.tree.best(1) == [kids[1]]
    assert root.tree.best(1, lower_is_better=True) == [kids[0]]


def test_a_score_without_a_finite_value_is_written_as_null(tmp_path):
    path = tmp_path / "events.jsonl"
    q = sr.ctx(events=str(path)).user("q")
    for score in (0.9, float("-inf"), float("nan")):
        q.score = score
    q.tree.events.close()
    events = [json.loads(line, parse_constant=lambda name: pytest.fail(f"{name} is not JSON")) for line in path.read_text().splitlines()]
    assert [e["score"] for e in events if e["ev"] == "score"] == [0.9, None, None]


def test_a_score_of_another_number_type_reaches_the_log(tmp_path):
    path = tmp_path / "events.jsonl"
    q = sr.ctx(events=str(path)).user("q")
    q.score = Fraction(3, 4)  # json refuses it like a NumPy int64
    q.tree.events.close()
    assert q.score == Fraction(3, 4)
    assert json.loads(path.read_text().splitlines()[-1])["score"] == 0.75


def test_content_cannot_change_after_interning():
    root = sr.ctx()
    q = root.user("q")
    with pytest.raises(AttributeError):
        q.text = "changed"
    with pytest.raises(AttributeError):
        del q.parent
    assert root.user("q").turn_text() == "q"


def test_gc_revival_restores_only_the_rebuilt_path():
    root = sr.ctx()
    trunk = root.user("q")
    a, b = trunk.add("a"), trunk.add("b")
    answer = a.assistant("answer")
    root.tree.gc([trunk])
    assert a.assistant("answer") is answer
    assert list(root.descendants()) == [trunk, a, answer]
    assert not b.alive


def test_invalid_gc_is_atomic_and_equal_content_does_not_join_trees():
    root = sr.ctx()
    a, foreign = root.user("q"), sr.ctx().user("q")
    with pytest.raises(ValueError):
        a.common_ancestor(foreign)
    for invalid in (root, foreign):
        with pytest.raises(ValueError):
            root.tree.gc([a, invalid])
        assert a.alive and foreign.alive
