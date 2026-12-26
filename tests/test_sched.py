import asyncio
import types

import pytest

import swarmrib as sr

TRUNK = "lorem ipsum dolor sit amet " * 1500  # ~40K chars, ~10K sim tokens


async def test_results_come_back_in_input_order_with_n_samples():
    b = sr.SimBackend(concurrency=4)
    root = sr.ctx(backend=b)
    kids = root.user("q").fork(3, lambda i, n: n.add(f" v{i}"))
    out = await sr.gen(kids, n=2, max_tokens=8)
    assert len(out) == 6
    assert [o.parent for o in out] == [kids[0], kids[0], kids[1], kids[1], kids[2], kids[2]]
    assert all(o.role == "assistant" and o.usage is not None for o in out)


async def test_open_turn_continues_the_same_message():
    b = sr.SimBackend(concurrency=1, reply=lambda node, seed: "continued.")
    a = sr.ctx(backend=b).user("q").assistant("Start. Assume", partial=True)
    (out,) = await sr.gen(a)
    assert out.messages()[-1] == {"role": "assistant", "content": "Start. Assumecontinued."}


async def test_refuses_a_finished_assistant_turn():
    a = sr.ctx(backend=sr.SimBackend()).user("q").assistant("done")
    with pytest.raises(ValueError, match="finished assistant turn"):
        await sr.gen(a)


async def test_serial_schedule_keeps_siblings_together():
    """Two trunks that cannot both stay resident: interleaved order thrashes, gen() does not."""

    def tree(backend):
        root = sr.ctx(backend=backend)
        a = root.user("A " + TRUNK)
        b = root.user("B " + TRUNK)
        ka = a.fork(3, lambda i, n: n.add(f" a{i}"))
        kb = b.fork(3, lambda i, n: n.add(f" b{i}"))
        return root, [x for pair in zip(ka, kb) for x in pair]  # a0 b0 a1 b1 a2 b2

    cap = len(TRUNK) + 2000  # room for one trunk at a time
    naive_b = sr.SimBackend(concurrency=1, capacity_chars=cap)
    _, interleaved = tree(naive_b)
    naive_cached = 0
    for n in interleaved:
        c = await naive_b.generate(n, max_tokens=8, temperature=0, stop=None)
        naive_cached += c.usage.cached_tokens

    sched_b = sr.SimBackend(concurrency=1, capacity_chars=cap)
    root, interleaved = tree(sched_b)
    await sr.gen(interleaved, max_tokens=8)
    sched_cached = root.tree.ledger.totals()["cached_tokens"]

    trunk_tokens = len(TRUNK) // 4
    assert naive_cached < trunk_tokens  # every switch evicted the other trunk
    assert sched_cached >= 4 * trunk_tokens  # 2 of 3 siblings per trunk hit


async def test_parallel_fanout_warms_the_trunk_once():
    def run(warm):
        b = sr.SimBackend(concurrency=8, latency=0.01)
        root = sr.ctx(backend=b)
        kids = root.user(TRUNK).fork(8, lambda i, n: n.add(f" branch {i}"))
        return root, sr.gen(kids, max_tokens=8, warm_trunks=warm)

    cold_root, job = run(False)
    await job
    warm_root, job = run(True)
    await job
    cold, hot = cold_root.tree.ledger, warm_root.tree.ledger
    assert cold.totals(["gen"])["cached_tokens"] == 0  # concurrent branches never see each other
    assert hot.totals(["warm"])["requests"] == 1
    assert hot.totals(["gen"])["hit_rate"] > 0.99
    assert hot.totals()["fresh_tokens"] < cold.totals()["fresh_tokens"] / 5


async def test_nested_forks_warm_each_level():
    b = sr.SimBackend(concurrency=8, latency=0.005)
    root = sr.ctx(backend=b)
    trunk = root.user(TRUNK)
    mids = trunk.fork(2, lambda i, n: n.add(f" mid {i} " + "x" * 8000))
    leaves = [m.add(f" leaf {j}") for m in mids for j in range(3)]
    await sr.gen(leaves, max_tokens=4)
    led = root.tree.ledger
    assert led.totals(["warm"])["requests"] == 3  # the trunk, then each mid
    assert led.totals(["gen"])["hit_rate"] > 0.99


async def test_keepalive_stops_after_gc():
    b = sr.SimBackend(concurrency=2)
    root = sr.ctx(backend=b)
    t = root.user("keep me warm")
    task = sr.keepalive([t], every=0.01)
    await asyncio.sleep(0.035)
    root.tree.gc([t])
    await asyncio.wait_for(task, 1)
    assert root.tree.ledger.totals(["keepalive"])["requests"] >= 2


async def test_invalid_batches_fail_before_a_request():
    b = sr.SimBackend(concurrency=0)
    q = sr.ctx(backend=b).user("q")
    with pytest.raises(ValueError, match="concurrency"):
        await asyncio.wait_for(sr.gen(q), 1)
    with pytest.raises(ValueError, match="n must"):
        await sr.gen(q, n=0, concurrency=1)
    with pytest.raises(ValueError, match="one tree"):
        await sr.gen([q, sr.ctx().user("q")], concurrency=1)
    assert not q.tree.ledger.entries


async def test_failed_batch_drains_siblings_before_returning():
    started = asyncio.Event()
    stopped = asyncio.Event()

    class Failing(sr.Backend):
        concurrency = 2

        async def generate(self, node, **kwargs):
            if node.text == "fail":
                await started.wait()
                raise RuntimeError("failed")
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

    root = sr.ctx(backend=Failing())
    with pytest.raises(RuntimeError, match="failed"):
        await asyncio.wait_for(sr.gen([root.user("wait"), root.user("fail")]), 1)
    assert stopped.is_set()


async def test_nested_finished_turns_do_not_rewarm_the_same_ancestor():
    trunk = sr.ctx(backend=sr.SimBackend()).user("prompt")
    leaves = [trunk.assistant(reply).user(q) for reply in ("a", "b") for q in ("c", "d")]
    await sr.gen(leaves)
    assert trunk.tree.ledger.totals(["warm"])["requests"] == 1
    assert trunk.tree.ledger.totals(iter(["gen"]))["requests"] == 4


async def test_keepalive_skips_collected_waiters_on_a_serial_backend():
    calls = []

    class Serial(sr.Backend):
        async def warm(self, node):
            calls.append(node)
            await asyncio.sleep(0)
            node.tree.gc(targets)
            return sr.Usage()

    root = sr.ctx(backend=Serial())
    targets = [root.user("a"), root.user("b")]
    await asyncio.wait_for(sr.keepalive(targets, every=0.001), 1)
    assert calls == targets[:1]


async def test_keepalive_survives_a_failed_touch():
    calls = []

    class Flaky(sr.Backend):
        async def warm(self, node):
            calls.append(node)
            if len(calls) == 1:
                raise RuntimeError("overloaded")
            node.tree.gc([node])
            return sr.Usage()

    trunk = sr.ctx(backend=Flaky()).user("q")
    with pytest.warns(UserWarning, match="overloaded"):
        await asyncio.wait_for(sr.keepalive([trunk], every=0.001), 1)
    assert calls == [trunk, trunk]


async def test_keepalive_touches_a_shared_trunk_once_and_keeps_its_period(monkeypatch):
    clock, delays, calls = [0.0], [], []
    real_sleep = asyncio.sleep

    async def sleep(delay):
        delays.append(delay)
        await real_sleep(0)

    class Slow(sr.SimBackend):
        async def warm(self, node):
            calls.append(node)
            clock[0] += 40
            if len(calls) == 2:
                node.tree.gc([node])
            return sr.Usage()

    trunk = sr.ctx(backend=Slow()).user("q")
    replies = await sr.gen(trunk, n=8, max_tokens=8)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr("swarmrib.sched.time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    calls.clear()
    await asyncio.wait_for(sr.keepalive(replies, every=270), 1)
    assert calls == [trunk, trunk]
    assert delays == [270, 230]


async def test_keepalive_without_a_backend_fails_at_once():
    with pytest.raises(ValueError, match="no backend"):
        sr.keepalive([sr.ctx().user("q")])


async def test_a_reply_after_gc_does_not_revive_its_trunk():
    class Pruned(sr.Backend):
        async def generate(self, node, **kwargs):
            node.tree.gc([trunk])
            return sr.Completion(text="late", usage=sr.Usage())

    trunk = sr.ctx(backend=Pruned()).user("q")
    ask = trunk.add(" a")
    (late,) = await sr.gen(ask)
    assert late.parent is ask and late.text == "late"
    assert not (trunk.alive or ask.alive or late.alive)
    trunk.tree.backend = sr.SimBackend()
    (again,) = await sr.gen(ask)  # asking for a collected node on purpose still revives it
    assert trunk.alive and ask.alive and again.alive


async def test_questions_that_share_only_a_system_prompt_are_not_warmed():
    root = sr.ctx("rules", backend=sr.SimBackend())
    await sr.gen([root.user("a"), root.user("b")])
    assert root.tree.ledger.totals(["warm"])["requests"] == 0


async def test_an_empty_user_turn_is_warmed_as_a_shared_trunk():
    root = sr.ctx(TRUNK, backend=sr.SimBackend(latency=0.01))
    await sr.gen(root.user("").fork(4, lambda i, n: n.add(f"q{i}")))
    led = root.tree.ledger
    assert led.totals(["warm"])["requests"] == 1
    assert led.totals(["gen"])["hit_rate"] > 0.99


async def test_warm_threshold_counts_the_whole_path():
    for limit, warms in ((101, 1), (102, 0)):
        root = sr.ctx("s" * 50, backend=sr.SimBackend(min_warm_chars=limit))
        trunk = root.user("u" * 50).add("!")
        assert trunk.chars() == 101
        await sr.gen([trunk.add("a"), trunk.add("b")])
        assert root.tree.ledger.totals(["warm"])["requests"] == warms
