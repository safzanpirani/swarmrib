import asyncio
import json
import time
from email.utils import formatdate

import httpx
import pytest

import swarmrib as sr


def _transport(seen, reply):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handler)


def _both(transport):
    return sr.OpenAIBackend("http://x/v1", "m", transport=transport), sr.AnthropicBackend("claude-x", api_key="k", transport=transport)


async def test_openai_reads_cached_tokens_from_usage_details():
    seen = []
    reply = {
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 96}},
    }
    b = sr.OpenAIBackend("http://x/v1", "m", transport=_transport(seen, reply))
    c = await b.generate(sr.ctx("s").user("q"), max_tokens=5, temperature=0, stop=None)
    assert (c.text, c.usage.prompt_tokens, c.usage.cached_tokens) == ("hi", 100, 96)
    assert seen[0]["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]


async def test_a_warm_request_behind_openrouter_asks_for_16_tokens():
    seen = []
    for url in ("https://openrouter.ai/api/v1", "http://x/v1"):
        await sr.OpenAIBackend(url, "m", transport=_transport(seen, {"choices": [{"message": {"content": "hi"}}]})).warm(sr.ctx().user("q"))
    assert [body["max_tokens"] for body in seen] == [16, 1]


async def test_openai_reads_llamacpp_timings_and_continues_open_turns():
    seen = []
    reply = {
        "choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 1},
        "timings": {"cache_n": 42, "prompt_n": 8},
    }
    b = sr.OpenAIBackend("http://x/v1", "m", open_turns="flag", transport=_transport(seen, reply))
    node = sr.ctx().user("q").assistant("partial", partial=True)
    c = await b.generate(node, max_tokens=5, temperature=0, stop=["\n"])
    assert c.usage.cached_tokens == 42
    assert seen[0]["continue_final_message"] is True and seen[0]["add_generation_prompt"] is False
    assert seen[0]["messages"][-1] == {"role": "assistant", "content": "partial"}
    assert seen[0]["stop"] == ["\n"]


def test_anthropic_breakpoints_mark_request_and_deepest_branch_points():
    b = sr.AnthropicBackend("claude-x", api_key="k")
    root = sr.ctx("sys")
    trunk = root.user("corpus")
    kids = trunk.fork(2, lambda i, n: n.add(f" q{i}"))
    sub = kids[0].assistant("a").user("follow")
    sub2 = kids[0].assistant("b")  # makes kids[0] a branch point too
    assert sub2 is not None
    marks = b.breakpoints(sub)
    assert marks == {sub.id, kids[0].id, trunk.id}
    body = b.payload(sub, max_tokens=10, temperature=0, stop=None)
    assert body["system"] == [{"type": "text", "text": "sys"}]
    first_user = body["messages"][0]["content"]
    assert [blk["text"] for blk in first_user] == ["corpus", " q0"]
    assert all("cache_control" in blk for blk in first_user)
    assert sum("cache_control" in blk for m in body["messages"] for blk in m["content"]) == 3


def test_anthropic_marks_the_request_and_the_three_deepest_branch_points():
    b = sr.AnthropicBackend("claude-x", api_key="k")
    n = sr.ctx().user("u0")
    forks = []
    for i in range(8):
        forks.append(n)
        n.add(f" side{i}")  # sibling makes n a branch point
        n = n.add(f" main{i}")
    assert b.breakpoints(n) == {x.id for x in (n, *forks[-3:])}


def test_anthropic_finds_a_warm_trunk_up_to_79_spans_back():
    b = sr.AnthropicBackend("claude-x", api_key="k")

    def found(node, entry):  # a breakpoint searches 20 blocks, itself included
        path, marks = node.path(), b.breakpoints(node)
        assert len(marks) <= 4
        return any(entry in path[max(0, i - 19) : i + 1] for i, n in enumerate(path) if n.id in marks)

    trunk = node = sr.ctx("s").user("corpus")
    for i in range(79):
        node = node.add(f" doc {i}")
        assert found(node, trunk), i
    # forks come first: this one is too far away to be reached in steps
    trunk.add("other")
    assert trunk.id in b.breakpoints(node.add("a").add("b"))


async def test_anthropic_prefill_is_stripped_and_usage_is_normalised():
    seen = []
    reply = {
        "content": [{"type": "text", "text": " more"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 90, "output_tokens": 3},
    }
    b = sr.AnthropicBackend("claude-x", api_key="k", ttl="1h", transport=_transport(seen, reply))
    node = sr.ctx().user("q").assistant("We assume ", partial=True)
    c = await b.generate(node, max_tokens=5, temperature=0, stop=None)
    assert seen[0]["messages"][-1]["content"][0]["text"] == "We assume"
    assert seen[0]["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    u = c.usage
    assert (u.prompt_tokens, u.cached_tokens, u.cache_write_tokens, u.fresh_tokens) == (1000, 900, 90, 100)


async def test_openai_emulates_open_turns_for_servers_that_restart_them():
    seen = []
    reply = {"choices": [{"message": {"content": "5 6"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}
    b = sr.OpenAIBackend("http://x/v1", "m", open_turns="emulate", transport=_transport(seen, reply))
    node = sr.ctx().user("count").assistant("1 2 3 4 ", partial=True)
    await b.generate(node, max_tokens=5, temperature=0, stop=None)
    msgs = seen[0]["messages"]
    assert msgs[-2] == {"role": "assistant", "content": "1 2 3 4 "}
    assert msgs[-1]["role"] == "user" and "continue" in msgs[-1]["content"].lower()
    assert "continue_final_message" not in seen[0]


async def test_openai_strips_an_echoed_prefill():
    reply = {
        "choices": [{"message": {"content": "1 2 3 4 5 6"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2},
    }
    b = sr.OpenAIBackend("http://x/v1", "m", transport=_transport([], reply))
    node = sr.ctx().user("count").assistant("1 2 ", partial=True).assistant("3 4", partial=True)
    c = await b.generate(node, max_tokens=5, temperature=0, stop=None)
    assert c.text == " 5 6"


async def test_flag_mode_preserves_a_repeated_prefix():
    reply = {"choices": [{"message": {"content": "ha!"}}]}
    b = sr.OpenAIBackend("http://x/v1", "m", open_turns="flag", transport=_transport([], reply))
    node = sr.ctx().user("laugh").assistant("ha", partial=True)
    c = await b.generate(node, max_tokens=5, temperature=0, stop=None)
    assert c.text == "ha!"


def test_rewind_to_start_sends_no_empty_prefill_or_nudge():
    node = sr.ctx().user("question ").assistant("answer").rewind(0)
    for mode in ("native", "flag", "emulate"):
        b = sr.OpenAIBackend("http://x/v1", "m", open_turns=mode)
        body = b.payload(node, max_tokens=5, temperature=0, stop=None)
        assert body["messages"] == [{"role": "user", "content": "question "}]
        assert "continue_final_message" not in body
    b = sr.AnthropicBackend("claude-haiku-5-5", api_key="k")
    body = b.payload(node, max_tokens=5, temperature=0.8, stop=None)
    assert body["messages"][-1]["content"][0]["text"] == "question "
    assert "temperature" not in body


def test_anthropic_marks_last_nonblank_prefill_span_and_preserves_system_roles():
    b = sr.AnthropicBackend("claude-haiku-4-5", api_key="k")
    prefix = sr.ctx("rules").user("q").assistant("answer  ", partial=True)
    node = prefix.add(" \n").add("\t")
    body = b.payload(node, max_tokens=5, temperature=0, stop=None)
    # a fork sends "answer  ", so only the span before it is the same text there
    assert b.breakpoints(node) == {prefix.id, prefix.parent.id}
    assert [block["text"] for block in body["messages"][-1]["content"]] == ["answer"]
    assert "cache_control" in body["messages"][-1]["content"][0]
    assert body["temperature"] == 0


async def test_anthropic_generation_preserves_mid_conversation_system_roles():
    seen = []
    reply = {"content": [{"type": "text", "text": "answer"}]}
    b = sr.AnthropicBackend("claude-haiku-5-5", api_key="k", transport=_transport(seen, reply))
    await sr.gen(sr.ctx("rules", backend=b).user("q").system("update"))
    body = seen[0]
    assert [m["role"] for m in body["messages"]] == ["user", "system"]
    assert body["system"][0]["text"] == "rules"


@pytest.mark.parametrize("status", [302, 400])
async def test_http_errors_and_redirects_name_the_status_and_the_answer(status):
    for b in _both(httpx.MockTransport(lambda request: httpx.Response(status, text="use another address"))):
        with pytest.raises(RuntimeError, match=f"answered {status}: use another address"):
            await b.warm(sr.ctx().user("q"))


async def test_an_error_inside_a_200_answer_is_raised():
    err = {"code": 502, "message": "provider went away"}
    for reply in ({"error": err}, {"choices": [{"message": {"content": "The key pre"}, "finish_reason": "error", "error": err}]}):
        b = sr.OpenAIBackend("http://x/v1", "m", transport=_transport([], reply))
        with pytest.raises(RuntimeError, match="provider went away"):
            await b.generate(sr.ctx().user("q"), max_tokens=5, temperature=0, stop=None)


def test_a_backend_works_in_a_second_event_loop(monkeypatch):
    async def handle(self, request):
        # a real connection fails like this once the loop it was opened in is closed
        if self.__dict__.setdefault("loop", asyncio.get_running_loop()) is not asyncio.get_running_loop():
            raise RuntimeError("Event loop is closed")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}], "content": [{"type": "text", "text": "hi"}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    for b in _both(None):
        q = sr.ctx(backend=b).user("q")
        asyncio.run(sr.warm(q))
        (out,) = asyncio.run(sr.gen(q))
        assert out.text == "hi"


def _answers(monkeypatch, *answers):
    """A transport that gives these answers in turn, and the pauses taken between them."""
    pauses, left = [], list(answers)

    async def sleep(delay):
        pauses.append(delay)

    def handler(request):
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return httpx.MockTransport(handler), pauses


async def test_temporary_errors_are_sent_again(monkeypatch):
    reply = {"choices": [{"message": {"content": "hi"}}], "content": [{"type": "text", "text": "hi"}]}
    for i in range(2):
        transport, pauses = _answers(
            monkeypatch,
            httpx.Response(429, headers={"retry-after": "20"}),
            httpx.ConnectError("refused"),
            httpx.Response(529),
            httpx.Response(200, json=reply),
        )
        c = await _both(transport)[i].generate(sr.ctx().user("q"), max_tokens=5, temperature=0, stop=None)
        assert c.text == "hi"
        assert pauses[0] == 20 and 2 <= pauses[1] <= 3 and 4 <= pauses[2] <= 6


async def test_errors_that_stay_are_raised(monkeypatch):
    q = sr.ctx().user("q")
    transport, pauses = _answers(monkeypatch, *[httpx.Response(503, text="loading")] * 4)
    with pytest.raises(RuntimeError, match="answered 503: loading"):
        await _both(transport)[0].warm(q)
    assert len(pauses) == 3
    for status, wait in ((429, "3600"), (500, "1")):  # a long wait, and an error that is not temporary
        transport, pauses = _answers(monkeypatch, httpx.Response(status, headers={"retry-after": wait}, text="no"))
        with pytest.raises(RuntimeError, match=f"answered {status}: no"):
            await _both(transport)[0].warm(q)
        assert pauses == []


async def test_retry_after_may_be_a_date(monkeypatch):
    q = sr.ctx().user("q")
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    soon, late = (httpx.Response(429, headers={"retry-after": formatdate(time.time() + s, usegmt=True)}, text="no") for s in (30, 120))
    transport, pauses = _answers(monkeypatch, soon, httpx.Response(429, headers={"retry-after": "later"}), ok)
    await _both(transport)[0].warm(q)
    assert 20 < pauses[0] <= 30 and 2 <= pauses[1] <= 3
    transport, pauses = _answers(monkeypatch, late)
    with pytest.raises(RuntimeError, match="answered 429: no"):
        await _both(transport)[0].warm(q)
    assert pauses == []


async def test_retry_after_may_be_a_fraction(monkeypatch):
    q = sr.ctx().user("q")
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    transport, pauses = _answers(monkeypatch, httpx.Response(429, headers={"retry-after": "12.5"}), ok)
    await _both(transport)[0].warm(q)
    assert pauses == [12.5]


async def test_sim_keeps_the_longer_entry_and_reports_its_latency():
    b = sr.SimBackend(capacity_chars=250, latency=0.01, reply=lambda node, seed: "r" * 100)
    q = sr.ctx(backend=b).user("q" * 100)
    (out,) = await sr.gen(q)
    assert out.usage.seconds > 0.005
    await sr.warm(q)  # a prefix of the entry above; as an entry of its own it would push that one out
    c = await b.generate(out.user("next"), max_tokens=1, temperature=0, stop=None)
    assert c.usage.cached_tokens >= 50


async def test_openai_reads_the_key_file_when_the_key_is_empty(tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("secret\n")
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    for key in (None, ""):
        b = sr.OpenAIBackend("http://x/v1", "m", api_key=key, api_key_file=str(key_file), transport=httpx.MockTransport(handler))
        await b.warm(sr.ctx().user("q"))
    assert seen == ["Bearer secret"] * 2


def test_anthropic_from_env_takes_the_general_key_last(tmp_path, monkeypatch):
    key_file = tmp_path / "key"
    key_file.write_text("from file\n")
    monkeypatch.setenv("SWARMRIB_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "own")
    monkeypatch.setenv("SWARMRIB_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("SWARMRIB_API_KEY", "general")
    assert sr.from_env()._http.headers["x-api-key"] == "own"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert sr.from_env()._http.headers["x-api-key"] == "from file"
    monkeypatch.delenv("SWARMRIB_API_KEY_FILE")
    assert sr.from_env()._http.headers["x-api-key"] == "general"


async def test_anthropic_refuses_an_empty_user_turn_but_forks_from_it():
    seen = []
    b = sr.AnthropicBackend("claude-x", api_key="k", transport=_transport(seen, {"content": [{"type": "text", "text": "hi"}]}))
    b.min_warm_chars = 0
    q = sr.ctx("s", backend=b).user("q")
    empty = q.assistant("a").user("")
    for node in (empty, sr.ctx("s", backend=b).user("")):
        with pytest.raises(ValueError, match="empty user turn"):
            await sr.gen(node)
    assert seen == []
    await sr.gen([empty.add("x"), empty.add("y")])
    warmed, *asks = [[m["content"][-1]["text"] for m in body["messages"]] for body in seen]
    assert warmed == ["q"] and asks == [["q", "a", "x"], ["q", "a", "y"]]
    await sr.gen(q.add(""))  # the turn has text, the last span does not


def test_anthropic_refuses_an_empty_user_turn_that_was_answered():
    b = sr.AnthropicBackend("claude-x", api_key="k")

    def roles(node):
        return [m["role"] for m in b.payload(node, max_tokens=5, temperature=0, stop=None)["messages"]]

    first = sr.ctx("s").user("q").assistant("first")
    empty = first.user("")
    for node in (empty.assistant("second", partial=True), empty.assistant("second").user("next"), empty.assistant("", partial=True)):
        with pytest.raises(ValueError, match="empty user turn"):
            roles(node)
    # an empty span is fine in a turn that has text
    assert roles(empty.add("more").add("").assistant("second").user("next")) == ["user", "assistant", "user", "assistant", "user"]
    assert roles(first.add("").user("next")) == ["user", "assistant", "user"]


async def test_anthropic_refuses_an_empty_user_turn_with_only_system_text_behind_it():
    seen = []
    b = sr.AnthropicBackend("claude-x", api_key="k", transport=_transport(seen, {"content": [{"type": "text", "text": "hi"}]}))
    b.min_warm_chars = 0
    rules = sr.ctx("s", backend=b).user("").system("rules")
    for node in (rules, rules.assistant("a", partial=True), rules.assistant("a").user("next")):
        with pytest.raises(ValueError, match="empty user turn"):
            await sr.gen(node)
    assert seen == []
    # questions behind it are fine, but the part they share is no request yet
    await sr.gen([rules.user("x"), rules.user("y")])
    assert [body["messages"][0]["content"][0]["text"] for body in seen] == ["x", "y"]
    assert all([block["text"] for block in body["system"]] == ["s", "rules"] for body in seen)


async def test_anthropic_sends_no_block_of_whitespace_alone():
    seen = []
    b = sr.AnthropicBackend("claude-x", api_key="k", transport=_transport(seen, {"content": [{"type": "text", "text": "hi"}]}))
    b.min_warm_chars = 0
    corpus = sr.ctx("rules", backend=b).system("\n").user("\n").add("corpus")
    trunk = corpus.add("\n\n")
    (reply, _) = await sr.gen([trunk.add("q1"), trunk.add("q2")])
    await sr.gen(reply.user("\n").add("next").add(" "))
    texts = [[[block["text"] for block in m["content"]] for m in body["messages"]] for body in seen]
    # the warm request is the start of both questions
    assert texts == [[["\ncorpus"]], [["\ncorpus", "\n\nq1"]], [["\ncorpus", "\n\nq2"]], [["\ncorpus", "\n\nq1"], ["hi"], ["\nnext"]]]
    assert all(body["system"] == [{"type": "text", "text": "rules"}] for body in seen)
    assert all("cache_control" in body["messages"][0]["content"][0] for body in seen)
    with pytest.raises(ValueError, match="empty user turn"):
        await sr.gen(reply.user(" \n"))


async def test_anthropic_warms_a_blank_user_turn_from_further_up():
    seen = []
    b = sr.AnthropicBackend("claude-x", api_key="k", transport=_transport(seen, {"content": [{"type": "text", "text": "hi"}]}))
    b.min_warm_chars = 0
    blank = sr.ctx(backend=b).user("q").assistant("a").user("\n")
    await sr.gen([blank.add("x"), blank.add("y")])
    assert [body["messages"][-1]["content"][-1]["text"] for body in seen] == ["q", "\nx", "\ny"]
