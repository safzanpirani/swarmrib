"""Writes parallel.jsonl, an invented run for `swarmrib-view --demo` and the tests."""

import json
import pathlib
import random

rnd = random.Random(7)
events = []
rid = 0
T = 1_790_000_000.0


def put(ev, t, **kw):
    events.append({"ev": ev, "t": round(T + t, 3), **kw})


def node(t, id, parent, role, text, partial=False, chars=None):
    put("node", t, id=id, parent=parent, role=role, partial=partial, chars=chars or len(text), text=text, trunc=chars is not None)


def ask(t, took, at, child=None, text="", kind="gen", hit=0.99, prompt=31_400, error=None):
    global rid
    rid += 1
    put("req_start", t, rid=rid, kind=kind, node=at)
    if took is None:
        return
    if child:
        node(t + took, child, at, "assistant", text)
    usage = None if error else {"prompt_tokens": prompt, "cached_tokens": int(prompt * hit), "output_tokens": max(1, len(text) // 4), "seconds": took}
    put("req_end", t + took, rid=rid, kind=kind, node=at, child=child, usage=usage, error=error)


def score(t, id, s):
    put("score", t, id=id, score=s)


put("run", 0, v=1, backend="openai", model="inkling-2-mini")
node(0, "sys", None, "system", "You make slow programs fast. Measure before you claim.")
node(0, "code", "sys", "user", "Here is the image resizer and its profile. " + "def resize(img, w, h): ... " * 40, chars=121_000)
ask(0.1, 6.2, "code", kind="warm", hit=0, prompt=31_200)

IDEAS = ["the memory layout", "the inner loop", "the number of copies", "the thread pool", "the filter weights", "reading the file", "the colour conversion", "the output encoder"]
ends = []
for i, idea in enumerate(IDEAS):
    t = 6.4 + 0.03 * i
    node(t, f"q{i}", "code", "user", f"Name the one change that would make {idea} faster, and how to measure it.")
    took = rnd.uniform(2.4, 6.5)
    if i == 3:
        ask(t, 3.1, f"q{i}", error="HTTP 500: the server ran out of slots")
        ask(t + 3.3, 4.0, f"q{i}", f"a{i}", "Reuse the pool between calls. Starting eight threads costs 0.6 ms a picture.", hit=0.99)
        took = 7.3
    else:
        ask(t, took, f"q{i}", f"a{i}", f"Change {idea}. Expect about {rnd.randint(8, 40)} % less time; measure it with 200 pictures of 12 megapixels.", hit=0.02 if i == 6 else 0.99)
    ends.append(t + took)
S = [0.41, 0.83, 0.62, 0.38, 0.77, 0.12, 0.35, 0.29]
for i, s in enumerate(S):
    score(max(ends) + 0.1, f"a{i}", s)

# The two best ideas go on, each in several versions.
t0 = max(ends) + 9.0
last = []
for a, words in ((1, ["with SIMD over rows", "with tiles of 64 pixels", "with a table of weights", "in fixed point"]), (4, ["once per width", "as 16 bit numbers", "shared by all channels"])):
    for j, w in enumerate(words):
        t = t0 + 0.05 * j + (1.2 if a == 4 else 0)
        node(t, f"v{a}{j}", f"a{a}", "user", f"Write the version {w} and run the benchmark.")
        took = rnd.uniform(3, 9)
        ask(t, took, f"v{a}{j}", f"b{a}{j}", f"Version {w}: {rnd.uniform(3, 9):.1f} ms a picture, before 11.8 ms.", prompt=33_900)
        t += took + 0.8
        node(t, f"r{a}{j}", f"b{a}{j}", "user", "The test with a 1 pixel wide picture fails. Repair it.")
        more = rnd.uniform(1.5, 4)
        ask(t, more, f"r{a}{j}", f"c{a}{j}", "Repaired: the last column was skipped when the width is not a multiple of eight.", prompt=34_600)
        last.append((t + more, f"c{a}{j}"))
end = max(t for t, _ in last)
for (t, id), s in zip(last, [0.71, 0.88, 0.95, 0.64, 0.79, 0.81, 0.58]):
    score(t + 0.05, id, s)
put("gc", end + 0.2, ids=["a0", "a2", "a3", "a5", "a6", "a7", "q0", "q2", "q3", "q5", "q6", "q7", "v13", "b13", "r13", "c13", "v42", "b42", "r42", "c42"])

t = end + 0.5
for j, w in enumerate(["against the old program", "against Pillow", "on the slow laptop"]):
    node(t, f"j{j}", "c12", "user", f"Check the result {w}.")
    ask(t + 0.02 * j, [3.4, 4.1, 16.5][j], f"j{j}", f"k{j}", ["Same pixels, 2.9 times as fast.", "1.4 times as fast as Pillow.", "2.2 times as fast there."][j], prompt=35_100)
for j, s in enumerate([0.97, 0.9, 0.93]):
    score(t + 17, f"k{j}", s)

events.sort(key=lambda e: e["t"])
pathlib.Path(__file__).with_suffix(".jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
