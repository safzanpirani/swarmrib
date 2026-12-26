# Walkthrough: fork a warm 34K-token context 14 ways on one GPU

This guide reproduces the two runs in the README from scratch: a fork, rewind
and re-fork sweep over a long corpus, and a tree-search autoresearch loop
where every branch also gets its own checkout. Each step shows the exact
prompt sent and the numbers that came back.

## 1. Pick a server that shares diverging prefixes

Forking only saves work if the server keeps the common prefix of two
prompts that differ at the end. Check this before anything else: do the
install and exports of step 2, save the probe below as `probe.py` and run
`python probe.py`. It sends the same long prefix with two different questions:

```python
import asyncio, os, swarmrib as sr

async def probe():
    b = sr.from_env()
    base = open(os.path.join(os.path.dirname(asyncio.__file__), "base_events.py")).read()[:80000]
    trunk = sr.ctx(backend=b).user(base + "\n\n")
    # fork before the first request: Anthropic caches where the branches meet
    asks = [trunk.add(q) for q in ("Q1: name one function.", "Q2: name another function.")]
    for ask in asks:
        (out,) = await sr.gen(ask, max_tokens=4)
        print(ask.text, out.usage.prompt_tokens, out.usage.cached_tokens)

asyncio.run(probe())
```

Each line ends in the prompt tokens and how many of them came from the cache. If
the second line has nearly all of them cached, forks are cheap. vLLM and SGLang
show 0 until they are told to report it, see step 2. Two servers on the same RTX
3090:

| Server | Q1 cached | Q2 cached | Q2 prompt time |
|---|---|---|---|
| llama.cpp `llama-server` (Inkling 2 Mini) | 0 of 22,032 | 21,504 of 22,032 | 0.33 s |
| Strata chat API (Qwen4-35B-A3B) | 0 of 16,847 | 0 of 16,847 | 3.4 s |

llama.cpp keeps the common prefix in 512-token blocks. Strata only reuses its
cache when the new prompt extends the previous one exactly. Both are fine
servers; only the first one makes forks cheap.

## 2. Point swarmrib at the server

The examples are in the repository, so clone it, and run every command of this
guide in that folder. You need Python 3.10 or newer; the `python3` in Apple's
command line tools is older. The commands are for a Unix shell; swarmrib is not
tested on Windows.

```bash
git clone https://github.com/safzanpirani/swarmrib && cd swarmrib
python3 -m venv .venv && source .venv/bin/activate
pip install .
```

For a server with an OpenAI-compatible API, such as `llama-server`:

```bash
export SWARMRIB_URL=http://YOUR-HOST:8414/v1
export SWARMRIB_MODEL=inkling-2-mini
export SWARMRIB_API_KEY_FILE=~/.config/swarmrib/server.key   # only if the server wants a key
export SWARMRIB_EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
```

`SWARMRIB_EXTRA` is merged into every request body. Here it turns off the
model's thinking so replies stay short. For Strata, add
`SWARMRIB_OPEN_TURNS=emulate` because its chat route starts a new turn
instead of continuing a prefilled one. For vLLM and SGLang, add
`SWARMRIB_OPEN_TURNS=flag`, and start vLLM with `--enable-prompt-tokens-details`
or SGLang with `--enable-cache-report`; without it they report no cached tokens.

The run below sends about 35,000 tokens per request: give the server 40,000
tokens of context (`llama-server -c 40000`) or pass the script a smaller
`--corpus-chars`.

For Anthropic, these are enough:

```bash
export SWARMRIB_BACKEND=anthropic
export ANTHROPIC_API_KEY=YOUR-KEY
export SWARMRIB_MODEL=claude-haiku-5-5   # the default
```

Step 5 continues a reply that was cut in the middle. Some Claude models refuse
that with a 400 error; the script then reports the first round only. Set
`SWARMRIB_MODEL` to one that accepts an assistant prefill to get both.

## 3. Prefill once, fork eight ways

`examples/fork_theories.py` loads 120,000 characters of CPython's asyncio
source as the trunk and warms it. This command runs steps 3 to 6:

```bash
python examples/fork_theories.py --width 8 --refork 6
```

The parts of the script that matter:

```python
root = sr.ctx("You are a systems researcher. Be concrete and brief. Name the functions you rely on.", backend=backend)
trunk = root.user(f"Here is a codebase.\n{corpus}\n\n")
await sr.warm(trunk)
```

Then it forks the trunk once per lens. Each branch appends this to the same
user turn, with a different lens:

> Through the lens of cancellation and cleanup, state the one design theory
> that best explains this code. First say in two sentences which code you are
> looking at. Then write your key premise on its own line, starting with
> 'Assumption:', and derive two consequences from it.

```python
asks = trunk.fork(8, lambda i, n: n.add(f"Through the lens of {LENSES[i]}, ..."))
first = await sr.gen(asks, max_tokens=450, temperature=0.7, warm_trunks=False)  # the trunk is warm already
```

The warm request read 34,133 tokens in 11.7 s. Each of the eight branches then
read about 34,190 tokens, 33,792 of them from cache, and finished in 3.0 to
3.8 s including 337 to 442 output tokens.

## 4. Rewind to just before the assumption

Every reply states its premise on a line starting with `Assumption:`. The
script picks one branch, finds that line and cuts the reply there:

```python
cut = pick.find(r"^\W*(?:\w+ )?Assumption[ *]*:", flags=re.M | re.I)   # 160 in the recorded run
rewound = pick.rewind(cut)
```

`rewound` is an open assistant turn holding the reply's first 160 characters:

> The code is asyncio's event-loop core: `base_events.py` (`BaseEventLoop`,
> `Server`, `_run_once`) plus `tasks.py`/`events.py` (`Task`, `Handle`,
> `TimerHandle`).

## 5. Fork again from inside the turn

Each new branch writes a different premise into the open turn and lets the
model continue from there:

```python
alts = rewound.fork(6, lambda i, n: n.assistant(f"Assumption: {ALTERNATIVES[i]}.\n", partial=True))
second = await sr.gen(alts, max_tokens=450, temperature=0.7)
```

One of the six continuations, for "the clock can jump backwards":

> `_run_once` computes `timeout = min(max(0, when - self.time()), MAXIMUM_SELECT_TIMEOUT)`
> and `end_time = self.time() + self._clock_resolution`, so a backward clock
> jump makes `timeout` 0 and `end_time` earlier, causing the loop to spin/poll
> more often and run timers early.

The six re-forks took 1.0 to 1.8 s each. The full output of both rounds is in
[example-runs/fork-theories-llamacpp.md](example-runs/fork-theories-llamacpp.md).

## 6. Collect what you abandoned and read the ledger

```python
root.tree.gc([a for a in asks if a is not pick.parent])  # each question with its reply
print(root.tree.ledger)
```

```
kind        reqs    prompt    cached    fresh  written   output    hit     sec
all           15    513283    473088    40195        0     4005  92.2%   48.65
gen           14    479150    473088     6062        0     4004  98.7%   36.93
warm           1     34133         0    34133        0        1   0.0%   11.72
```

The same script against the Strata server reported 0 cached tokens for all 14
branch requests and took 6.1 to 7.2 s per branch, almost all of it prefill
([example-runs/fork-theories-strata.md](example-runs/fork-theories-strata.md)).

### See the run on a timeline

The script logs to `runs/fork-theories-<stamp>/events.jsonl`, or to the file in
`SWARMRIB_EVENTS` if that is set. `swarmrib-view runs/` opens the newest log. It
needs Rust; the install line and a viewer in Python are in the
[README](../README.md#watch-a-run).

![Fourteen branches as lanes on a time axis](timeline-fork-theories.png)

*A later run of the same script, so its times and replies differ from the ones above.*

Every branch is one lane, named by the words in which its prompt differs. The bars
form a staircase and the line on top says "one at a time": the server had one slot, so
the client sent one request after the other. The ledger's 98.7% says that the cache
worked. The picture says where the remaining time went. With a server whose parallel
requests share one cache (vLLM, SGLang), set `SWARMRIB_CONCURRENCY` and the staircase
becomes a stack. In llama.cpp each slot has its own cache and would read the trunk again.

## 7. Give each branch a checkout: tree-search autoresearch

`examples/autoresearch_tree.py` runs the same fork pattern against code. The
toy target is a trial-division prime counter, and its harness prints
`METRIC ms=<value>` after checking ten known results:

```bash
python examples/autoresearch_tree.py --repo examples/toy-primes --file primes.py --width 4 --depth 3
```

The system prompt is:

> You optimise code against a benchmark. Keep behaviour identical. Reply with
> one line starting 'Idea:' and then the complete new file in a single fenced
> code block.

The trunk holds the goal, the harness contract, the baseline and the current
file. Each branch appends one direction hint ("try a better algorithm", "try
precomputation or caching", and so on). Every reply is written into its own
workspace fork and benchmarked:

```python
ws = best["ws"].fork(f"sr{stamp}-d{d}-{i}")
ws.write(args.file, code)
res = harness(ws, args.cmd)   # ws.run() in a way that Ctrl-C ends it; res.metrics["ms"]
```

The winner gets its result appended as a user turn and becomes the next
trunk; the losers are collected with `tree.gc` and their workspaces dropped.
The harness runs code the model wrote, with the rights of your account. For your
own project use a machine or container where that is fine.

Recorded run ([example-runs/autoresearch-toy-primes.md](example-runs/autoresearch-toy-primes.md)):
baseline 409.47 ms, best 1.42 ms after round 0 (a bytearray sieve). Rounds 1
and 2 produced odd-only sieves that broke the `n < 3` cases and slower
variants, so the round 0 winner stayed.

The first harness I wrote timed repeated calls in one process. In round 0 one
branch cached the sieve between calls and scored 0 ms. The bundled `bench.py`
now times each call in a fresh interpreter with a different `n`. A search that
runs many branches against one metric finds holes in the metric quickly, so
write the harness before you trust its numbers.

## 8. Use it from an agent's kernel

In omp, run `%pip install git+https://github.com/safzanpirani/swarmrib` in an
`eval` cell; top-level `await` works there. The snippets above are excerpts: the
names they use, such as `backend`, `corpus` and `LENSES`, are defined in `examples/`.
In Prime Agent, install the package into the kernel venv. `SKILL.md` in the
repository root describes the API and the backend facts above for an agent.

## 9. Verify it on Linux with Capy

I wrote swarmrib on macOS with Python 3.12. Before publishing it I handed the
Linux check to a [Capy](https://capy.ai) thread, started from omp with the
`capy` tool (Claude Haiku 5.5, a medium cloud machine). The assignment, condensed:

> swarmrib has only been tested on macOS with Python 3.12. Install it with
> `pip install -e '.[dev]'` and run `pytest -q` on Python 3.12 and 3.10. Fix
> every failure at its cause without weakening assertions. Run `ruff check .`
> and `ruff format --check .` and fix the findings without changing
> behaviour. Add a GitHub Actions workflow: ubuntu-latest only, Python 3.10
> and 3.12, skip Markdown-only changes, run ruff and pytest. Do not call any
> LLM API from tests or examples. Open a pull request that lists what failed
> on Linux, what you changed, and the commands you ran with their results.

What came back, in [pull request #1](https://github.com/safzanpirani/swarmrib/pull/1):

- The suite passed unchanged on Linux: 37 passed and 1 skipped on Python
  3.12.3 and on 3.10.22. The skipped test needs `ovnfs`, which the VM does
  not have. The timeout test that kills a benchmark's whole process group
  passed there too.
- `ruff check` found 20 issues, all fixed without behaviour changes. Two were
  closures in the autoresearch loop that read the loop variables. They run
  inside the same iteration, so no result was wrong, but Capy bound the
  variables as default arguments so a later refactor cannot break them.
- `ruff format` rewrote 10 files, in a separate commit. Ruff also formats
  Python blocks inside Markdown, so Capy excluded `*.md` from ruff instead of
  letting it rewrite the docs.
- The new workflow passed on its first run: Python 3.12 in 19 s and 3.10 in
  25 s.

I read the three commits and merged them with a rebase.

Disclosure: I'm a Capy Ambassador and get Capy Max free.
