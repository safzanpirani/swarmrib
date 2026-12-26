# swarmrib

An LLM context as a value you can fork, rewind and garbage-collect, with the
prompt cache kept warm. Built for RLM-style research loops run from a Python
REPL: prefill a long corpus once, branch it many ways, score the branches,
rewind the interesting one to just before a choice it made, branch again, and
drop the subtrees that went nowhere.

```python
import swarmrib as sr

root = sr.ctx("You are a systems researcher.", backend=sr.from_env())
trunk = root.user(corpus)                          # 34K tokens of source code
await sr.warm(trunk)                               # prefill once: 11.7 s
asks = trunk.fork(8, lambda i, n: n.add(f" Through the lens of {LENSES[i]}, ..."))
outs = await sr.gen(asks, max_tokens=450, warm_trunks=False)  # trunk already warm

cut = outs[7].find(r"Assumption:")                 # where branch 7 committed to a premise
if cut is None:
    raise ValueError("branch 7 did not state an assumption")
alts = outs[7].rewind(cut).fork(6, lambda i, n: n.assistant(f"Assumption: {ALTS[i]}.\n", partial=True))
await sr.gen(alts)                                 # 6 continuations from inside that turn
root.tree.gc(asks[:7])                             # the other branches, replies included
print(root.tree.ledger)
```

`await` outside a function works in Jupyter, omp and `python -m asyncio`. In a
script, put these lines in an `async def` and start it with `asyncio.run()`.

## Why

Prime Agent, omp's `eval` and the original RLM setup all give the model a
persistent Python kernel where context lives in variables and sub-agents are
function calls. In all of them a sub-agent starts from an empty context. None
lets you take the context you already paid to prefill and branch it, so a
100-way sweep over a 150K-token corpus pays for the corpus 100 times, or
relies on whatever the server happens to keep in cache.

swarmrib makes the shared prefix explicit. A `Node` is an immutable,
content-addressed span with a parent pointer; building on it never copies the
prefix, so every branch sends byte-identical bytes up to its fork point.
`gen()` then schedules requests so that the server can actually reuse them,
and the ledger shows, per request, how much of the prompt came from cache.

## Measured

`examples/fork_theories.py` on one RTX 3090 serving Inkling 2 Mini through
llama.cpp (`llama-server`, one slot): a 120,000-character trunk (CPython's
asyncio source, 34,133 tokens), 8 forks, a rewind into one reply, 6 more forks
from inside that turn.

```
kind        reqs    prompt    cached    fresh  written   output    hit     sec
all           15    513283    473088    40195        0     4005  92.2%   48.65
gen           14    479150    473088     6062        0     4004  98.7%   36.93
warm           1     34133         0    34133        0        1   0.0%   11.72
```

The trunk was prefilled once. The 14 branch requests together read 479K prompt
tokens and computed 6K of them. Without the shared prefix each request would
have paid the 11.7 s prefill again, about 164 s for prefill alone.

The same script against Strata's chat API on the same GPU (Qwen4-35B-A3B)
reported 0 cached tokens on every fork: Strata reuses the KV cache only when a
prompt extends the live conversation exactly, so any divergence recomputes the
whole prompt (6.7 s per branch). The ledger makes that visible in one run.

## Watch a run

![swarmrib-view on an invented run: a timeline of all branches above the context tree](docs/timeline.png)

Pass `events="runs/x/events.jsonl"` to `ctx()` or set `SWARMRIB_EVENTS`, then run
`swarmrib tui`. It opens `swarmrib-view`, a small Rust program (ratatui), when that is
installed, and a Textual viewer otherwise. Without a path, `swarmrib tui` and
`swarmrib summary` open `$SWARMRIB_EVENTS`, or the newest `events*.jsonl` under `runs/`
when it is not set.

```bash
cargo install --git https://github.com/safzanpirani/swarmrib swarmrib-view
swarmrib-view --demo
swarmrib-view runs/
swarmrib-view runs/ --print 160x45
```

`--demo` replays an invented run, `runs/` opens the newest `events*.jsonl` in that folder and
follows it, and `--print` writes one frame as text for scripts and agents.

- **One sentence on top** says how the run is doing: branches, what is running, what failed,
  a request that takes much longer than the others, the best score, how many
  requests ran at a time, and the share of the prompt that came from cache.
- **The timeline** has one lane per branch, hanging where it forked off and named by the
  words that set it apart. A lane six or more levels deep also shows its level. Green came
  from cache, orange was computed again, purple warmed the cache, red failed, blue is
  running. Pale lanes were collected. A dotted line is a branch that waited for its turn.
  Time in which nothing ran is cut short (≈). Many branches share the space at half height;
  when they still do not fit, the lanes around the picked request are shown.
- **Below**, the context tree, indented only where it forks, and the picked request:
  its cache split (an estimate, see below) and the start of its text.

`space` replays the run, `←` `→` walk through the requests, `↑` `↓` through the tree, `b` picks
the best score, `x` the next failure, `d` hides collected branches, `f` follows the
newest request. The mouse shows what is under it; a click picks it.

### The event log and the Textual viewer

![swarmrib tui on a live fork_theories run](docs/tui.png)

The log includes up to 20,000 characters of each prompt and reply span. Keep it
private. Call `root.tree.events.close()` when the run ends. If you reuse a file,
`swarmrib tui` and `swarmrib summary` show the latest run. The viewer tails the file:

- **Left, the context tree.** Each span shows its role, first line and size;
  how many requests served it whole from cache (green ⟲), partly (yellow ◑)
  or recomputed it (red ↻); the cache bar of the request that produced it;
  and its score. Collected branches are struck through (`d` hides them), a
  span with a request in flight is marked ◐.
- **Right, the highlighted span.** Its last three requests, the cache split
  for the latest request with data, and a preview of its text.
- **Bottom, the request log.** Prompt size, cache hit and output per request.
- **Header.** Run totals and the spans with the most reuse. The ranking
  multiplies span length by the number of whole or partial cache hits.

Servers report how many prompt tokens were cached, not which ones, so the
split is mapped onto the path in proportion to characters and labelled as an
estimate. In the screenshot the 34K-token trunk shows ◑14 because llama.cpp
reuses 512-token blocks and recomputed the tail of the trunk on each branch.

```bash
pip install 'swarmrib[tui] @ git+https://github.com/safzanpirani/swarmrib'
swarmrib demo --out runs/demo/events.jsonl
swarmrib tui runs/
swarmrib summary runs/demo/events.jsonl
```

`demo` is a paced offline run on the simulated backend and needs no server, `tui` follows the
newest `events*.jsonl` under `runs/`, and `summary` prints totals and the most reused spans.

Keys: `f` follow newest, `b` jump to best score, `d` hide collected, `e`/`c`
expand or collapse, `q` quit. Picking a span yourself stops following.

## Install

```bash
pip install git+https://github.com/safzanpirani/swarmrib
```

Python 3.10+, one dependency (`httpx`). The Textual viewer needs the `tui` extra
(`textual`); `swarmrib-view` needs only itself. Tested on macOS and Linux, not on
Windows: the commands here are for a Unix shell, and a benchmark that runs into
its time limit may keep running there.

## Backends

| Backend | Prefix reuse | Rewind into a reply | Notes |
|---|---|---|---|
| `OpenAIBackend` on llama.cpp `llama-server` | common prefix of the slot's last prompt | yes, `open_turns="native"` (the echoed prefill is stripped) | `timings.cache_n` read as cached tokens |
| `OpenAIBackend` on vLLM / SGLang | automatic prefix cache / RadixAttention | yes, `open_turns="flag"` | to report hits, vLLM needs `--enable-prompt-tokens-details`, SGLang `--enable-cache-report` |
| `OpenAIBackend` on Strata | exact continuation only | emulated, `open_turns="emulate"` | forks do not hit |
| `AnthropicBackend` | explicit breakpoints, 5m or 1h TTL | as an assistant prefill (models that accept one) | breakpoints go on the request and the deepest branch points, at most 4 |
| `SimBackend` | simulated LRU prefix cache | yes | for tests and for comparing schedules offline |

`sr.from_env()` builds one from `SWARMRIB_BACKEND`, `SWARMRIB_URL`,
`SWARMRIB_MODEL`, `SWARMRIB_API_KEY_FILE`, `SWARMRIB_CONCURRENCY`,
`SWARMRIB_OPEN_TURNS`, `SWARMRIB_EXTRA` (JSON merged into OpenAI requests) and
`SWARMRIB_TTL`.

Both HTTP backends send a request again, up to three times, after a 429, 502,
503, 504 or 529 and when the connection is refused. They wait as long as
`retry-after` asks, or 1 to 6 seconds without it. If the server asks for more
than a minute, the error is raised at once.

## How `gen()` schedules

`gen()` groups requests from one tree by their shared trunk. It walks the groups depth first on serial servers.

- **Serial servers** (one slot): siblings run back to back, so the prefix they
  share is still resident. With two trunks that cannot both stay cached,
  interleaved order evicts on every switch; the test suite measures the gap.
- **Parallel servers and TTL caches**: requests in flight at the same time do
  not share work, so 8 concurrent cold branches pay for the trunk 8 times (and
  on Anthropic can write 8 cache entries). `gen()` warms each shared trunk
  above the backend's `min_warm_chars` threshold before its branches run.
  It uses the nearest valid request if the trunk ends in a finished assistant
  turn. A system prompt alone is not a valid request: branches that share only
  that each pay for it, so put a long shared text in a user turn. Pass
  `warm_trunks=False` after an explicit warm to skip this step.

`sr.keepalive(nodes, every=270)` re-touches trunks so a 5-minute TTL cache does
not expire them between rounds. A touch that fails gives a warning and is tried
again next time. `Tree.gc()` marks subtrees dead, which stops
their keepalive and removes them from branch-point accounting.

## Branches that own a checkout

For autoresearch each branch also needs its own copy of the code.
`sr.Workspace(repo).fork(name)` opens one: an
ovnfs copy-on-write checkout when `ovnfs` is
installed (about a second, uncommitted edits included, and forking a branch
snapshots it so children inherit its edits), else a plain copy. `ws.run(cmd)`
parses `METRIC name=value` lines, the format omp's `/autoresearch` uses.
The harness runs generated code with your account's permissions. Use an
isolated environment for untrusted code. A checkout is not a sandbox.

`examples/autoresearch_tree.py` runs a beam search over one file: fork the
best context W ways, write each reply into its own workspace, run the
harness, keep the winner (with its result appended to its context), collect
the rest. Measured on the bundled toy (`examples/toy-primes`, a trial-division
prime counter timed at n=300,000), width 4, depth 3, same model and GPU as above:

| round | branches | best result | winning idea |
|---|---|---|---|
| baseline | | 409.47 ms | trial division |
| 0 | 4 (all passed) | 1.42 ms | bytearray sieve with slice assignment |
| 1 | 4 (1 passed, 3 broke the n<3 cases) | 1.72 ms | no improvement, trunk kept |
| 2 | 4 (2 passed) | 1.76 ms | no improvement, trunk kept |

12 generations and 12 harness runs took about 85 s, with every branch in its
own ovnfs checkout. The first version of the harness timed repeated calls in
one process, and in round 0 one branch cached the sieve between calls and
scored 0 ms. The bundled `bench.py` now times each call in a fresh
interpreter with a different n. Write the harness so that caching between
calls gains nothing.

Prompts in this example are short (about 340 tokens), below llama.cpp's
512-token reuse granularity, so its ledger shows no cache hits. Cache reuse
pays off on long trunks like the one in `fork_theories.py`.

## Using it from an agent kernel

- **omp**: `%pip install git+https://github.com/safzanpirani/swarmrib` in an
  `eval` cell, then `import swarmrib as sr`; top-level `await` works.
- **Prime Agent**: install into the kernel venv; Python skills in your user
  config are imported into the kernel at start.
- **Any harness**: `SKILL.md` is a drop-in agent skill describing the API and
  the backend facts above.

## Limits

- Rewinding is at character offsets inside a node's text. Token-exact
  continuation needs a server that continues a trailing assistant message
  (llama.cpp, vLLM, SGLang). Hosted APIs that reject prefills cannot rewind
  into a reply.
- The Anthropic backend strips trailing whitespace from prefills, leaves out a
  whitespace-only span at the end of a turn, and omits `temperature` on Claude
  models that reject it. In `native` mode the OpenAI backend strips an echoed
  prefill; `flag` mode treats all returned text as new.
- `SimBackend` counts tokens as characters / 4; it compares schedules, not
  models.
- Workspaces copy files only. Processes and kernel state are not forked.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

MIT licensed.

A step-by-step walkthrough of both measured runs, with every prompt, is in
[docs/GUIDE.md](docs/GUIDE.md).
