---
name: swarmrib
description: Fork, rewind and prune LLM contexts from a Python REPL with the prompt cache kept warm. Use inside a persistent Python kernel (omp eval, prime-agent, Jupyter) when one long context should branch many ways (best-of-N, hypothesis sweeps, tree-search autoresearch), when a branch should be re-run from just before a choice it made, or when you need proof of how much of the prompt the server served from cache.
---

# swarmrib

`import swarmrib as sr`. A context is a `Node`: immutable, content-addressed,
pointing at its parent. Branches share their prefix. Check the ledger for cache hits.

## Core moves

```python
b = sr.from_env()                       # or sr.OpenAIBackend(url, model, ...) / sr.AnthropicBackend(model)
root = sr.ctx("system prompt", backend=b)
trunk = root.user(long_corpus)          # the shared prefix
await sr.warm(trunk)                    # prefill it once
asks = trunk.fork(8, lambda i, n: n.add(f" angle {i}"))   # 8 branches, nothing copied
outs = await sr.gen(asks, max_tokens=400, warm_trunks=False)  # already warm
cut = outs[3].find(r"Assumption:")      # char offset in that reply
if cut is None:
    raise ValueError("no assumption to rewind to")
alt = outs[3].rewind(cut).assistant("Assumption: X fails.\n", partial=True)
more = await sr.gen(alt.fork(4), n=1)   # continue from inside the turn
root.tree.gc(lambda n: n.score is not None and n.score < 0.5)
print(root.tree.ledger)                 # prompt, cached, fresh tokens per kind
```

- `gen(nodes, n=k)` samples k continuations per node in one tree and returns them in input order.
- A node ending in a finished assistant turn cannot be generated from: add a user turn or `rewind()`.
- Scores are yours: set `node.score`, then `tree.best(k)`.
- `gc` drops a node and all below it. To drop a branch with its question, pass `reply.parent`.
- `sr.keepalive(nodes, every=270)` re-touches trunks on TTL caches (Anthropic 5m); `gc` stops it for collected nodes.
- `sr.Workspace(repo).fork(name)` gives a branch its own checkout (ovnfs if installed, else a copy);
  `ws.run(cmd)` returns `.metrics` parsed from `METRIC name=value` lines.

## Look at a run

Pass `events="runs/x/events.jsonl"` to `ctx()`. `swarmrib-view runs/x/events.jsonl --print 160x45`
prints one frame as text: a headline (running, failed, slow, best score, requests at a time, share
from cache), one lane per branch on a time axis, and the context tree. `--at SECONDS` shows an earlier
moment. For a person: `swarmrib tui`. Totals only: `swarmrib summary`.

## Backend facts that change the plan

- llama.cpp `llama-server` keeps the common prefix of the last prompt (512-token granularity): forks hit.
- Strata's chat route reuses only exact continuations of the live conversation: diverging forks recompute
  the whole prompt. Use `open_turns="emulate"` there; it also restarts prefilled turns.
- Anthropic caches at breakpoints only; swarmrib puts them on the request and the deepest branch points (max 4).
  Parallel `gen` warms shared trunks above `min_warm_chars` before fanout, but not a system prompt alone:
  put long shared text in a user turn.
- vLLM and SGLang: `open_turns="flag"`. To report hits, vLLM needs `--enable-prompt-tokens-details` and
  SGLang `--enable-cache-report`.

A low hit rate can mean a short prefix, eviction, missing usage data or a server that cannot reuse forks.
