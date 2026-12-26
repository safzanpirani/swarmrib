"""OpenAI-compatible chat servers: Strata, llama.cpp `llama-server`, SGLang, vLLM, OpenRouter.

All of these keep a prefix cache, but they report it differently. `cached_tokens`
is read from whichever field the server fills:

- `usage.prompt_tokens_details.cached_tokens` (OpenAI, OpenRouter, vLLM with
  `--enable-prompt-tokens-details`, SGLang with `--enable-cache-report`)
- `timings.cache_n` (llama.cpp and its forks)
- `usage.cached_tokens` (some proxies)

How an open assistant turn (after `rewind()`) is sent depends on the server,
set with `open_turns=`:

- "native": a trailing assistant message, continued as-is (llama.cpp `llama-server`;
  its reply repeats the prefilled text, which is stripped)
- "flag": the same plus `continue_final_message` (vLLM, SGLang)
- "emulate": the partial turn is closed and a user message asks the model to
  continue it. Use this for servers that start a fresh turn instead of continuing
  (Strata's chat route does). The continuation is then no longer token-exact.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from ..node import Node, Usage
from .base import Completion, HttpBackend


def _cached_tokens(body: dict[str, Any]) -> int:
    usage = body.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    for v in (details.get("cached_tokens"), usage.get("cached_tokens"), (body.get("timings") or {}).get("cache_n")):
        if isinstance(v, int):
            return v
    return 0


EMULATE_NUDGE = "Continue your previous message from exactly where it stops. Do not repeat any of it and do not comment on this request."


class OpenAIBackend(HttpBackend):
    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        api_key_file: str | None = None,
        concurrency: int = 1,
        open_turns: str = "native",
        extra: dict[str, Any] | None = None,
        timeout: float = 600.0,
        min_warm_chars: int = 4000,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not api_key and api_key_file:
            with open(os.path.expanduser(api_key_file)) as f:
                api_key = f.read().strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.concurrency = concurrency
        if open_turns not in ("native", "flag", "emulate"):
            raise ValueError("open_turns must be 'native', 'flag' or 'emulate'")
        self.open_turns = open_turns
        self.extra = extra or {}
        self.min_warm_chars = min_warm_chars
        if "openrouter.ai" in self.base_url:
            self.warm_tokens = 16  # OpenAI's models refuse less there
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(headers=headers, timeout=timeout, transport=transport)

    def payload(self, node: Node, *, max_tokens: int, temperature: float, stop: list[str] | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(node),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            **self.extra,
        }
        if stop:
            body["stop"] = stop
        if node.open_turn and self.open_turns == "flag" and body["messages"] and body["messages"][-1]["role"] == "assistant":
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        return body

    def _messages(self, node: Node) -> list[dict[str, str]]:
        msgs = node.messages()
        if node.open_turn:
            if not msgs[-1]["content"]:  # rewind(0) starts a fresh reply
                msgs.pop()
            elif self.open_turns == "emulate":
                msgs.append({"role": "user", "content": EMULATE_NUDGE})
        return msgs

    async def generate(self, node: Node, *, max_tokens: int, temperature: float, stop: list[str] | None) -> Completion:
        body = self.payload(node, max_tokens=max_tokens, temperature=temperature, stop=stop)
        t0 = time.monotonic()
        r = await self._post(f"{self.base_url}/chat/completions", body)
        if not r.is_success:
            raise RuntimeError(f"{self.base_url} answered {r.status_code}: {r.text[:500]}")
        data = r.json()
        # OpenRouter reports a failure after the start in a 200 answer, on its own or beside the cut text
        err = data.get("error") or (data.get("choices") or [{}])[0].get("error")
        if err:
            raise RuntimeError(f"{self.base_url} answered {r.status_code} with an error: {str(err)[:500]}")
        choice = data["choices"][0]
        u = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(u.get("prompt_tokens") or 0),
            cached_tokens=_cached_tokens(data),
            output_tokens=int(u.get("completion_tokens") or 0),
            seconds=time.monotonic() - t0,
        )
        text = choice["message"].get("content") or ""
        if node.open_turn and self.open_turns == "native":
            # llama.cpp returns the prefilled text followed by the continuation
            prefix = node.turn_text()
            if prefix and text.startswith(prefix):
                text = text[len(prefix) :]
        return Completion(text=text, usage=usage, finish=choice.get("finish_reason") or "", raw=data)
