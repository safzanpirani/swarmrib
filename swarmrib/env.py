"""Build a backend from environment variables, so examples and kernels need no code changes.

SWARMRIB_BACKEND       openai (default) | anthropic | sim
SWARMRIB_URL           base URL of an OpenAI-compatible server, ending in /v1
SWARMRIB_MODEL         model id
SWARMRIB_API_KEY_FILE  file holding the API key (or SWARMRIB_API_KEY / ANTHROPIC_API_KEY)
SWARMRIB_CONCURRENCY   requests in flight (default: 1 for openai, 8 for anthropic)
SWARMRIB_OPEN_TURNS    native | flag | emulate (openai only, default native)
SWARMRIB_EXTRA         JSON merged into every OpenAI request body, e.g. {"reasoning_effort": "off"}
SWARMRIB_TTL           5m | 1h (anthropic only)
"""

from __future__ import annotations

import json
import os

from .backends import AnthropicBackend, Backend, OpenAIBackend, SimBackend


def from_env() -> Backend:
    kind = os.environ.get("SWARMRIB_BACKEND", "openai")
    conc = os.environ.get("SWARMRIB_CONCURRENCY")
    if kind == "sim":
        return SimBackend(concurrency=int(conc or 8))
    if kind == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key and not os.environ.get("SWARMRIB_API_KEY_FILE"):
            key = os.environ.get("SWARMRIB_API_KEY")
        elif not key:
            with open(os.path.expanduser(os.environ["SWARMRIB_API_KEY_FILE"])) as f:
                key = f.read().strip()
        return AnthropicBackend(
            os.environ.get("SWARMRIB_MODEL", "claude-haiku-5-5"),
            api_key=key,
            ttl=os.environ.get("SWARMRIB_TTL", "5m"),
            concurrency=int(conc or 8),
        )
    if kind == "openai":
        url = os.environ.get("SWARMRIB_URL")
        if not url:
            raise RuntimeError("set SWARMRIB_URL to an OpenAI-compatible base URL (…/v1)")
        return OpenAIBackend(
            url,
            os.environ.get("SWARMRIB_MODEL", "default"),
            api_key=os.environ.get("SWARMRIB_API_KEY"),
            api_key_file=os.environ.get("SWARMRIB_API_KEY_FILE"),
            concurrency=int(conc or 1),
            open_turns=os.environ.get("SWARMRIB_OPEN_TURNS", "native"),
            extra=json.loads(os.environ.get("SWARMRIB_EXTRA", "{}")),
        )
    raise RuntimeError(f"unknown SWARMRIB_BACKEND {kind!r}")
