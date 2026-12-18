"""swarmrib: an LLM context as a forkable, rewindable value for RLM-style research loops."""

from .backends import AnthropicBackend, Backend, Completion, OpenAIBackend, SimBackend
from .env import from_env
from .ledger import Ledger
from .node import Node, Tree, Usage, ctx
from .sched import gen, keepalive, warm
from .workspace import RunResult, Workspace, parse_metrics

__version__ = "0.2.0"

__all__ = [
    "AnthropicBackend",
    "Backend",
    "Completion",
    "Ledger",
    "Node",
    "OpenAIBackend",
    "RunResult",
    "SimBackend",
    "Tree",
    "Usage",
    "Workspace",
    "ctx",
    "from_env",
    "gen",
    "keepalive",
    "parse_metrics",
    "warm",
]
