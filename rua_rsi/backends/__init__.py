"""Coding-agent backends. ``get_backend("codex", auth="subscription")`` etc."""

from __future__ import annotations

from typing import Any

from .base import AgentBackend, AgentResult, BackendError
from .claude_cli import ClaudeCodeBackend
from .codex_cli import CodexBackend
from .local_agent import LocalAgentBackend

BACKENDS = {"claude": ClaudeCodeBackend, "codex": CodexBackend, "local": LocalAgentBackend}


def get_backend(name: str, **kwargs: Any) -> AgentBackend:
    try:
        cls = BACKENDS[name]
    except KeyError as exc:
        raise BackendError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}") from exc
    return cls(**kwargs)


__all__ = ["AgentBackend", "AgentResult", "BackendError", "BACKENDS", "get_backend"]
