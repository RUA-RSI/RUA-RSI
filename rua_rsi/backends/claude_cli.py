"""Claude Code backend: ``claude -p`` in headless mode.

Auth modes
----------
subscription
    Uses a Claude Pro/Max login. Provide ``CLAUDE_CODE_OAUTH_TOKEN`` (from ``claude setup-token``)
    or log in once interactively with ``CLAUDE_CONFIG_DIR=$RUA_RSI_CLAUDE_HOME claude`` → ``/login``.
    Claude Code is pointed at its own config dir (``RUA_RSI_CLAUDE_HOME``, default
    ``~/.rua_rsi/claude-home``) so a machine-wide ``~/.claude/settings.json`` (e.g. an AWS Bedrock
    setup) cannot silently take over billing. API-key and cloud-provider variables are removed.
api_key
    Uses ``ANTHROPIC_API_KEY`` (Claude Console). Runs with ``--bare`` for reproducible scripted calls.
bedrock
    Inherits whatever Bedrock configuration the machine already has (``~/.claude/settings.json``).
    Billed to that AWS account; only use it if you mean to.

Docs: https://code.claude.com/docs/en/headless , https://code.claude.com/docs/en/authentication
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .base import AgentBackend, BackendError, json_lines, scrubbed_env

_PROVIDER_VARS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
)
DEFAULT_TOOLS = "Read,Write,Edit,MultiEdit,Glob,Grep,Bash"


def default_claude_home() -> Path:
    return Path(os.environ.get("RUA_RSI_CLAUDE_HOME", Path.home() / ".rua_rsi" / "claude-home"))


class ClaudeCodeBackend(AgentBackend):
    name = "claude"
    binary = "claude"
    default_model = "claude-opus-5-5"
    auth_modes = ("subscription", "api_key", "bedrock")

    def __init__(self, *args: Any, allowed_tools: str = DEFAULT_TOOLS, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.allowed_tools = allowed_tools
        self._version: tuple[int, ...] | None = None

    # --- version-dependent flags -------------------------------------------------------
    def version(self) -> tuple[int, ...]:
        if self._version is None:
            try:
                out = subprocess.run(
                    [self.resolve_binary(), "--version"], capture_output=True, text=True, timeout=30
                ).stdout
                m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
                self._version = tuple(int(x) for x in m.groups()) if m else (0, 0, 0)
            except Exception:  # noqa: BLE001
                self._version = (0, 0, 0)
        return self._version

    def build_command(self, workdir: Path, images: list[Path], last_message_path: Path) -> list[str]:
        cmd = [
            self.binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "acceptEdits",
            "--allowedTools",
            self.allowed_tools,
        ]
        if self.version() >= (2, 1, 259):
            cmd += ["--permission-prompts", "none"]  # nobody is there to answer a prompt
        if self.auth == "api_key":
            cmd.append("--bare")
        if self.model:
            cmd += ["--model", self.model]
        if self.effort:
            cmd += ["--effort", self.effort]
        # Claude Code opens images itself with its Read tool; the prompt lists their paths.
        return cmd + self.extra_args

    def build_resume_command(self, session_id: str, workdir: Path, last_message_path: Path) -> list[str] | None:
        return self.build_command(workdir, [], last_message_path) + ["--resume", session_id]

    def made_progress(self, lines: list[str]) -> bool:
        return any(ev.get("type") == "assistant" for ev in json_lines(lines))

    def sandbox_setup(self, meta_dir: Path, home: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
        """A fresh per-run config dir: no earlier transcripts, settings, skills or plugins."""
        host = meta_dir / "claude_home"
        host.mkdir(parents=True, exist_ok=True)
        inner = f"{home}/.rua_rsi-claude"
        binds = [(str(host), inner)]
        aws = Path.home() / ".aws"   # Bedrock through an AWS profile / SSO instead of a Bedrock API key
        if self.auth == "bedrock" and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK") and aws.is_dir():
            binds.append((str(aws), f"{home}/.aws"))
        return binds, {"CLAUDE_CONFIG_DIR": inner}

    def build_env(self, sandboxed: bool = False) -> dict[str, str]:
        if self.auth == "bedrock":
            env = scrubbed_env(("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
            creds = (env.get("AWS_BEARER_TOKEN_BEDROCK") or env.get("AWS_PROFILE") or env.get("AWS_ACCESS_KEY_ID")
                     or (Path.home() / ".aws").is_dir())
            if env.get("CLAUDE_CODE_USE_BEDROCK") != "1" or not creds:
                raise BackendError("claude/bedrock: set CLAUDE_CODE_USE_BEDROCK=1 and AWS_REGION, plus AWS_BEARER_TOKEN_BEDROCK "
                                   "(a Bedrock API key) or AWS credentials (AWS_PROFILE / ~/.aws, or AWS_ACCESS_KEY_ID ...)")
            return env
        env = scrubbed_env(_PROVIDER_VARS)
        home = default_claude_home()
        home.mkdir(parents=True, exist_ok=True)
        env["CLAUDE_CONFIG_DIR"] = str(home)
        if self.auth == "subscription":
            env.pop("ANTHROPIC_API_KEY", None)  # an API key would outrank the subscription
            has_token = bool(env.get("CLAUDE_CODE_OAUTH_TOKEN"))
            has_login = (home / ".credentials.json").exists() and not sandboxed
            if not (has_token or has_login):
                raise BackendError(
                    "claude/subscription: no credentials. Run `claude setup-token` on a machine with a browser "
                    "and export CLAUDE_CODE_OAUTH_TOKEN=..., or log in once with "
                    f"`CLAUDE_CONFIG_DIR={home} claude` then /login."
                )
        else:  # api_key
            env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
            if not env.get("ANTHROPIC_API_KEY"):
                raise BackendError("claude/api_key: ANTHROPIC_API_KEY is not set")
        return env

    def parse_events(self, lines: list[str], last_message_path: Path) -> dict[str, Any]:
        out: dict[str, Any] = {"final_message": "", "usage": {}}
        texts: list[str] = []
        for ev in json_lines(lines):
            etype = ev.get("type")
            if etype == "system" and ev.get("subtype") == "init":
                out["session_id"] = ev.get("session_id")
                out["model_used"] = ev.get("model")
            elif etype == "assistant":
                for block in (ev.get("message") or {}).get("content", []) or []:
                    if isinstance(block, dict) and block.get("type") == "text":
                        texts.append(block.get("text", ""))
            elif etype == "result":
                out["final_message"] = ev.get("result") or ""
                out["session_id"] = ev.get("session_id") or out.get("session_id")
                out["cost_usd"] = ev.get("total_cost_usd")
                usage = dict(ev.get("usage") or {})
                usage["num_turns"] = ev.get("num_turns")
                usage["duration_api_ms"] = ev.get("duration_api_ms")
                out["usage"] = usage
                out["is_error"] = bool(ev.get("is_error"))
                if out["is_error"]:
                    out["error"] = ev.get("result") or ev.get("subtype")
        if not out["final_message"] and texts:
            out["final_message"] = texts[-1]
        last_message_path.write_text(out["final_message"])
        return out
