"""Codex backend: ``codex exec`` in non-interactive mode.

Auth modes
----------
subscription
    Uses the ChatGPT login stored in ``$CODEX_HOME`` (default ``~/.codex``), created with
    ``codex login`` (or ``codex login --device-auth`` on a headless machine). API-key variables are
    removed from the environment so the subscription is used.
api_key
    Passes ``CODEX_API_KEY`` (falls back to ``OPENAI_API_KEY``) for this run only; billed at API rates.

We run with ``--ignore-user-config`` so a personal ``config.toml`` (MCP servers, profiles, a
default model) does not change experiments, and disable user-installed skills
(``$CODEX_HOME/skills/*``, ``~/.agents/skills/*``) through ``-c skills.config=[...]``; Codex's
bundled system skills stay. Pass ``-m`` explicitly to pin the model.

Docs: https://learn.chatgpt.com/docs/non-interactive-mode , https://learn.chatgpt.com/docs/auth
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .base import AgentBackend, BackendError, json_lines, scrubbed_env


class CodexBackend(AgentBackend):
    name = "codex"
    binary = "codex"
    default_model = "gpt-6-astra"   # GPT-6 Astra, the model of the paper and of the real-robot runs; on Bedrock "openai.gpt-6-astra"
    bedrock_default_model = "openai.gpt-6-astra"
    auth_modes = ("subscription", "api_key", "bedrock")

    def __init__(self, *args: Any, sandbox: str | None = None, reasoning_effort: str | None = None,
                 ignore_user_config: bool = True, disable_user_skills: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not kwargs.get("model") and self.auth == "bedrock":   # Bedrock names the same model differently
            self.model = self.bedrock_default_model
        # This selects Codex's inner sandbox only; RUA-RSI's outer SandboxSpec still applies.
        # Hosts that disallow nested namespaces can opt in without overriding explicit callers.
        self.sandbox = sandbox if sandbox is not None else (os.environ.get("RUA_RSI_CODEX_SANDBOX") or "workspace-write")
        self.reasoning_effort = reasoning_effort or self.effort
        self.ignore_user_config = ignore_user_config
        self.disable_user_skills = disable_user_skills
        self._fresh_home = False

    @staticmethod
    def real_codex_home() -> Path:
        return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))

    def sandbox_setup(self, meta_dir: Path, home: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
        """A fresh per-run CODEX_HOME (no history, sessions, memories, user skills or config).

        Only the login file is shared, bound in place so a token refresh updates the real one.
        """
        host = meta_dir / "codex_home"
        host.mkdir(parents=True, exist_ok=True)
        inner = f"{home}/.rua_rsi-codex"
        binds = [(str(host), inner)]
        if self.auth == "subscription":
            (host / "auth.json").touch()
            binds.append((str(self.real_codex_home() / "auth.json"), f"{inner}/auth.json"))
        self._fresh_home = True
        return binds, {"CODEX_HOME": inner}

    def local_setup(self, meta_dir: Path) -> dict[str, str]:
        """Without our sandbox: the same fresh per-run CODEX_HOME (a cached provider token in ~/.codex can be stale);
        a subscription login is linked in so a token refresh still updates the real file."""
        host = meta_dir / "codex_home"
        host.mkdir(parents=True, exist_ok=True)
        if self.auth == "subscription":
            real = self.real_codex_home() / "auth.json"
            link = host / "auth.json"
            if real.exists() and not link.exists():
                link.symlink_to(real)
        self._fresh_home = True
        return {"CODEX_HOME": str(host)}

    @staticmethod
    def user_skill_files() -> list[Path]:
        """SKILL.md files a person installed (not Codex's bundled ``.system`` skills)."""
        roots = [Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "skills", Path.home() / ".agents" / "skills"]
        found = []
        for root in roots:
            if root.is_dir():
                for d in sorted(root.iterdir()):
                    if d.is_dir() and not d.name.startswith(".") and (d / "SKILL.md").exists():
                        found.append(d / "SKILL.md")
        return found

    def build_command(self, workdir: Path, images: list[Path], last_message_path: Path) -> list[str]:
        cmd = [
            self.binary,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--color",
            "never",
            "-C",
            str(workdir),
            "-s",
            self.sandbox,
            "-o",
            str(last_message_path),
        ]
        if self.ignore_user_config:
            cmd.append("--ignore-user-config")
        if self.auth == "bedrock":
            cmd += ["-c", 'model_provider="amazon-bedrock"']
        if self.model:
            cmd += ["-m", self.model]
        if self.reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
        if self.disable_user_skills and not self._fresh_home:
            skills = self.user_skill_files()
            if skills:
                entries = ",".join(f"{{path={json.dumps(str(p))},enabled=false}}" for p in skills)
                cmd += ["-c", f"skills.config=[{entries}]"]
        cmd += self.extra_args
        # No positional prompt: codex reads it from stdin. ``-i`` takes several values, so it goes last.
        for img in images:
            cmd += ["-i", str(img)]
        return cmd

    def build_resume_command(self, session_id: str, workdir: Path, last_message_path: Path) -> list[str] | None:
        # ``exec resume`` has no -C/-s: the sandbox's working dir is already the task folder, and the
        # sandbox mode is passed as config.
        cmd = [self.binary, "exec", "resume", "--json", "--skip-git-repo-check", "-o", str(last_message_path),
               "-c", f'sandbox_mode="{self.sandbox}"']
        if self.ignore_user_config:
            cmd.append("--ignore-user-config")
        if self.auth == "bedrock":
            cmd += ["-c", 'model_provider="amazon-bedrock"']
        if self.model:
            cmd += ["-m", self.model]
        if self.reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
        # The first command's config overrides hold for the resumed session too (11-04): without them a session resumed
        # after a rate limit lost ``sandbox_workspace_write.network_access`` and could no longer reach the robot.
        cmd += self.resume_config_args()
        return cmd + [session_id, "-"]

    def resume_config_args(self) -> list[str]:
        """The ``-c``/``--enable``/``--disable`` pairs of ``extra_args`` (``exec resume`` takes no other flags)."""
        out: list[str] = []
        extra = list(self.extra_args)
        i = 0
        while i < len(extra):
            if extra[i] in ("-c", "--config", "--enable", "--disable") and i + 1 < len(extra):
                out += extra[i:i + 2]
                i += 2
            elif extra[i].startswith("--config="):
                out.append(extra[i])
                i += 1
            else:
                i += 1
        return out

    def made_progress(self, lines: list[str]) -> bool:
        return any(ev.get("type") in ("item.started", "item.completed") for ev in json_lines(lines))

    def post_run(self, meta_dir: Path) -> dict[str, Any]:
        """The plan's rate-limit usage as Codex last reported it (sessions in the per-run CODEX_HOME)."""
        latest = None
        for f in sorted((meta_dir / "codex_home" / "sessions").rglob("*.jsonl")) if (meta_dir / "codex_home").exists() else []:
            for line in f.read_text(errors="ignore").splitlines():
                if '"rate_limits"' in line:
                    try:
                        latest = json.loads(line)
                    except json.JSONDecodeError:
                        continue
        if not latest:
            return {}
        rl = _find_key(latest, "rate_limits") or {}
        prim = rl.get("primary") or {}
        return {"plan_used_percent": prim.get("used_percent"), "plan_window_min": prim.get("window_minutes")}

    def build_env(self, sandboxed: bool = False) -> dict[str, str]:
        env = scrubbed_env(("CODEX_API_KEY",))
        if self.auth == "subscription":
            env.pop("OPENAI_API_KEY", None)
            codex_home = self.real_codex_home()
            if not (codex_home / "auth.json").exists():
                raise BackendError(
                    f"codex/subscription: no login found in {codex_home}. Run `codex login` "
                    "(or `codex login --device-auth` on a headless machine)."
                )
        elif self.auth == "bedrock":
            env.pop("OPENAI_API_KEY", None)
            if not env.get("AWS_BEARER_TOKEN_BEDROCK"):
                raise BackendError("codex/bedrock: set AWS_BEARER_TOKEN_BEDROCK and AWS_REGION")
        else:
            key = os.environ.get("CODEX_API_KEY") or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise BackendError("codex/api_key: set CODEX_API_KEY or OPENAI_API_KEY")
            env["CODEX_API_KEY"] = key
        return env

    def parse_events(self, lines: list[str], last_message_path: Path) -> dict[str, Any]:
        out: dict[str, Any] = {"final_message": "", "usage": {}}
        messages: list[str] = []
        totals: dict[str, int] = {}
        completed = False
        failed: str | None = None
        last_err: str | None = None
        for ev in json_lines(lines):
            etype = ev.get("type", "")
            if etype == "thread.started":
                out["session_id"] = ev.get("thread_id")
            elif etype == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") in ("agent_message", "assistant_message"):
                    messages.append(item.get("text", ""))
            elif etype == "turn.completed":
                completed = True
                for k, v in (ev.get("usage") or {}).items():
                    if isinstance(v, (int, float)):
                        totals[k] = totals.get(k, 0) + int(v)
            elif etype in ("turn.failed", "error"):
                err = ev.get("error") or ev.get("message") or ev
                msg = err.get("message") if isinstance(err, dict) else str(err)
                if etype == "turn.failed":
                    failed = msg
                else:
                    last_err = msg
        # "error" events also report retried hiccups ("Reconnecting... 2/5"); only a failed or
        # unfinished turn is an error.
        if failed or (last_err and not completed):
            out["is_error"] = True
            out["error"] = failed or last_err
        elif last_err:
            out["warning"] = last_err
        out["usage"] = totals
        if last_message_path.exists():
            out["final_message"] = last_message_path.read_text()
        elif messages:
            out["final_message"] = messages[-1]
            last_message_path.write_text(out["final_message"])
        return out


def _find_key(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None
