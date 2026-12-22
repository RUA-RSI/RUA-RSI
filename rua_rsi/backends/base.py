"""Common interface for coding-agent backends (Claude Code, Codex).

A backend runs one headless agent session inside a task workspace and returns an
``AgentResult``. Backends never see benchmark internals: they get a prompt, a working
directory, and optional image paths.

Authentication modes (``auth``):
  - ``subscription``: the vendor's own login (Claude Pro/Max token or ChatGPT login).
    Good for development; subject to plan rate limits.
  - ``api_key``: pay-as-you-go API key from the environment. Use for paper experiments.
  - ``bedrock`` (Claude only): inherit an AWS Bedrock setup already configured on the machine.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

# Service-side hiccups (rate limits, overload, gateway errors, dropped streams). A run that ends on
# one of these is paused and resumed, so the experiment measures the agent, not the network.
TRANSIENT_RE = re.compile(
    r"\b429\b|too many requests|rate.?limit|overloaded|\b529\b|\b50[0234]\b|service unavailable|bad gateway|"
    r"internal server error|exceeded retry limit|stream disconnected|connection (reset|closed|error)|"
    r"usage limit|temporarily unavailable|spend limit|hit your org|throttl|serviceunavailable|modelnotready",
    re.I,
)
CONTINUE_PROMPT = (
    "Your session was interrupted by a temporary service error. Continue the task from where you stopped; "
    "everything you wrote is still in this folder."
)


def is_transient(error: str | None) -> bool:
    return bool(error) and not str(error).startswith("timeout after") and bool(TRANSIENT_RE.search(str(error)))


def merge_usage(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(out.get(k), (int, float)):
            out[k] = out[k] + v
        elif k not in out or v is not None:
            out[k] = v
    return out


@dataclass
class AgentResult:
    backend: str
    auth: str
    model: str | None
    ok: bool
    returncode: int
    final_message: str
    session_id: str | None = None
    wall_s: float = 0.0          # time the agent was actually running (excludes waits after service errors)
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    log_path: str | None = None
    error: str | None = None
    backoff_s: float = 0.0       # time spent waiting after transient service errors
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class BackendError(RuntimeError):
    pass


class AgentBackend(ABC):
    """Run a coding agent as a subprocess in ``workdir``."""

    name: str = "base"
    binary: str = ""
    default_model: str | None = None
    auth_modes: tuple[str, ...] = ("subscription", "api_key")

    def __init__(
        self,
        model: str | None = None,
        auth: str = "subscription",
        timeout_s: float = 1800.0,
        extra_args: Iterable[str] = (),
        binary: str | None = None,
        effort: str | None = None,
        max_retries: int = 5,
        backoff_s: float = 60.0,
    ) -> None:
        if auth not in self.auth_modes:
            raise BackendError(f"{self.name}: auth must be one of {self.auth_modes}, got {auth!r}")
        self.model = model or self.default_model
        self.effort = effort  # None = the model's default reasoning effort
        self.auth = auth
        self.timeout_s = timeout_s
        self.extra_args = list(extra_args)
        self.binary = binary or os.environ.get(f"RUA_RSI_{self.name.upper()}_BIN") or self.binary
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    # ---- to implement -------------------------------------------------------------
    @abstractmethod
    def build_command(self, workdir: Path, images: list[Path], last_message_path: Path) -> list[str]:
        """Command line; the prompt is always sent on stdin."""

    def build_resume_command(self, session_id: str, workdir: Path, last_message_path: Path) -> list[str] | None:
        """Command that continues ``session_id`` with a new prompt on stdin (None: not supported)."""
        return None

    def made_progress(self, lines: list[str]) -> bool:
        """Did a failed attempt get far enough (tool calls, messages) that resuming beats restarting?"""
        return False

    def post_run(self, meta_dir: Path) -> dict[str, Any]:
        """Extra facts read from the CLI's own state after a run (e.g. plan rate-limit usage)."""
        return {}

    @abstractmethod
    def build_env(self, sandboxed: bool = False) -> dict[str, str]:
        """Environment for the subprocess (credentials chosen by ``self.auth``)."""

    @abstractmethod
    def parse_events(self, lines: list[str], last_message_path: Path) -> dict[str, Any]:
        """Parse the JSON event stream into final_message/session_id/usage/cost/is_error."""

    # ---- shared ---------------------------------------------------------------------
    def resolve_binary(self) -> str:
        path = shutil.which(self.binary) or shutil.which(
            self.binary, path=os.pathsep.join([os.environ.get("PATH", ""), str(Path.home() / ".local/bin")])
        )
        if not path:
            raise BackendError(
                f"{self.name}: executable {self.binary!r} not found on PATH (set RUA_RSI_{self.name.upper()}_BIN)"
            )
        return path

    def sandbox_setup(self, meta_dir: Path, home: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
        """Per-run config dir(s) for the CLI inside the sandbox: (rw binds, env overrides)."""
        return [], {}

    def local_setup(self, meta_dir: Path) -> dict[str, str]:
        """Env overrides for a run without the sandbox (e.g. a fresh per-run CLI home)."""
        return {}

    def run(
        self,
        prompt: str,
        workdir: str | Path,
        images: Iterable[str | Path] = (),
        log_path: str | Path | None = None,
        meta_dir: str | Path | None = None,
        sandbox: Any = None,
        followup: Callable[[], str | None] | None = None,
    ) -> AgentResult:
        """Run the agent in ``workdir``.

        ``followup`` (optional) is called once when the agent finishes; if it returns a message, the same session is
        resumed with that message (at least 5 more minutes), e.g. the harness's practice gate.

        ``meta_dir`` (outside the workspace) receives the prompt, command, stderr and CLI state, so
        nothing about the run's location leaks into the workspace. With ``sandbox`` (a
        ``SandboxSpec``) the CLI runs under bubblewrap with the workspace mounted at /workspace.

        If an attempt ends on a transient service error (rate limit, overload, gateway error), we wait
        (about 60 s, 120 s, 240 s, ...) and continue the same session when it already did some work,
        or start it again when it did not. ``timeout_s`` bounds the agent's running time; the waits
        are reported separately as ``backoff_s``.
        """
        workdir = Path(workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        meta = Path(meta_dir).resolve() if meta_dir else workdir / ".agent"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "prompt.md").write_text(prompt)
        log_path = Path(log_path) if log_path else meta / f"{self.name}_events.jsonl"
        host_last = workdir / ".last_message.txt"
        binds: list[tuple[str, str]] = []
        env_over: dict[str, str] = {}
        if sandbox is not None:
            binds, env_over = self.sandbox_setup(meta, sandbox.home)
        else:
            env_over = self.local_setup(meta)
        ws_in = Path(sandbox.inner_ws) if sandbox is not None else workdir
        to_in = (lambda p: ws_in / Path(p).resolve().relative_to(workdir)) if sandbox is not None else (lambda p: Path(p).resolve())  # noqa: E731
        env = self.build_env(sandboxed=sandbox is not None)
        env.update(env_over)

        attempts: list[dict[str, Any]] = []
        active = backoff = 0.0
        usage: dict[str, Any] = {}
        cost: float | None = None
        session: str | None = None
        last: dict[str, Any] = {}
        for k in range(self.max_retries + 1):
            resume = session if (k > 0 and session and last.get("progress")) else None
            cmd = self.build_resume_command(resume, ws_in, ws_in / ".last_message.txt") if resume else None
            if cmd is None:
                resume = None
                cmd = self.build_command(ws_in, [to_in(p) for p in images], ws_in / ".last_message.txt")
            cmd[0] = self.resolve_binary()
            if sandbox is not None:
                cmd = sandbox.prefix(workdir, binds, network=True) + cmd  # the CLI reaches the model API
            (meta / ("command.json" if k == 0 else f"command_{k}.json")).write_text(
                json.dumps({"cmd": cmd, "auth": self.auth, "sandbox": sandbox is not None, "resume": resume}, indent=2))
            last = self._attempt(cmd, env, workdir, CONTINUE_PROMPT if resume else prompt, log_path, meta,
                                 host_last, max(60.0, self.timeout_s - active), append=k > 0)
            active += last["wall"]
            usage = merge_usage(usage, last["parsed"].get("usage", {}))
            if last["parsed"].get("cost_usd") is not None:
                cost = (cost or 0.0) + float(last["parsed"]["cost_usd"])
            session = last["parsed"].get("session_id") or session
            attempts.append({"resumed": bool(resume), "wall_s": round(last["wall"], 1), "ok": last["ok"],
                             "error": (last["error"] or "")[:300] or None, "progress": last["progress"]})
            if last["ok"] or not is_transient(last["error"]) or k == self.max_retries \
                    or self.timeout_s - active < min(60.0, 0.2 * self.timeout_s):
                break
            wait = min(self.backoff_s * 2 ** k, 900.0) * random.uniform(1.0, 1.25)
            attempts[-1]["then_waited_s"] = round(wait, 1)
            with open(meta / f"{self.name}_stderr.txt", "a") as err:
                err.write(f"\n[rua_rsi] transient error, waiting {wait:.0f}s before attempt {k + 2}\n")
            time.sleep(wait)
            backoff += wait
        for _ in range(10):  # practice gate(s), then up to a few real attempts with feedback
            msg = followup() if (followup is not None and last.get("ok") and session) else None
            if not msg:
                break
            cmd = self.build_resume_command(session, ws_in, ws_in / ".last_message.txt")
            if cmd is None:
                break
            cmd[0] = self.resolve_binary()
            if sandbox is not None:
                cmd = sandbox.prefix(workdir, binds, network=True) + cmd  # the CLI reaches the model API
            (meta / "command_followup.json").write_text(json.dumps({"cmd": cmd, "message": msg}, indent=2))
            last = self._attempt(cmd, env, workdir, msg, log_path, meta, host_last, max(600.0, self.timeout_s - active), append=True)
            active += last["wall"]
            usage = merge_usage(usage, last["parsed"].get("usage", {}))
            if last["parsed"].get("cost_usd") is not None:
                cost = (cost or 0.0) + float(last["parsed"]["cost_usd"])
            session = last["parsed"].get("session_id") or session
            attempts.append({"followup": msg[:400], "wall_s": round(last["wall"], 1), "ok": last["ok"],
                             "error": (last["error"] or "")[:300] or None})
        extra = self.post_run(meta)
        if extra:
            usage.update(extra)
        return AgentResult(
            backend=self.name,
            auth=self.auth,
            model=self.model,
            ok=last["ok"],
            returncode=last["returncode"],
            final_message=last["parsed"].get("final_message", ""),
            session_id=session,
            wall_s=round(active, 2),
            usage=usage,
            cost_usd=cost,
            log_path=str(log_path),
            error=last["error"],
            backoff_s=round(backoff, 1),
            attempts=attempts,
        )

    def _attempt(self, cmd: list[str], env: dict[str, str], workdir: Path, prompt: str, log_path: Path, meta: Path,
                 host_last: Path, timeout_s: float, append: bool) -> dict[str, Any]:
        host_last.unlink(missing_ok=True)
        t0 = time.time()
        lines: list[str] = []
        error: str | None = None
        mode = "a" if append else "w"
        with open(log_path, mode) as log, open(meta / f"{self.name}_stderr.txt", mode) as err:
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=err, text=True, bufsize=1)
            assert proc.stdin and proc.stdout
            proc.stdin.write(prompt)
            proc.stdin.close()

            def _pump() -> None:
                for line in proc.stdout:  # type: ignore[union-attr]
                    lines.append(line)
                    log.write(line)
                    log.flush()

            reader = threading.Thread(target=_pump, daemon=True)
            reader.start()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                error = f"timeout after {timeout_s:.0f}s"
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join(timeout=10)
        wall = time.time() - t0
        meta_last = meta / "last_message.txt"
        if host_last.exists():
            shutil.move(str(host_last), meta_last)
        parsed = self.parse_events(lines, meta_last)
        stderr_tail = (meta / f"{self.name}_stderr.txt").read_text()[-2000:]
        if not error and (proc.returncode != 0 or parsed.get("is_error")):
            error = parsed.get("error") or stderr_tail.strip() or f"exit code {proc.returncode}"
        ok = proc.returncode == 0 and not parsed.get("is_error") and error is None
        return {"ok": ok, "error": error, "returncode": proc.returncode, "parsed": parsed, "wall": wall,
                "progress": self.made_progress(lines)}

    def check(self, timeout_s: float = 180.0) -> AgentResult:
        """Smallest end-to-end call: proves the binary runs and the credentials work."""
        saved = self.timeout_s, self.max_retries
        self.timeout_s, self.max_retries = timeout_s, 1
        try:
            with tempfile.TemporaryDirectory(prefix=f"rua_rsi_check_{self.name}_") as tmp:
                res = self.run("Reply with exactly the word OK and nothing else. Do not run any tools.", tmp)
                res.log_path = None
                return res
        finally:
            self.timeout_s, self.max_retries = saved


def scrubbed_env(drop: Iterable[str]) -> dict[str, str]:
    env = dict(os.environ)
    for key in drop:
        env.pop(key, None)
    return env


def json_lines(lines: list[str]) -> list[dict[str, Any]]:
    events = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
