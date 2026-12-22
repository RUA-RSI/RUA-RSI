"""Local backend: an open-weight model served on our own GPUs (vLLM, SGLang, ...) through an
OpenAI-compatible endpoint, driven by a small built-in agent loop.

    vllm serve Qwen/Qwen3.8-27B --tensor-parallel-size 2 --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder --reasoning-parser qwen3 --port 8001     (scripts/serve_model.sh)
    rua-rsi run --backend local --model Qwen/Qwen3.8-27B --endpoint http://localhost:8001/v1 ...

Claude Code and Codex bring their own agent harness; an open model needs one, so this module is it.
It is deliberately small and gives the model the same reach as the CLIs:

    bash(command, timeout_s)   run a shell command in the task folder, inside the same bubblewrap sandbox
                               (the folder is /workspace, the benchmark is out of reach, no network needed)
    view_image(path)           look at an image in the task folder (the image is attached to the next turn)
    write_file(path, content)  create or overwrite a file in the task folder
    finish(summary)            end the session with a short summary

The task prompt is the same as for the CLIs. The first frames are attached to the first message, as
for Codex. Long tool outputs are cut; when the context fills up, old tool outputs and images are
replaced by a note. Events go to agent_events.jsonl in a simple format ({"type": "assistant" | "tool" | ...}).
No credentials are involved for a local server (``auth`` is ignored).

Hosted OpenAI-compatible APIs work through the same loop. ``RUA_RSI_LOCAL_PROVIDER=gemini`` with
``--endpoint https://generativelanguage.googleapis.com/v1beta/openai`` runs a Gemini model: the API key comes from
``RUA_RSI_LOCAL_API_KEY`` or ``RUA_RSI_LOCAL_API_KEY_FILE`` (one key per line, one picked at random per session),
vLLM-only request fields are left out, the thought signatures Gemini attaches to tool calls are sent back with them,
and rate-limit / server errors are retried until the time limit.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

from .base import AgentBackend, AgentResult, BackendError

SYSTEM = (
    "You are an autonomous coding agent working alone in a Linux task folder, /workspace. You act only through "
    "the tools: run shell commands with `bash`, look at images with `view_image`, write files with `write_file`, "
    "and end with `finish`. Work step by step: inspect, act, check the result, repeat. Use the tools in every turn "
    "until the task is complete; nobody will answer questions. Keep each command short and check its output. "
    "When everything the task asks for is written and checked, call `finish` with a short summary."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a bash command in /workspace and return its exit code and output (stdout and stderr, cut if long).",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command, e.g. `ls frames` or `./py -m rua_rsi.world.practice --world world.xml --compare`."},
            "timeout_s": {"type": "integer", "description": "Seconds before the command is stopped (default 180, max 900)."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "view_image",
        "description": "Look at an image file (png/jpg) in /workspace, e.g. frames/agentview_t0.png or compare_agentview.png.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or overwrite a text file in /workspace with the given content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End the session. Call this only when the task is complete.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]

OUT_HEAD, OUT_TAIL = 5000, 3000     # characters of a tool output kept (start and end)
IMG_MAX = 768                       # longest side of images sent to the model


def _cut(s: str) -> str:
    return s if len(s) <= OUT_HEAD + OUT_TAIL else s[:OUT_HEAD] + f"\n... [{len(s) - OUT_HEAD - OUT_TAIL} characters cut] ...\n" + s[-OUT_TAIL:]


def _image_part(path: Path) -> dict[str, Any]:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((IMG_MAX, IMG_MAX))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


class LocalAgentBackend(AgentBackend):
    name = "local"
    binary = ""
    default_model = None
    auth_modes = ("subscription", "api_key", "none")

    def __init__(self, *args: Any, endpoint: str | None = None, max_turns: int = 150, temperature: float = 0.6,
                 top_p: float = 0.95, max_tokens: int = 16384, thinking: bool = True, max_context: int | None = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # working-context budget (tokens): above it, old tool outputs and images are replaced by a note. Keeps each
        # session's KV cache small so many sessions share one GPU without evicting each other's cached prefixes.
        self.max_context = int(max_context or os.environ.get("RUA_RSI_LOCAL_MAX_CONTEXT") or 48000)
        self.endpoint = (endpoint or os.environ.get("RUA_RSI_LOCAL_ENDPOINT") or "http://localhost:8000/v1").rstrip("/")
        self.max_turns = max_turns
        self.temperature, self.top_p, self.max_tokens, self.thinking = temperature, top_p, max_tokens, thinking
        self._max_len: int | None = None
        self.provider = os.environ.get("RUA_RSI_LOCAL_PROVIDER", "vllm")
        self.api_key = os.environ.get("RUA_RSI_LOCAL_API_KEY") or ""
        key_file = os.environ.get("RUA_RSI_LOCAL_API_KEY_FILE")
        if not self.api_key and key_file and Path(key_file).exists():
            keys = [k.strip() for k in Path(key_file).read_text().splitlines() if k.strip()]
            self.api_key = random.SystemRandom().choice(keys) if keys else ""
        if self.provider == "gemini":
            self.max_tokens = int(os.environ.get("RUA_RSI_LOCAL_MAX_TOKENS") or 32768)

    # ---- not used (no subprocess CLI) ---------------------------------------------------
    def build_command(self, workdir: Path, images: list[Path], last_message_path: Path) -> list[str]:  # pragma: no cover
        raise NotImplementedError

    def parse_events(self, lines: list[str], last_message_path: Path) -> dict[str, Any]:  # pragma: no cover
        return {}

    def build_env(self, sandboxed: bool = False) -> dict[str, str]:
        """Fail fast if the endpoint is not serving the model."""
        served = self.served_models()
        if self.model is None and served:
            self.model = served[0]["id"]
        ids = [m["id"] for m in served]
        if self.provider == "gemini" and f"models/{self.model}" in ids:
            return {}
        if self.model not in ids:
            raise BackendError(f"local: {self.endpoint} serves {[m['id'] for m in served]}, not {self.model!r}")
        return {}

    # ---- HTTP ------------------------------------------------------------------------------
    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(self.endpoint + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key or 'EMPTY'}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def served_models(self) -> list[dict[str, Any]]:
        try:
            req = urllib.request.Request(self.endpoint + "/models", headers={"Authorization": f"Bearer {self.api_key or 'EMPTY'}"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read()).get("data", [])
        except (urllib.error.URLError, OSError) as exc:
            raise BackendError(f"local: no model server at {self.endpoint} ({exc})") from exc

    def max_model_len(self) -> int:
        if self._max_len is None and self.provider == "gemini":
            self._max_len = 1048576
        if self._max_len is None:
            m = next((m for m in self.served_models() if m["id"] == self.model), {})
            self._max_len = int(m.get("max_model_len") or 32768)
        return self._max_len

    def _chat(self, messages: list[dict[str, Any]], deadline: float) -> dict[str, Any]:
        if self.provider == "gemini":  # the model's default sampling and reasoning effort; no vLLM-only fields
            body = {"model": self.model, "messages": messages, "tools": TOOLS, "tool_choice": "auto",
                    "max_tokens": self.max_tokens}
            if os.environ.get("RUA_RSI_LOCAL_REASONING_EFFORT"):
                body["reasoning_effort"] = os.environ["RUA_RSI_LOCAL_REASONING_EFFORT"]
        else:
            body = {"model": self.model, "messages": messages, "tools": TOOLS, "tool_choice": "auto",
                    "max_tokens": self.max_tokens, "temperature": self.temperature, "top_p": self.top_p,
                    "top_k": 20, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        last_exc: Exception | None = None
        k = 0
        while True:
            k += 1
            # a hosted API's rate limits and overloads are retried until the time limit; anything else 6 times
            retryable = self.provider != "vllm" and any(f"HTTP {c}:" in str(last_exc) for c in (429, 500, 502, 503, 504))
            if k > 6 and not retryable:
                break
            if k > 1 and time.time() >= deadline:
                raise DeadlineReached(f"time limit reached ({last_exc})")
            try:
                return self._post("/chat/completions", body, timeout=max(60.0, min(1800.0, deadline - time.time())))
            except urllib.error.HTTPError as exc:
                text = exc.read().decode(errors="ignore")[:1000]
                if exc.code == 400 and "maximum context length" in text.lower():
                    raise ContextFull(text) from exc
                last_exc = RuntimeError(f"HTTP {exc.code}: {text}")
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_exc = exc
                if time.time() >= deadline:
                    raise DeadlineReached(f"time limit reached during a request ({exc})") from exc
            time.sleep(min(60, 5 * 2 ** min(k - 1, 6)) * (0.75 + 0.5 * random.random()))
        raise RuntimeError(f"model server error: {last_exc}")

    # ---- tools -------------------------------------------------------------------------------
    def _inside(self, workdir: Path, rel: str) -> Path:
        rel = str(rel).strip()
        if rel.startswith("/workspace"):
            rel = rel[len("/workspace"):].lstrip("/")
        p = (workdir / rel).resolve()
        if not str(p).startswith(str(workdir)):
            raise ValueError(f"{rel} is outside /workspace")
        return p

    def _tool(self, name: str, args: dict[str, Any], workdir: Path, sandbox: Any, pending_images: list[Path]) -> tuple[str, bool]:
        """Run one tool call; returns (output text, finished)."""
        if name == "finish":
            return str(args.get("summary", "")), True
        if name == "bash":
            cmd = str(args.get("command", ""))
            tmo = int(min(900, max(5, int(args.get("timeout_s") or 180))))
            argv = (sandbox.prefix(workdir) if sandbox is not None else []) + ["bash", "-lc", cmd]
            try:
                p = subprocess.run(argv, cwd=workdir, capture_output=True, text=True, timeout=tmo, errors="replace")
                return f"exit code {p.returncode}\n" + _cut((p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")), False
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                return f"timed out after {tmo} s\n" + _cut(out), False
        if name == "view_image":
            p = self._inside(workdir, args.get("path", ""))
            if not p.exists():
                return f"no such file: {args.get('path')}", False
            pending_images.append(p)
            return f"{args.get('path')} is attached in the next message.", False
        if name == "write_file":
            p = self._inside(workdir, args.get("path", ""))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content", "")))
            return f"wrote {args.get('path')} ({len(str(args.get('content', '')))} characters)", False
        return f"unknown tool {name!r}; use bash, view_image, write_file or finish", False

    # ---- context ------------------------------------------------------------------------------
    @staticmethod
    def _shrink(messages: list[dict[str, Any]], keep_last: int = 12) -> bool:
        """Replace old tool outputs and images with a note. Returns False if nothing was left to drop."""
        changed = False
        for m in messages[2:max(2, len(messages) - keep_last)]:
            if m["role"] == "tool" and not str(m.get("content", "")).startswith("[omitted"):
                m["content"] = "[omitted to save context]"
                changed = True
            elif m["role"] == "user" and isinstance(m.get("content"), list):
                m["content"] = [c for c in m["content"] if c.get("type") != "image_url"] or "[image omitted to save context]"
                changed = True
        return changed

    # ---- main loop ------------------------------------------------------------------------------
    def run(self, prompt: str, workdir: str | Path, images: Iterable[str | Path] = (), log_path: str | Path | None = None,
            meta_dir: str | Path | None = None, sandbox: Any = None,
            followup: Callable[[], str | None] | None = None) -> AgentResult:
        workdir = Path(workdir).resolve()
        meta = Path(meta_dir).resolve() if meta_dir else workdir / ".agent"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "prompt.md").write_text(prompt)
        log_path = Path(log_path) if log_path else meta / "local_events.jsonl"
        (meta / "command.json").write_text(json.dumps({"endpoint": self.endpoint, "model": self.model, "sandbox": sandbox is not None,
                                                       "max_turns": self.max_turns, "temperature": self.temperature,
                                                       "thinking": self.thinking, "max_context": self.max_context,
                                                       "time_checks": os.environ.get("RUA_RSI_LOCAL_TIME_CHECKS", "")}, indent=1))
        t0 = time.time()
        deadline = t0 + self.timeout_s
        first: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in images:
            first.append({"type": "text", "text": f"Attached: {Path(p).relative_to(workdir) if Path(p).is_absolute() else p}"})
            first.append(_image_part(Path(p)))
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first}]
        usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "turns": 0, "max_prompt_tokens": 0}
        final, error, finished, nudges, cuts = "", None, False, 0, 0
        followups: list[str] = []
        # Open models can spend the whole time limit analysing pixels without writing a policy (Qwen3.8-27B in round 6:
        # 17/20 timed out with no policy.py). RUA_RSI_LOCAL_TIME_CHECKS="0.4,0.7": at these fractions of the time
        # limit, if policy.py is still missing, the harness says so (off by default; rounds 6 direct ran without it).
        time_checks = sorted(float(x) for x in os.environ.get("RUA_RSI_LOCAL_TIME_CHECKS", "").split(",") if x.strip())
        log = open(log_path, "w")

        def emit(ev: dict[str, Any]) -> None:
            ev["t"] = round(time.time() - t0, 2)
            log.write(json.dumps(ev) + "\n")
            log.flush()

        emit({"type": "start", "model": self.model, "endpoint_local": True, "n_images": len(first) // 2})

        def next_followup() -> bool:
            """When the agent ends, the harness may send one more message (practice gate) and continue the session."""
            nonlocal deadline, finished, nudges
            if followup is None or len(followups) >= 4:
                return False
            msg = followup()
            if not msg:
                return False
            followups.append(msg)
            emit({"type": "followup", "message": msg})
            messages.append({"role": "user", "content": msg})
            deadline = max(deadline, time.time() + max(600.0, 0.5 * self.timeout_s))  # slow open models: half the limit
            finished, nudges = False, 0
            return True

        try:
            for turn in range(self.max_turns):
                if time.time() > deadline:
                    # a slow model often uses the whole limit; if it left a policy, the harness's follow-up (practice
                    # gate, real attempts) still runs, as it does when a faster model finishes in time
                    if (workdir / "policy.py").exists() and next_followup():
                        continue
                    error = f"timeout after {self.timeout_s:.0f}s"
                    break
                try:
                    resp = self._chat(messages, deadline)
                except DeadlineReached:
                    if (workdir / "policy.py").exists() and next_followup():
                        continue
                    error = f"timeout after {self.timeout_s:.0f}s"
                    break
                except ContextFull:
                    if not self._shrink(messages, keep_last=6):
                        error = "context full"
                        break
                    emit({"type": "context_shrunk", "turn": turn})
                    continue
                u = resp.get("usage") or {}
                usage["input_tokens"] += int(u.get("prompt_tokens") or 0)
                usage["output_tokens"] += int(u.get("completion_tokens") or 0)
                usage["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                usage["max_prompt_tokens"] = max(usage["max_prompt_tokens"], int(u.get("prompt_tokens") or 0))
                usage["turns"] += 1
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                calls = msg.get("tool_calls") or []
                cut = choice.get("finish_reason") == "length"
                emit({"type": "assistant", "turn": turn, "content": content,
                      "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "")[:4000],
                      "tool_calls": [{"name": c["function"]["name"], "arguments": c["function"].get("arguments")} for c in calls],
                      "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")})
                messages.append({"role": "assistant", "content": content,
                                 **({"tool_calls": [{"id": c.get("id") or f"call_{turn}_{i}", "type": "function", "function": c["function"],
                                                     # Gemini: the thought signature must come back with its call
                                                     **({"extra_content": c["extra_content"]} if c.get("extra_content") else {})}
                                                    for i, c in enumerate(calls)]} if calls else {})})
                if not calls:
                    final = content or final
                    # A reply cut off at the token limit (usually mid-thinking) is not the model deciding to stop: tell
                    # it and go on. Two consecutive replies without a tool call that were not cut off end the session.
                    if cut:
                        cuts += 1
                        if cuts <= 6:
                            messages.append({"role": "user", "content": "Your last reply was cut off at the length limit before "
                                             "any tool call. Think less per step: make the next tool call now."})
                            continue
                    if nudges >= 2 or cut:
                        if next_followup():
                            continue
                        break
                    nudges += 1
                    messages.append({"role": "user", "content": "Continue with a tool call. If the task is complete, call `finish`."})
                    continue
                nudges = 0
                pending: list[Path] = []
                for i, c in enumerate(calls):
                    name = c["function"]["name"]
                    try:
                        args = json.loads(c["function"].get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be a JSON object")
                        out, done = self._tool(name, args, workdir, sandbox, pending)
                    except Exception as exc:  # noqa: BLE001
                        args, out, done = {}, f"tool error: {type(exc).__name__}: {exc}", False
                    emit({"type": "tool", "turn": turn, "name": name,
                          **({"command": args.get("command")} if name == "bash" else {"args": {k: (v if k != "content" else f"<{len(str(v))} chars>") for k, v in args.items()}}),
                          "output": out[:3000]})
                    messages.append({"role": "tool", "tool_call_id": self._call_id(messages, turn, i), "content": out})
                    if done:
                        final, finished = out, True
                if pending:
                    messages.append({"role": "user", "content": [p for img in pending for p in
                                                                 ({"type": "text", "text": f"Image: {img.relative_to(workdir)}"}, _image_part(img))]})
                if finished:
                    if next_followup():
                        continue
                    break
                if time_checks and time.time() - t0 >= time_checks[0] * self.timeout_s:
                    time_checks.pop(0)
                    if not (workdir / "policy.py").exists():
                        left = max(0.0, (deadline - time.time()) / 60)
                        emit({"type": "time_check", "turn": turn, "min_left": round(left, 1)})
                        messages.append({"role": "user", "content": f"Time check: about {left:.0f} minutes are left and policy.py "
                                         "does not exist yet. Write a complete policy.py now from your current best estimates; "
                                         "use the remaining time to test and refine it."})
                ctx = int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
                if ctx > min(self.max_context, 0.8 * self.max_model_len()):
                    if self._shrink(messages, keep_last=6):
                        emit({"type": "context_shrunk", "turn": turn, "tokens": ctx})
            else:
                error = f"turn limit ({self.max_turns}) reached"
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        usage["followups"] = len(followups)
        emit({"type": "end", "finished": finished, "error": error, "usage": usage})
        log.close()
        (meta / "last_message.txt").write_text(final)
        wall = time.time() - t0
        ok = error is None or finished
        return AgentResult(backend=self.name, auth="none", model=self.model, ok=ok, returncode=0 if ok else 1,
                           final_message=final, wall_s=round(wall, 2), usage=usage, cost_usd=None, log_path=str(log_path),
                           error=None if ok else error)

    @staticmethod
    def _call_id(messages: list[dict[str, Any]], turn: int, i: int) -> str:
        """id of the i-th tool call of the latest assistant message."""
        for m in reversed(messages):
            if m["role"] == "assistant":
                calls = m.get("tool_calls") or []
                return calls[i]["id"] if i < len(calls) else f"call_{turn}_{i}"
        return f"call_{turn}_{i}"

    def check(self, timeout_s: float = 180.0) -> AgentResult:
        self.build_env()
        t0 = time.time()
        resp = self._chat([{"role": "user", "content": "Reply with exactly the word OK."}], time.time() + timeout_s)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        return AgentResult(backend=self.name, auth="none", model=self.model, ok=True, returncode=0,
                           final_message=msg.get("content") or "", wall_s=round(time.time() - t0, 2), usage=resp.get("usage") or {})


class ContextFull(RuntimeError):
    pass


class DeadlineReached(Exception):
    """The time limit passed while waiting for the model server."""
