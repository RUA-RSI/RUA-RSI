"""VLM transports for the Show-Harness baseline, on top of Show-Harness's own ``VLMClient``.

Show-Harness talks to OpenAI-compatible chat endpoints (Gemini's, OpenAI's, vLLM). Opus 5.5 and GPT-6 Astra are
reached here through Amazon Bedrock instead, so ``BedrockVLMClient`` keeps every request Show-Harness builds (the
same prompts, images, token budgets and reasoning settings) and only changes the wire: the finalized
chat-completions payload is sent to Bedrock's Converse API and the reply is handed back in chat-completions shape.
Both clients count tokens per call so a run can report its cost.
"""

from __future__ import annotations

import base64
import json
import os
import random
import threading
import time
from typing import Any

import requests

from core.vlm.vlm_client import VLMClient  # Show-Harness (SHOW_HARNESS_ROOT on sys.path)


class UsageMeter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "latency_s": 0.0}

    def add(self, inp: int = 0, out: int = 0, cache: int = 0, latency: float = 0.0) -> None:
        with self._lock:
            u = self.usage
            u["calls"] += 1
            u["input_tokens"] += int(inp or 0)
            u["output_tokens"] += int(out or 0)
            u["cache_read_tokens"] += int(cache or 0)
            u["latency_s"] = round(u["latency_s"] + float(latency or 0.0), 2)


class MeteredVLMClient(VLMClient):
    """Show-Harness's client unchanged (Gemini / OpenAI-compatible), plus a token count per call."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.meter = UsageMeter()

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        data = super()._post_chat(payload)
        u = data.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        self.meter.add(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), cached, time.monotonic() - t0)
        return data


def _data_url_image(url: str) -> dict[str, Any]:
    head, _, b64 = url.partition(",")
    fmt = "png"
    if "jpeg" in head or "jpg" in head:
        fmt = "jpeg"
    elif "webp" in head:
        fmt = "webp"
    return {"image": {"format": fmt, "source": {"bytes": b64}}}


def _to_converse_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    system: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        parts: list[dict[str, Any]] = []
        if isinstance(content, str):
            parts.append({"text": content})
        else:
            for p in content or []:
                if p.get("type") == "text":
                    if p.get("text"):
                        parts.append({"text": p["text"]})
                elif p.get("type") == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    if url.startswith("data:"):
                        parts.append(_data_url_image(url))
        if role == "system":
            system += [x for x in parts if "text" in x]
            continue
        out.append({"role": "assistant" if role == "assistant" else "user", "content": parts})
    return out, system


class BedrockVLMClient(VLMClient):
    """Show-Harness requests, sent to Amazon Bedrock's Converse API (bearer API key: AWS_BEARER_TOKEN_BEDROCK).

    ``bedrock_extra`` goes into ``additionalModelRequestFields`` (e.g. Claude's thinking settings); for OpenAI models
    the payload's ``reasoning_effort`` is forwarded there too.
    """

    def __init__(self, *a: Any, region: str | None = None, bedrock_extra: dict[str, Any] | None = None,
                 **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.region = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2"
        self.bedrock_extra = dict(bedrock_extra or {})
        token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not token:
            raise RuntimeError("BedrockVLMClient: AWS_BEARER_TOKEN_BEDROCK is not set (source the Bedrock env first)")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        self.meter = UsageMeter()
        m = str(self.model)
        self._no_temperature = ("claude-opus-5" in m) or ("gpt-6" in m)

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages, system = _to_converse_messages(payload.get("messages") or [])
        max_tokens = payload.get("max_completion_tokens") or payload.get("max_tokens") or self.max_tokens
        body: dict[str, Any] = {"messages": messages, "inferenceConfig": {"maxTokens": int(max_tokens)}}
        if system:
            body["system"] = system
        extra = dict(self.bedrock_extra)
        if payload.get("reasoning_effort") and "anthropic" not in self.model:
            # OpenAI models on Converse take the Responses-API shape (measured: reasoning_effort is rejected)
            extra.setdefault("reasoning", {"effort": payload["reasoning_effort"]})
        thinking = isinstance(extra.get("thinking"), dict) and extra["thinking"].get("type") in ("enabled", "adaptive")
        # Opus 5.5 and GPT-6 Astra reject a temperature on Bedrock (measured): sampled at the model's default
        if "temperature" in payload and not thinking and not self._no_temperature:
            body["inferenceConfig"]["temperature"] = float(payload["temperature"])
        if thinking and "budget_tokens" in extra["thinking"]:
            body["inferenceConfig"]["maxTokens"] = max(int(max_tokens), int(extra["thinking"]["budget_tokens"]) + 1024)
        if payload.get("response_format", {}).get("type") == "json_object" and messages:
            # Converse has no JSON mode for every model: ask for it in words (the parser already tolerates prose)
            messages[-1]["content"].append({"text": "Answer with a single JSON object only."})
        if extra:
            body["additionalModelRequestFields"] = extra
        url = f"https://bedrock-runtime.{self.region}.amazonaws.com/model/{requests.utils.quote(self.model, safe='')}/converse"
        delay, last = self.retry_base_delay_s, "unknown error"
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                r = self.session.post(url, data=json.dumps(body), timeout=self.timeout_s)
            except requests.RequestException as exc:
                last = f"request error: {exc}"
            else:
                if r.status_code < 400:
                    d = r.json()
                    parts = ((d.get("output") or {}).get("message") or {}).get("content") or []
                    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                    u = d.get("usage") or {}
                    self.meter.add(u.get("inputTokens", 0), u.get("outputTokens", 0),
                                   u.get("cacheReadInputTokens", 0), time.monotonic() - t0)
                    if text.strip() or attempt >= self.max_retries:
                        return {"choices": [{"message": {"role": "assistant", "content": text}}],
                                "usage": {"prompt_tokens": u.get("inputTokens", 0),
                                          "completion_tokens": u.get("outputTokens", 0)},
                                "stop_reason": d.get("stopReason")}
                    last = f"empty reply (stopReason={d.get('stopReason')})"
                else:
                    last = f"HTTP {r.status_code}: {r.text[:600]}"
                    if r.status_code == 400 and "temperature" in r.text and "temperature" in body["inferenceConfig"]:
                        self._no_temperature = True
                        body["inferenceConfig"].pop("temperature")
                        continue
                    if r.status_code in (400, 401, 403, 404) and "throttl" not in r.text.lower():
                        raise RuntimeError(f"Bedrock converse failed: {last}")
            if attempt >= self.max_retries:
                break
            wait = min(delay, self.retry_max_delay_s) * random.uniform(0.8, 1.2)
            print(f"[bedrock] transient ({' '.join(last.split())[:160]}); retry {attempt + 1}/{self.max_retries} in {wait:.1f}s",
                  flush=True)
            time.sleep(wait)
            delay = min(delay * 2, self.retry_max_delay_s)
        raise RuntimeError(f"Bedrock converse failed after {self.max_retries} retries: {last}")


def make_client(vlm_cfg: dict[str, Any]) -> VLMClient:
    """Show-Harness's make_vlm_client, with Bedrock as one more provider."""
    from core.config import make_api_key_refresher

    common = dict(
        base_url=vlm_cfg.get("base_url", "https://bedrock"), model=vlm_cfg["model"], api_key=vlm_cfg.get("api_key", "EMPTY"),
        timeout_s=float(vlm_cfg.get("timeout_s", 120)), max_tokens=int(vlm_cfg.get("max_tokens", 256)),
        temperature=float(vlm_cfg.get("temperature", 0.0)), chat_template_kwargs=vlm_cfg.get("chat_template_kwargs", {}),
        cot_max_tokens=vlm_cfg.get("cot_max_tokens"), reasoning_directive=vlm_cfg.get("reasoning_directive"),
        reasoning_effort=vlm_cfg.get("reasoning_effort"), max_retries=vlm_cfg.get("max_retries"),
        retry_base_delay_s=vlm_cfg.get("retry_base_delay_s"), retry_max_delay_s=vlm_cfg.get("retry_max_delay_s"),
    )
    if str(vlm_cfg.get("provider")).lower() == "bedrock":
        # the request is shaped by Show-Harness's hosted dialect, then re-sent through Converse
        return BedrockVLMClient(provider="openai" if vlm_cfg.get("api_dialect") == "openai" else "gemini",
                                api_dialect=vlm_cfg.get("api_dialect", "gemini"), region=vlm_cfg.get("region"),
                                bedrock_extra=vlm_cfg.get("bedrock_extra"), **common)
    return MeteredVLMClient(provider=vlm_cfg.get("provider", "vllm"), api_dialect=vlm_cfg.get("api_dialect"),
                            api_key_refresh=make_api_key_refresher(vlm_cfg), **common)
