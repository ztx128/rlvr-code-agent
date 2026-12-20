"""OpenAI-compatible chat client for the cp-agent project.

Two backends, one interface:

  * strong  - a hosted model (Aliyun Bailian, `deepseek-v4.1-flash`), configured
              entirely from environment variables: LLM_BASE_URL / LLM_MODEL /
              LLM_API_KEY. The key is never logged, never written to a trace.
  * student - a local vLLM OpenAI-compatible server (VLLM_BASE_URL /
              VLLM_MODEL / VLLM_API_KEY optional).
  * mock    - deterministic scripted responses, for offline unit tests.

Quirks of the strong backend that this client handles explicitly:
  * thinking is ON by default; the visible answer is `message.content`, the
    chain of thought is `message.reasoning_content`. Only `content` may be used
    for code extraction; `reasoning_content` is recorded but never trained on.
  * with too small a `max_tokens` the answer comes back EMPTY with
    `finish_reason == "length"` - we detect that and retry with a bigger budget.

    client = LLMClient.from_env("strong")
    resp = client.chat([{"role": "user", "content": "hi"}])
    print(resp.text, resp.usage.total_tokens, client.meter.summary())
"""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 180.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_RETRIES = 5
DEFAULT_CONCURRENCY = 4


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        if other.reasoning_tokens is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + other.reasoning_tokens


@dataclass
class ChatResponse:
    text: str
    reasoning: str = ""
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = ""
    model: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    truncated: bool = False
    ttft_ms: Optional[float] = None


class ChatModel(Protocol):
    def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> ChatResponse: ...


class Meter:
    """Thread-safe token / cost accounting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.retries = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0

    def record(self, usage: Usage, retries: int = 0) -> None:
        with self._lock:
            self.calls += 1
            self.retries += retries
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            self.reasoning_tokens += usage.reasoning_tokens or 0

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def summary(self, price_in: float = 0.0, price_out: float = 0.0) -> Dict[str, Any]:
        with self._lock:
            cost = (
                self.prompt_tokens / 1e6 * price_in
                + self.completion_tokens / 1e6 * price_out
            )
            return {
                "calls": self.calls,
                "failures": self.failures,
                "retries": self.retries,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "priced": bool(price_in or price_out),
                "cost_estimate": round(cost, 6) if (price_in or price_out) else None,
            }


def mask_key(key: str) -> str:
    if not key:
        return "<unset>"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-2:]}"


# --------------------------------------------------------------------------
# real backend
# --------------------------------------------------------------------------
class OpenAICompatClient:
    """Minimal OpenAI-compatible /chat/completions client (stdlib only)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_RETRIES,
        concurrency: int = DEFAULT_CONCURRENCY,
        temperature: float = 0.2,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_thinking: bool = False,
        price_in: float = 0.0,
        price_out: float = 0.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is empty; set LLM_BASE_URL (or VLLM_BASE_URL)")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.price_in = price_in
        self.price_out = price_out
        self.extra_headers = extra_headers or {}
        self.meter = Meter()
        self._sem = threading.Semaphore(max(1, concurrency))

    # -- construction -------------------------------------------------------
    @classmethod
    def from_env(cls, role: str = "strong") -> "OpenAICompatClient":
        role = role.lower()
        prefix = "LLM" if role == "strong" else "VLLM"
        base = os.environ.get(f"{prefix}_BASE_URL") or os.environ.get("LLM_BASE_URL", "")
        model = os.environ.get(f"{prefix}_MODEL") or os.environ.get("LLM_MODEL", "")
        key = os.environ.get(f"{prefix}_API_KEY") or os.environ.get("LLM_API_KEY", "EMPTY")
        thinking_default = role == "strong"
        return cls(
            base_url=base,
            model=model,
            api_key=key,
            timeout_s=float(os.environ.get("LLM_TIMEOUT_SEC", DEFAULT_TIMEOUT_S)),
            max_retries=int(os.environ.get("LLM_MAX_RETRIES", DEFAULT_RETRIES)),
            concurrency=int(os.environ.get("LLM_CONCURRENCY", DEFAULT_CONCURRENCY)),
            max_tokens=int(os.environ.get("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
            enable_thinking=(os.environ.get("LLM_ENABLE_THINKING", str(int(thinking_default))) == "1"),
            price_in=float(os.environ.get("LLM_PRICE_IN_PER_M", 0) or 0),
            price_out=float(os.environ.get("LLM_PRICE_OUT_PER_M", 0) or 0),
        )

    # -- api ----------------------------------------------------------------
    def _payload(self, messages, max_tokens, temperature, enable_thinking, extra) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if enable_thinking is not None:
            # Aliyun/vLLM accept this as an extra top-level field (extra_body).
            body["enable_thinking"] = bool(enable_thinking)
        if extra:
            body.update(extra)
        return body

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                **self.extra_headers,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> ChatResponse:
        """One completion, with retry/backoff and the empty-content quirk handled."""
        max_tokens = self.max_tokens if max_tokens is None else int(max_tokens)
        temperature = self.temperature if temperature is None else float(temperature)
        thinking = self.enable_thinking if enable_thinking is None else bool(enable_thinking)

        attempts = 0
        last_error = ""
        started = time.perf_counter()
        for attempt in range(1, self.max_retries + 1):
            attempts = attempt
            body = self._payload(messages, max_tokens, temperature, thinking, extra)
            try:
                with self._sem:
                    data = self._post(body)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300] if exc.fp else ""
                last_error = f"HTTP {exc.code}: {detail}"
                self.meter.record_failure()
                if exc.code in (400, 401, 403, 404):
                    raise RuntimeError(f"chat request rejected ({last_error})") from exc
            except Exception as exc:  # noqa: BLE001 - network/timeout/JSON
                last_error = f"{type(exc).__name__}: {exc}"
                self.meter.record_failure()
            else:
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                text = message.get("content") or ""
                reasoning = message.get("reasoning_content") or ""
                finish = choice.get("finish_reason") or ""
                usage_raw = data.get("usage") or {}
                details = usage_raw.get("completion_tokens_details") or {}
                usage = Usage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                    completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                    reasoning_tokens=details.get("reasoning_tokens"),
                    total_tokens=int(usage_raw.get("total_tokens") or 0),
                )
                # Known quirk: with too small a budget the answer is empty, or it
                # is silently cut mid-code. Both are unusable, so retry bigger.
                if finish == "length" and max_tokens < 16384 and attempt < 4:
                    bumped = min(max(max_tokens * 2, max_tokens + 1024), 16384)
                    log.warning(
                        "finish_reason=length (%s content, %d chars); retrying with max_tokens=%d",
                        "empty" if not text else "truncated", len(text), bumped,
                    )
                    last_error = "finish_reason=length"
                    max_tokens = bumped
                    self.meter.record_failure()
                    continue
                self.meter.record(usage, retries=attempt - 1)
                return ChatResponse(
                    text=text,
                    reasoning=reasoning,
                    usage=usage,
                    finish_reason=finish,
                    model=data.get("model") or self.model,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    attempts=attempt,
                    truncated=(finish == "length"),
                )

            backoff = min(30.0, (2 ** (attempt - 1)) * 0.8) * (0.7 + 0.6 * random.random())
            time.sleep(backoff)

        raise RuntimeError(f"chat failed after {attempts} attempts: {last_error}")

    def summary(self) -> Dict[str, Any]:
        return self.meter.summary(self.price_in, self.price_out)


# --------------------------------------------------------------------------
# mock backend (offline tests)
# --------------------------------------------------------------------------
class MockClient:
    """Scripted responses; records every call for assertions."""

    def __init__(self, script: Sequence[str], *, repeat_last: bool = True) -> None:
        self.script = list(script)
        self.repeat_last = repeat_last
        self.calls: List[Dict[str, Any]] = []
        self.meter = Meter()
        self.model = "mock"
        self._lock = threading.Lock()

    def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> ChatResponse:
        with self._lock:
            index = len(self.calls)
            self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
            if index < len(self.script):
                text = self.script[index]
            elif self.repeat_last and self.script:
                text = self.script[-1]
            else:
                text = ""
        usage = Usage(prompt_tokens=len(messages[-1]["content"]) // 4 if messages else 0,
                      completion_tokens=len(text) // 4,
                      total_tokens=(len(messages[-1]["content"]) // 4 if messages else 0) + len(text) // 4)
        self.meter.record(usage)
        return ChatResponse(text=text, reasoning="", usage=usage, finish_reason="stop",
                            model="mock", latency_ms=1.0, attempts=1)

    def summary(self) -> Dict[str, Any]:
        return self.meter.summary()