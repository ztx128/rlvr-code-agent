"""OpenAI-compatible client for the local vLLM server (P7).

Implements the same `ChatModel` protocol as `agent.llm.OpenAICompatClient` and
`agent.hf_client.HFLocalClient`, so `run_single_turn` works unchanged:

    client = VLLMClient("http://127.0.0.1:8001/v1", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    resp = client.chat([{"role": "user", "content": "..."}],
                       on_token=lambda delta: print(delta, end=""))

Streaming is on by default: the server is asked for SSE chunks so the HTTP layer
can forward tokens and measure TTFT (time to first token). `resp.latency_ms` is
the full call; `resp.ttft_ms` is the time to the first delta.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from .llm import ChatResponse, Usage


class VLLMClient:
    def __init__(self, base_url: str, model: str, *, api_key: str = "EMPTY",
                 max_tokens: int = 1024, temperature: float = 0.0,
                 top_p: float = 0.95, timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.model_id = f"vllm:{model}"
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0

    # ------------------------------------------------------------------
    def _post(self, payload: Dict[str, Any], stream: bool):
        import requests  # noqa: PLC0415

        session = requests.Session()
        session.trust_env = False      # never route a localhost call through a proxy
        return session.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json=payload, stream=stream, timeout=self.timeout)

    def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> ChatResponse:
        on_token: Optional[Callable[[str], None]] = kwargs.pop("on_token", None)
        max_tokens = int(kwargs.pop("max_tokens", self.max_tokens))
        temperature = float(kwargs.pop("temperature", self.temperature))
        stream = bool(kwargs.pop("stream", True))

        payload = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": self.top_p,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}

        started = time.perf_counter()
        ttft_ms: Optional[float] = None
        text_parts: List[str] = []
        usage: Dict[str, Any] = {}
        finish_reason = "stop"

        resp = self._post(payload, stream)
        if resp.status_code != 200:
            raise RuntimeError(f"vLLM HTTP {resp.status_code}: {resp.text[:300]}")

        if not stream:
            body = resp.json()
            choice = (body.get("choices") or [{}])[0]
            text_parts.append((choice.get("message") or {}).get("content") or "")
            usage = body.get("usage") or {}
            finish_reason = choice.get("finish_reason") or "stop"
            if on_token and text_parts[0]:
                on_token(text_parts[0])
        else:
            for raw in resp.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - started) * 1000.0, 1)
                        text_parts.append(piece)
                        if on_token:
                            on_token(piece)
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

        text = "".join(text_parts)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        self.calls += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens

        return ChatResponse(
            text=text,
            reasoning="",
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                        total_tokens=int(usage.get("total_tokens") or 0)),
            finish_reason=finish_reason,
            model=self.model_id,
            latency_ms=latency_ms,
            attempts=1,
            truncated=finish_reason == "length",
            ttft_ms=ttft_ms,
        )

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {"calls": self.calls, "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "model": self.model_id, "priced": False, "cost_estimate": 0.0}

    def close(self) -> None:
        return None