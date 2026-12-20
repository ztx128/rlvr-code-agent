"""Deterministic replay cache for LLM responses.

Why this exists
---------------
`run_one.py` used to be a serial loop; P4 makes it concurrent. A live sampling
backend (temperature 0.2) never returns the same answer twice, so "serial and
concurrent produce identical verdicts" cannot be shown on a live API. This
module closes that gap:

    record: run once with a real backend, every response is written to JSONL
    replay: run again with the recorded responses; no network at all

Replaying the same responses through the serial and the concurrent scheduler
must produce byte-identical verdicts, code, iteration counts and per-step
token counts. Any difference is a scheduling bug (raced state, clobbered file,
out-of-order aggregation), not model noise.

The key is a hash of the *effective* request - model, messages, max_tokens,
temperature, enable_thinking - so a replay can never serve an answer that was
produced under different decoding settings.

    effective = kwargs override, else the inner client's own setting

That matters because `graph.py` calls `client.chat(messages)` with no kwargs;
the budget/thinking knobs live on the client object.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any, Dict, Optional, Sequence

from .llm import ChatResponse, Usage


def canonical(messages: Sequence[Dict[str, str]], model: str,
              effective: Dict[str, Any]) -> str:
    body = {
        "model": model,
        "messages": list(messages),
        "max_tokens": effective.get("max_tokens"),
        "temperature": effective.get("temperature"),
        "enable_thinking": effective.get("enable_thinking"),
        "extra": effective.get("extra"),
    }
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


class CachingClient:
    """Wrap a ChatModel and record / replay its responses.

    mode="record": always call the inner client, append the response to *path*.
    mode="replay": never call the inner client; raise KeyError on a cache miss
                   (strict) so a divergence cannot be silently papered over.
    """

    def __init__(self, inner: Any, path: str, mode: str = "record",
                 model: Optional[str] = None, strict: bool = True) -> None:
        if mode not in {"record", "replay"}:
            raise ValueError(f"unknown cache mode: {mode}")
        self.inner = inner
        self.path = path
        self.mode = mode
        self.strict = strict
        self._model = model or getattr(inner, "model", "")
        self._lock = threading.Lock()
        self._store: Dict[str, Dict[str, Any]] = {}
        self._fh = None
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if mode == "record":
            self._fh = open(path, "a", encoding="utf-8")
        else:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self._store[rec["k"]] = rec["v"]

    # -- pass-through attributes used by run_one ---------------------------
    @property
    def model(self) -> str:
        return self._model

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes not defined on the wrapper itself.
        return getattr(self.__dict__["inner"], name)

    # -- cache -------------------------------------------------------------
    def _effective(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        inner = self.inner
        return {
            "max_tokens": kwargs.get("max_tokens", getattr(inner, "max_tokens", None)),
            "temperature": kwargs.get("temperature", getattr(inner, "temperature", None)),
            "enable_thinking": kwargs.get("enable_thinking", getattr(inner, "enable_thinking", None)),
            "extra": kwargs.get("extra"),
        }

    def _key(self, messages, kwargs) -> str:
        payload = canonical(messages, self._model, self._effective(kwargs))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _lookup(self, key: str) -> Optional[ChatResponse]:
        with self._lock:
            value = self._store.get(key)
        if value is None:
            return None
        return ChatResponse(
            text=value["text"],
            reasoning=value.get("reasoning", ""),
            usage=Usage(**value["usage"]),
            finish_reason=value.get("finish_reason", ""),
            model=value.get("model", self._model),
            latency_ms=value.get("latency_ms", 0.0),
            attempts=value.get("attempts", 1),
            truncated=value.get("truncated", False),
        )

    def _remember(self, key: str, resp: ChatResponse) -> None:
        value = {
            "text": resp.text,
            "reasoning": resp.reasoning,
            "usage": {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "reasoning_tokens": resp.usage.reasoning_tokens,
                "total_tokens": resp.usage.total_tokens,
            },
            "finish_reason": resp.finish_reason,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "attempts": resp.attempts,
            "truncated": resp.truncated,
        }
        with self._lock:
            self._store[key] = value
            if self._fh is not None:
                self._fh.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
                self._fh.flush()

    # -- ChatModel protocol ------------------------------------------------
    def chat(self, messages, **kwargs: Any) -> ChatResponse:
        key = self._key(messages, kwargs)
        if self.mode == "replay":
            hit = self._lookup(key)
            if hit is None:
                if self.strict:
                    raise KeyError(f"replay cache miss for key {key[:12]} ({self.path})")
                return self.inner.chat(messages, **kwargs)
            return hit
        resp = self.inner.chat(messages, **kwargs)
        self._remember(key, resp)
        return resp

    def summary(self) -> Dict[str, Any]:
        return self.inner.summary()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)