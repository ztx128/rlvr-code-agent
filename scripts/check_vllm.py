#!/usr/bin/env python3
"""Smoke-check the vLLM OpenAI-compatible server (P7 acceptance).

    python scripts/check_vllm.py --base-url http://127.0.0.1:8001/v1

Verifies /v1/models, one non-streaming completion, and one streaming completion
with TTFT. Exits non-zero on failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8001/v1"))
    ap.add_argument("--model", default=os.environ.get("MODEL_NAME",
                                                      "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    args = ap.parse_args()

    import requests  # noqa: PLC0415

    session = requests.Session()
    session.trust_env = False          # never route localhost through a proxy

    base = args.base_url.rstrip("/")
    try:
        models = session.get(f"{base}/models", timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL /models: {type(exc).__name__}: {exc}")
        return 2
    ids = [m.get("id") for m in models.get("data", [])]
    print(f"OK   /models -> {ids}")
    if args.model not in ids:
        print(f"WARN model {args.model} not in {ids}")

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "用一个词回答：1+1 等于几？"}],
        "max_tokens": 32, "temperature": 0.0,
    }
    started = time.perf_counter()
    resp = session.post(f"{base}/chat/completions", json=payload, timeout=180)
    if resp.status_code != 200:
        print(f"FAIL /chat/completions: HTTP {resp.status_code} {resp.text[:200]}")
        return 3
    body = resp.json()
    text = (body["choices"][0]["message"]["content"] or "").strip()
    print(f"OK   completion {round((time.perf_counter() - started) * 1000)}ms "
          f"usage={body.get('usage')} text={text[:60]!r}")

    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    started = time.perf_counter()
    ttft = None
    pieces = []
    usage = {}
    with session.post(f"{base}/chat/completions", json=payload, stream=True, timeout=180) as r:
        if r.status_code != 200:
            print(f"FAIL stream: HTTP {r.status_code}")
            return 4
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = (time.perf_counter() - started) * 1000
                    pieces.append(piece)
    total_ms = (time.perf_counter() - started) * 1000
    print(f"OK   stream ttft={round(ttft or 0)}ms total={round(total_ms)}ms "
          f"usage={usage} text={''.join(pieces)[:60]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())