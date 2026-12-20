#!/usr/bin/env python3
"""End-to-end /solve check (P7 acceptance): stream events, print the round flow."""
from __future__ import annotations

import json
import sys
import time

import requests

APP = "http://127.0.0.1:8000"
s = requests.Session()
s.trust_env = False

body = {
    "statement": "输入两个整数 a 和 b（同一行或分行均可），输出它们的和。",
    "samples": [{"input": "1 2\n", "output": "3\n"},
                {"input": "10\n20\n", "output": "30\n"}],
    "max_iter": 3,
    "lang": "python",
}
t0 = time.perf_counter()
ttft = None
events = []
with s.post(f"{APP}/solve", json=body, stream=True, timeout=600) as resp:
    print("http", resp.status_code)
    for raw in resp.iter_lines():
        if not raw:
            continue
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue
        ev = json.loads(line[5:].strip())
        events.append(ev)
        if ev["type"] == "token" and ttft is None:
            ttft = (time.perf_counter() - t0) * 1000
        if ev["type"] in ("done", "error"):
            print("final:", json.dumps({k: ev.get(k) for k in
                                        ("type", "verdict", "passed", "total", "rounds", "wall_ms")},
                                       ensure_ascii=False))
            break

total_ms = (time.perf_counter() - t0) * 1000
kinds = {}
for ev in events:
    kinds[ev["type"]] = kinds.get(ev["type"], 0) + 1
print(f"events={kinds} ttft={round(ttft or 0)}ms total={round(total_ms)}ms")
rounds = {}
for ev in events:
    if ev["type"] == "judge":
        rounds[ev["round"]] = ev["verdict"]
print("per-round verdicts:", rounds)
sys.exit(0 if events and events[-1]["type"] == "done" else 1)