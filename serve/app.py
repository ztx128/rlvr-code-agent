"""FastAPI service for the P7 end-to-end demo.

Endpoints
    POST /solve   {statement, samples?, lang?, max_iter?} -> text/event-stream
                  events: round_start | token | code | judge | done | error
    POST /judge   {code, tests} -> sandbox verdict (standalone use)
    GET  /health  service + vLLM + sandbox status
    GET  /api/config
    GET  /        single-page UI

The inference logic is exactly `agent/single_turn.py` (same prompt, same retry
loop, same judge) — this layer only forwards progress events as SSE.

    uvicorn serve.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent.graph import AgentConfig  # noqa: E402
from agent.single_turn import run_single_turn  # noqa: E402
from agent.vllm_client import VLLMClient  # noqa: E402
from serve.sandbox_service import SandboxBusy, SandboxService  # noqa: E402

VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8001/v1")
MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
STATIC_DIR = os.path.join(HERE, "static")

app = FastAPI(title="cp-agent demo", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

sandbox = SandboxService(max_concurrency=int(os.environ.get("JUDGE_CONCURRENCY", "4")),
                         max_queue=int(os.environ.get("JUDGE_QUEUE", "16")))
_client: Optional[VLLMClient] = None
_started_at = time.time()


def get_client() -> VLLMClient:
    global _client
    if _client is None:
        _client = VLLMClient(VLLM_URL, MODEL, max_tokens=1024)
    return _client


class Sample(BaseModel):
    input: str = ""
    output: str = ""


class SolveRequest(BaseModel):
    statement: str = Field(..., min_length=1)
    samples: List[Sample] = Field(default_factory=list)
    lang: str = "python"
    max_iter: int = Field(3, ge=1, le=5)
    time_limit_s: float = 2.0
    mem_limit_mb: int = 256


class JudgeRequest(BaseModel):
    code: str
    tests: List[Sample]
    lang: str = "python"


@app.get("/health")
def health() -> Dict[str, Any]:
    import requests  # noqa: PLC0415

    vllm_ok = False
    vllm_detail: Any = None
    try:
        r = requests.get(f"{VLLM_URL}/models", timeout=3)
        vllm_ok = r.status_code == 200
        vllm_detail = [m.get("id") for m in r.json().get("data", [])]
    except Exception as exc:  # noqa: BLE001
        vllm_detail = str(exc)[:200]
    return {
        "status": "ok" if vllm_ok else "degraded",
        "uptime_s": round(time.time() - _started_at, 1),
        "vllm": {"url": VLLM_URL, "ok": vllm_ok, "models": vllm_detail},
        "sandbox": sandbox.stats(),
    }


@app.get("/api/config")
def config() -> Dict[str, Any]:
    return {"model": MODEL, "vllm_url": VLLM_URL, "pipeline": "single_turn",
            "max_iter_default": 3, "judge_concurrency": sandbox.max_concurrency}


@app.post("/judge")
def judge(req: JudgeRequest) -> Dict[str, Any]:
    tests = [t.model_dump() for t in req.tests]
    if not tests:
        raise HTTPException(400, "tests must not be empty")
    try:
        return sandbox.judge(req.code, tests, req.lang)
    except SandboxBusy as exc:
        raise HTTPException(429, str(exc)) from exc


@app.post("/solve")
async def solve(req: SolveRequest):
    statement = req.statement.strip()
    samples = [s.model_dump() for s in req.samples]
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def push(event: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        cfg = AgentConfig(max_iter=req.max_iter, enable_reflect=True, enable_stress=False,
                          lang=req.lang, time_limit_s=req.time_limit_s,
                          mem_limit_mb=req.mem_limit_mb)
        started = time.perf_counter()
        try:
            final = run_single_turn(get_client(), cfg, statement, samples,
                                    judge=sandbox.judge, on_event=push)
            push({"type": "done",
                  "verdict": final["verdict"],
                  "passed": next((t.get("passed") for t in reversed(final["trace"])
                                  if t.get("node") == "run_samples"), 0),
                  "total": len(samples),
                  "rounds": final["iteration"],
                  "solved": final["solved"],
                  "stop_reason": final["stop_reason"],
                  "code": final["code"],
                  "wall_ms": round((time.perf_counter() - started) * 1000, 1)})
        except Exception as exc:  # noqa: BLE001
            push({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    threading.Thread(target=worker, daemon=True).start()

    async def event_stream():
        yield "retry: 1000\n\n"
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event["type"] in ("done", "error"):
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/")
def index():
    path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(path):
        raise HTTPException(404, "index.html missing")
    return FileResponse(path)


@app.on_event("shutdown")
def _shutdown() -> None:
    sandbox.close()


if __name__ == "__main__":
    import uvicorn  # noqa: PLC0415

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")))