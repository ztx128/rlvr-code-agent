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

from agent.envloader import estimate_cost, load_dotenv, price_pair  # noqa: E402
from agent.graph import AgentConfig, run_agent  # noqa: E402
from agent.single_turn import run_single_turn  # noqa: E402
from agent.vllm_client import VLLMClient  # noqa: E402
from serve.sandbox_service import SandboxBusy, SandboxService  # noqa: E402

load_dotenv()                       # strong-model key/url/prices come from .env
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

# Session-wide spend for the paid backend (the UI also keeps its own tally).
_cost_lock = threading.Lock()
_cost_totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}


def _record_cost(prompt_tokens: int, completion_tokens: int) -> Optional[float]:
    cost = estimate_cost(prompt_tokens, completion_tokens)
    with _cost_lock:
        _cost_totals["requests"] += 1
        _cost_totals["prompt_tokens"] += prompt_tokens
        _cost_totals["completion_tokens"] += completion_tokens
        if cost is not None:
            _cost_totals["cost"] = round(_cost_totals["cost"] + cost, 6)
    return cost


def get_client() -> VLLMClient:
    global _client
    if _client is None:
        _client = VLLMClient(VLLM_URL, MODEL, max_tokens=1024)
    return _client


TRACE_DIR = os.path.join(PROJECT_ROOT, "runs", "new_problem")


def _slugify(text: str) -> str:
    import re  # noqa: PLC0415
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())[:6]
    return "-".join(words) or "problem"


def save_web_trace(model: str, statement: str, samples: list, lang: str,
                   final: dict, usage: dict, cost: float | None,
                   elapsed_s: float) -> str:
    """Keep the last web run on disk so it can be re-run / inspected (runs/ is gitignored)."""
    import re  # noqa: PLC0415
    os.makedirs(TRACE_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"web_{model}_{stamp}_{_slugify(statement)[:40]}.json"
    path = os.path.join(TRACE_DIR, name)
    payload = {
        "source": "web", "model": model, "lang": lang,
        "statement": statement, "samples": samples,
        "verdict": final.get("verdict"), "rounds": final.get("iteration"),
        "code": final.get("code"), "trace": final.get("trace"),
        "usage": usage, "cost": cost, "elapsed_s": round(elapsed_s, 1),
    }
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError:
        return ""
    return path


def build_strong_client():
    """Paid backend: deepseek-v4.1-flash from .env, thinking on, one client per request.

    A fresh client per request keeps the per-request token counters (and thus the
    cost estimate) exact; construction does no network I/O.
    """
    from agent.llm import OpenAICompatClient  # noqa: PLC0415

    if not (os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL")):
        raise RuntimeError("strong backend not configured: LLM_API_KEY / LLM_BASE_URL missing")
    client = OpenAICompatClient.from_env("strong")
    if hasattr(client, "enable_thinking"):
        client.enable_thinking = True
    if hasattr(client, "max_tokens"):
        client.max_tokens = int(os.environ.get("STRONG_MAX_TOKENS", "8192"))
    return client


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
    # "local" = Qwen2.5-Coder-1.5B via vLLM (free, single-turn pipeline)
    # "strong" = deepseek-v4.1-flash via API (paid, multi-turn agent graph)
    model: str = Field("local", pattern="^(local|strong)$")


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
        session = requests.Session()
        session.trust_env = False      # localhost must never go through an http_proxy
        r = session.get(f"{VLLM_URL}/models", timeout=3)
        vllm_ok = r.status_code == 200
        vllm_detail = [m.get("id") for m in r.json().get("data", [])]
    except Exception as exc:  # noqa: BLE001
        vllm_detail = str(exc)[:200]
    price_in, price_out = price_pair()
    with _cost_lock:
        totals = dict(_cost_totals)
    return {
        "status": "ok" if vllm_ok else "degraded",
        "uptime_s": round(time.time() - _started_at, 1),
        "vllm": {"url": VLLM_URL, "ok": vllm_ok, "models": vllm_detail},
        "sandbox": sandbox.stats(),
        "strong": {
            "configured": bool(os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL")),
            "model": os.environ.get("LLM_MODEL", ""),
            "price_in_per_m": price_in, "price_out_per_m": price_out,
        },
        "cost_totals": totals,
    }


@app.get("/api/config")
def config() -> Dict[str, Any]:
    price_in, price_out = price_pair()
    return {"model": MODEL, "vllm_url": VLLM_URL, "pipeline": "single_turn",
            "max_iter_default": 3, "judge_concurrency": sandbox.max_concurrency,
            "backends": {
                "local": {"model": MODEL, "pipeline": "single_turn", "free": True},
                "strong": {"model": os.environ.get("LLM_MODEL", "deepseek-v4.1-flash"),
                           "pipeline": "multi_turn", "free": False,
                           "price_in_per_m": price_in, "price_out_per_m": price_out},
            }}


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
        started = time.perf_counter()
        cfg = AgentConfig(max_iter=req.max_iter, enable_reflect=True, enable_stress=False,
                          lang=req.lang, time_limit_s=req.time_limit_s,
                          mem_limit_mb=req.mem_limit_mb)
        try:
            if req.model == "strong":
                strong = build_strong_client()
                # same multi-turn workflow P4 evaluated; on_event only mirrors nodes
                final = run_agent(strong, cfg, statement, samples, on_event=push)
                stats = strong.summary() if hasattr(strong, "summary") else {}
                prompt_tokens = int(stats.get("prompt_tokens") or 0)
                completion_tokens = int(stats.get("completion_tokens") or 0)
                cost = _record_cost(prompt_tokens, completion_tokens)
                elapsed = time.perf_counter() - started
                save_web_trace("strong", statement, samples, req.lang, final,
                               {"prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens},
                               cost, elapsed)
                push({"type": "done",
                      "model": "strong", "backend_model": strong.model,
                      "verdict": final.get("verdict"),
                      "passed": next((t.get("passed") for t in reversed(final.get("trace") or [])
                                      if t.get("node") == "run_samples"), 0),
                      "total": len(samples),
                      "rounds": final.get("iteration"),
                      "solved": final.get("solved"),
                      "stop_reason": final.get("stop_reason"),
                      "code": final.get("code"),
                      "cost": cost,
                      "usage": {"prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens},
                      "wall_ms": round(elapsed * 1000, 1)})
                return

            final = run_single_turn(get_client(), cfg, statement, samples,
                                    judge=sandbox.judge, on_event=push)
            elapsed = time.perf_counter() - started
            save_web_trace("local", statement, samples, req.lang, final, {}, None, elapsed)
            push({"type": "done",
                  "model": "local", "backend_model": MODEL,
                  "verdict": final["verdict"],
                  "passed": next((t.get("passed") for t in reversed(final["trace"])
                                  if t.get("node") == "run_samples"), 0),
                  "total": len(samples),
                  "rounds": final["iteration"],
                  "solved": final["solved"],
                  "stop_reason": final["stop_reason"],
                  "code": final["code"],
                  "cost": None,
                  "wall_ms": round(elapsed * 1000, 1)})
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