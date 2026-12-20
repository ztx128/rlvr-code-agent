"""Sandbox judging as a bounded-concurrency service module (P7, no Docker).

The judge itself (sandbox/batched.py) spawns one short-lived CPython process per
test batch. Running many of them at once on a laptop is what makes an unguarded
demo fall over, so this module puts a hard cap on in-flight submissions and
rejects (rather than queues forever) when saturated.

Used in-process by serve/app.py; also usable standalone:

    from serve.sandbox_service import SandboxService
    svc = SandboxService(max_concurrency=4)
    svc.judge(code, tests)          # blocking
    await svc.ajudge(code, tests)   # from async code
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from agent import tools


class SandboxBusy(RuntimeError):
    """Raised when the sandbox queue is full."""


class SandboxService:
    def __init__(self, max_concurrency: int = 4, max_queue: int = 16,
                 time_limit_s: float = 2.0, mem_limit_mb: int = 256) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(0, int(max_queue))
        self.time_limit_s = float(time_limit_s)
        self.mem_limit_mb = int(mem_limit_mb)
        self._pool = ThreadPoolExecutor(max_workers=self.max_concurrency,
                                        thread_name_prefix="judge")
        self._lock = threading.Lock()
        self._inflight = 0
        self._waiting = 0
        self._stats = {"judged": 0, "ac": 0, "rejected": 0, "timeouts": 0,
                       "total_ms": 0.0, "max_inflight": 0}

    # ------------------------------------------------------------------
    def _admit(self) -> None:
        with self._lock:
            if self._inflight >= self.max_concurrency and self._waiting >= self.max_queue:
                self._stats["rejected"] += 1
                raise SandboxBusy("sandbox saturated; retry later")
            self._waiting += 1
        while True:
            with self._lock:
                if self._inflight < self.max_concurrency:
                    self._inflight += 1
                    self._waiting -= 1
                    self._stats["max_inflight"] = max(self._stats["max_inflight"], self._inflight)
                    return
            time.sleep(0.01)

    def _release(self) -> None:
        with self._lock:
            self._inflight -= 1

    def _judge_sync(self, code: str, tests: List[Dict[str, str]], lang: str,
                    time_limit_s: Optional[float] = None,
                    mem_limit_mb: Optional[int] = None) -> Dict[str, Any]:
        self._admit()
        started = time.perf_counter()
        try:
            result = tools.judge(code, tests, lang,
                                 float(time_limit_s or self.time_limit_s),
                                 int(mem_limit_mb or self.mem_limit_mb))
            return result
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self._stats["judged"] += 1
                self._stats["total_ms"] += elapsed
            self._release()

    # ------------------------------------------------------------------
    def judge(self, code: str, tests: List[Dict[str, str]], lang: str = "python",
              time_limit_s: Optional[float] = None,
              mem_limit_mb: Optional[int] = None) -> Dict[str, Any]:
        future = self._pool.submit(self._judge_sync, code, tests, lang,
                                   time_limit_s, mem_limit_mb)
        result = future.result()
        if result.get("verdict") == "AC":
            with self._lock:
                self._stats["ac"] += 1
        return result

    async def ajudge(self, code: str, tests: List[Dict[str, str]],
                     lang: str = "python") -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.judge, code, tests, lang)

    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            s = dict(self._stats)
            s["inflight"] = self._inflight
            s["waiting"] = self._waiting
        s["avg_ms"] = round(s["total_ms"] / s["judged"], 1) if s["judged"] else 0.0
        s.pop("total_ms", None)
        return s

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)