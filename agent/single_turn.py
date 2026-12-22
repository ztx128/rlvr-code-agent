"""Single-turn inference path for the student model (P6 onwards).

Why: the SFT data is one shot — `statement + samples -> 思路 + code` — while the
original graph calls the model separately for analyze/plan/code. Training and
inference would then disagree about what the model is asked to do.

This module asks the model exactly what it was trained on, and on failure
appends the judge feedback to the same prompt (never rewrites the prefix, so the
first attempt is byte-identical to the training prompt).

    final = run_single_turn(client, cfg, statement, samples)
    final["code"], final["trace"], final["stop_reason"]  # same shape as run_agent

The graph (`agent/graph.py`) is untouched: `--pipeline multi_turn` still uses it.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from . import tools
from .extract import extract_code
from .graph import AgentConfig
from .prompting import single_turn_prompt


def run_single_turn(client: Any, cfg: AgentConfig, statement: str,
                    samples: List[Dict[str, str]],
                    judge: Optional[Any] = None,
                    on_event: Optional[Any] = None) -> Dict[str, Any]:
    """One model call per attempt; retry with judge feedback up to cfg.max_iter.

    `on_event`, when given, receives dicts describing progress so an HTTP layer
    can stream them: {"type": "round_start"|"token"|"code"|"judge", ...}.
    """
    samples = list(samples or [])
    judge_fn = judge or tools.judge

    def emit(event: Dict[str, Any]) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:  # noqa: BLE001 - a broken consumer must not kill inference
                pass

    trace: List[Dict[str, Any]] = []
    code = ""
    verdict = ""
    feedback: Optional[str] = None
    iteration = 0

    while iteration < max(1, int(cfg.max_iter)):
        iteration += 1
        emit({"type": "round_start", "round": iteration,
              "max_iter": int(cfg.max_iter)})
        prompt = single_turn_prompt(statement, samples, feedback, lang=cfg.lang)
        started = time.perf_counter()
        chat_kwargs: Dict[str, Any] = {}
        if on_event is not None:
            chat_kwargs["on_token"] = (
                lambda delta, r=iteration: emit({"type": "token", "round": r, "text": delta}))
        try:
            resp = client.chat([{"role": "user", "content": prompt}], **chat_kwargs)
        except TypeError:            # client without streaming support
            resp = client.chat([{"role": "user", "content": prompt}])
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        code = extract_code(resp.text, cfg.lang)
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "reasoning_tokens": resp.usage.reasoning_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
        emit({"type": "code", "round": iteration, "code": code,
              "finish_reason": resp.finish_reason, "truncated": resp.truncated,
              "latency_ms": latency_ms,
              "completion_tokens": resp.usage.completion_tokens})
        trace.append({
            "node": "code", "iteration": iteration, "prompt": prompt,
            "response": resp.text, "code": code, "usage": usage,
            "finish_reason": resp.finish_reason, "truncated": resp.truncated,
            "latency_ms": latency_ms,
        })

        if not code.strip():
            verdict = "CE"
            emit({"type": "judge", "round": iteration, "verdict": "CE",
                  "passed": 0, "total": len(samples)})
            feedback = "模型没有给出可提取的代码块"
            trace.append({"node": "run_samples", "verdict": "CE", "note": "no code extracted",
                          "passed": 0, "total": len(samples)})
        else:
            result = judge_fn(code, samples, cfg.lang, cfg.time_limit_s, cfg.mem_limit_mb)
            verdict = result["verdict"]
            emit({"type": "judge", "round": iteration, "verdict": verdict,
                  "passed": result["passed"], "total": result["total"]})
            trace.append({
                "node": "run_samples", "verdict": verdict,
                "passed": result["passed"], "total": result["total"],
                "time_ms": result.get("time_ms"), "mem_mb": result.get("mem_mb"),
                "first_fail": result.get("first_fail"),
            })
            feedback = None if verdict == "AC" else tools.format_feedback(
                verdict, result.get("first_fail"))

        if verdict == "AC":
            break

    solved = verdict == "AC"
    if solved:
        stop_reason = "passed"
    elif iteration >= int(cfg.max_iter):
        stop_reason = "max_iter"
    else:
        stop_reason = "ended"

    return {
        "statement": statement,
        "code": code,
        "verdict": verdict,
        "iteration": iteration,
        "solved": solved,
        "stop_reason": stop_reason,
        "analysis": None,
        "plan": None,
        "trace": trace,
        "pipeline": "single_turn",
    }