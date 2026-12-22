"""LangGraph workflow for one competitive-programming problem.

    analyze -> plan -> code -> run_samples -> (stress) -> reflect -> plan|code
                                  |                        |
                                  +--- AC ---> END         +--- max_iter ---> END

Only the statement and the public sample tests ever enter this graph. The
caller decides what to score the final code against (holdout_tests for
evaluation, reward_tests for training reward) *after* the graph returns, so the
agent cannot see the hidden tests.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from string import Template
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from . import tools
from .extract import extract_code, extract_two

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
PROMPT_FILES = ("analyze", "plan", "code", "stress", "reflect")

MAX_SAMPLES_IN_PROMPT = 3
MAX_STATEMENT_CHARS = 8000


@dataclass
class AgentConfig:
    max_iter: int = 3
    enable_stress: bool = False
    enable_reflect: bool = True
    lang: str = "python"
    time_limit_s: float = 2.0
    mem_limit_mb: int = 256
    stress_rounds: int = 8


class AgentState(TypedDict, total=False):
    statement: str
    samples: List[Dict[str, str]]
    samples_text: str
    analysis: str
    plan: str
    code: str
    iteration: int
    verdict: str
    feedback: str
    counterexample: Optional[Dict[str, str]]
    next_action: str
    trace: List[Dict[str, Any]]
    solved: bool
    stop_reason: str


def load_prompts() -> Dict[str, Template]:
    out = {}
    for name in PROMPT_FILES:
        with open(os.path.join(PROMPT_DIR, f"{name}.md"), "r", encoding="utf-8") as fh:
            out[name] = Template(fh.read())
    return out


# Language-specific prompt pieces. The python values reproduce the original
# templates byte-for-byte (P4 prompts are unchanged); cpp switches instruction,
# code fence and I/O hints so the multi-turn graph actually asks for C++.
LANG_PROFILES: Dict[str, Dict[str, str]] = {
    "python": {
        "lang": "Python 3",
        "fence": "python",
        "io_hint": "从 sys.stdin 读取全部输入，向 sys.stdout 打印答案，不要用文件。",
        "io_hint_short": "从 sys.stdin 读输入，直接枚举出正确答案（复杂度差没关系，n 小时要正确）。",
        "lib_hint": "不要 import 第三方库。",
        "lang_note": "",
    },
    "cpp": {
        "lang": "C++17",
        "fence": "cpp",
        "io_hint": "从标准输入（std::cin）读取全部输入，向标准输出（std::cout）打印答案，不要用文件。",
        "io_hint_short": "从 std::cin 读输入，直接枚举出正确答案（复杂度差没关系，n 小时要正确）。",
        "lib_hint": "只使用标准库头文件（可以用 #include <bits/stdc++.h>），不要 include 第三方库。",
        "lang_note": "\n\n## 目标语言\n请用 C++17 实现（编译命令 g++ -std=c++17）。",
    },
}
LANG_PROFILES["c++"] = LANG_PROFILES["cpp"]


def lang_profile(lang: str) -> Dict[str, str]:
    return LANG_PROFILES.get((lang or "python").lower(), LANG_PROFILES["python"])


def format_samples(samples: List[Dict[str, str]], limit: int = MAX_SAMPLES_IN_PROMPT) -> str:
    chunks = []
    for i, test in enumerate(samples[:limit], 1):
        chunks.append(f"[样例 {i}]\n输入:\n{test.get('input', '').rstrip()}\n输出:\n{test.get('output', '').rstrip()}")
    return "\n\n".join(chunks) if chunks else "(无公开样例)"


def parse_kind(text: str) -> str:
    """Read the reflect decision; default to 'fix' (the safer, cheaper move)."""
    match = re.search(r'"kind"\s*:\s*"(\w+)"', text or "")
    if match:
        return match.group(1).lower()
    low = (text or "").lower()
    if "rethink" in low:
        return "rethink"
    if "fix" in low:
        return "fix"
    return "fix"


def build_agent(client: Any, cfg: AgentConfig, on_event: Optional[Any] = None):
    prompts = load_prompts()
    profile = lang_profile(cfg.lang)

    def _emit(event: Dict[str, Any]) -> None:
        """Forward progress to an HTTP layer; a broken consumer must not kill the run."""
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception:  # noqa: BLE001
            pass

    def _append(state: AgentState, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(state.get("trace") or []) + [entry]

    def _usage(resp) -> Dict[str, Any]:
        u = resp.usage
        return {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "reasoning_tokens": u.reasoning_tokens,
            "total_tokens": u.total_tokens,
        }

    def analyze(state: AgentState) -> Dict[str, Any]:
        prompt = prompts["analyze"].safe_substitute(
            statement=state["statement"][:MAX_STATEMENT_CHARS],
            samples=state.get("samples_text") or format_samples(state.get("samples") or []),
        )
        t0 = time.perf_counter()
        resp = client.chat([{"role": "user", "content": prompt}])
        _emit({"type": "analyze", "text": resp.text})
        return {
            "analysis": resp.text.strip(),
            "trace": _append(state, {
                "node": "analyze", "prompt": prompt, "response": resp.text,
                "reasoning": resp.reasoning, "usage": _usage(resp),
                "finish_reason": resp.finish_reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }),
        }

    def plan(state: AgentState) -> Dict[str, Any]:
        prompt = prompts["plan"].safe_substitute(
            statement=state["statement"][:MAX_STATEMENT_CHARS],
            analysis=state.get("analysis", "")[:3000],
            feedback=state.get("feedback", "") or "(无)",
            **profile,
        )
        t0 = time.perf_counter()
        resp = client.chat([{"role": "user", "content": prompt}])
        _emit({"type": "plan", "round": int(state.get("iteration") or 0) + 1,
               "text": resp.text})
        return {
            "plan": resp.text.strip(),
            "trace": _append(state, {
                "node": "plan", "prompt": prompt, "response": resp.text,
                "reasoning": resp.reasoning, "usage": _usage(resp),
                "finish_reason": resp.finish_reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }),
        }

    def code_node(state: AgentState) -> Dict[str, Any]:
        prompt = prompts["code"].safe_substitute(
            statement=state["statement"][:MAX_STATEMENT_CHARS],
            samples=state.get("samples_text") or format_samples(state.get("samples") or []),
            plan=state.get("plan", "")[:3000],
            feedback=state.get("feedback", "") or "(无)",
            **profile,
        )
        t0 = time.perf_counter()
        resp = client.chat([{"role": "user", "content": prompt}])
        code = extract_code(resp.text, cfg.lang)
        _emit({"type": "code", "round": int(state.get("iteration") or 0) + 1,
               "code": code, "finish_reason": resp.finish_reason,
               "truncated": resp.truncated,
               "completion_tokens": resp.usage.completion_tokens})
        return {
            "code": code,
            "iteration": int(state.get("iteration") or 0) + 1,
            "next_action": "",
            "trace": _append(state, {
                "node": "code", "prompt": prompt, "response": resp.text,
                "reasoning": resp.reasoning, "code": code, "usage": _usage(resp),
                "finish_reason": resp.finish_reason, "truncated": resp.truncated,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }),
        }

    def run_samples(state: AgentState) -> Dict[str, Any]:
        code = state.get("code") or ""
        if not code.strip():
            _emit({"type": "judge", "round": int(state.get("iteration") or 0),
                   "verdict": "CE", "passed": 0, "total": len(state.get("samples") or [])})
            return {
                "verdict": "CE",
                "feedback": "模型没有给出可提取的代码块",
                "trace": _append(state, {"node": "run_samples", "verdict": "CE",
                                         "note": "no code extracted"}),
            }
        res = tools.judge(code, state.get("samples") or [], cfg.lang,
                          cfg.time_limit_s, cfg.mem_limit_mb)
        verdict = res["verdict"]
        _emit({"type": "judge", "round": int(state.get("iteration") or 0),
               "verdict": verdict, "passed": res["passed"], "total": res["total"]})
        return {
            "verdict": verdict,
            "feedback": tools.format_feedback(verdict, res.get("first_fail")),
            "trace": _append(state, {
                "node": "run_samples", "verdict": verdict,
                "passed": res["passed"], "total": res["total"],
                "time_ms": res["time_ms"], "mem_mb": res["mem_mb"],
                "first_fail": res.get("first_fail"),
            }),
        }

    def stress_node(state: AgentState) -> Dict[str, Any]:
        prompt = prompts["stress"].safe_substitute(
            statement=state["statement"][:MAX_STATEMENT_CHARS],
            samples=state.get("samples_text") or format_samples(state.get("samples") or []),
            **profile,
        )
        t0 = time.perf_counter()
        resp = client.chat([{"role": "user", "content": prompt}])
        brute, gen = extract_two(resp.text)
        _emit({"type": "stress", "round": int(state.get("iteration") or 0),
               "brute_found": bool(brute), "gen_found": bool(gen)})
        entry = {
            "node": "stress", "prompt": prompt, "response": resp.text,
            "reasoning": resp.reasoning, "usage": _usage(resp),
            "finish_reason": resp.finish_reason,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "brute_found": bool(brute), "gen_found": bool(gen),
        }
        if not brute or not gen:
            entry["note"] = "模型没有给出两个代码块，跳过对拍"
            return {"counterexample": None, "trace": _append(state, entry)}

        ce = tools.stress(state.get("code") or "", brute, gen,
                          rounds=cfg.stress_rounds, lang=cfg.lang,
                          time_limit_s=cfg.time_limit_s, mem_limit_mb=cfg.mem_limit_mb)
        entry["counterexample"] = ce
        if ce is None:
            return {
                "counterexample": None,
                "verdict": "AC",
                "feedback": "对拍未发现差异",
                "trace": _append(state, entry),
            }
        return {
            "counterexample": ce,
            "verdict": "WA",
            "feedback": tools.format_feedback("WA", None, ce),
            "trace": _append(state, entry),
        }

    def reflect(state: AgentState) -> Dict[str, Any]:
        prompt = prompts["reflect"].safe_substitute(
            statement=state["statement"][:MAX_STATEMENT_CHARS],
            code=(state.get("code") or "")[:4000],
            feedback=state.get("feedback", "") or "(无反馈)",
            **profile,
        )
        t0 = time.perf_counter()
        resp = client.chat([{"role": "user", "content": prompt}])
        kind = parse_kind(resp.text)
        _emit({"type": "reflect", "round": int(state.get("iteration") or 0),
               "kind": kind, "text": resp.text})
        return {
            "next_action": kind,
            "trace": _append(state, {
                "node": "reflect", "prompt": prompt, "response": resp.text,
                "kind": kind, "usage": _usage(resp),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }),
        }

    # ---- routing ------------------------------------------------------
    def route_samples(state: AgentState) -> str:
        if state.get("verdict") == "AC":
            return "stress" if cfg.enable_stress else "solved"
        if int(state.get("iteration") or 0) >= cfg.max_iter:
            return "exhausted"
        if not cfg.enable_reflect:
            return "code"
        return "reflect"

    def route_stress(state: AgentState) -> str:
        if state.get("counterexample") is None:
            return "solved"
        if int(state.get("iteration") or 0) >= cfg.max_iter:
            return "exhausted"
        if not cfg.enable_reflect:
            return "code"
        return "reflect"

    def route_reflect(state: AgentState) -> str:
        if int(state.get("iteration") or 0) >= cfg.max_iter:
            return "exhausted"
        return "plan" if state.get("next_action") == "rethink" else "code"

    graph = StateGraph(AgentState)
    graph.add_node("analyze", analyze)
    graph.add_node("plan", plan)
    graph.add_node("code", code_node)
    graph.add_node("run_samples", run_samples)
    graph.add_node("stress", stress_node)
    graph.add_node("reflect", reflect)

    graph.set_entry_point("analyze")
    graph.add_edge("analyze", "plan")
    graph.add_edge("plan", "code")
    graph.add_edge("code", "run_samples")
    graph.add_conditional_edges("run_samples", route_samples, {
        "stress": "stress", "reflect": "reflect", "code": "code",
        "solved": END, "exhausted": END,
    })
    graph.add_conditional_edges("stress", route_stress, {
        "reflect": "reflect", "code": "code", "solved": END, "exhausted": END,
    })
    graph.add_conditional_edges("reflect", route_reflect, {
        "plan": "plan", "code": "code", "exhausted": END,
    })
    return graph.compile()


def run_agent(client: Any, cfg: AgentConfig, statement: str,
              samples: List[Dict[str, str]],
              on_event: Optional[Any] = None) -> Dict[str, Any]:
    """Execute the graph once and return the final state.

    `on_event`, when given, receives analyze/plan/code/judge/reflect/stress dicts
    so an HTTP layer can stream progress. Inference behaviour is unchanged.
    """
    app = build_agent(client, cfg, on_event=on_event)
    initial: AgentState = {
        "statement": statement,
        "samples": samples,
        "samples_text": format_samples(samples),
        "iteration": 0,
        "verdict": "",
        "feedback": "",
        "analysis": "",
        "plan": "",
        "code": "",
        "trace": [],
        "solved": False,
        "stop_reason": "",
    }
    final = app.invoke(initial, config={"recursion_limit": 4 * cfg.max_iter + 12})
    final["solved"] = final.get("verdict") == "AC"
    if final.get("solved"):
        final["stop_reason"] = "passed"
    elif int(final.get("iteration") or 0) >= cfg.max_iter:
        final["stop_reason"] = "max_iter"
    else:
        final["stop_reason"] = "ended"
    return final