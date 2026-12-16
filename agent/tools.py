"""Sandbox-backed tools used by the agent: judge, capture, stress test.

Everything goes through sandbox.judge_many / sandbox.run_many, i.e. one sandbox
invocation per call. The agent never sees reward_tests/holdout_tests: it only
gets the statement and the public samples, which the caller passes in.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sandbox import judge_many, run_many  # noqa: E402

SNIPPET = 600
MAX_SHRINK_ROUNDS = 5
MAX_SHRINK_CANDIDATES = 12


def judge(code: str, tests: Sequence[Dict[str, str]], lang: str = "python",
          time_limit_s: float = 2.0, mem_limit_mb: int = 256, float_tol: float = 0.0) -> Dict:
    return judge_many(code, lang, list(tests), time_limit_s, mem_limit_mb, float_tol=float_tol)


def capture(code: str, inputs: Sequence[str], lang: str = "python",
            time_limit_s: float = 2.0, mem_limit_mb: int = 256) -> List[Dict]:
    return run_many(code, lang, list(inputs), time_limit_s, mem_limit_mb)


def _norm(text: str) -> str:
    text = (text or "").replace("\r\n", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _differs(fast: Dict, brute: Dict) -> Optional[str]:
    """Return a reason string when the two runs disagree, else None."""
    if brute.get("exit_code") != 0 or brute.get("timed_out"):
        return None  # brute force is not a valid oracle here
    if fast.get("timed_out"):
        return "candidate timed out"
    if fast.get("exit_code") != 0:
        return f"candidate exit_code={fast.get('exit_code')}"
    if _norm(fast.get("stdout", "")) != _norm(brute.get("stdout", "")):
        return "output mismatch"
    return None


def _minimise(input_text: str, fast_code: str, brute_code: str, lang: str,
              time_limit_s: float, mem_limit_mb: int) -> str:
    """Greedy line-removal shrinking; at most MAX_SHRINK_ROUNDS batched rounds."""
    best = input_text
    for _ in range(MAX_SHRINK_ROUNDS):
        lines = best.rstrip("\n").split("\n")
        if len(lines) <= 1:
            break
        candidates = []
        for i in range(min(len(lines), MAX_SHRINK_CANDIDATES)):
            trial = lines[:i] + lines[i + 1:]
            if "".join(trial).strip():
                candidates.append("\n".join(trial) + "\n")
        if not candidates:
            break
        try:
            brutes = capture(brute_code, candidates, lang, time_limit_s, mem_limit_mb)
            fasts = capture(fast_code, candidates, lang, time_limit_s, mem_limit_mb)
        except Exception:  # noqa: BLE001 - shrinking is best effort
            break
        improved = None
        for trial, b, f in zip(candidates, brutes, fasts):
            if _differs(f, b):
                improved = trial
                break
        if improved is None:
            break
        best = improved
    return best


def stress(fast_code: str, brute_code: str, gen_code: str, *, rounds: int = 8,
           lang: str = "python", time_limit_s: float = 2.0,
           mem_limit_mb: int = 256) -> Optional[Dict[str, str]]:
    """Randomised differential test; returns a (minimised) counterexample or None."""
    try:
        gen_runs = capture(gen_code, [""] * rounds, lang, time_limit_s, mem_limit_mb)
    except Exception:  # noqa: BLE001 - a broken generator is not a counterexample
        return None
    inputs = []
    for run in gen_runs:
        text = run.get("stdout") or ""
        if run.get("exit_code") == 0 and text.strip():
            inputs.append(text if text.endswith("\n") else text + "\n")
    if not inputs:
        return None

    brute = capture(brute_code, inputs, lang, time_limit_s, mem_limit_mb)
    fast = capture(fast_code, inputs, lang, time_limit_s, mem_limit_mb)

    hit = None
    for raw, b, f in zip(inputs, brute, fast):
        reason = _differs(f, b)
        if reason:
            hit = (raw, b, f, reason)
            break
    if hit is None:
        return None

    raw, b, f, reason = hit
    raw = _minimise(raw, fast_code, brute_code, lang, time_limit_s, mem_limit_mb)
    try:
        b2 = capture(brute_code, [raw], lang, time_limit_s, mem_limit_mb)[0]
        f2 = capture(fast_code, [raw], lang, time_limit_s, mem_limit_mb)[0]
        if _differs(f2, b2):
            b, f = b2, f2
    except Exception:  # noqa: BLE001
        pass

    return {
        "input": raw[:SNIPPET],
        "expected": _norm(b.get("stdout", ""))[:SNIPPET],
        "actual": _norm(f.get("stdout", ""))[:SNIPPET] or f"exit_code={f.get('exit_code')}",
        "reason": reason,
    }


def format_feedback(verdict: str, first_fail: Optional[Dict],
                    counterexample: Optional[Dict] = None) -> str:
    """Compact, truncated feedback for the reflect node."""
    parts = [f"verdict: {verdict}"]
    if counterexample:
        parts.append("对拍发现反例（已尝试最小化）：")
        parts.append(f"  输入: {counterexample['input'][:SNIPPET]}")
        parts.append(f"  期望: {counterexample['expected'][:SNIPPET]}")
        parts.append(f"  实际: {counterexample['actual'][:SNIPPET]}")
        parts.append(f"  类型: {counterexample.get('reason', '')}")
    elif first_fail:
        parts.append(f"失败测试: {first_fail.get('name', '?')} ({first_fail.get('verdict', '?')})")
        parts.append(f"  原因: {str(first_fail.get('reason', ''))[:200]}")
        parts.append(f"  输入: {str(first_fail.get('input', ''))[:200]}")
        parts.append(f"  期望: {str(first_fail.get('expected', ''))[:200]}")
        parts.append(f"  实际: {str(first_fail.get('actual', ''))[:200]}")
    return "\n".join(parts)[:1800]