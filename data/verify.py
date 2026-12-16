"""Run reference solutions against test cases through the P1 sandbox.

Every reference solution used to validate a problem must be AC on every test the
problem ships with; anything else means the test data or the reference is wrong.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sandbox import judge  # noqa: E402

LANG_MAP = {"PYTHON3": "python", "CPP": "cpp"}

INFRA_MARKERS = ("bwrap:", "Creating new namespace failed", "unshare user ns")


class SandboxUnavailable(RuntimeError):
    """The host cannot create sandboxes right now; this is not a data problem."""


def runnable(ref: Dict[str, str]) -> bool:
    return ref.get("lang") in LANG_MAP and bool(ref.get("code", "").strip())


def _infra_failure(res: Dict) -> str:
    texts = [res.get("compile_error") or "", (res.get("first_fail") or {}).get("stderr") or ""]
    for text in texts:
        for marker in INFRA_MARKERS:
            if marker in text:
                return text.strip().splitlines()[0][:160]
    return ""


def verify_reference(
    ref: Dict[str, str],
    tests: Sequence[Dict[str, str]],
    time_limit_s: float,
    mem_limit_mb: int,
    isolate: bool = True,
    float_tol: float = 0.0,
    retries: int = 6,
) -> Dict:
    """Judge one reference solution, retrying host-level sandbox failures."""
    items = [{"input": t["input"], "expected": t["output"]} for t in tests]
    last = ""
    for attempt in range(retries):
        res = _judge_once(ref, items, time_limit_s, mem_limit_mb, isolate, float_tol)
        last = _infra_failure(res)
        if not last:
            return res
        time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    raise SandboxUnavailable(f"sandbox unavailable after {retries} attempts: {last}")


def _judge_once(ref, items, time_limit_s, mem_limit_mb, isolate, float_tol) -> Dict:
    return judge(
        ref["code"],
        LANG_MAP[ref["lang"]],
        items,
        time_limit_s,
        mem_limit_mb,
        isolate=isolate,
        stop_on_first_fail=True,
        float_tol=float_tol,
    )


def verify_refs(
    refs: Sequence[Dict[str, str]],
    tests: Sequence[Dict[str, str]],
    time_limit_s: float,
    mem_limit_mb: int,
    isolate: bool = True,
    float_tol: float = 0.0,
    batched: bool = True,
) -> tuple:
    """Return (ok, details). ok only if every reference is AC on every test.

    batched=True runs all tests of this problem inside ONE sandbox invocation
    (see data/batch_verify.py): WSL2 caps the total number of user namespaces a
    session can create, so one namespace per test does not scale past ~1300
    problems. batched=False keeps the per-test path (exact P1 semantics).
    """
    if batched:
        from batch_verify import verify_refs_batched

        return verify_refs_batched(refs, tests, time_limit_s, mem_limit_mb, float_tol)

    details = []
    ok = True
    for i, ref in enumerate(refs):
        res = verify_reference(
            ref, tests, time_limit_s, mem_limit_mb, isolate=isolate, float_tol=float_tol
        )
        details.append(
            {
                "ref": i,
                "lang": ref["lang"],
                "verdict": res["verdict"],
                "passed": res["passed"],
                "total": res["total"],
                "time_ms": res["time_ms"],
                "mem_mb": res["mem_mb"],
                "reason": (res["first_fail"] or {}).get("reason", ""),
                "compile_error": (res.get("compile_error") or "")[:300],
            }
        )
        if res["verdict"] != "AC":
            ok = False
            break
    return ok, details