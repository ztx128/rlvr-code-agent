"""Batched reference verification.

All reference solutions of one problem are judged with `sandbox.judge_many`,
which runs every test inside a single sandbox invocation. One namespace per
reference instead of one per test: WSL2 caps the total number of user
namespaces a session can create (see sandbox/ns_guard.py).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _path in (HERE, PROJECT_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from sandbox import judge_many  # noqa: E402

LANG_MAP = {"PYTHON3": "python", "CPP": "cpp"}


def runnable(ref: Dict[str, str]) -> bool:
    return ref.get("lang") in LANG_MAP and bool(ref.get("code", "").strip())


def verify_refs_batched(
    refs: Sequence[Dict[str, str]],
    tests: Sequence[Dict[str, str]],
    time_limit_s: float,
    mem_limit_mb: int,
    float_tol: float = 0.0,
) -> tuple:
    """Return (ok, details). ok only if every reference is AC on every test."""
    items = [{"input": t["input"], "expected": t["output"]} for t in tests]
    details = []
    ok = True
    for i, ref in enumerate(refs):
        res = judge_many(
            ref["code"],
            LANG_MAP[ref["lang"]],
            items,
            time_limit_s,
            mem_limit_mb,
            float_tol=float_tol,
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