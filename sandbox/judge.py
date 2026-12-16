"""Judge entry points: run a solution against tests and classify the verdict.

    judge(code, lang, tests, time_limit_s, mem_limit_mb) -> dict
    judge_batch(items, workers) -> list[dict]

Verdict semantics (see sandbox/README.md for the exact rules):
    AC  all tests passed
    WA  program exited cleanly but printed the wrong answer
    TLE wall clock exceeded (time_limit_s * language multiplier + slack)
    RE  non-zero exit / fatal signal, excluding the cases above
    MLE peak RSS exceeded mem_limit_mb, or an allocation failure was observed
    CE  compile error (C++) / syntax error (Python)
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import compiler, config, runner
from .compare import compare_output, first_diff
from .types import TestCase, normalize_tests

log = logging.getLogger(__name__)

MAX_SNIPPET = 2000

_LANG_ALIASES = {
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "python": "python",
    "py": "python",
    "python3": "python",
}


def _norm_lang(lang: str) -> str:
    key = str(lang).strip().lower()
    if key not in _LANG_ALIASES:
        raise ValueError(f"unsupported lang {lang!r}; expected one of {sorted(_LANG_ALIASES)}")
    return _LANG_ALIASES[key]


def _snip(value: str, limit: int = MAX_SNIPPET) -> str:
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _base_result(lang: str, total: int) -> Dict[str, Any]:
    return {
        "verdict": "AC",
        "passed": 0,
        "total": total,
        "time_ms": 0.0,
        "mem_mb": 0.0,
        "first_fail": None,
        "lang": lang,
        "isolated": None,
        "compile_ms": 0.0,
        "compile_error": None,
        "per_test": [],
        "tests_run": 0,
    }


def effective_time_limit(
    lang: str, time_limit_s: float, py_time_mult: Optional[float] = None
) -> float:
    """Wall/CPU limit after the per-language multiplier."""
    if _norm_lang(lang) == "python":
        mult = config.PY_TIME_MULT if py_time_mult is None else float(py_time_mult)
    else:
        mult = config.CPP_TIME_MULT
    return float(time_limit_s) * mult


def _classify(
    res: runner.RunResult,
    mem_limit_mb: float,
    float_tol: float,
    expected: str,
    eff_limit_s: float = 0.0,
) -> tuple:
    if res.killed_reason == "output_limit":
        return "RE", "output_limit_exceeded"
    if res.timed_out or res.killed_reason == "wall_timeout":
        return "TLE", "wall_clock_timeout"
    if res.killed_reason == "rss_limit":
        return "MLE", f"peak_rss exceeded {mem_limit_mb:.0f}MB"
    if res.peak_rss_mb > mem_limit_mb:
        return "MLE", f"peak_rss {res.peak_rss_mb:.1f}MB > {mem_limit_mb:.0f}MB"
    if res.signal_num == signal.SIGXCPU:
        return "TLE", "cpu_limit_reached"
    if (
        res.signal_num == signal.SIGKILL
        and eff_limit_s > 0
        and res.wall_ms >= eff_limit_s * 1000.0 * 0.9
    ):
        return "TLE", "killed_at_time_limit"
    if res.exit_code != 0 or res.signal_num is not None:
        low = res.stderr.lower()
        if any(k in low for k in ("memoryerror", "bad_alloc", "cannot allocate memory", "out of memory")):
            return "MLE", "allocation_failed"
        if res.signal_num is not None:
            try:
                detail = f"signal={signal.Signals(res.signal_num).name}"
            except ValueError:
                detail = f"signal={res.signal_num}"
        else:
            detail = f"exit_code={res.exit_code}"
        return "RE", detail
    if not compare_output(res.stdout, expected, float_tol):
        return "WA", first_diff(res.stdout, expected)
    return "AC", ""


def judge(
    code: str,
    lang: str,
    tests: Iterable[Any],
    time_limit_s: Optional[float] = None,
    mem_limit_mb: Optional[float] = None,
    *,
    py_time_mult: Optional[float] = None,
    float_tol: Optional[float] = None,
    stop_on_first_fail: Optional[bool] = None,
    isolate: Optional[bool] = None,
    cpp_flags: Optional[Sequence[str]] = None,
    output_limit_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Judge *code* against *tests*.

    Returns a dict with keys: verdict, passed, total, time_ms, mem_mb, first_fail,
    plus diagnostics (lang, isolated, compile_ms, compile_error, per_test).
    """
    lang_key = _norm_lang(lang)
    test_list: List[TestCase] = normalize_tests(tests)
    if not test_list:
        raise ValueError("tests must contain at least one case")

    time_limit_s = config.DEFAULT_TIME_LIMIT_S if time_limit_s is None else float(time_limit_s)
    mem_limit_mb = config.DEFAULT_MEM_LIMIT_MB if mem_limit_mb is None else float(mem_limit_mb)
    py_time_mult = config.PY_TIME_MULT if py_time_mult is None else float(py_time_mult)
    float_tol = config.DEFAULTS["float_tol"] if float_tol is None else float(float_tol)
    stop_on_first_fail = (
        config.STOP_ON_FIRST_FAIL if stop_on_first_fail is None else bool(stop_on_first_fail)
    )
    isolate = config.ISOLATE if isolate is None else bool(isolate)
    output_limit_bytes = output_limit_bytes or config.OUTPUT_LIMIT_BYTES

    eff_limit = effective_time_limit(lang_key, time_limit_s, py_time_mult)

    result = _base_result(lang_key, len(test_list))

    if not code or not code.strip():
        result.update(verdict="CE", compile_error="empty source")
        return result

    binary_path: Optional[str] = None
    if lang_key == "cpp":
        t0 = time.perf_counter()
        binary_path, compile_log, _cached = compiler.compile_cpp(
            code, flags=cpp_flags, isolate=isolate
        )
        result["compile_ms"] = (time.perf_counter() - t0) * 1000.0
        if binary_path is None:
            result.update(verdict="CE", compile_error=_snip(compile_log))
            return result
    else:
        try:
            compile(code, "<solution>", "exec")
        except SyntaxError as exc:
            result.update(
                verdict="CE",
                compile_error=f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})",
            )
            return result

    max_time_ms = 0.0
    max_mem_mb = 0.0
    first_fail: Optional[Dict[str, Any]] = None

    for index, tc in enumerate(test_list):
        workdir = tempfile.mkdtemp(prefix="cpagent-test-")
        try:
            if lang_key == "python":
                rel = "solution.py"
                with open(os.path.join(workdir, rel), "w", encoding="utf-8") as fh:
                    fh.write(code)
                argv = [config.PYTHON_BIN, "-I", "-B", rel]
            else:
                rel = "solution.bin"
                target = os.path.join(workdir, rel)
                shutil.copyfile(binary_path, target)
                os.chmod(target, 0o755)
                argv = ["./" + rel]

            res = runner.run_program(
                argv,
                workdir,
                stdin_bytes=tc.input.encode("utf-8"),
                time_limit_s=eff_limit,
                mem_limit_mb=mem_limit_mb,
                isolate=isolate,
                output_limit_bytes=output_limit_bytes,
                nproc=config.NPROC if isolate else None,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        verdict, note = _classify(res, mem_limit_mb, float_tol, tc.expected, eff_limit)
        if result["isolated"] is None:
            result["isolated"] = res.isolated

        max_time_ms = max(max_time_ms, res.wall_ms)
        max_mem_mb = max(max_mem_mb, res.peak_rss_mb)
        result["tests_run"] += 1
        result["per_test"].append(
            {
                "name": tc.name,
                "source": tc.source,
                "verdict": verdict,
                "time_ms": round(res.wall_ms, 3),
                "mem_mb": round(res.peak_rss_mb, 3),
                "note": note,
            }
        )

        if verdict == "AC":
            result["passed"] += 1
            continue

        first_fail = {
            "name": tc.name,
            "source": tc.source,
            "verdict": verdict,
            "reason": note,
            "input": _snip(tc.input),
            "expected": _snip(tc.expected),
            "actual": _snip(res.stdout),
            "stderr": _snip(res.stderr),
        }
        result["verdict"] = verdict
        if stop_on_first_fail:
            for skipped in test_list[index + 1:]:
                result["per_test"].append(
                    {
                        "name": skipped.name,
                        "source": skipped.source,
                        "verdict": "SKIP",
                        "time_ms": 0.0,
                        "mem_mb": 0.0,
                        "note": "not run (stopped at first failure)",
                    }
                )
            break

    result["time_ms"] = round(max_time_ms, 3)
    result["mem_mb"] = round(max_mem_mb, 3)
    result["first_fail"] = first_fail
    return result


def judge_batch(
    items: Iterable[Dict[str, Any]],
    workers: int = 8,
    **common: Any,
) -> List[Dict[str, Any]]:
    """Judge many submissions concurrently.

    Each item is a kwargs dict for judge(); *common* provides defaults that the
    item may override. Exceptions are captured per item so one bad submission
    cannot abort a batch.
    """
    items = list(items)

    def _one(item: Dict[str, Any]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = dict(common)
        kwargs.update(item)
        started = time.perf_counter()
        try:
            res = judge(**kwargs)
        except Exception as exc:  # noqa: BLE001 - never abort the batch
            res = _base_result(str(kwargs.get("lang", "?")), 0)
            res.update(
                verdict="RE",
                compile_error=f"{type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
        res["latency_ms"] = (time.perf_counter() - started) * 1000.0
        return res

    if workers <= 1:
        return [_one(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, items))