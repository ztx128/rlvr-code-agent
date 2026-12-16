"""Batched judging: one sandbox invocation per submission.

    judge(code, lang, tests, ...)        -> one sandbox per test
    judge_many(code, lang, tests, ...)   -> one sandbox for ALL tests

Both return the same dict shape. Use judge_many whenever a submission has more
than a couple of tests: WSL2 caps the total number of user namespaces a session
may create (see sandbox/ns_guard.py), so one namespace per test does not scale.

Trade-off: the batched path starts the interpreter once and then forks per test,
so per-test startup is cheaper, but a crash of the harness itself invalidates
the whole submission (reported as a runtime error, not as WA).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import Any, Dict, Iterable, List, Optional

from . import compiler, config, ns_guard, runner
from .compare import compare_output, first_diff
from .judge import _norm_lang, effective_time_limit
from .types import TestCase, normalize_tests

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py")
MAX_SNIPPET = 2000


def _snip(value: str, limit: int = MAX_SNIPPET) -> str:
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _classify(entry: Dict[str, Any], expected: str, mem_limit_mb: float, float_tol: float):
    if entry.get("timed_out"):
        return "TLE", "wall_clock_timeout"
    if (entry.get("peak_mb") or 0.0) > mem_limit_mb:
        return "MLE", f"peak_rss {entry['peak_mb']:.1f}MB > {mem_limit_mb:.0f}MB"
    if entry.get("exit_code", 0) != 0 or entry.get("signal"):
        if entry.get("signal") == 9:
            return "TLE", "killed"
        return "RE", f"exit_code={entry.get('exit_code')}"
    if not compare_output(entry.get("stdout") or "", expected, float_tol):
        return "WA", first_diff(entry.get("stdout") or "", expected)
    return "AC", ""


def judge_many(
    code: str,
    lang: str,
    tests: Iterable[Any],
    time_limit_s: Optional[float] = None,
    mem_limit_mb: Optional[float] = None,
    *,
    py_time_mult: Optional[float] = None,
    float_tol: float = 0.0,
    stop_on_first_fail: bool = True,
    isolate: Optional[bool] = None,
) -> Dict[str, Any]:
    """Judge *code* against all *tests* inside a single sandbox.

    Same return contract as sandbox.judge.
    """
    lang_key = _norm_lang(lang)
    test_list: List[TestCase] = normalize_tests(tests)
    if not test_list:
        raise ValueError("tests must contain at least one case")

    time_limit_s = config.DEFAULT_TIME_LIMIT_S if time_limit_s is None else float(time_limit_s)
    mem_limit_mb = config.DEFAULT_MEM_LIMIT_MB if mem_limit_mb is None else float(mem_limit_mb)
    isolate = config.ISOLATE if isolate is None else bool(isolate)
    eff_limit = effective_time_limit(lang_key, time_limit_s, py_time_mult)

    result: Dict[str, Any] = {
        "verdict": "AC", "passed": 0, "total": len(test_list), "time_ms": 0.0,
        "mem_mb": 0.0, "first_fail": None, "lang": lang_key, "isolated": None,
        "compile_ms": 0.0, "compile_error": None, "per_test": [], "tests_run": 0,
        "batched": True,
    }

    if not code or not code.strip():
        result.update(verdict="CE", compile_error="empty source")
        return result

    workdir = tempfile.mkdtemp(prefix="cpagent-many-")
    try:
        shutil.copyfile(HARNESS, os.path.join(workdir, "harness.py"))
        if lang_key == "python":
            try:
                compile(code, "<solution>", "exec")
            except SyntaxError as exc:
                result.update(verdict="CE",
                              compile_error=f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})")
                return result
            name = "solution.py"
            with open(os.path.join(workdir, name), "w", encoding="utf-8") as fh:
                fh.write(code)
            argv = [config.PYTHON_BIN, "-I", "-B", name]
        else:
            import time as _time

            t0 = _time.perf_counter()
            binary, log_text, _cached = compiler.compile_cpp(code, isolate=isolate)
            result["compile_ms"] = round((_time.perf_counter() - t0) * 1000.0, 3)
            if binary is None:
                result.update(verdict="CE", compile_error=_snip(log_text))
                return result
            name = "solution.bin"
            shutil.copyfile(binary, os.path.join(workdir, name))
            os.chmod(os.path.join(workdir, name), 0o755)
            argv = ["./" + name]

        test_entries = []
        for idx, test in enumerate(test_list):
            fname = f"t{idx}.in"
            with open(os.path.join(workdir, fname), "w", encoding="utf-8") as fh:
                fh.write(test.input)
            test_entries.append({"id": f"t{idx}", "input": fname})

        manifest = {
            "time_limit_s": eff_limit,
            "mem_limit_mb": float(mem_limit_mb),
            "poll_s": 0.003,
            "solutions": [{"id": "s0", "argv": argv}],
            "tests": test_entries,
        }
        with open(os.path.join(workdir, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)

        budget = max(5.0, eff_limit * len(test_list) * 1.2 + 10.0)
        run = runner.run_program(
            [config.PYTHON_BIN, "-I", "-B", "harness.py", "manifest.json", "result.json"],
            workdir,
            b"",
            time_limit_s=budget,
            mem_limit_mb=max(512.0, mem_limit_mb * 2.0),
            isolate=isolate,
            wall_grace_s=5.0,
        )
        result["isolated"] = run.isolated

        payload_path = os.path.join(workdir, "result.json")
        if not os.path.exists(payload_path):
            raise RuntimeError(
                f"batched judge failed to produce results: "
                f"{(run.stderr or run.infra_error or '')[:300]}"
            )
        with open(payload_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        entries = {e["id"]: e for e in payload["solutions"][0]["tests"]}
        max_time = 0.0
        max_mem = 0.0
        first_fail = None

        for idx, test in enumerate(test_list):
            entry = entries.get(f"t{idx}")
            if entry is None:
                verdict, note = "TLE", "not reached (earlier failure)"
                result["per_test"].append({
                    "name": test.name, "source": test.source, "verdict": verdict,
                    "time_ms": 0.0, "mem_mb": 0.0, "note": note,
                })
                if first_fail is None:
                    first_fail = {"name": test.name, "source": test.source, "verdict": verdict,
                                  "reason": note, "input": _snip(test.input),
                                  "expected": _snip(test.expected), "actual": "", "stderr": ""}
                    result["verdict"] = verdict
                break

            verdict, note = _classify(entry, test.expected, mem_limit_mb, float_tol)
            max_time = max(max_time, entry.get("wall_ms") or 0.0)
            max_mem = max(max_mem, entry.get("peak_mb") or 0.0)
            result["tests_run"] += 1
            result["per_test"].append({
                "name": test.name, "source": test.source, "verdict": verdict,
                "time_ms": round(entry.get("wall_ms") or 0.0, 3),
                "mem_mb": round(entry.get("peak_mb") or 0.0, 3), "note": note,
            })
            if verdict == "AC":
                result["passed"] += 1
                continue
            first_fail = {
                "name": test.name, "source": test.source, "verdict": verdict, "reason": note,
                "input": _snip(test.input), "expected": _snip(test.expected),
                "actual": _snip(entry.get("stdout") or ""), "stderr": _snip(entry.get("stderr") or ""),
            }
            result["verdict"] = verdict
            if stop_on_first_fail:
                for skipped in test_list[idx + 1:]:
                    result["per_test"].append({
                        "name": skipped.name, "source": skipped.source, "verdict": "SKIP",
                        "time_ms": 0.0, "mem_mb": 0.0,
                        "note": "not run (stopped at first failure)",
                    })
                break

        result["time_ms"] = round(max_time, 3)
        result["mem_mb"] = round(max_mem, 3)
        result["first_fail"] = first_fail
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

def run_many(
    code: str,
    lang: str,
    inputs,
    time_limit_s: Optional[float] = None,
    mem_limit_mb: Optional[float] = None,
    *,
    py_time_mult: Optional[float] = None,
    isolate: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Run *code* on each input in ONE sandbox and return the raw runs.

    Used by the stress-tester, where the expected output is produced by a brute
    force solution rather than stored with the problem.
    """
    lang_key = _norm_lang(lang)
    inputs = list(inputs)
    if not inputs:
        return []
    time_limit_s = config.DEFAULT_TIME_LIMIT_S if time_limit_s is None else float(time_limit_s)
    mem_limit_mb = config.DEFAULT_MEM_LIMIT_MB if mem_limit_mb is None else float(mem_limit_mb)
    isolate = config.ISOLATE if isolate is None else bool(isolate)
    eff_limit = effective_time_limit(lang_key, time_limit_s, py_time_mult)

    workdir = tempfile.mkdtemp(prefix="cpagent-run-many-")
    try:
        shutil.copyfile(HARNESS, os.path.join(workdir, "harness.py"))
        if lang_key == "python":
            name = "solution.py"
            with open(os.path.join(workdir, name), "w", encoding="utf-8") as fh:
                fh.write(code)
            argv = [config.PYTHON_BIN, "-I", "-B", name]
        else:
            binary, log_text, _ = compiler.compile_cpp(code, isolate=isolate)
            if binary is None:
                raise ValueError(f"compile failed: {log_text[:200]}")
            name = "solution.bin"
            shutil.copyfile(binary, os.path.join(workdir, name))
            os.chmod(os.path.join(workdir, name), 0o755)
            argv = ["./" + name]

        entries = []
        for idx, text in enumerate(inputs):
            fname = f"t{idx}.in"
            with open(os.path.join(workdir, fname), "w", encoding="utf-8") as fh:
                fh.write(text)
            entries.append({"id": f"t{idx}", "input": fname})

        manifest = {
            "time_limit_s": eff_limit,
            "mem_limit_mb": float(mem_limit_mb),
            "poll_s": 0.003,
            "solutions": [{"id": "s0", "argv": argv}],
            "tests": entries,
        }
        with open(os.path.join(workdir, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)

        budget = max(5.0, eff_limit * len(inputs) * 1.2 + 10.0)
        run = runner.run_program(
            [config.PYTHON_BIN, "-I", "-B", "harness.py", "manifest.json", "result.json"],
            workdir,
            b"",
            time_limit_s=budget,
            mem_limit_mb=max(512.0, mem_limit_mb * 2.0),
            isolate=isolate,
            wall_grace_s=5.0,
        )
        payload_path = os.path.join(workdir, "result.json")
        if not os.path.exists(payload_path):
            raise RuntimeError(f"run_many failed: {(run.stderr or run.infra_error or '')[:300]}")
        with open(payload_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        by_id = {e["id"]: e for e in payload["solutions"][0]["tests"]}
        return [by_id.get(f"t{i}", {}) for i in range(len(inputs))]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
