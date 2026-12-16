#!/usr/bin/env python3
"""Throughput benchmark for the sandbox judge.

Runs 100 judgments (50 C++ / 50 Python, 3 tests each) twice: serially and with a
thread pool, and prints a report. Every number in the report is measured at run
time; nothing is hard-coded.

    python3 scripts/sandbox_bench.py
    python3 scripts/sandbox_bench.py --n 200 --workers 8 --json docs/bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sandbox import judge, judge_batch  # noqa: E402

CPP_SOL = """#include <iostream>
int main() {
    long long a, b;
    std::cin >> a >> b;
    std::cout << a + b << "\\n";
    return 0;
}
"""

PY_SOL = """import sys
data = sys.stdin.read().split()
print(int(data[0]) + int(data[1]))
"""


def make_items(n: int) -> list:
    items = []
    for i in range(n):
        lang = "cpp" if i % 2 == 0 else "python"
        a, b = i, 2 * i + 1
        tests = [
            {"input": f"{a} {b}\n", "expected": f"{a + b}\n", "source": "official", "name": "t1"},
            {"input": f"{b} {a}\n", "expected": f"{a + b}\n", "source": "official", "name": "t2"},
            {"input": "0 0\n", "expected": "0\n", "source": "synthetic", "name": "t3"},
        ]
        items.append(
            {
                "code": CPP_SOL if lang == "cpp" else PY_SOL,
                "lang": lang,
                "tests": tests,
                "time_limit_s": 2.0,
                "mem_limit_mb": 256,
            }
        )
    return items


def summarize(results: list, wall_s: float, label: str, workers: int) -> dict:
    latencies = sorted(r.get("latency_ms", 0.0) for r in results)
    n = len(results)
    total_tests = sum(r.get("total", 0) for r in results)
    verdicts = {}
    for r in results:
        verdicts[r.get("verdict", "?")] = verdicts.get(r.get("verdict", "?"), 0) + 1
    compile_ms = [r.get("compile_ms", 0.0) for r in results]
    recompiled = [c for c in compile_ms if c > 1.0]
    exec_ms = [t["time_ms"] for r in results for t in r.get("per_test", [])]
    mems = [t["mem_mb"] for r in results for t in r.get("per_test", [])]

    def pct(values, p):
        if not values:
            return 0.0
        k = max(0, min(len(values) - 1, int(round((len(values) - 1) * p))))
        return values[k]

    return {
        "label": label,
        "workers": workers,
        "judgments": n,
        "testcases": total_tests,
        "wall_s": round(wall_s, 3),
        "judgments_per_s": round(n / wall_s, 2) if wall_s else 0.0,
        "testcases_per_s": round(total_tests / wall_s, 2) if wall_s else 0.0,
        "latency_ms_mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "latency_ms_p50": round(pct(latencies, 0.50), 2),
        "latency_ms_p95": round(pct(latencies, 0.95), 2),
        "latency_ms_max": round(latencies[-1], 2) if latencies else 0.0,
        "verdicts": verdicts,
        "cache_hits": n - len(recompiled),
        "compiles": len(recompiled),
        "compile_ms_mean_when_compiling": round(statistics.fmean(recompiled), 1) if recompiled else 0.0,
        "per_test_exec_ms_mean": round(statistics.fmean(exec_ms), 2) if exec_ms else 0.0,
        "per_test_mem_mb_mean": round(statistics.fmean(mems), 2) if mems else 0.0,
        "per_test_mem_mb_max": round(max(mems), 2) if mems else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json", default=os.path.join(PROJECT_ROOT, "docs", "sandbox_bench.json"))
    args = ap.parse_args()

    print("=" * 78)
    print("sandbox judge throughput benchmark")
    print("=" * 78)
    print(f"host: python {sys.version.split()[0]}, cpus={os.cpu_count()}, loadavg={os.getloadavg()}")
    print(f"n_judgments={args.n}, workers={args.workers}, 3 tests each")

    # cold start: one compile, measured separately
    cold = judge(CPP_SOL, "cpp", [{"input": "1 1\n", "expected": "2\n"}], 2.0, 256)
    print(f"cold cpp judgment (includes compile): {cold['compile_ms']:.1f} ms "
          f"(verdict={cold['verdict']})")

    items = make_items(args.n)

    t0 = time.perf_counter()
    serial = judge_batch(items, workers=1)
    serial_wall = time.perf_counter() - t0
    serial_summary = summarize(serial, serial_wall, "serial", 1)
    print(f"\n[serial]  {serial_summary['judgments']} judgments / "
          f"{serial_summary['testcases']} testcases in {serial_wall:.2f}s "
          f"-> {serial_summary['judgments_per_s']} judgments/s, "
          f"{serial_summary['testcases_per_s']} testcases/s")
    print(f"          latency mean={serial_summary['latency_ms_mean']}ms "
          f"p50={serial_summary['latency_ms_p50']}ms p95={serial_summary['latency_ms_p95']}ms")

    load_before = os.getloadavg()
    t0 = time.perf_counter()
    parallel = judge_batch(items, workers=args.workers)
    parallel_wall = time.perf_counter() - t0
    parallel_summary = summarize(parallel, parallel_wall, "parallel", args.workers)
    print(f"\n[parallel x{args.workers}] {parallel_summary['judgments']} judgments / "
          f"{parallel_summary['testcases']} testcases in {parallel_wall:.2f}s "
          f"-> {parallel_summary['judgments_per_s']} judgments/s, "
          f"{parallel_summary['testcases_per_s']} testcases/s")
    print(f"          latency mean={parallel_summary['latency_ms_mean']}ms "
          f"p50={parallel_summary['latency_ms_p50']}ms p95={parallel_summary['latency_ms_p95']}ms "
          f"max={parallel_summary['latency_ms_max']}ms")
    print(f"          speedup vs serial: {serial_wall / parallel_wall:.2f}x")
    print(f"          verdicts={parallel_summary['verdicts']}, "
          f"cache_hits={parallel_summary['cache_hits']}/{args.n}, "
          f"compiles={parallel_summary['compiles']} "
          f"(mean {parallel_summary['compile_ms_mean_when_compiling']}ms)")
    print(f"          per-test exec mean={parallel_summary['per_test_exec_ms_mean']}ms, "
          f"mem mean={parallel_summary['per_test_mem_mb_mean']}MB "
          f"max={parallel_summary['per_test_mem_mb_max']}MB")
    print(f"          loadavg {tuple(round(x, 2) for x in load_before)} "
          f"-> {tuple(round(x, 2) for x in os.getloadavg())}")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {
            "python": sys.version.split()[0],
            "cpus": os.cpu_count(),
            "loadavg_before_parallel": [round(x, 2) for x in load_before],
            "loadavg_after": [round(x, 2) for x in os.getloadavg()],
        },
        "cold_cpp_compile_ms": round(cold["compile_ms"], 1),
        "serial": serial_summary,
        "parallel": parallel_summary,
    }
    out = args.json
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nreport written to {out}")

    bad = [r for r in parallel if r.get("verdict") != "AC"]
    if bad:
        print(f"WARNING: {len(bad)} judgments did not return AC", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())