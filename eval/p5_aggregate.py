"""Aggregate the P5 sampling results across resumed runs.

`eval/p5_sft.py` writes a summary.json per process, so after a resume the last
summary only covers the resumed chunk. This rebuilds docs/p5-sampling-stats.json
from runs/p5/results.jsonl (the full picture) and recomputes cost from tokens:

    python eval/p5_aggregate.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from eval.p4 import load_dotenv  # noqa: E402

RUNS = os.path.join(PROJECT_ROOT, "runs", "p5", "results.jsonl")
OUT = os.path.join(PROJECT_ROOT, "docs", "p5-sampling-stats.json")


def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            item = json.loads(line)
            rows.append({"row": item["row"], "usage": item["usage"],
                         "config": item.get("config"), "model": item.get("model"),
                         "thinking": item.get("thinking")})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    price_in = float(os.environ.get("LLM_PRICE_IN_PER_M", 0) or 0)
    price_out = float(os.environ.get("LLM_PRICE_OUT_PER_M", 0) or 0)

    items = load(args.runs)
    rows = [i["row"] for i in items]
    scored = [r for r in rows if not r.get("error")]
    kept = [r for r in rows if r.get("keep")]
    prompt = sum(r["usage"]["prompt_tokens"] for r in rows)
    completion = sum(r["usage"]["completion_tokens"] for r in rows)
    reasoning = sum(r["usage"]["reasoning_tokens"] for r in rows)
    cost = prompt / 1e6 * price_in + completion / 1e6 * price_out

    lat = sorted(r["elapsed_s"] for r in scored)
    reasons: Dict[str, int] = {}
    for r in rows:
        reasons[r.get("reason", "?")] = reasons.get(r.get("reason", "?"), 0) + 1

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for bucket in sorted({r.get("rating_bucket") or "-" for r in rows}):
        sub = [r for r in rows if (r.get("rating_bucket") or "-") == bucket]
        by_bucket[bucket] = {
            "n": len(sub),
            "kept": sum(1 for r in sub if r.get("keep")),
            "pass_rate": round(100.0 * sum(1 for r in sub if r["passed_eval"]) / len(sub), 1),
        }

    passed = sum(1 for r in scored if r["passed_eval"])
    summary = {
        "source": args.runs,
        "n_attempted": len(rows),
        "n_scored": len(scored),
        "n_kept": len(kept),
        "keep_rate": round(100.0 * len(kept) / len(rows), 1) if rows else 0.0,
        "passed": passed,
        "pass_rate": round(100.0 * passed / len(scored), 1) if scored else 0.0,
        "pass_rate_ci95": list(R.bootstrap_ci(passed, len(scored))),
        "verdicts": {v: sum(1 for r in scored if r["eval_verdict"] == v)
                     for v in sorted({r["eval_verdict"] for r in scored})},
        "drop_reasons": dict(sorted(reasons.items())),
        "errors": [{"id": r["id"], "error": (r.get("error") or "")[:160]}
                   for r in rows if r.get("error")],
        "by_bucket": by_bucket,
        "avg_iterations": round(statistics.fmean([r["iterations"] for r in scored]), 2) if scored else 0,
        "avg_prompt_tokens": round(prompt / len(rows), 1) if rows else 0,
        "avg_completion_tokens": round(completion / len(rows), 1) if rows else 0,
        "avg_reasoning_tokens": round(reasoning / len(rows), 1) if rows else 0,
        "total_prompt_tokens": prompt,
        "total_completion_tokens": completion,
        "total_reasoning_tokens": reasoning,
        "latency_median_s": round(statistics.median(lat), 1) if lat else 0.0,
        "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else 0.0,
        "latency_max_s": round(max(lat), 1) if lat else 0.0,
        "price_in_per_m": price_in,
        "price_out_per_m": price_out,
        "cost_estimate_cny": round(cost, 4),
        "avg_cost_per_problem_cny": round(cost / len(rows), 5) if rows else 0.0,
        "projected_cost_1917_cny": round(cost / len(rows) * 1917, 2) if rows else 0.0,
        "config": items[0]["config"] if items else {},
        "model": items[0]["model"] if items else "",
    }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"attempted={summary['n_attempted']} scored={summary['n_scored']} kept={summary['n_kept']} "
          f"({summary['keep_rate']}%)")
    print(f"pass@1={summary['passed']}/{summary['n_scored']} = {summary['pass_rate']}% "
          f"CI {summary['pass_rate_ci95']}")
    print(f"drop_reasons={summary['drop_reasons']}")
    print(f"tokens: prompt={prompt} completion={completion} (reasoning {reasoning})")
    print(f"cost @ {price_in}/{price_out} CNY per M = {summary['cost_estimate_cny']} CNY "
          f"({summary['avg_cost_per_problem_cny']} CNY/problem)")
    print(f"projection 1917 problems = {summary['projected_cost_1917_cny']} CNY")
    print(f"latency: median={summary['latency_median_s']}s p95={summary['latency_p95_s']}s "
          f"max={summary['latency_max_s']}s")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())