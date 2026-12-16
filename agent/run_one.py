"""Run the agent on one or more problems and report measured metrics.

    # 5-problem smoke run on the valid split, strong model
    python agent/run_one.py --split valid --n 5 --seed 3 --backend strong

    # 20-problem run on dev, with stress + reflect enabled
    python agent/run_one.py --split dev --n 20 --seed 3 --backend strong --stress

    # offline check without any API key
    python agent/run_one.py --split valid --n 1 --backend mock

Scoring: the final code is judged against `holdout_tests` (evaluation) or
`reward_tests` (training reward) - chosen by --eval-tests. Those tests are read
here, after the graph returns; the agent itself only ever sees statement +
sample_tests.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import tools  # noqa: E402
from agent.graph import AgentConfig, run_agent  # noqa: E402
from agent.llm import MockClient, OpenAICompatClient, mask_key  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
BUCKET_DIR = os.path.join(DATA_DIR, "buckets")
DEFAULT_TRACE_DIR = os.path.join(PROJECT_ROOT, "runs", "agent_traces")


def load_records(split: str) -> List[Dict[str, Any]]:
    if split == "dev":
        path = os.path.join(BUCKET_DIR, "dev_heldout.jsonl")
    else:
        path = os.path.join(DATA_DIR, f"{split}.clean.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run data/select_bucket.py / data/validate.py first")
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def bootstrap_ci(successes: int, n: int, iters: int = 2000, seed: int = 0) -> tuple:
    """95% percentile bootstrap CI for a pass rate."""
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    flags = [1] * successes + [0] * (n - successes)
    means = []
    for _ in range(iters):
        sample = [flags[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[min(iters - 1, int(0.975 * iters))]
    return (round(lo * 100, 1), round(hi * 100, 1))


def make_client(args) -> Any:
    if args.backend == "mock":
        return MockClient(["这是一个 mock 分析。", "这是一个 mock 计划。",
                           "```python\nprint(0)\n```"], repeat_last=True)
    if args.backend == "strong":
        client = OpenAICompatClient.from_env("strong")
    else:
        client = OpenAICompatClient.from_env("student")
    if not getattr(client, "model", ""):
        raise SystemExit("model id is empty; set LLM_MODEL / VLLM_MODEL")
    print(f"backend={args.backend} model={client.model} "
          f"key={mask_key(getattr(client, 'api_key', ''))} base={client.base_url}")
    return client


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test", "dev"])
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--backend", default="strong", choices=["strong", "student", "mock"])
    ap.add_argument("--max-iter", type=int, default=3)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--no-reflect", action="store_true")
    ap.add_argument("--eval-tests", default="holdout", choices=["holdout", "reward"])
    ap.add_argument("--out-dir", default=DEFAULT_TRACE_DIR)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", default="", choices=["", "1", "0"])
    args = ap.parse_args()

    records = load_records(args.split)
    rng = random.Random(args.seed)
    picked = rng.sample(records, min(args.n, len(records)))
    print(f"split={args.split} pool={len(records)} picked={len(picked)} seed={args.seed}")

    client = make_client(args)
    if args.thinking != "" and hasattr(client, "enable_thinking"):
        client.enable_thinking = args.thinking == "1"
    if hasattr(client, "max_tokens"):
        client.max_tokens = args.max_tokens

    cfg = AgentConfig(max_iter=args.max_iter, enable_stress=args.stress,
                      enable_reflect=not args.no_reflect)
    os.makedirs(args.out_dir, exist_ok=True)

    os.makedirs(args.out_dir, exist_ok=True)
    started = time.perf_counter()
    rows = []
    for i, rec in enumerate(picked, 1):
        statement = rec["statement"]
        samples = rec.get("sample_tests") or []
        # leakage guard: the agent must never receive hidden tests
        assert "reward_tests" not in statement and "holdout_tests" not in statement

        t0 = time.perf_counter()
        final = run_agent(client, cfg, statement, samples)
        elapsed_s = time.perf_counter() - t0

        eval_tests = rec.get(f"{args.eval_tests}_tests") or []
        if not eval_tests:
            eval_tests = rec.get("holdout_tests") or []
        code = final.get("code") or ""
        if code.strip() and eval_tests:
            judge_res = tools.judge(code, eval_tests, cfg.lang, cfg.time_limit_s, cfg.mem_limit_mb)
        else:
            judge_res = {"verdict": "CE", "passed": 0, "total": len(eval_tests)}

        usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        for step in final["trace"]:
            u = step.get("usage") or {}
            usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            usage["completion_tokens"] += u.get("completion_tokens", 0)
            usage["reasoning_tokens"] += u.get("reasoning_tokens") or 0

        row = {
            "id": rec["id"],
            "rating": rec.get("rating"),
            "rating_bucket": rec.get("rating_bucket"),
            "iterations": int(final.get("iteration") or 0),
            "solved_in_graph": bool(final.get("solved")),
            "stop_reason": final.get("stop_reason"),
            "eval_verdict": judge_res["verdict"],
            "eval_passed": judge_res["passed"],
            "eval_total": judge_res["total"],
            "passed_eval": judge_res["verdict"] == "AC",
            "usage": usage,
            "elapsed_s": round(elapsed_s, 2),
        }
        rows.append(row)

        trace = {
            "id": rec["id"],
            "split": args.split,
            "rating": rec.get("rating"),
            "rating_bucket": rec.get("rating_bucket"),
            "config": vars(cfg),
            "eval_tests_used": args.eval_tests,
            "graph": final["trace"],
            "analysis": final.get("analysis"),
            "plan": final.get("plan"),
            "final_code": code,
            "final_verdict": final.get("verdict"),
            "stop_reason": final.get("stop_reason"),
            "eval": {"verdict": judge_res["verdict"], "passed": judge_res["passed"],
                     "total": judge_res["total"],
                     "first_fail": judge_res.get("first_fail")},
            "usage_total": usage,
        }
        path = os.path.join(args.out_dir, f"{rec['id']}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False, indent=2)
        print(f"[{i}/{len(picked)}] {rec['id']} eval={judge_res['verdict']} "
              f"({judge_res['passed']}/{judge_res['total']}) iters={row['iterations']} "
              f"tokens={usage['prompt_tokens']}+{usage['completion_tokens']} {elapsed_s:.1f}s")

    wall = time.perf_counter() - started
    solved = sum(1 for r in rows if r["passed_eval"])
    lo, hi = bootstrap_ci(solved, len(rows), seed=args.seed)
    total_prompt = sum(r["usage"]["prompt_tokens"] for r in rows)
    total_completion = sum(r["usage"]["completion_tokens"] for r in rows)
    total_reasoning = sum(r["usage"]["reasoning_tokens"] for r in rows)

    summary = {
        "backend": args.backend,
        "model": getattr(client, "model", ""),
        "split": args.split,
        "n": len(rows),
        "passed": solved,
        "pass_rate": round(100.0 * solved / len(rows), 1) if rows else 0.0,
        "pass_rate_ci95": [lo, hi],
        "avg_iterations": round(statistics.fmean([r["iterations"] for r in rows]), 2) if rows else 0,
        "avg_prompt_tokens": round(total_prompt / len(rows), 1) if rows else 0,
        "avg_completion_tokens": round(total_completion / len(rows), 1) if rows else 0,
        "avg_reasoning_tokens": round(total_reasoning / len(rows), 1) if rows else 0,
        "wall_seconds": round(wall, 1),
        "client_summary": client.summary() if hasattr(client, "summary") else {},
        "config": vars(cfg),
        "rows": rows,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"pass@1           : {summary['passed']}/{summary['n']} = {summary['pass_rate']}% "
          f"(95% CI {lo}-{hi}%)")
    print(f"avg iterations   : {summary['avg_iterations']}")
    print(f"avg tokens       : prompt {summary['avg_prompt_tokens']}, "
          f"completion {summary['avg_completion_tokens']}, "
          f"reasoning {summary['avg_reasoning_tokens']}")
    print(f"wall time        : {summary['wall_seconds']}s")
    print(f"client meter     : {json.dumps(summary['client_summary'], ensure_ascii=False)}")
    print(f"traces           : {args.out_dir}")
    return 0


if __name__ == "__main__":
    from agent.graph import AgentConfig  # noqa: F401  (re-export for callers)

    sys.exit(main())