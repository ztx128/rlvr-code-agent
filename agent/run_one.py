"""Run the agent on one or more problems and report measured metrics.

    # 5-problem smoke run on the valid split, strong model
    python agent/run_one.py --split valid --n 5 --seed 3 --backend strong

    # 20-problem run on dev, with stress + reflect enabled
    python agent/run_one.py --split dev --n 20 --seed 3 --backend strong --stress

    # offline check without any API key
    python agent/run_one.py --split valid --n 1 --backend mock

    # P4: same 20 problems, serial vs concurrent
    python agent/run_one.py --split valid --n 20 --concurrency 1
    python agent/run_one.py --split valid --n 20 --concurrency 4

Scheduling
----------
`--concurrency N` runs N *problems* at once; each problem still walks the
LangGraph state machine sequentially. The LLM backend has its own request
semaphore (`LLM_CONCURRENCY`), and the sandbox has its own process cap
(`CPAGENT_MAX_CONCURRENT_RUNS`, default 4, `sandbox/runner.py`). The three
limits compose instead of multiplying:

    problems in flight  <= --concurrency
    HTTP requests       <= LLM_CONCURRENCY
    bwrap sandboxes     <= CPAGENT_MAX_CONCURRENT_RUNS

Because judging (one `judge_many` per problem) takes ~0.05-2 s while a problem
takes ~5-300 s, the sandbox cap is never the bottleneck; it only bounds the
burst when several problems finish at the same instant.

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
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import tools  # noqa: E402
from agent.caching import CachingClient  # noqa: E402
from agent.graph import AgentConfig, run_agent  # noqa: E402
from agent.single_turn import run_single_turn  # noqa: E402
from agent.llm import MockClient, OpenAICompatClient, mask_key  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
BUCKET_DIR = os.path.join(DATA_DIR, "buckets")
DEFAULT_TRACE_DIR = os.path.join(PROJECT_ROOT, "runs", "agent_traces")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# client
# --------------------------------------------------------------------------
def make_client(args: Any) -> Any:
    if args.backend == "mock":
        client: Any = MockClient(["这是一个 mock 分析。", "这是一个 mock 计划。",
                                  "```python\nprint(0)\n```"], repeat_last=True)
    elif args.backend == "strong":
        client = OpenAICompatClient.from_env("strong")
    else:
        client = OpenAICompatClient.from_env("student")
    if not getattr(client, "model", ""):
        raise SystemExit("model id is empty; set LLM_MODEL / VLLM_MODEL")
    if args.thinking != "" and hasattr(client, "enable_thinking"):
        client.enable_thinking = args.thinking == "1"
    if hasattr(client, "max_tokens"):
        client.max_tokens = args.max_tokens

    print(f"backend={args.backend} model={client.model} "
          f"key={mask_key(getattr(client, 'api_key', ''))} base={myattr(client, 'base_url', '-')} "
          f"thinking={getattr(client, 'enable_thinking', '-')} max_tokens={args.max_tokens}")

    if getattr(args, "cache_record", ""):
        client = CachingClient(client, args.cache_record, mode="record")
        print(f"cache: recording -> {args.cache_record}")
    elif getattr(args, "cache_replay", ""):
        client = CachingClient(client, args.cache_replay, mode="replay")
        print(f"cache: replaying <- {args.cache_replay} ({len(client)} responses)")
    return client


def myattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:  # noqa: BLE001 - the wrapper may proxy lazily
        return default


# --------------------------------------------------------------------------
# one problem
# --------------------------------------------------------------------------
def evaluate_one(rec: Dict[str, Any], client: Any, cfg: AgentConfig,
                 eval_tests: str = "holdout", pipeline: str = "graph") -> Dict[str, Any]:
    """judge one problem; pipeline="graph" (multi-turn) or "single_turn"."""
    """Run the graph on one problem, judge the final code, return row + trace."""
    statement = rec["statement"]
    samples = rec.get("sample_tests") or []
    # leakage guard: the agent must never receive hidden tests
    assert "reward_tests" not in statement and "holdout_tests" not in statement

    runner = run_single_turn if pipeline == "single_turn" else run_agent
    t0 = time.perf_counter()
    final = runner(client, cfg, statement, samples)
    elapsed_s = time.perf_counter() - t0

    tests = rec.get(f"{eval_tests}_tests") or []
    if not tests:
        tests = rec.get("holdout_tests") or []
    code = final.get("code") or ""
    if code.strip() and tests:
        judge_res = tools.judge(code, tests, cfg.lang, cfg.time_limit_s, cfg.mem_limit_mb)
    else:
        judge_res = {"verdict": "CE", "passed": 0, "total": len(tests)}

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for step in final["trace"]:
        u = step.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        usage["completion_tokens"] += u.get("completion_tokens", 0)
        usage["reasoning_tokens"] += u.get("reasoning_tokens") or 0

    truncated_steps = sum(1 for s in final["trace"] if s.get("finish_reason") == "length")

    row = {
        "id": rec["id"],
        "split": rec.get("split"),
        "rating": rec.get("rating"),
        "rating_bucket": rec.get("rating_bucket"),
        "iterations": int(final.get("iteration") or 0),
        "solved_in_graph": bool(final.get("solved")),
        "stop_reason": final.get("stop_reason"),
        "eval_verdict": judge_res["verdict"],
        "eval_passed": judge_res["passed"],
        "eval_total": judge_res["total"],
        "passed_eval": judge_res["verdict"] == "AC",
        "truncated_steps": truncated_steps,
        "usage": usage,
        "elapsed_s": round(elapsed_s, 2),
        "error": None,
    }
    trace = {
        "id": rec["id"],
        "split": rec.get("split"),
        "rating": rec.get("rating"),
        "rating_bucket": rec.get("rating_bucket"),
        "config": vars(cfg),
        "pipeline": pipeline,
        "eval_tests_used": eval_tests,
        "graph": final["trace"],
        "analysis": final.get("analysis"),
        "plan": final.get("plan"),
        "final_code": code,
        "final_verdict": final.get("verdict"),
        "stop_reason": final.get("stop_reason"),
        "eval": {"verdict": judge_res["verdict"], "passed": judge_res["passed"],
                 "total": judge_res["total"], "first_fail": judge_res.get("first_fail")},
        "usage_total": usage,
        "truncated_steps": truncated_steps,
    }
    return {"row": row, "trace": trace}


def _error_row(rec: Dict[str, Any], exc: BaseException) -> Dict[str, Any]:
    return {
        "id": rec.get("id"),
        "split": rec.get("split"),
        "rating": rec.get("rating"),
        "rating_bucket": rec.get("rating_bucket"),
        "iterations": 0,
        "solved_in_graph": False,
        "stop_reason": "error",
        "eval_verdict": "ERROR",
        "eval_passed": 0,
        "eval_total": 0,
        "passed_eval": False,
        "truncated_steps": 0,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
        "elapsed_s": 0.0,
        "error": f"{type(exc).__name__}: {exc}"[:500],
    }


# --------------------------------------------------------------------------
# batch driver (shared by the CLI and eval/p4.py)
# --------------------------------------------------------------------------
def run_records(records: Sequence[Dict[str, Any]], client: Any, cfg: AgentConfig, *,
                out_dir: str, concurrency: int = 1, eval_tests: str = "holdout",
                pipeline: str = "graph",
                progress: bool = True, label: str = "",
                on_result: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Evaluate *records*, optionally N problems in flight, and summarise.

    Deterministic by construction: results are stored by input index, so the
    summary does not depend on completion order. Every problem writes its own
    trace file (unique id), so concurrent writers never touch the same path.
    """
    os.makedirs(out_dir, exist_ok=True)
    concurrency = max(1, int(concurrency))
    rows: List[Optional[Dict[str, Any]]] = [None] * len(records)
    lock = threading.Lock()
    started = time.perf_counter()
    done = {"n": 0}

    def work(index: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        try:
            out = evaluate_one(rec, client, cfg, eval_tests, pipeline)
        except Exception as exc:  # noqa: BLE001 - one bad problem must not kill a 200-problem run
            out = {"row": _error_row(rec, exc),
                   "trace": {"id": rec.get("id"), "error": str(exc)[:500], "graph": []}}
        trace = out["trace"]
        trace["job_index"] = index
        path = os.path.join(out_dir, f"{rec['id']}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False, indent=2)
        row = out["row"]
        with lock:
            rows[index] = row
            done["n"] += 1
            if on_result is not None:
                on_result(row)
            if progress:
                print(f"[{done['n']}/{len(records)}] {row['id']} "
                      f"eval={row['eval_verdict']} ({row['eval_passed']}/{row['eval_total']}) "
                      f"iters={row['iterations']} "
                      f"tokens={row['usage']['prompt_tokens']}+{row['usage']['completion_tokens']} "
                      f"{row['elapsed_s']:.1f}s", flush=True)
        return row

    if concurrency <= 1:
        for i, rec in enumerate(records):
            work(i, rec)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, i, rec) for i, rec in enumerate(records)]
            for fut in as_completed(futures):
                fut.result()  # surface unexpected scheduler failures

    wall = time.perf_counter() - started
    final_rows = [r for r in rows if r is not None]
    return summarize(final_rows, wall, cfg, client, concurrency=concurrency,
                     label=label, out_dir=out_dir)


def summarize(rows: List[Dict[str, Any]], wall: float, cfg: AgentConfig, client: Any, *,
              concurrency: int = 1, label: str = "", out_dir: str = "") -> Dict[str, Any]:
    scored = [r for r in rows if not r.get("error")]
    solved = sum(1 for r in scored if r["passed_eval"])
    n = len(scored)
    lo, hi = bootstrap_ci(solved, n)
    total_prompt = sum(r["usage"]["prompt_tokens"] for r in scored)
    total_completion = sum(r["usage"]["completion_tokens"] for r in scored)
    total_reasoning = sum(r["usage"]["reasoning_tokens"] for r in scored)
    latencies = sorted(r["elapsed_s"] for r in scored)

    summary = {
        "label": label,
        "backend": getattr(client, "model", ""),
        "model": getattr(client, "model", ""),
        "n": n,
        "n_errors": len(rows) - n,
        "passed": solved,
        "pass_rate": round(100.0 * solved / n, 1) if n else 0.0,
        "pass_rate_ci95": [lo, hi],
        "avg_iterations": round(statistics.fmean([r["iterations"] for r in scored]), 2) if scored else 0,
        "avg_prompt_tokens": round(total_prompt / n, 1) if n else 0,
        "avg_completion_tokens": round(total_completion / n, 1) if n else 0,
        "avg_reasoning_tokens": round(total_reasoning / n, 1) if n else 0,
        "wall_seconds": round(wall, 1),
        "concurrency": concurrency,
        "seconds_per_problem": round(wall / n, 1) if n else 0.0,
        "latency_median_s": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_p95_s": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1) if latencies else 0.0,
        "latency_max_s": round(latencies[-1], 1) if latencies else 0.0,
        "truncated_steps": sum(int(r.get("truncated_steps") or 0) for r in scored),
        "client_summary": client.summary() if hasattr(client, "summary") else {},
        "config": vars(cfg),
        "out_dir": out_dir,
        "rows": rows,
    }
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    lo, hi = summary["pass_rate_ci95"]
    print("\n" + "=" * 70)
    print(f"label            : {summary['label'] or '-'}")
    print(f"concurrency      : {summary['concurrency']}")
    print(f"pass@1           : {summary['passed']}/{summary['n']} = {summary['pass_rate']}% "
          f"(95% CI {lo}-{hi}%)")
    print(f"errors           : {summary['n_errors']}")
    print(f"avg iterations   : {summary['avg_iterations']}")
    print(f"avg tokens       : prompt {summary['avg_prompt_tokens']}, "
          f"completion {summary['avg_completion_tokens']}, "
          f"reasoning {summary['avg_reasoning_tokens']}")
    print(f"latency          : median {summary['latency_median_s']}s, "
          f"p95 {summary['latency_p95_s']}s, max {summary['latency_max_s']}s")
    print(f"truncated steps  : {summary['truncated_steps']}")
    print(f"wall time        : {summary['wall_seconds']}s "
          f"({summary['seconds_per_problem']}s/problem, concurrency={summary['concurrency']})")
    print(f"client meter     : {json.dumps(summary['client_summary'], ensure_ascii=False)}")
    print(f"traces           : {summary['out_dir']}")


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
    ap.add_argument("--pipeline", default="single_turn", choices=["single_turn", "multi_turn"],
                    help="single_turn = one call per attempt (matches the SFT data); "
                         "multi_turn = the analyze/plan/code graph used in P1-P4")
    ap.add_argument("--out-dir", default=DEFAULT_TRACE_DIR)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", default="", choices=["", "1", "0"])
    ap.add_argument("--concurrency", type=int,
                    default=int(os.environ.get("LLM_CONCURRENCY", "1")),
                    help="problems in flight (default: $LLM_CONCURRENCY or 1); "
                         "the LLM request semaphore and the sandbox process cap still apply")
    ap.add_argument("--ids-file", default="",
                    help="optional newline-separated problem ids; overrides --n/--seed")
    ap.add_argument("--limit", type=int, default=0, help="cap the number of problems")
    ap.add_argument("--cache-record", default="", help="record every LLM response to this JSONL")
    ap.add_argument("--cache-replay", default="", help="replay LLM responses from this JSONL (no network)")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    records = load_records(args.split)
    if args.ids_file:
        wanted = [ln.strip() for ln in open(args.ids_file, encoding="utf-8") if ln.strip()]
        by_id = {r["id"]: r for r in records}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} id(s) not in split {args.split}: {missing[:5]}")
        picked = [by_id[i] for i in wanted]
    else:
        rng = random.Random(args.seed)
        picked = rng.sample(records, min(args.n, len(records)))
    if args.limit and args.limit > 0:
        picked = picked[: args.limit]
    print(f"split={args.split} pool={len(records)} picked={len(picked)} seed={args.seed}")

    client = make_client(args)
    cfg = AgentConfig(max_iter=args.max_iter, enable_stress=args.stress,
                      enable_reflect=not args.no_reflect)

    summary = run_records(picked, client, cfg, out_dir=args.out_dir,
                          concurrency=args.concurrency, eval_tests=args.eval_tests,
                          pipeline="single_turn" if args.pipeline == "single_turn" else "graph",
                          progress=not args.no_progress, label=args.out_dir)
    if hasattr(client, "close"):
        client.close()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())