"""P5 rejection sampling: generate SFT data with the strong model (thinking ON).

One sample per problem (N=1), as agreed for the 50 CNY budget. Per problem:

    statement + sample tests -> graph (analyze/plan/code[/reflect]) -> final code
    -> judged on reward_tests (20 tests, never shown to the agent)
    -> kept only if AC and nothing was truncated

Outputs
-------
    runs/p5/results.jsonl                 one line per finished problem (resume key)
    runs/p5/traces/<id>.json              full trajectory (not committed)
    data/processed/sft/sft_*.jsonl        accepted samples (not committed)
    docs/p5-sampling-stats.json           committed statistics (counts, tokens, cost)

Cost guard
----------
`--max-cost-cny` aborts submission of new problems once the client's
cost_estimate (price from LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M) reaches the
budget. Problems already in flight (at most `--concurrency`) still finish, so
the overshoot is bounded by one batch.

    # calibration: 200 problems, abort at 5 CNY
    python eval/p5_sft.py --limit 200 --max-cost-cny 5

    # full run after the budget is confirmed: 1917 problems, abort at 30 CNY
    python eval/p5_sft.py --max-cost-cny 30
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent.graph import AgentConfig  # noqa: E402
from agent.llm import OpenAICompatClient, mask_key  # noqa: E402
from eval.p4 import load_dotenv  # noqa: E402

BUCKET = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
RUN_DIR = os.path.join(PROJECT_ROOT, "runs", "p5")
SFT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sft")
DOCS = os.path.join(PROJECT_ROOT, "docs")
SEED = 5


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_pool(path: str = BUCKET) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    rows.sort(key=lambda r: r["id"])
    random.Random(SEED).shuffle(rows)      # deterministic order, stable across runs
    return rows


def done_ids(path: str) -> set:
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    continue
    return out


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------
def select(row: Dict[str, Any]) -> tuple:
    """(keep, reason) for one finished problem."""
    if row.get("error"):
        return False, "error"
    if not row.get("passed_eval"):
        return False, f"not_ac_{row.get('eval_verdict', '?').lower()}"
    if int(row.get("truncated_steps") or 0) > 0:
        return False, "truncated"
    return True, "ac"


def code_step(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Last code node of the trajectory (the answer that was judged)."""
    steps = [s for s in trace.get("graph", []) if s.get("node") == "code"]
    return steps[-1] if steps else {}


# --------------------------------------------------------------------------
# one problem
# --------------------------------------------------------------------------
def evaluate(rec: Dict[str, Any], client: Any, cfg: AgentConfig) -> Dict[str, Any]:
    out = R.evaluate_one(rec, client, cfg, eval_tests="reward")
    row, trace = out["row"], out["trace"]
    keep, reason = select(row)
    row["keep"], row["reason"] = keep, reason
    step = code_step(trace)
    row["_prompt"] = step.get("prompt") or ""
    row["_completion"] = step.get("response") or ""
    row["_code"] = trace.get("final_code") or ""
    return {"row": row, "trace": trace}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def over_budget(cost: Optional[float], max_cost: Optional[float]) -> bool:
    """True when a known cost has reached the budget. Unknown cost never stops."""
    return bool(max_cost is not None and cost is not None and cost >= max_cost)


def cost_of(client: Any) -> Optional[float]:
    try:
        summary = client.summary()
    except Exception:  # noqa: BLE001
        return None
    return summary.get("cost_estimate")


def run(records: Sequence[Dict[str, Any]], client: Any, cfg: AgentConfig, *,
        out_dir: str, concurrency: int = 6, max_cost: Optional[float] = None,
        budget_total: Optional[float] = None, prior_cost: float = 0.0,
        progress: bool = True) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    trace_dir = os.path.join(out_dir, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    results_path = os.path.join(out_dir, "results.jsonl")

    rows: List[Dict[str, Any]] = []
    started = time.perf_counter()
    stopped = False
    lock_cost = 0

    def one(rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal lock_cost
        try:
            out = evaluate(rec, client, cfg)
        except Exception as exc:  # noqa: BLE001 - one bad problem must not kill the batch
            row = R._error_row(rec, exc)
            row["keep"], row["reason"] = False, "error"
            row["_prompt"] = row["_completion"] = row["_code"] = ""
            out = {"row": row,
                   "trace": {"id": rec.get("id"), "error": str(exc)[:500], "graph": []}}
        row, trace = out["row"], out["trace"]
        with open(os.path.join(trace_dir, f"{rec['id']}.json"), "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False, indent=2)
        payload = {
            "id": row["id"], "ts": time.time(),
            "row": {k: v for k, v in row.items() if not k.startswith("_")},
            "prompt": row["_prompt"],
            "completion": row["_completion"],
            "code": row["_code"],
            "usage": row["usage"],
            "config": vars(cfg),
            "model": getattr(client, "model", ""),
            "thinking": bool(getattr(client, "enable_thinking", False)),
            "max_tokens": getattr(client, "max_tokens", None),
        }
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        rows.append(row)
        lock_cost += 1
        if progress and (lock_cost % 25 == 0 or lock_cost == len(records)):
            cost = cost_of(client)
            print(f"[{lock_cost}/{len(records)}] kept={sum(1 for r in rows if r['keep'])} "
                  f"cost={('%.2f' % cost) if cost is not None else 'n/a'} CNY", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for start in range(0, len(records), max(1, concurrency)):
            if stopped:
                break
            chunk = records[start:start + concurrency]
            futures = [pool.submit(one, rec) for rec in chunk]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001 - keep the batch alive
                    print(f"!! worker failed: {type(exc).__name__}: {exc}", flush=True)
            cost = cost_of(client)
            total = prior_cost + (cost or 0.0)
            if over_budget(cost, max_cost) or over_budget(total, budget_total):
                stopped = True
                print(f"\n!! spend this process {cost or 0:.2f} CNY, with prior {prior_cost:.2f} "
                      f"CNY the total is {total:.2f} CNY; budget_total={budget_total}, "
                      f"max_cost={max_cost}. Stopping before the remaining "
                      f"{len(records) - start - len(chunk)} problems", flush=True)

    wall = time.perf_counter() - started
    return summarise(rows, wall, client, stopped=stopped, out_dir=out_dir,
                     prior_cost=prior_cost)


def summarise(rows: List[Dict[str, Any]], wall: float, client: Any, *,
              stopped: bool, out_dir: str, prior_cost: float = 0.0) -> Dict[str, Any]:
    kept = [r for r in rows if r["keep"]]
    scored = [r for r in rows if not r.get("error")]
    n = len(scored)
    passed = sum(1 for r in scored if r["passed_eval"])
    lo, hi = R.bootstrap_ci(passed, n)
    reasons: Dict[str, int] = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    lat = [r["elapsed_s"] for r in scored]
    return {
        "n_attempted": len(rows),
        "n_kept": len(kept),
        "keep_rate": round(100.0 * len(kept) / len(rows), 1) if rows else 0.0,
        "n_scored": n,
        "passed": passed,
        "pass_rate": round(100.0 * passed / n, 1) if n else 0.0,
        "pass_rate_ci95": [lo, hi],
        "verdicts": {v: sum(1 for r in scored if r["eval_verdict"] == v)
                     for v in sorted({r["eval_verdict"] for r in scored})},
        "drop_reasons": dict(sorted(reasons.items())),
        "avg_iterations": round(statistics.fmean([r["iterations"] for r in scored]), 2) if scored else 0,
        "avg_prompt_tokens": round(statistics.fmean([r["usage"]["prompt_tokens"] for r in scored]), 1) if scored else 0,
        "avg_completion_tokens": round(statistics.fmean([r["usage"]["completion_tokens"] for r in scored]), 1) if scored else 0,
        "avg_reasoning_tokens": round(statistics.fmean([r["usage"]["reasoning_tokens"] for r in scored]), 1) if scored else 0,
        "total_prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in scored),
        "total_completion_tokens": sum(r["usage"]["completion_tokens"] for r in scored),
        "latency_median_s": round(statistics.median(lat), 1) if lat else 0.0,
        "latency_p95_s": round(sorted(lat)[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else 0.0,
        "latency_max_s": round(max(lat), 1) if lat else 0.0,
        "wall_seconds": round(wall, 1),
        "stopped_by_budget": stopped,
        "prior_cost_cny": round(prior_cost, 4),
        "client_summary": client.summary() if hasattr(client, "summary") else {},
        "out_dir": out_dir,
    }


def write_outputs(rows: List[Dict[str, Any]], summary: Dict[str, Any], out_dir: str) -> str:
    os.makedirs(SFT_DIR, exist_ok=True)
    sft_path = os.path.join(SFT_DIR, "sft_800_1600.jsonl")
    kept = [r for r in rows if r["keep"]]
    with open(sft_path, "w", encoding="utf-8") as fh:
        for r in sorted(kept, key=lambda r: r["id"]):
            fh.write(json.dumps({
                "id": r["id"],
                "rating": r.get("rating"),
                "rating_bucket": r.get("rating_bucket"),
                "prompt": r["_prompt"],
                "completion": r["_completion"],
                "code": r["_code"],
                "source": "p5_rejection_sampling",
            }, ensure_ascii=False) + "\n")
    summary["sft_file"] = sft_path
    summary["sft_size_bytes"] = os.path.getsize(sft_path)
    return sft_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all 1917")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-cost-cny", type=float, default=None,
                    help="cap for THIS process only")
    ap.add_argument("--budget-total-cny", type=float, default=None,
                    help="cap for the whole job, including results already on disk")
    ap.add_argument("--out-dir", default=RUN_DIR)
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    client = OpenAICompatClient.from_env("strong")
    client.enable_thinking = True
    client.max_tokens = args.max_tokens
    print(f"model={client.model} key={mask_key(client.api_key)} "
          f"thinking={client.enable_thinking} max_tokens={client.max_tokens} "
          f"price_in={client.price_in}/M price_out={client.price_out}/M")

    cfg = AgentConfig(max_iter=3, enable_reflect=True, enable_stress=False)
    pool_rows = load_pool()
    if args.limit:
        pool_rows = pool_rows[: args.limit]
    results_path = os.path.join(args.out_dir, "results.jsonl")

    # Spend already on disk, so a restart cannot reset the budget.
    prior_cost = 0.0
    if os.path.exists(results_path):
        for line in open(results_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            usage = json.loads(line).get("usage") or {}
            prior_cost += (usage.get("prompt_tokens", 0) / 1e6 * client.price_in
                           + usage.get("completion_tokens", 0) / 1e6 * client.price_out)
    print(f"prior spend on disk: {prior_cost:.2f} CNY "
          f"(price {client.price_in}/{client.price_out} per M)")

    done = done_ids(results_path)
    todo = [r for r in pool_rows if r["id"] not in done]
    print(f"pool={len(pool_rows)} already_done={len(pool_rows) - len(todo)} todo={len(todo)}")
    if not todo:
        print("nothing to do")
        return 0

    summary = run(todo, client, cfg, out_dir=args.out_dir, concurrency=args.concurrency,
                  max_cost=args.max_cost_cny, budget_total=args.budget_total_cny,
                  prior_cost=prior_cost, progress=not args.no_progress)

    # reload every result for this limit so the SFT file is complete after a resume
    all_rows = []
    if os.path.exists(results_path):
        for line in open(results_path, encoding="utf-8"):
            line = line.strip()
            if line:
                item = json.loads(line)
                row = item["row"]
                row["_prompt"], row["_completion"], row["_code"] = (
                    item["prompt"], item["completion"], item["code"])
                all_rows.append(row)
    write_outputs(all_rows, summary, args.out_dir)

    os.makedirs(DOCS, exist_ok=True)
    stats_path = os.path.join(DOCS, "p5-sampling-stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"attempted      : {summary['n_attempted']}")
    print(f"kept           : {summary['n_kept']} ({summary['keep_rate']}%)")
    print(f"pass@1 (reward_tests): {summary['passed']}/{summary['n_scored']} = "
          f"{summary['pass_rate']}% (95% CI {summary['pass_rate_ci95'][0]}-{summary['pass_rate_ci95'][1]}%)")
    print(f"drop reasons   : {summary['drop_reasons']}")
    print(f"tokens         : prompt {summary['total_prompt_tokens']}, "
          f"completion {summary['total_completion_tokens']}")
    print(f"cost           : {summary['client_summary'].get('cost_estimate')} CNY "
          f"(priced={summary['client_summary'].get('priced')})")
    print(f"wall           : {summary['wall_seconds']}s")
    print(f"stopped_by_budget: {summary['stopped_by_budget']}")
    print(f"prior spend      : {summary.get('prior_cost_cny', 0):.2f} CNY on disk before this run")
    print(f"sft file       : {summary['sft_file']} ({summary['sft_size_bytes']} bytes)")
    print(f"stats          : {stats_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())