"""P5 acceptance: rebuild the SFT files from runs/p5/results.jsonl and audit them.

The sampling process was stopped by hand, so it never wrote its final SFT file.
This script rebuilds both artefacts from the 706 result rows and checks:

  * only AC-on-reward_tests samples are kept        (not "sample tests passed")
  * no truncated generation ends up in the data
  * no reasoning_content leaks into the training text
  * per-rating retention so no single band dominates

Outputs
-------
    data/processed/sft/sft_800_1600.jsonl     raw trajectory form (prompt used at the code node)
    data/processed/sft/sft_single_turn.jsonl  training form: statement+samples -> 思路+code
    docs/p5-acceptance.json                   every number printed below

    python eval/p5_acceptance.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent.graph import format_samples  # noqa: E402
from eval.p4 import load_dotenv  # noqa: E402

POOL = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
RUNS = os.path.join(PROJECT_ROOT, "runs", "p5")
TRACES = os.path.join(RUNS, "traces")
SFT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sft")
OUT = os.path.join(PROJECT_ROOT, "docs", "p5-acceptance.json")

BINS = [(800, 999), (1000, 1199), (1200, 1399), (1400, 1600)]


def bin_of(rating) -> str:
    for lo, hi in BINS:
        if lo <= (rating or 0) <= hi:
            return f"{lo}-{hi}"
    return "unknown"


def dist(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    values = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 1),
        "median": round(statistics.median(values), 1),
        "p90": round(values[min(len(values) - 1, int(0.9 * len(values)))], 1),
        "max": round(values[-1], 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    args = ap.parse_args()

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    price_in = float(os.environ.get("LLM_PRICE_IN_PER_M", 0) or 0)
    price_out = float(os.environ.get("LLM_PRICE_OUT_PER_M", 0) or 0)

    pool = {json.loads(line)["id"]: json.loads(line)
            for line in open(POOL, encoding="utf-8") if line.strip()}
    items = [json.loads(line) for line in open(os.path.join(args.runs, "results.jsonl"),
                                               encoding="utf-8") if line.strip()]
    rows = [it["row"] for it in items]

    kept = [r for r in rows if r.get("keep")]
    reasons = Counter(r.get("reason") for r in rows)

    # ---- integrity of the kept set -------------------------------------
    checks = {"not_reward_judged": 0, "not_ac": 0, "truncated_in_kept": 0,
              "reasoning_leak": 0, "missing_trace": 0, "missing_plan": 0}
    by_bin: Dict[str, Dict[str, int]] = {f"{lo}-{hi}": {"attempted": 0, "kept": 0}
                                         for lo, hi in BINS}
    token_prompt, token_comp, token_reason = [], [], []
    chars_prompt, chars_completion = [], []
    single_turn: List[Dict[str, Any]] = []
    raw_records: List[Dict[str, Any]] = []

    for it in items:
        row = it["row"]
        rec = pool.get(row["id"])
        if rec is None:
            continue
        b = bin_of(rec.get("rating"))
        if b in by_bin:
            by_bin[b]["attempted"] += 1
            if row.get("keep"):
                by_bin[b]["kept"] += 1
        token_prompt.append(row["usage"]["prompt_tokens"])
        token_comp.append(row["usage"]["completion_tokens"])
        token_reason.append(row["usage"]["reasoning_tokens"])
        if not row.get("keep"):
            continue

        trace_path = os.path.join(TRACES, f"{row['id']}.json")
        if not os.path.exists(trace_path):
            checks["missing_trace"] += 1
            continue
        trace = json.load(open(trace_path, encoding="utf-8"))

        # (c) judged on reward_tests, verdict AC
        if trace.get("eval_tests_used") != "reward":
            checks["not_reward_judged"] += 1
        if (trace.get("eval") or {}).get("verdict") != "AC":
            checks["not_ac"] += 1
        # (b) no truncated generation
        if int(row.get("truncated_steps") or 0) > 0:
            checks["truncated_in_kept"] += 1
        code_step = [s for s in trace.get("graph", []) if s.get("node") == "code"]
        code_step = code_step[-1] if code_step else {}
        if code_step.get("truncated"):
            checks["truncated_in_kept"] += 1

        code = trace.get("final_code") or ""
        plan = (trace.get("plan") or "").strip()
        if not plan:
            plans = [s.get("response") for s in trace.get("graph", []) if s.get("node") == "plan"]
            plan = (plans[-1] if plans else "").strip()
        if not plan:
            checks["missing_plan"] += 1

        completion_raw = it.get("completion") or code_step.get("response") or ""
        # (a) reasoning text must not appear in the training text
        for step in trace.get("graph", []):
            reasoning = (step.get("reasoning") or "").strip()
            if len(reasoning) > 60 and (reasoning[:60] in completion_raw or reasoning[:60] in code):
                checks["reasoning_leak"] += 1
                break

        raw_records.append({
            "id": row["id"],
            "rating": rec.get("rating"),
            "rating_bucket": rec.get("rating_bucket"),
            "prompt": it.get("prompt") or "",
            "completion": completion_raw,
            "code": code,
            "judged_on": trace.get("eval_tests_used"),
        })

        statement = rec["statement"]
        samples = format_samples(rec.get("sample_tests") or [])
        prompt_single = (f"{statement}\n\n## 样例\n{samples}\n\n"
                         "## 要求\n先用一两句话说明思路，再给出完整、可直接运行的 Python 3 代码块"
                         "（从 stdin 读入，向 stdout 输出）。")
        completion_single = f"思路：{plan}\n\n```python\n{code.rstrip()}\n```"
        chars_prompt.append(len(prompt_single))
        chars_completion.append(len(completion_single))
        single_turn.append({
            "id": row["id"],
            "rating": rec.get("rating"),
            "rating_bucket": rec.get("rating_bucket"),
            "prompt": prompt_single,
            "completion": completion_single,
            "code": code,
            "source": "p5_rejection_sampling",
            "judged_on": "reward_tests",
        })

    # ---- write files ----------------------------------------------------
    os.makedirs(SFT_DIR, exist_ok=True)
    raw_path = os.path.join(SFT_DIR, "sft_800_1600.jsonl")
    single_path = os.path.join(SFT_DIR, "sft_single_turn.jsonl")
    with open(raw_path, "w", encoding="utf-8") as fh:
        for r in sorted(raw_records, key=lambda r: r["id"]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(single_path, "w", encoding="utf-8") as fh:
        for r in sorted(single_turn, key=lambda r: r["id"]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_prompt = sum(token_prompt)
    total_comp = sum(token_comp)
    cost = total_prompt / 1e6 * price_in + total_comp / 1e6 * price_out
    scored = [r for r in rows if not r.get("error")]
    passed = sum(1 for r in scored if r["passed_eval"])

    report = {
        "n_attempted": len(rows),
        "n_scored": len(scored),
        "n_kept": len(kept),
        "pass_rate": round(100.0 * passed / len(scored), 1) if scored else 0.0,
        "pass_rate_ci95": list(R.bootstrap_ci(passed, len(scored))),
        "drop_reasons": dict(sorted(reasons.items())),
        "cost_cny": round(cost, 4),
        "price_in_per_m": price_in,
        "price_out_per_m": price_out,
        "rating_bins": {k: {**v, "retention_pct": round(100.0 * v["kept"] / v["attempted"], 1) if v["attempted"] else 0.0}
                        for k, v in by_bin.items()},
        "checks": checks,
        "tokens_api": {
            "prompt": dist(token_prompt),
            "completion": dist(token_comp),
            "reasoning": dist(token_reason),
            "completion_without_reasoning": dist([c - r for c, r in zip(token_comp, token_reason)]),
        },
        "chars_single_turn": {
            "prompt": dist(chars_prompt),
            "completion": dist(chars_completion),
        },
        "files": {
            raw_path: {"lines": len(raw_records), "bytes": os.path.getsize(raw_path)},
            single_path: {"lines": len(single_turn), "bytes": os.path.getsize(single_path)},
        },
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"attempted={report['n_attempted']} scored={report['n_scored']} kept={report['n_kept']}")
    print(f"pass@1={passed}/{len(scored)}={report['pass_rate']}% CI {report['pass_rate_ci95']}")
    print(f"drop_reasons={report['drop_reasons']}")
    print(f"cost @ {price_in}/{price_out} CNY=M = {report['cost_cny']} CNY")
    print("\nrating bins (attempted / kept / retention):")
    for k, v in report["rating_bins"].items():
        print(f"  {k:10s} {v['attempted']:3d} / {v['kept']:3d} = {v['retention_pct']:5.1f}%")
    print(f"\nintegrity checks: {report['checks']}")
    print(f"tokens (api, per problem): prompt {report['tokens_api']['prompt']}")
    print(f"                           completion {report['tokens_api']['completion']}")
    print(f"                           completion w/o reasoning {report['tokens_api']['completion_without_reasoning']}")
    print(f"single-turn chars: prompt {report['chars_single_turn']['prompt']}")
    print(f"                   completion {report['chars_single_turn']['completion']}")
    for path, info in report["files"].items():
        print(f"file {path}: {info['lines']} lines, {info['bytes']} bytes")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())