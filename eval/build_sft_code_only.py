"""B′ dataset: same prompts, but the completion is ONLY the code block (no 思路).

The 10-epoch run showed the model learning the style of the 思路 section while
losing the ability to solve — so this variant gives the same 689 accepted
solutions without the natural-language plan, to see whether the plan was the
load-bearing distraction.

    python eval/build_sft_code_only.py
    # -> data/processed/sft/sft_code_only.jsonl

Then train on it with:
    python train/sft.py --data data/processed/sft/sft_code_only.jsonl --skip-contract --epochs 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.prompting import single_turn_prompt  # noqa: E402

POOL = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
RESULTS = os.path.join(PROJECT_ROOT, "runs", "p5", "results.jsonl")
TRACES = os.path.join(PROJECT_ROOT, "runs", "p5", "traces")
OUT = os.path.join(PROJECT_ROOT, "data", "processed", "sft", "sft_code_only.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    pool = {rec["id"]: rec for rec in
            (json.loads(line) for line in open(POOL, encoding="utf-8") if line.strip())}
    kept: List[str] = []
    for line in open(RESULTS, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)["row"]
        if row.get("keep"):
            kept.append(row["id"])

    rows: List[Dict[str, Any]] = []
    missing = 0
    for pid in kept:
        trace_path = os.path.join(TRACES, f"{pid}.json")
        if not os.path.exists(trace_path) or pid not in pool:
            missing += 1
            continue
        trace = json.load(open(trace_path, encoding="utf-8"))
        if trace.get("eval_tests_used") != "reward" or (trace.get("eval") or {}).get("verdict") != "AC":
            continue
        code = (trace.get("final_code") or "").rstrip()
        if not code.strip():
            continue
        rec = pool[pid]
        rows.append({
            "id": pid,
            "rating": rec.get("rating"),
            "rating_bucket": rec.get("rating_bucket"),
            "prompt": single_turn_prompt(rec["statement"], rec.get("sample_tests") or []),
            "completion": f"```python\n{code}\n```",
            "code": code,
            "source": "p5_rejection_sampling",
            "judged_on": "reward_tests",
            "format": "code_only",
        })

    rows.sort(key=lambda r: r["id"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"kept_in_results={len(kept)} written={len(rows)} missing={missing}")
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())