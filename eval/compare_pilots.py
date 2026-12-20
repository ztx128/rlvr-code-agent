"""Compare the SFT pilot against the base-model control, paired by problem id.

    python eval/compare_pilots.py
    # reads runs/p6_pilot_sft.json + runs/p6_pilot_base.json
    # writes runs/p6_pilot_compare.json

Both runs must use the same split/seed (scripts/run_pilot.sh guarantees that);
this script refuses to compare runs whose id sets differ.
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

from eval import stats  # noqa: E402

SFT = os.path.join(PROJECT_ROOT, "runs", "p6_pilot_sft.json")
BASE = os.path.join(PROJECT_ROOT, "runs", "p6_pilot_base.json")
OUT = os.path.join(PROJECT_ROOT, "runs", "p6_pilot_compare.json")


def load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default=SFT)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    sft, base = load(args.sft), load(args.base)
    if sft["ids"] != base["ids"]:
        raise SystemExit("id sets differ; both runs must use the same split/seed")

    rows_sft = {r["id"]: r for r in sft["rows"]}
    rows_base = {r["id"]: r for r in base["rows"]}
    ids = sft["ids"]

    flags_sft = [bool(rows_sft[i]["passed_eval"]) for i in ids]
    flags_base = [bool(rows_base[i]["passed_eval"]) for i in ids]
    sft_only = sum(1 for a, b in zip(flags_base, flags_sft) if b and not a)
    base_only = sum(1 for a, b in zip(flags_base, flags_sft) if a and not b)
    diff = stats.paired_diff(flags_base, flags_sft, iters=5000, seed=0)

    per_problem: List[Dict[str, Any]] = []
    for i in ids:
        a, b = rows_base[i], rows_sft[i]
        per_problem.append({
            "id": i,
            "rating": a.get("rating"),
            "base": {"verdict": a["eval_verdict"], "passed": a["eval_passed"],
                     "total": a["eval_total"], "iters": a["iterations"],
                     "elapsed_s": a["elapsed_s"]},
            "sft": {"verdict": b["eval_verdict"], "passed": b["eval_passed"],
                    "total": b["eval_total"], "iters": b["iterations"],
                    "elapsed_s": b["elapsed_s"]},
        })

    summary = {
        "split": sft["split"],
        "seed": sft["seed"],
        "n": len(ids),
        "ids": ids,
        "adapter": sft["adapter"],
        "base": {"passed": base["passed"], "pass_rate": base["pass_rate"],
                 "avg_iterations": base["avg_iterations"], "wall_seconds": base["wall_seconds"]},
        "sft": {"passed": sft["passed"], "pass_rate": sft["pass_rate"],
                "avg_iterations": sft["avg_iterations"], "wall_seconds": sft["wall_seconds"]},
        "paired": {
            "delta_pp": diff["delta_pp"],
            "ci95": diff["ci95"],
            "base_only": base_only,
            "sft_only": sft_only,
            "both": diff["both"],
            "neither": diff["neither"],
            "mcnemar_p": diff["mcnemar_p"],
        },
        "per_problem": per_problem,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"n={len(ids)} split={sft['split']} seed={sft['seed']}")
    print(f"base: {base['passed']}/{len(ids)} = {base['pass_rate']}%  "
          f"iters={base['avg_iterations']} wall={base['wall_seconds']}s")
    print(f"sft : {sft['passed']}/{len(ids)} = {sft['pass_rate']}%  "
          f"iters={sft['avg_iterations']} wall={sft['wall_seconds']}s")
    print(f"delta {diff['delta_pp']}pp (95% CI {diff['ci95'][0]}..{diff['ci95'][1]}), "
          f"base_only={base_only} sft_only={sft_only} mcnemar p={diff['mcnemar_p']}")
    print("\nper problem:")
    for p in per_problem:
        print(f"  {p['id']:34s} r={str(p['rating']):5s} "
              f"base={p['base']['verdict']:3s}({p['base']['passed']}/{p['base']['total']}) "
              f"sft={p['sft']['verdict']:3s}({p['sft']['passed']}/{p['sft']['total']})")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())