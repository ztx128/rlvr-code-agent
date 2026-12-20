"""Why does the 270-problem pass rate differ from P3's valid-20?

Reproduces section 4 of docs/agent-eval-p4.md from files on disk:

  1. difficulty composition (rating distribution, bucket shares) per split
  2. judging criteria of the two runs (config + holdout sizes)
  3. the valid-20 subset inside the scale run, compared with the two P3 runs
  4. pass rate by rating bin

    python eval/p4_baseline.py            # prints a summary, writes docs/p4-baseline-analysis.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402

SCALE = os.path.join(PROJECT_ROOT, "runs", "p4", "scale")
OUT = os.path.join(PROJECT_ROOT, "docs", "p4-baseline-analysis.json")
P3_RUN1 = os.path.join(PROJECT_ROOT, "docs", "agent-summary-valid20.json")
P3_RUN2 = os.path.join(PROJECT_ROOT, "runs", "agent_traces", "summary.json")

BINS = [(800, 999), (1000, 1199), (1200, 1399), (1400, 1600),
        (1601, 2000), (2001, 2600), (2601, 4000)]


def bin_of(rating):
    for lo, hi in BINS:
        if lo <= (rating or 0) <= hi:
            return f"{lo}-{hi}"
    return "unknown"


def bin_index(label):
    return [f"{lo}-{hi}" for lo, hi in BINS].index(label)


def load_all_records():
    out = {}
    for split in ("dev", "test", "valid"):
        for rec in R.load_records(split):
            out[(split, rec["id"])] = rec
    return out


def rating_stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    return {
        "n": len(values),
        "min": values[0],
        "p25": values[len(values) // 4],
        "median": statistics.median(values),
        "p75": values[3 * len(values) // 4],
        "max": values[-1],
        "mean": round(statistics.fmean(values), 1),
    }


def pass_block(rows):
    passed = sum(1 for r in rows if r["passed_eval"])
    return {
        "n": len(rows),
        "passed": passed,
        "pass_rate": round(100.0 * passed / len(rows), 1) if rows else 0.0,
        "ci95": list(R.bootstrap_ci(passed, len(rows))),
    }


def main() -> int:
    if not os.path.exists(os.path.join(SCALE, "results.jsonl")):
        raise SystemExit("missing runs/p4/scale/results.jsonl; run --job scale first")

    recs = load_all_records()
    rows = [json.loads(line)["row"]
            for line in open(os.path.join(SCALE, "results.jsonl"), encoding="utf-8")
            if line.strip()]
    for row in rows:
        rec = recs[(row["split"], row["id"])]
        row["rating"] = rec.get("rating")
        row["bucket"] = rec.get("rating_bucket")
        row["n_holdout"] = len(rec.get("holdout_tests") or [])

    analysis = {}

    # 1. composition
    composition = {}
    for split in ("dev", "test", "valid"):
        sub = [r for r in rows if r["split"] == split]
        pool = [recs[(split, r["id"])] for r in sub]
        composition[split] = {
            "n": len(sub),
            "ratings": rating_stats([p.get("rating") for p in pool]),
            "buckets": dict(Counter(p.get("rating_bucket") for p in pool)),
            "rating_bins": dict(Counter(bin_of(p.get("rating")) for p in pool)),
            "holdout_sizes": dict(Counter(len(p.get("holdout_tests") or []) for p in pool)),
        }
    composition["pooled"] = {
        "n": len(rows),
        "buckets": dict(Counter(r["bucket"] for r in rows)),
        "rating_bins": dict(Counter(bin_of(r["rating"]) for r in rows)),
        "rating_mean": round(statistics.fmean([r["rating"] for r in rows]), 1),
    }
    analysis["composition"] = composition

    # 2. judging criteria
    scale_summary = json.load(open(os.path.join(SCALE, "summary.json"), encoding="utf-8"))
    p3_summary = json.load(open(P3_RUN1, encoding="utf-8"))
    analysis["criteria"] = {
        "p3_valid20": {
            "config": p3_summary["config"],
            "eval_tests": "holdout",
            "n": p3_summary["n"],
            "passed": p3_summary["passed"],
            "pass_rate": p3_summary["pass_rate"],
            "holdout_sizes": dict(Counter(
                len(recs[("valid", r["id"])].get("holdout_tests") or [])
                for r in p3_summary["rows"])),
        },
        "p4_scale": {
            "config": scale_summary["config"],
            "eval_tests": "holdout",
            "n": scale_summary["n"],
            "passed": scale_summary["passed"],
            "pass_rate": scale_summary["pass_rate"],
            "holdout_sizes": dict(Counter(r["n_holdout"] for r in rows)),
        },
        "identical_config": p3_summary["config"] == scale_summary["config"],
        "judge_call": "tools.judge(code, tests, lang, cfg.time_limit_s, cfg.mem_limit_mb) in both",
    }

    # 3. valid-20 subset inside the scale run
    valid_rows = [r for r in rows if r["split"] == "valid"]
    subset = pass_block(valid_rows)
    subset["bucket_800_1600"] = {
        "n": sum(1 for r in valid_rows if r["bucket"] == "800-1600"),
        "passed": sum(1 for r in valid_rows if r["bucket"] == "800-1600" and r["passed_eval"]),
    }
    subset["bucket_other"] = {
        "n": sum(1 for r in valid_rows if r["bucket"] != "800-1600"),
        "passed": sum(1 for r in valid_rows if r["bucket"] != "800-1600" and r["passed_eval"]),
    }
    p3a = {r["id"]: r["passed_eval"] for r in p3_summary["rows"]}
    p3b = {r["id"]: r["passed_eval"]
           for r in json.load(open(P3_RUN2, encoding="utf-8"))["rows"]} if os.path.exists(P3_RUN2) else {}
    p4 = {r["id"]: r["passed_eval"] for r in valid_rows}
    ids = sorted(p4)
    subset["per_problem"] = [
        {"id": i,
         "rating": next((r["rating"] for r in valid_rows if r["id"] == i), None),
         "bucket": next((r["bucket"] for r in valid_rows if r["id"] == i), None),
         "p3_run1": p3a.get(i), "p3_run2": p3b.get(i), "p4_scale": p4.get(i)}
        for i in ids
    ]
    agreement = {
        "p3run1_vs_p4": round(100.0 * sum(1 for i in ids if p3a.get(i) == p4.get(i)) / len(ids), 1),
    }
    if p3b:
        agreement["p3run1_vs_p3run2"] = round(
            100.0 * sum(1 for i in ids if p3a.get(i) == p3b.get(i)) / len(ids), 1)
        agreement["p3run2_vs_p4"] = round(
            100.0 * sum(1 for i in ids if p3b.get(i) == p4.get(i)) / len(ids), 1)
    subset["agreement"] = agreement
    analysis["valid20_subset"] = subset

    # 4. pass rate by split / bucket / rating bin
    analysis["pass_by_split"] = {
        split: pass_block([r for r in rows if r["split"] == split])
        for split in sorted({r["split"] for r in rows})
    }
    analysis["pass_by_bucket"] = {
        bucket: pass_block([r for r in rows if r["bucket"] == bucket])
        for bucket in sorted({r["bucket"] for r in rows})
    }
    bins = sorted({bin_of(r["rating"]) for r in rows}, key=bin_index)
    analysis["pass_by_rating_bin"] = {
        label: pass_block([r for r in rows if bin_of(r["rating"]) == label]) for label in bins
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(analysis, fh, ensure_ascii=False, indent=2)

    print(f"wrote {OUT}")
    print("\ncomposition (n / share of 800-1600 / rating median):")
    for split in ("dev", "test", "valid"):
        c = composition[split]
        share = 100.0 * c["buckets"].get("800-1600", 0) / c["n"]
        print(f"  {split:6s} n={c['n']:3d}  800-1600={share:5.1f}%  "
              f"median={c['ratings']['median']}  mean={c['ratings']['mean']}")
    print(f"\nvalid-20 inside scale: {subset['passed']}/{subset['n']} = {subset['pass_rate']}% "
          f"(800-1600 {subset['bucket_800_1600']['passed']}/{subset['bucket_800_1600']['n']}, "
          f"other {subset['bucket_other']['passed']}/{subset['bucket_other']['n']})")
    print(f"agreement with P3: {agreement}")
    print(f"identical config: {analysis['criteria']['identical_config']}")
    print("\npass@1 by rating bin:")
    for label, block in analysis["pass_by_rating_bin"].items():
        print(f"  {label:10s} {block['passed']:3d}/{block['n']:3d} = {block['pass_rate']:5.1f}%  "
              f"CI {block['ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())