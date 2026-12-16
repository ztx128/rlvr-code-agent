#!/usr/bin/env python3
"""Statistics over the processed dataset.

    python3 data/stats.py
    python3 data/stats.py --splits train valid test --out docs/dataset-stats.json

Everything printed here is computed from the files on disk, including the drop
counts taken from build_report_*.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROCESSED_DIR, read_jsonl  # noqa: E402


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round((len(values) - 1) * p))))
    return values[k]


def describe(values):
    if not values:
        return None
    return {
        "n": len(values),
        "min": min(values),
        "p25": pct(values, 0.25),
        "p50": pct(values, 0.50),
        "p75": pct(values, 0.75),
        "p90": pct(values, 0.90),
        "max": max(values),
        "mean": round(statistics.fmean(values), 2),
    }


def summarize_split(split: str, path: str) -> dict:
    if not os.path.exists(path):
        return {"split": split, "missing": True}

    buckets = collections.Counter()
    sources = collections.Counter()
    tags = collections.Counter()
    ref_langs = collections.Counter()
    test_sources = collections.Counter()
    notes = collections.Counter()
    ratings, total_tests, reward_sizes, holdout_sizes = [], [], [], []
    stmt_chars = []
    n = 0

    for rec in read_jsonl(path):
        n += 1
        buckets[rec.get("rating_bucket")] += 1
        sources[rec.get("source")] += 1
        for tag in rec.get("tags") or []:
            tags[tag] += 1
        ref_langs["+".join(r["lang"] for r in rec.get("ref_solutions") or [])] += 1
        for key in ("reward_tests", "holdout_tests"):
            for t in rec.get(key) or []:
                test_sources[t.get("source")] += 1
        for note in rec.get("filter_notes") or []:
            notes[note.split(":")[0]] += 1
        if rec.get("rating"):
            ratings.append(rec["rating"])
        total_tests.append(rec.get("n_tests") or 0)
        reward_sizes.append(len(rec.get("reward_tests") or []))
        holdout_sizes.append(len(rec.get("holdout_tests") or []))
        stmt_chars.append(len(rec.get("statement") or ""))

    return {
        "split": split,
        "path": path,
        "problems": n,
        "rating_buckets": dict(buckets),
        "sources": dict(sources),
        "ref_language_combos": dict(ref_langs),
        "test_source_mix": dict(test_sources),
        "filter_notes": dict(notes),
        "rating": describe(ratings),
        "total_tests_per_problem": describe(total_tests),
        "reward_tests_per_problem": describe(reward_sizes),
        "holdout_tests_per_problem": describe(holdout_sizes),
        "statement_chars": describe(stmt_chars),
        "top_tags": tags.most_common(30),
        "distinct_tags": len(tags),
    }


def build_report(out_dir: str, split: str) -> dict:
    path = os.path.join(out_dir, f"build_report_{split}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--suffix", default="", help="read <split><suffix>.jsonl, e.g. .clean")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "dataset-stats.json"))
    args = ap.parse_args()

    report = {"splits": {}}
    for split in args.splits:
        path = os.path.join(args.out_dir, f"{split}{args.suffix}.jsonl")
        summary = summarize_split(split, path)
        report["splits"][split] = summary
        if summary.get("missing"):
            print(f"\n[{split}] MISSING {path}")
            continue
        br = build_report(args.out_dir, split) if not args.suffix else {}
        summary["build"] = {
            "scanned": br.get("scanned"),
            "kept": br.get("kept"),
            "drop_reasons": br.get("drop_reasons"),
            "wall_seconds": br.get("wall_seconds"),
            "rows_per_second": br.get("rows_per_second"),
        }

        print("=" * 78)
        if br:
            print(f"[{split}] problems={summary['problems']}  "
                  f"(scanned={br.get('scanned')}, kept={br.get('kept')}, {br.get('wall_seconds')}s)")
        else:
            print(f"[{split}] problems={summary['problems']}  (no build report for this suffix)")
        print(f"  rating buckets : {json.dumps(summary['rating_buckets'], ensure_ascii=False)}")
        print(f"  sources        : {json.dumps(summary['sources'], ensure_ascii=False)}")
        print(f"  ref langs      : {json.dumps(summary['ref_language_combos'], ensure_ascii=False)}")
        print(f"  test sources   : {json.dumps(summary['test_source_mix'], ensure_ascii=False)}")
        print(f"  drop reasons   : {json.dumps(br.get('drop_reasons') or {}, ensure_ascii=False)}")
        print(f"  rating         : {json.dumps(summary['rating'])}")
        print(f"  tests/problem  : {json.dumps(summary['total_tests_per_problem'])}")
        print(f"  statement chars: {json.dumps(summary['statement_chars'])}")
        print(f"  distinct tags  : {summary['distinct_tags']}")
        print(f"  top tags       : {json.dumps(summary['top_tags'][:15], ensure_ascii=False)}")

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())