#!/usr/bin/env python3
"""Report what CodeContests actually contains, from the downloaded parquet.

    python3 data/probe_schema.py                 # first train shard
    python3 data/probe_schema.py --split valid

Streams one shard in record batches; never loads the whole split.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    DIFFICULTY_NAMES,
    RAW_DIR,
    SOURCE_NAMES,
    solution_pairs,
    shard_paths,
    struct_pairs,
)


def describe(values):
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    return {
        "min": values[0],
        "p50": values[n // 2],
        "p90": values[int(n * 0.9)],
        "max": values[-1],
        "mean": round(sum(values) / n, 2),
        "zero_count": sum(1 for v in values if v == 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "docs", "dataset-probe.json"))
    args = ap.parse_args()

    paths = shard_paths(args.split, limit=1)
    if not paths:
        raise SystemExit(f"no {args.split} parquet under {RAW_DIR}; run data/download.py first")
    path = paths[0]
    pf = pq.ParquetFile(path)

    print("=" * 78)
    print(f"file: {os.path.basename(path)}  ({os.path.getsize(path) / 1024 ** 2:.1f} MiB)")
    print(f"rows: {pf.metadata.num_rows}   row_groups: {pf.metadata.num_row_groups}")
    print("=" * 78)
    print("schema:")
    for field in pf.schema_arrow:
        print(f"  {field.name:28s} {field.type}")

    first = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
    print("\nfirst row (truncated):")
    for key, value in first.items():
        print(f"  {key:28s} {json.dumps(value, ensure_ascii=False)[:200]}")

    stats = collections.defaultdict(collections.Counter)
    counts = collections.Counter()
    public_counts, private_counts, generated_counts, total_counts = [], [], [], []
    rating_values = []

    for batch in pf.iter_batches(batch_size=256):
        for row in batch.to_pylist():
            counts["rows"] += 1
            src = row.get("source")
            stats["source"][SOURCE_NAMES.get(src, str(src))] += 1
            stats["difficulty"][DIFFICULTY_NAMES.get(row.get("difficulty"), str(row.get("difficulty")))] += 1

            rating = row.get("cf_rating") or 0
            if rating > 0:
                rating_values.append(rating)
            if rating <= 0:
                stats["rating_bucket"]["none"] += 1
            elif rating < 800:
                stats["rating_bucket"]["<800"] += 1
            elif rating <= 1600:
                stats["rating_bucket"]["800-1600"] += 1
            elif rating <= 2400:
                stats["rating_bucket"]["1601-2400"] += 1
            else:
                stats["rating_bucket"][">2400"] += 1

            sols = solution_pairs(row.get("solutions"))
            bad = solution_pairs(row.get("incorrect_solutions"))
            for s in sols:
                stats["solution_lang"][s["lang"]] += 1
            for s in bad:
                stats["incorrect_solution_lang"][s["lang"]] += 1
            py3 = sum(1 for s in sols if s["lang"] == "PYTHON3")
            cpp = sum(1 for s in sols if s["lang"] == "CPP")
            counts["rows_with_python3"] += py3 > 0
            counts["rows_with_ge2_python3"] += py3 >= 2
            counts["rows_with_cpp"] += cpp > 0
            counts["rows_with_no_correct_solution"] += len(sols) == 0
            counts["rows_with_no_incorrect_solution"] += len(bad) == 0
            counts["rows_with_input_file"] += bool(row.get("input_file"))
            counts["rows_with_output_file"] += bool(row.get("output_file"))
            counts["rows_translated"] += bool(row.get("is_description_translated"))
            counts["rows_with_time_limit"] += row.get("time_limit") is not None

            pub = struct_pairs(row.get("public_tests"))
            pri = struct_pairs(row.get("private_tests"))
            gen = struct_pairs(row.get("generated_tests"))
            public_counts.append(len(pub))
            private_counts.append(len(pri))
            generated_counts.append(len(gen))
            total_counts.append(len(pub) + len(pri) + len(gen))
            counts["rows_with_zero_tests"] += (len(pub) + len(pri) + len(gen)) == 0
            counts["rows_with_zero_public"] += len(pub) == 0

    print("\nshard statistics (this shard only):")
    print(f"  rows                          {counts['rows']}")
    for key in ("source", "rating_bucket", "difficulty", "solution_lang", "incorrect_solution_lang"):
        print(f"  {key:28s} {json.dumps(dict(stats[key]), ensure_ascii=False)}")
    for key in ("rows_with_python3", "rows_with_ge2_python3", "rows_with_cpp",
                "rows_with_no_correct_solution", "rows_with_no_incorrect_solution",
                "rows_with_input_file", "rows_with_output_file", "rows_translated",
                "rows_with_time_limit", "rows_with_zero_tests", "rows_with_zero_public"):
        print(f"  {key:28s} {counts[key]}")
    for name, values in (("public", public_counts), ("private", private_counts),
                         ("generated", generated_counts), ("total", total_counts)):
        print(f"  {name + '_tests':28s} {json.dumps(describe(values))}")
    if rating_values:
        print(f"  {'cf_rating':28s} {json.dumps(describe(rating_values))}")

    payload = {
        "file": os.path.basename(path),
        "rows": counts["rows"],
        "counters": {k: dict(v) for k, v in stats.items()},
        "counts": dict(counts),
        "public_counts": describe(public_counts),
        "private_counts": describe(private_counts),
        "generated_counts": describe(generated_counts),
        "total_counts": describe(total_counts),
        "cf_rating": describe(rating_values),
        "first_row": first,
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())