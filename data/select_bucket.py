#!/usr/bin/env python3
"""Emit bucket manifests so training stages can select problems explicitly.

Policy implemented here (and documented in data/README.md):

  * GRPO reward training uses ONLY the 800-1600 bucket. That bucket is the one
    the user asked for, its reference solutions are the most reliable, and its
    problems are hard enough that a 1.5B student sometimes succeeds and
    sometimes does not - which is exactly what makes a group-relative advantage
    non-zero.
  * SFT may use every bucket (800-1600 + other_rated + unrated): SFT only needs
    input/output pairs, a bad difficulty mix cannot destabilise it the way it
    destabilises GRPO.
  * `other_rated` and `unrated` are therefore written as separate manifests and
    never mixed into the GRPO file by accident.

    python3 data/select_bucket.py --suffix .clean --write-jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROCESSED_DIR, read_jsonl  # noqa: E402

GRPO_BUCKET = "800-1600"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--split", default="train")
    ap.add_argument("--suffix", default=".clean")
    ap.add_argument("--bucket-dir", default=os.path.join(PROCESSED_DIR, "buckets"))
    ap.add_argument("--write-jsonl", action="store_true",
                    help="also write the filtered records, not just id lists")
    args = ap.parse_args()

    src = os.path.join(args.out_dir, f"{args.split}{args.suffix}.jsonl")
    if not os.path.exists(src):
        raise SystemExit(f"missing {src}")
    os.makedirs(args.bucket_dir, exist_ok=True)

    groups = collections.defaultdict(list)
    counts = collections.Counter()
    for rec in read_jsonl(src):
        bucket = rec.get("rating_bucket") or ("unrated" if not rec.get("rating") else "other_rated")
        groups[bucket].append(rec)
        counts[bucket] += 1

    def write_ids(name, recs):
        path = os.path.join(args.bucket_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(rec["id"] + "\n")
        return path

    def write_jsonl(name, recs):
        path = os.path.join(args.bucket_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return path

    grpo = groups.get(GRPO_BUCKET, [])
    other = groups.get("other_rated", [])
    unrated = groups.get("unrated", [])
    everything = [r for bucket in ("800-1600", "other_rated", "unrated") for r in groups.get(bucket, [])]

    written = {
        "grpo_800_1600": write_ids("grpo_800_1600.txt", grpo),
        "sft_all": write_ids("sft_all.txt", everything),
        "sft_other_rated_optional": write_ids("sft_other_rated_optional.txt", other),
        "sft_unrated_optional": write_ids("sft_unrated_optional.txt", unrated),
    }
    if args.write_jsonl:
        written["grpo_jsonl"] = write_jsonl("grpo_800_1600.jsonl", grpo)
        written["other_jsonl"] = write_jsonl("optional_other_rated.jsonl", other)
        written["unrated_jsonl"] = write_jsonl("optional_unrated.jsonl", unrated)

    summary = {
        "source": os.path.abspath(src),
        "counts": dict(counts),
        "grpo_bucket": GRPO_BUCKET,
        "grpo_problems": len(grpo),
        "sft_problems": len(everything),
        "policy": {
            "grpo": "only rating_bucket == '800-1600'",
            "sft": "all buckets; other_rated / unrated are optional and tagged",
        },
        "files": written,
    }
    path = os.path.join(args.bucket_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"source: {summary['source']}")
    for bucket, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {bucket:12s} {n}")
    print(f"  GRPO (800-1600) : {len(grpo)}")
    print(f"  SFT  (all)      : {len(everything)}")
    for name, p in written.items():
        print(f"  wrote {name}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())