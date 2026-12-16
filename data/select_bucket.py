#!/usr/bin/env python3
"""Emit bucket manifests for SFT / GRPO, carving a held-out dev set first.

Policy (data/README.md §7):

  * `dev`  : 200 problems drawn with a fixed seed from the 800-1600 pool. They
             are never used for SFT and never for GRPO training; they are an
             evaluation set only, scored on their `holdout_tests`.
  * GRPO   : 800-1600 bucket MINUS dev. Written to grpo_800_1600.jsonl, which is
             the only file train/grpo.py will read.
  * SFT    : every bucket MINUS dev; `other_rated` and `unrated` are optional
             extras, tagged separately.

    python3 data/select_bucket.py --suffix .clean --write-jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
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
    ap.add_argument("--dev-size", type=int, default=200)
    ap.add_argument("--dev-seed", type=int, default=11)
    ap.add_argument("--write-jsonl", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.out_dir, f"{args.split}{args.suffix}.jsonl")
    if not os.path.exists(src):
        raise SystemExit(f"missing {src}")
    os.makedirs(args.bucket_dir, exist_ok=True)

    groups = collections.defaultdict(list)
    for rec in read_jsonl(src):
        bucket = rec.get("rating_bucket") or ("unrated" if not rec.get("rating") else "other_rated")
        groups[bucket].append(rec)

    pool = sorted(groups.get(GRPO_BUCKET, []), key=lambda r: r["id"])
    if args.dev_size > len(pool):
        raise SystemExit(f"dev_size {args.dev_size} > pool {len(pool)}")
    rng = random.Random(args.dev_seed)
    dev = rng.sample(pool, args.dev_size)
    dev_ids = {r["id"] for r in dev}
    grpo = [r for r in pool if r["id"] not in dev_ids]

    other = [r for r in groups.get("other_rated", []) if r["id"] not in dev_ids]
    unrated = [r for r in groups.get("unrated", []) if r["id"] not in dev_ids]
    sft_all = sorted(grpo + other + unrated, key=lambda r: r["id"])

    def write(path_name, rows, dump_json=False):
        path = os.path.join(args.bucket_dir, path_name)
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                if dump_json:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    fh.write(row["id"] + "\n")
        return path

    written = {
        "dev_heldout": write("dev_heldout.txt", dev),
        "grpo_train": write("grpo_train.txt", grpo),
        "sft_all": write("sft_all.txt", sft_all),
        "sft_other_rated_optional": write("sft_other_rated_optional.txt", other),
        "sft_unrated_optional": write("sft_unrated_optional.txt", unrated),
    }
    if args.write_jsonl:
        written["grpo_jsonl"] = write("grpo_800_1600.jsonl", grpo, dump_json=True)
        written["dev_jsonl"] = write("dev_heldout.jsonl", dev, dump_json=True)
        written["other_jsonl"] = write("optional_other_rated.jsonl", other, dump_json=True)
        written["unrated_jsonl"] = write("optional_unrated.jsonl", unrated, dump_json=True)

    summary = {
        "source": os.path.abspath(src),
        "counts": {
            GRPO_BUCKET: len(pool),
            "other_rated": len(groups.get("other_rated", [])),
            "unrated": len(groups.get("unrated", [])),
        },
        "dev": {"size": len(dev), "seed": args.dev_seed, "drawn_from": GRPO_BUCKET},
        "grpo_train": len(grpo),
        "sft_all": len(sft_all),
        "policy": {
            "dev": "evaluation only; never in SFT, never in GRPO training",
            "grpo": "rating_bucket == '800-1600' minus dev",
            "sft": "all buckets minus dev; other_rated / unrated optional",
            "eval_sets": "test (130, focus on its 50 in 800-1600) + dev (200); valid is a smoke set",
        },
        "files": written,
    }
    with open(os.path.join(args.bucket_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"source: {summary['source']}")
    print(f"  800-1600 pool : {len(pool)}")
    print(f"  dev (seed={args.dev_seed}) : {len(dev)}")
    print(f"  GRPO train    : {len(grpo)}")
    print(f"  SFT all       : {len(sft_all)} (other {len(other)} + unrated {len(unrated)})")
    for name, path in written.items():
        print(f"  wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())