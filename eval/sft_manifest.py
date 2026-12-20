"""Freeze how the P5 SFT dataset is used: train on all of it, evaluate on dev/test.

Writes docs/sft-manifest.json with the file hash, the counts and the
id-overlap checks, so the training script can assert the same invariants:

    train : data/processed/sft/sft_single_turn.jsonl   (all 689, never split)
    eval  : test.clean.jsonl (130) + buckets/dev_heldout.jsonl (200)
    quick : valid.clean.jsonl (85)

    python eval/sft_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402

SFT = os.path.join(PROJECT_ROOT, "data", "processed", "sft", "sft_single_turn.jsonl")
OUT = os.path.join(PROJECT_ROOT, "docs", "sft-manifest.json")

EVAL_SETS = [
    ("test", os.path.join(PROJECT_ROOT, "data", "processed", "test.clean.jsonl"), "130 题，最终报告用一次"),
    ("dev", os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "dev_heldout.jsonl"),
     "200 题，超参数选择"),
    ("valid", os.path.join(PROJECT_ROOT, "data", "processed", "valid.clean.jsonl"),
     "85 题，训练中途快速检查"),
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not os.path.exists(SFT):
        raise SystemExit(f"missing {SFT}; run eval/p5_acceptance.py first")

    train_rows = [json.loads(line) for line in open(SFT, encoding="utf-8") if line.strip()]
    train_ids = {r["id"] for r in train_rows}

    eval_info: List[Dict[str, Any]] = []
    for split, path, note in EVAL_SETS:
        records = R.load_records(split)
        ids = {r["id"] for r in records}
        eval_info.append({
            "split": split,
            "path": os.path.relpath(path, PROJECT_ROOT),
            "n": len(records),
            "note": note,
            "overlap_with_train": len(ids & train_ids),
        })

    manifest = {
        "train": {
            "path": os.path.relpath(SFT, PROJECT_ROOT),
            "lines": len(train_rows),
            "sha256": sha256(SFT),
            "fields": sorted({k for r in train_rows for k in r}),
            "format": "single_turn: prompt = statement + samples + instruction; "
                      "completion = 思路(最后一次 plan) + ```python code```",
            "judged_on": "reward_tests (20 per problem)",
            "split_policy": "ALL rows are training data; never carve a validation split out of it",
        },
        "eval": eval_info,
        "rules": [
            "train on all rows, in one split; no train/val split of the SFT file",
            "hyper-parameter selection uses dev only",
            "test is reported once, at the end",
            "valid is a mid-training smoke check only",
            "training script must assert overlap_with_train == 0 for every eval set",
        ],
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"train: {manifest['train']['path']}  lines={manifest['train']['lines']}")
    print(f"       sha256={manifest['train']['sha256'][:16]}...")
    print("eval sets:")
    for e in eval_info:
        print(f"  {e['split']:6s} n={e['n']:3d} overlap_with_train={e['overlap_with_train']}  {e['note']}")
    bad = [e for e in eval_info if e["overlap_with_train"]]
    if bad:
        print("!! overlap detected:", bad)
        return 1
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())