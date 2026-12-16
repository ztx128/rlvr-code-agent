#!/usr/bin/env python3
"""Validate the processed dataset and clean the one leak that is fixable.

    python3 data/validate.py                      # report only
    python3 data/validate.py --write-clean        # also write *.clean.jsonl

Checks
  (a) cross-split: no shared problem id, no near-duplicate statement between
      train and valid/test (bottom-k MinHash, same estimator as the builder);
  (b) within a problem: reward_tests and holdout_tests share no input;
  (c) within a problem: no sample_tests input may appear in reward/holdout -
      if it does, it is removed from the latter and counted; a problem that no
      longer has enough tests after removal is dropped from the cleaned output;
  (d) composition report: how valid/test eval sets are built and whether they
      use the same holdout rule as train.

Nothing is overwritten: the cleaned records go to <split>.clean.jsonl.
Exit code is 1 when a *structural* problem remains (it does not fail just
because the cleaner had to drop sample-duplicate tests).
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
from dedup import jaccard_estimate, sketch  # noqa: E402

SPLITS = ("train", "valid", "test")


def load(out_dir: str, suffix: str = "") -> dict:
    data = {}
    for split in SPLITS:
        path = os.path.join(out_dir, f"{split}{suffix}.jsonl")
        if os.path.exists(path):
            data[split] = (path, list(read_jsonl(path)))
    return data


def check_ids(data: dict) -> list:
    problems = []
    owners = {}
    for split, (_path, recs) in data.items():
        for rec in recs:
            pid = rec["id"]
            if pid in owners and owners[pid] != split:
                problems.append(f"id {pid} appears in both {owners[pid]} and {split}")
            owners.setdefault(pid, split)
    return problems


def check_cross_split_statements(data: dict, threshold: float = 0.80) -> tuple:
    """(a) near-duplicate statements between train and valid/test."""
    if "train" not in data:
        return [], {}
    held = {}
    for split in ("valid", "test"):
        if split in data:
            for rec in data[split][1]:
                held[rec["id"]] = (split, sketch(rec.get("statement") or ""))
    problems = []
    worst = {}
    for rec in data["train"][1]:
        sk = sketch(rec.get("statement") or "")
        best, best_id = 0.0, None
        for hid, (hsplit, hsk) in held.items():
            score = jaccard_estimate(sk, hsk)
            if score > best:
                best, best_id = score, hid
        if best >= threshold:
            problems.append(
                f"train {rec['id']} is ~{best:.2f} similar to {best_id} in valid/test"
            )
        worst[rec["id"]] = round(best, 3)
    top = sorted(worst.items(), key=lambda kv: -kv[1])[:5]
    return problems, {"threshold": threshold, "held_out_docs": len(held),
                      "max_similarity_top5": top}


def check_reward_holdout(data: dict) -> list:
    """(b) reward_tests and holdout_tests must be disjoint."""
    problems = []
    for split, (_path, recs) in data.items():
        for rec in recs:
            overlap = {t["input"] for t in rec.get("reward_tests") or []} & {
                t["input"] for t in rec.get("holdout_tests") or []
            }
            if overlap:
                problems.append(f"{split} {rec['id']}: {len(overlap)} shared reward/holdout inputs")
    return problems


def clean_sample_overlap(data: dict, out_dir: str, suffix: str,
                         min_reward: int, min_holdout: int) -> tuple:
    """(c) remove sample inputs from reward/holdout and write cleaned files."""
    report = {}
    for split, (_path, recs) in data.items():
        touched = removed_tests = dropped = 0
        out_records = []
        for rec in recs:
            sample_inputs = {t["input"] for t in rec.get("sample_tests") or []}
            sample_inputs |= {t["input"].strip() for t in rec.get("sample_tests") or []}
            reward = [t for t in rec.get("reward_tests") or []
                      if t["input"] not in sample_inputs and t["input"].strip() not in sample_inputs]
            holdout = [t for t in rec.get("holdout_tests") or []
                       if t["input"] not in sample_inputs and t["input"].strip() not in sample_inputs]
            n_removed = (len(rec.get("reward_tests") or []) - len(reward)) + (
                len(rec.get("holdout_tests") or []) - len(holdout)
            )
            if n_removed:
                touched += 1
                removed_tests += n_removed
            enough = len(holdout) >= min_holdout and (
                len(reward) >= min_reward if split == "train" else True
            )
            if not enough:
                dropped += 1
                continue
            if n_removed:
                notes = list(rec.get("filter_notes") or [])
                notes.append(f"removed_sample_dup_tests:{n_removed}")
                rec = {**rec, "filter_notes": notes}
            rec = {**rec, "reward_tests": reward, "holdout_tests": holdout,
                   "n_tests": len(rec.get("sample_tests") or []) + len(reward) + len(holdout)}
            out_records.append(rec)

        out_path = os.path.join(out_dir, f"{split}{suffix}.jsonl")
        with open(out_path, "w", encoding="utf-8") as fh:
            for rec in out_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        report[split] = {
            "input": len(recs),
            "output": len(out_records),
            "problems_with_removed_tests": touched,
            "removed_tests": removed_tests,
            "dropped_after_removal": dropped,
            "path": out_path,
        }
    return report, report


def composition(data: dict) -> dict:
    """(d) how each split's evaluation tests are built."""
    out = {}
    for split, (_path, recs) in data.items():
        reward_src = collections.Counter()
        holdout_src = collections.Counter()
        reward_sizes, holdout_sizes, sample_sizes = [], [], []
        for rec in recs:
            for t in rec.get("reward_tests") or []:
                reward_src[t.get("source")] += 1
            for t in rec.get("holdout_tests") or []:
                holdout_src[t.get("source")] += 1
            reward_sizes.append(len(rec.get("reward_tests") or []))
            holdout_sizes.append(len(rec.get("holdout_tests") or []))
            sample_sizes.append(len(rec.get("sample_tests") or []))

        def agg(values):
            if not values:
                return None
            values = sorted(values)
            return {"min": values[0], "p50": values[len(values) // 2],
                    "max": values[-1], "mean": round(sum(values) / len(values), 2)}

        out[split] = {
            "problems": len(recs),
            "reward_tests_source": dict(reward_src),
            "holdout_tests_source": dict(holdout_src),
            "reward_per_problem": agg(reward_sizes),
            "holdout_per_problem": agg(holdout_sizes),
            "sample_per_problem": agg(sample_sizes),
            "uses_reward_split": split == "train",
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--write-clean", action="store_true",
                    help="write <split>.clean.jsonl (never overwrites inputs)")
    ap.add_argument("--clean-suffix", default=".clean")
    ap.add_argument("--min-reward", type=int, default=1)
    ap.add_argument("--min-holdout", type=int, default=1)
    ap.add_argument("--jaccard", type=float, default=0.80)
    ap.add_argument("--report", default=os.path.join(HERE, "..", "docs", "validation-report.json"))
    args = ap.parse_args()

    data = load(args.out_dir)
    if not data:
        raise SystemExit(f"no *.jsonl under {args.out_dir}")

    problems = []
    problems += check_ids(data)
    cross_problems, cross_stats = check_cross_split_statements(data, args.jaccard)
    problems += cross_problems
    problems += check_reward_holdout(data)

    comp = composition(data)
    print("== composition ==")
    for split, info in comp.items():
        print(f"  [{split}] problems={info['problems']} "
              f"reward={info['reward_tests_source']} holdout={info['holdout_tests_source']}")
        print(f"           reward/prob={info['reward_per_problem']} holdout/prob={info['holdout_per_problem']}")

    print("\n== cross-split similarity ==")
    print(f"  held-out docs: {cross_stats.get('held_out_docs')}, threshold: {cross_stats.get('threshold')}")
    print(f"  top-5 max similarity: {cross_stats.get('max_similarity_top5')}")
    print(f"  violations: {len(cross_problems)}")

    clean_report = {}
    if args.write_clean:
        clean_report, _ = clean_sample_overlap(
            data, args.out_dir, args.clean_suffix, args.min_reward, args.min_holdout
        )
        print("\n== sample-overlap cleaning ==")
        for split, info in clean_report.items():
            print(f"  [{split}] in={info['input']} out={info['output']} "
                  f"problems_touched={info['problems_with_removed_tests']} "
                  f"tests_removed={info['removed_tests']} dropped={info['dropped_after_removal']}")
            print(f"           -> {info['path']}")

    print("\n== structural problems ==")
    if problems:
        for p in problems[:30]:
            print("  -", p)
        if len(problems) > 30:
            print(f"  ... and {len(problems) - 30} more")
    else:
        print("  none")

    payload = {
        "out_dir": os.path.abspath(args.out_dir),
        "composition": comp,
        "cross_split": cross_stats,
        "structural_problems": problems,
        "cleaning": clean_report,
    }
    path = os.path.abspath(args.report)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"\nreport: {path}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())