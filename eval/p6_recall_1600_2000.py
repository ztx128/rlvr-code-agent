#!/usr/bin/env python3
"""Recall / zero-shot probe for the 1600-2000 rating range (local GPU, no API cost).

Two groups, same protocol as the P6 train-recall test (single_turn pipeline,
`reward_tests` judging, up to 3 attempts):

  sft1600      problems rated exactly 1600 that the SFT model was trained on
               (94 of the 689 SFT rows; the top edge of its training range)
  other_rated  problems rated 1700-1999 from the train split's other_rated
               bucket (optional_other_rated.jsonl); the SFT model never saw
               these (0 of them are in the SFT set) -> zero-shot

    python eval/p6_recall_1600_2000.py --groups sft1600 other_rated --n 20 --seed 7
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent.graph import AgentConfig  # noqa: E402
from agent.hf_client import HFLocalClient  # noqa: E402

SFT = os.path.join(PROJECT_ROOT, "data", "processed", "sft", "sft_single_turn.jsonl")
GRPO = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
OTHER = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "optional_other_rated.jsonl")


def latest_adapter() -> str:
    dirs = [d for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "sft_lora_*")))
            if os.path.exists(os.path.join(d, "adapter_config.json"))]
    if not dirs:
        raise SystemExit("no adapter under outputs/")
    return dirs[-1]


def load_rows(path: str) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def fits(tok, row: Dict[str, Any], max_len: int) -> bool:
    templated = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                        tokenize=True, add_generation_prompt=True)
    prompt_ids = (tok(templated, add_special_tokens=False)["input_ids"]
                  if isinstance(templated, str)
                  else (list(templated["input_ids"]) if hasattr(templated, "keys") else list(templated)))
    answer = tok(row["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    return len(prompt_ids) + len(answer) <= max_len


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["sft1600", "other_rated"],
                    choices=["sft1600", "other_rated"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--max-iter", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "runs"))
    args = ap.parse_args()

    adapter = args.adapter or latest_adapter()
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(args.model)

    sft = load_rows(SFT)
    grpo_by_id = {r["id"]: r for r in load_rows(GRPO)}
    other = load_rows(OTHER)

    pools: Dict[str, List[Dict[str, Any]]] = {}
    if "sft1600" in args.groups:
        usable = [r for r in sft if fits(tok, r, args.max_seq_len)]
        sft1600 = [r for r in usable if r.get("rating") == 1600]
        pools["sft1600"] = [grpo_by_id[r["id"]] for r in sft1600 if r["id"] in grpo_by_id]
    if "other_rated" in args.groups:
        pools["other_rated"] = [r for r in other
                                if isinstance(r.get("rating"), (int, float))
                                and 1600 <= r["rating"] < 2000]

    client = HFLocalClient(args.model, adapter, max_new_tokens=args.max_new_tokens)
    cfg = AgentConfig(max_iter=args.max_iter, enable_reflect=True, enable_stress=False)

    for group, pool in pools.items():
        picked = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
        picked.sort(key=lambda r: r["id"])
        ids = [r["id"] for r in picked]
        print(f"\n=== group={group} pool={len(pool)} sampled={len(ids)} seed={args.seed} ===", flush=True)
        print("ids:", ids, flush=True)

        rows: List[Dict[str, Any]] = []
        started = time.perf_counter()
        for i, rec in enumerate(picked, 1):
            try:
                out = R.evaluate_one(rec, client, cfg, eval_tests="reward", pipeline="single_turn")
                row = out["row"]
            except Exception as exc:  # noqa: BLE001
                row = R._error_row(rec, exc)
            row["id"] = rec["id"]
            rows.append(row)
            print(f"[{i}/{len(ids)}] {rec['id']} rating={rec.get('rating')} "
                  f"eval={row['eval_verdict']} ({row['eval_passed']}/{row['eval_total']}) "
                  f"iters={row['iterations']} {row['elapsed_s']}s", flush=True)
        wall = time.perf_counter() - started
        passed = sum(1 for r in rows if r["passed_eval"])
        verdicts: Dict[str, int] = {}
        for r in rows:
            verdicts[r["eval_verdict"]] = verdicts.get(r["eval_verdict"], 0) + 1
        summary = {
            "kind": "train_recall", "group": group, "seed": args.seed,
            "n": len(rows), "pool": len(pool), "ids": ids,
            "adapter": os.path.relpath(adapter, PROJECT_ROOT),
            "judged_on": "reward_tests", "pipeline": "single_turn",
            "passed": passed,
            "pass_rate": round(100.0 * passed / len(rows), 1) if rows else 0.0,
            "verdicts": verdicts,
            "avg_iterations": round(sum(r["iterations"] for r in rows) / len(rows), 2) if rows else 0,
            "wall_seconds": round(wall, 1),
            "client": client.summary(),
            "rows": rows,
        }
        out_path = os.path.join(args.out_dir, f"p6_recall_1600_2000_{group}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print(f"RESULT {group}: {passed}/{len(rows)} = {summary['pass_rate']}%  "
              f"verdicts={verdicts}  avg_iters={summary['avg_iterations']}  wall={summary['wall_seconds']}s", flush=True)
        print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())