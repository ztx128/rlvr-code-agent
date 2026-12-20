"""Train-set recall: can the SFT model solve problems it was trained on?

Samples 20 rows from the 657 that the training run actually used (same tokenizer
filter, max_seq_len=1536), asks the model with the single-turn prompt, and
judges on `reward_tests` — the same criterion used when the data was built
(not "does the code run").

    python eval/p6_train_recall.py --n 20 --seed 7

Writes runs/p6_pilot_train_recall.json.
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
POOL = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
OUT = os.path.join(PROJECT_ROOT, "runs", "p6_pilot_train_recall.json")


def latest_adapter() -> str:
    dirs = [d for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "sft_lora_*")))
            if os.path.exists(os.path.join(d, "adapter_config.json"))]
    if not dirs:
        raise SystemExit("no adapter under outputs/")
    return dirs[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    adapter = args.adapter or latest_adapter()

    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in open(SFT, encoding="utf-8") if line.strip()]

    def fits(row: Dict[str, Any]) -> bool:
        templated = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                            tokenize=True, add_generation_prompt=True)
        if isinstance(templated, str):
            prompt_ids = tok(templated, add_special_tokens=False)["input_ids"]
        elif hasattr(templated, "keys"):
            prompt_ids = list(templated["input_ids"])
        else:
            prompt_ids = list(templated)
        answer = tok(row["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        return len(prompt_ids) + len(answer) <= args.max_seq_len

    usable = [r for r in rows if fits(r)]
    print(f"dataset={len(rows)} used_in_training={len(usable)}", flush=True)

    picked = random.Random(args.seed).sample(usable, min(args.n, len(usable)))
    picked.sort(key=lambda r: r["id"])
    ids = [r["id"] for r in picked]
    print(f"sampled n={len(ids)} seed={args.seed}\nids={ids}", flush=True)

    pool = {rec["id"]: rec for rec in
            (json.loads(line) for line in open(POOL, encoding="utf-8") if line.strip())}
    missing = [i for i in ids if i not in pool]
    if missing:
        raise SystemExit(f"ids missing from pool: {missing}")

    client = HFLocalClient(args.model, adapter, max_new_tokens=args.max_new_tokens)
    cfg = AgentConfig(max_iter=3, enable_reflect=True, enable_stress=False)

    # resume: keep whatever an interrupted run already finished
    out_rows: List[Dict[str, Any]] = []
    done = set()
    if os.path.exists(args.out):
        try:
            previous = json.load(open(args.out, encoding="utf-8"))
            out_rows = previous.get("rows", [])
            done = {r["id"] for r in out_rows}
            print(f"resume: {len(done)} rows already done", flush=True)
        except Exception:  # noqa: BLE001
            out_rows, done = [], set()

    def flush() -> None:
        passed_now = sum(1 for r in out_rows if r.get("passed_eval"))
        payload = {
            "kind": "train_recall", "split": "train", "seed": args.seed,
            "n": len(out_rows), "dataset_rows": len(rows),
            "used_in_training": len(usable), "ids": ids,
            "adapter": os.path.relpath(adapter, PROJECT_ROOT),
            "judged_on": "reward_tests", "pipeline": "single_turn",
            "passed": passed_now,
            "pass_rate": round(100.0 * passed_now / len(out_rows), 1) if out_rows else 0.0,
            "avg_iterations": round(sum(r["iterations"] for r in out_rows) / len(out_rows), 2) if out_rows else 0,
            "client": client.summary(), "rows": out_rows,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        return payload

    started = time.perf_counter()
    for i, pid in enumerate(ids, 1):
        if pid in done:
            print(f"[{i}/{len(ids)}] {pid} skipped (done)", flush=True)
            continue
        rec = pool[pid]
        try:
            out = R.evaluate_one(rec, client, cfg, eval_tests="reward", pipeline="single_turn")
            row = out["row"]
        except Exception as exc:  # noqa: BLE001 - one judge failure must not kill the batch
            row = R._error_row(rec, exc)
            print(f"[{i}/{len(ids)}] {pid} ERROR {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        row["id"] = pid
        out_rows.append(row)
        flush()
        print(f"[{i}/{len(ids)}] {pid} rating={row.get('rating')} "
              f"eval={row['eval_verdict']} ({row['eval_passed']}/{row['eval_total']}) "
              f"iters={row['iterations']} {row['elapsed_s']}s", flush=True)

    wall = time.perf_counter() - started
    summary = flush()
    summary["wall_seconds"] = round(wall, 1)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    passed = summary["passed"]
    print("\n" + "=" * 60)
    print(f"train-set recall: {passed}/{len(out_rows)} = {summary['pass_rate']}%")
    print(f"avg iterations: {summary['avg_iterations']}  wall: {summary['wall_seconds']}s")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())