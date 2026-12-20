"""Connectivity check for the SFT adapter: 3 dev problems, single-turn, judged.

Loads base + LoRA adapter locally (no API, no cost), asks each problem exactly
the prompt the model was trained on, extracts the code and judges it on the
problem's holdout tests.

    python eval/smoke_sft.py                 # 3 dev problems, seed 3
    python eval/smoke_sft.py --n 5 --split test
    python eval/smoke_sft.py --adapter outputs/sft_lora_r16_20261218-233206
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

OUT = os.path.join(PROJECT_ROOT, "runs", "smoke_sft.json")


def latest_adapter() -> str:
    dirs = [d for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "sft_lora_*")))
            if os.path.exists(os.path.join(d, "adapter_config.json"))]
    if not dirs:
        raise SystemExit("no adapter under outputs/; run scripts/run_sft.sh first")
    return dirs[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--no-adapter", action="store_true", help="base model control")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "valid"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--rating-min", type=int, default=0)
    ap.add_argument("--rating-max", type=int, default=10 ** 9)
    ap.add_argument("--out", default="", help="summary path (default runs/smoke_sft.json)")
    ap.add_argument("--tag", default="", help="label stored in the summary")
    args = ap.parse_args()

    adapter = "" if args.no_adapter else (args.adapter or latest_adapter())
    records = R.load_records(args.split)
    pool = [r for r in records if args.rating_min <= (r.get("rating") or 0) <= args.rating_max]
    print(f"rating filter {args.rating_min}-{args.rating_max}: pool={len(pool)}/{len(records)}")
    if not pool:
        raise SystemExit("no problems in that rating range")
    picked = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    print(f"model={args.model}\nadapter={adapter}\nsplit={args.split} n={len(picked)} seed={args.seed}",
          flush=True)

    client = HFLocalClient(args.model, adapter, max_new_tokens=args.max_new_tokens)
    cfg = AgentConfig(max_iter=3, enable_reflect=True, enable_stress=False)

    traces: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for i, rec in enumerate(picked, 1):
        out = R.evaluate_one(rec, client, cfg, eval_tests="holdout", pipeline="single_turn")
        row = out["row"]
        row["_code"] = out["trace"].get("final_code") or ""
        row["prompt_chars"] = len(out["trace"]["graph"][0]["prompt"]) if out["trace"].get("graph") else 0
        row["answer_chars"] = len(out["trace"]["graph"][0]["response"]) if out["trace"].get("graph") else 0
        rows.append(row)
        traces.append({"id": rec["id"], "trace": out["trace"], "code": row["_code"] if "_code" in row else None})
        first = out["trace"]["graph"][0].get("code") or ""
        print(f"[{i}/{len(picked)}] {row['id']} rating={row['rating']} "
              f"eval={row['eval_verdict']} ({row['eval_passed']}/{row['eval_total']}) "
              f"iters={row['iterations']} {row['elapsed_s']}s "
              f"tokens={row['usage']['prompt_tokens']}+{row['usage']['completion_tokens']}", flush=True)
        print("    code head:", first.splitlines()[0][:80] if first else "<no code>", flush=True)

    wall = time.perf_counter() - started
    passed = sum(1 for r in rows if r["passed_eval"])
    summary = {
        "tag": args.tag or ("base" if not adapter else "sft"),
        "seed": args.seed,
        "rating_min": args.rating_min,
        "rating_max": args.rating_max,
        "ids": [r["id"] for r in rows],
        "model": args.model,
        "adapter": os.path.relpath(adapter, PROJECT_ROOT) if adapter else "<base>",
        "split": args.split,
        "n": len(rows),
        "passed": passed,
        "pass_rate": round(100.0 * passed / len(rows), 1) if rows else 0.0,
        "avg_iterations": round(sum(r["iterations"] for r in rows) / len(rows), 2) if rows else 0,
        "wall_seconds": round(wall, 1),
        "client": client.summary(),
        "rows": rows,
    }
    out_path = args.out or OUT
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"pass: {passed}/{len(rows)} = {summary['pass_rate']}%")
    print(f"wall: {summary['wall_seconds']}s  avg_iters: {summary['avg_iterations']}")
    print(f"client: {json.dumps(summary['client'], ensure_ascii=False)}")
    raw_path = os.path.join(os.path.dirname(os.path.abspath(out_path)),
                            os.path.basename(out_path).replace(".json", "_traces.json"))
    with open(raw_path, "w", encoding="utf-8") as fh:
        json.dump(traces, fh, ensure_ascii=False, indent=2)
    print(f"wrote {out_path}")
    print(f"wrote {raw_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())