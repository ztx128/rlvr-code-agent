"""Sampling-only probe: does temperature explain the zero-reward GRPO run?

No training, no API. Same 60 problems as the GRPO probe (same seed / rating
filter), three rollout settings, 4 samples each, reward = passed/total on
reward_tests.

    python eval/grpo_sampling_probe.py --limit 60
    python eval/grpo_sampling_probe.py --limit 3        # timing smoke

Writes runs/p6_sampling_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import tools  # noqa: E402
from agent.extract import extract_code  # noqa: E402
from agent.prompting import single_turn_prompt  # noqa: E402

BUCKET = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
OUT = os.path.join(PROJECT_ROOT, "runs", "p6_sampling_probe.json")

CONFIGS = [("temp0.9", 0.9), ("temp0.2", 0.2), ("greedy", 0.0)]


def load_prompts(n: int, seed: int, rating_min: int, rating_max: int):
    import random
    rows = [json.loads(line) for line in open(BUCKET, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if rating_min <= (r.get("rating") or 0) <= rating_max]
    random.Random(seed).shuffle(rows)
    picked = rows[:n]
    return [{"id": r["id"], "rating": r.get("rating"),
             "prompt": single_turn_prompt(r["statement"], r.get("sample_tests") or []),
             "tests": r.get("reward_tests") or r.get("holdout_tests") or []} for r in picked]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rating-min", type=int, default=800)
    ap.add_argument("--rating-max", type=int, default=999)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa").eval()

    prompts = load_prompts(args.limit, args.seed, args.rating_min, args.rating_max)
    print(f"problems={len(prompts)} group={args.group} max_new={args.max_new} "
          f"seed={args.seed} range={args.rating_min}-{args.rating_max}", flush=True)

    def ids_of(text: str) -> List[int]:
        templated = tok.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=True, add_generation_prompt=True)
        if isinstance(templated, str):
            return tok(templated, add_special_tokens=False)["input_ids"]
        if hasattr(templated, "keys"):
            return list(templated["input_ids"])
        return list(templated)

    results: Dict[str, Dict[str, Any]] = {}
    started = time.perf_counter()
    for name, temp in CONFIGS:
        samples: List[Dict[str, Any]] = []
        per_problem: List[Dict[str, Any]] = []
        for i, item in enumerate(prompts, 1):
            ids = ids_of(item["prompt"])
            x = torch.tensor([ids], device="cuda").repeat(args.group, 1)
            with torch.no_grad():
                out = model.generate(
                    input_ids=x, attention_mask=torch.ones_like(x),
                    max_new_tokens=args.max_new,
                    do_sample=temp > 0,
                    temperature=temp if temp > 0 else None,
                    top_p=0.95 if temp > 0 else None,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            rewards, lengths = [], []
            for row in out:
                new = row[len(ids):].tolist()
                text = tok.decode(new, skip_special_tokens=True)
                code = extract_code(text, "python")
                reward = 0.0
                if code.strip():
                    try:
                        res = tools.judge(code, item["tests"], "python", 2.0, 256)
                        reward = res.get("passed", 0) / max(1, res.get("total") or 1)
                    except Exception:  # noqa: BLE001 - flaky sandbox must not kill the probe
                        reward = 0.0
                rewards.append(reward)
                lengths.append(len(new))
                samples.append({"id": item["id"], "reward": reward, "len": len(new)})
            per_problem.append({"id": item["id"], "rating": item["rating"],
                                "rewards": rewards, "pass4": max(rewards) >= 0.999})
            if i % 10 == 0 or i == len(prompts):
                n_ac = sum(1 for s in samples if s["reward"] >= 0.999)
                print(f"[{name}] {i}/{len(prompts)}  sample_AC={n_ac}/{len(samples)}  "
                      f"elapsed={time.perf_counter() - started:.0f}s", flush=True)
        n = len(samples)
        results[name] = {
            "temperature": temp,
            "n_samples": n,
            "ac_samples": sum(1 for s in samples if s["reward"] >= 0.999),
            "ac_rate": round(100.0 * sum(1 for s in samples if s["reward"] >= 0.999) / max(1, n), 2),
            "mean_reward": round(sum(s["reward"] for s in samples) / max(1, n), 4),
            "nonzero_samples": sum(1 for s in samples if s["reward"] > 0),
            "mean_len": round(sum(s["len"] for s in samples) / max(1, n), 1),
            "pass4": sum(1 for p in per_problem if p["pass4"]),
            "pass4_rate": round(100.0 * sum(1 for p in per_problem if p["pass4"]) / max(1, len(per_problem)), 2),
            "per_problem": per_problem,
        }
        del model  # keep one model alive only
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, device_map={"": 0},
            attn_implementation="sdpa").eval()

    summary = {"model": args.model, "seed": args.seed, "limit": len(prompts),
               "group": args.group, "max_new": args.max_new,
               "rating_range": [args.rating_min, args.rating_max],
               "wall_seconds": round(time.perf_counter() - started, 1),
               "configs": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 66)
    print(f"{'config':9s} {'samples':>8s} {'AC rate':>8s} {'nonzero':>8s} {'pass@4':>7s} {'len':>6s}")
    for name, _ in CONFIGS:
        r = results[name]
        print(f"{name:9s} {r['n_samples']:>8d} {r['ac_rate']:>7.2f}% {r['nonzero_samples']:>8d} "
              f"{r['pass4']:>3d}/{len(r['per_problem']):<3d} {r['mean_len']:>6.0f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())