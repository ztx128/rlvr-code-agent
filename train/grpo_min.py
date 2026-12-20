"""Minimal GRPO on the base model (no SFT adapter, reward from the local judge).

Deliberately small and self-contained so it fits in 8 GiB and stays readable:

    policy   = Qwen2.5-Coder-1.5B-Instruct + LoRA(r=16)
    reward   = sandbox judge on reward_tests -> passed/total in [0, 1]  (partial credit)
    advantage= (r - group_mean) / (group_std + eps)          # G samples per problem
    loss     = -mean(advantage * sum_logprob)                # REINFORCE with group baseline
    KL       = measured every --kl-every steps against the adapter-disabled model (no grad)

Why partial credit: with binary AC, roughly half the steps produce an all-zero group
(no advantage signal); passed/total keeps a gradient even when nothing is AC.

    python train/grpo_min.py --train-n 60 --steps 40

Writes runs/p6_grpo_min.json and outputs/grpo_min_<stamp>/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (PROJECT_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import tools  # noqa: E402
from agent.extract import extract_code  # noqa: E402
from agent.prompting import single_turn_prompt  # noqa: E402

BUCKET = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
OUT_JSON = os.path.join(PROJECT_ROOT, "runs", "p6_grpo_min.json")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")


def load_prompts(n: int, seed: int, rating_min: int = 0, rating_max: int = 10 ** 9) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in open(BUCKET, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if rating_min <= (r.get("rating") or 0) <= rating_max]
    if not rows:
        raise SystemExit("no problems in that rating range")
    random.Random(seed).shuffle(rows)
    picked = rows[:n]
    return [{
        "id": r["id"],
        "prompt": single_turn_prompt(r["statement"], r.get("sample_tests") or []),
        "tests": r.get("reward_tests") or r.get("holdout_tests") or [],
    } for r in picked]


def build(args):
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa",
        trust_remote_code=True)
    model.config.use_cache = True
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer, dtype


def encode(tokenizer, text: str) -> List[int]:
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    if isinstance(templated, str):
        return tokenizer(templated, add_special_tokens=False)["input_ids"]
    if hasattr(templated, "keys"):
        return list(templated["input_ids"])
    return list(templated)


def completion_logprobs(model, torch, prompt_ids: List[int], gen_ids: List[int]):
    """sum of per-token logprob of gen_ids under the current policy (with grad)."""
    import torch.nn.functional as F  # noqa: PLC0415

    full = torch.tensor([prompt_ids + gen_ids], device="cuda")
    mask = torch.ones_like(full)
    n = len(gen_ids)
    keep = min(full.shape[1], n + 1)
    out = model(input_ids=full, attention_mask=mask, logits_to_keep=keep)
    logits = out.logits[0][: keep - 1].float()
    labels = torch.tensor(gen_ids[-(keep - 1):], device="cuda")
    logp = F.log_softmax(logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    return logp.sum(), logp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--train-n", type=int, default=60)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--kl-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rating-min", type=int, default=0)
    ap.add_argument("--rating-max", type=int, default=10 ** 9)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    import torch  # noqa: PLC0415

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer, dtype = build(args)
    prompts = load_prompts(args.train_n, args.seed, args.rating_min, args.rating_max)
    print(f"train prompts={len(prompts)} steps={args.steps} group={args.group} "
          f"lr={args.lr} max_new={args.max_new}", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.0)
    model.train()

    history: List[Dict[str, float]] = []
    started = time.perf_counter()

    def judge(code: str, tests: List[Dict[str, str]]) -> float:
        if not code.strip() or not tests:
            return 0.0
        res = tools.judge(code, tests, "python", 2.0, 256)
        total = res.get("total") or len(tests)
        return float(res.get("passed", 0)) / max(1, total)

    def sample_batch(prompt: str):
        ids = encode(tokenizer, prompt)
        input_ids = torch.tensor([ids], device="cuda").repeat(args.group, 1)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new,
                do_sample=True, temperature=args.temp, top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gens = []
        for row in out:
            new = row[len(ids):].tolist()
            text = tokenizer.decode(new, skip_special_tokens=True)
            gens.append({"ids": new, "text": text})
        return ids, gens

    for step in range(1, args.steps + 1):
        item = prompts[(step - 1) % len(prompts)]
        prompt_ids, gens = sample_batch(item["prompt"])

        rewards, codes, lengths = [], [], []
        for g in gens:
            code = extract_code(g["text"], "python")
            rewards.append(judge(code, item["tests"]))
            codes.append(code)
            lengths.append(len(g["ids"]))

        r = torch.tensor(rewards, device="cuda")
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)

        optimizer.zero_grad(set_to_none=True)
        n_used = 0
        loss_value = 0.0
        for i, g in enumerate(gens):
            if not g["ids"]:
                continue
            lp_sum, _ = completion_logprobs(model, torch, prompt_ids, g["ids"])
            # backward per sample: only one graph is alive at a time
            (-adv[i] * lp_sum / max(1, len(gens))).backward()
            loss_value += float((-adv[i] * lp_sum).detach()) / max(1, len(gens))
            n_used += 1
            del lp_sum
        if n_used:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
        loss = torch.tensor(loss_value, device="cuda")

        entry = {
            "step": step,
            "prompt_id": item["id"],
            "reward_mean": round(float(r.mean()), 4),
            "reward_max": round(float(r.max()), 4),
            "ac_rate": round(sum(1 for x in rewards if x >= 0.999) / len(rewards), 3),
            "len_mean": round(sum(lengths) / len(lengths), 1),
            "loss": round(float(loss), 4) if torch.is_tensor(loss) else 0.0,
            "adv_abs_mean": round(float(adv.abs().mean()), 4),
        }

        if step % args.kl_every == 0:
            # KL(policy || base) on the first sample of this batch, no grad
            g = gens[0]
            if g["ids"]:
                with torch.no_grad():
                    lp_policy, _ = completion_logprobs(model, torch, prompt_ids, g["ids"])
                    with model.disable_adapter():
                        lp_base, _ = completion_logprobs(model, torch, prompt_ids, g["ids"])
                torch.cuda.empty_cache()
                entry["kl_per_token"] = round(float((lp_policy - lp_base) / max(1, len(g["ids"]))), 5)

        history.append(entry)
        if step % 5 == 0 or step == 1:
            print(f"step {step}/{args.steps} reward={entry['reward_mean']:.3f} "
                  f"ac={entry['ac_rate']:.2f} len={entry['len_mean']:.0f} "
                  f"loss={entry['loss']:.3f} "
                  f"kl={entry.get('kl_per_token', float('nan')):.4f}", flush=True)

    wall = time.perf_counter() - started
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, f"grpo_min_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "model": args.model,
        "adapter": os.path.relpath(out_dir, PROJECT_ROOT),
        "train_prompts": len(prompts),
        "steps": args.steps,
        "group": args.group,
        "lr": args.lr,
        "max_new": args.max_new,
        "temperature": args.temp,
        "wall_seconds": round(wall, 1),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        "history": history,
        "first5_reward": round(sum(h["reward_mean"] for h in history[:5]) / max(1, len(history[:5])), 4),
        "last5_reward": round(sum(h["reward_mean"] for h in history[-5:]) / max(1, len(history[-5:])), 4),
        "ac_rate_first5": round(sum(h["ac_rate"] for h in history[:5]) / max(1, len(history[:5])), 3),
        "ac_rate_last5": round(sum(h["ac_rate"] for h in history[-5:]) / max(1, len(history[-5:])), 3),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"\nreward first5={summary['first5_reward']} last5={summary['last5_reward']}  "
          f"ac first5={summary['ac_rate_first5']} last5={summary['ac_rate_last5']}")
    print(f"peak {summary['peak_alloc_gib']} GiB, wall {summary['wall_seconds']}s")
    print(f"adapter {summary['adapter']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())