"""LoRA SFT for Qwen2.5-Coder-1.5B-Instruct on the P5 rejection-sampling data.

Data contract (docs/sft-manifest.json)
--------------------------------------
    train : data/processed/sft/sft_single_turn.jsonl   689 rows, ALL of them used
    eval  : dev (200) + test (130)                      never seen in training
    no validation split is carved out of the SFT file; dev is the only
    model-selection set.

The script asserts the invariants before touching the GPU:
  * the file has the expected sha256 (unless --allow-sha-change)
  * the number of rows matches the manifest
  * no training id appears in dev/test

    python train/sft.py --smoke 32 --steps 20
    python train/sft.py                     # 689 rows x 3 epochs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
JSON_DIR = os.path.join(PROJECT_ROOT, "docs")
for _p in (PROJECT_ROOT,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA = os.path.join(PROJECT_ROOT, "data", "processed", "sft", "sft_single_turn.jsonl")
MANIFEST = os.path.join(PROJECT_ROOT, "docs", "sft-manifest.json")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
META_OUT = os.path.join(PROJECT_ROOT, "docs", "sft-train.json")

DEFAULTS: Dict[str, Any] = {
    "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "lr": 1.0e-4,
    "epochs": 3,
    "batch": 1,
    "grad_accum": 8,
    "max_seq_len": 1536,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "seed": 42,
    "dtype": "fp16",
    "load_4bit": False,
    "save_every": 2,
    "init_adapter": "",
    "max_grad_norm": 1.0,
}
CONFIG_FILE = os.path.join(HERE, "configs", "sft_lora.yaml")


# --------------------------------------------------------------------------
# config / data
# --------------------------------------------------------------------------
def load_config(path: str = CONFIG_FILE) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if not os.path.exists(path):
        return cfg
    text = open(path, encoding="utf-8").read()
    try:
        import yaml  # noqa: PLC0415
        cfg.update(yaml.safe_load(text) or {})
    except Exception:  # noqa: BLE001 - yaml is optional
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if not value:
                continue
            try:
                cfg[key] = int(value)
            except ValueError:
                try:
                    cfg[key] = float(value)
                except ValueError:
                    cfg[key] = value
    return cfg


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: str = DATA) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def assert_contract(rows: List[Dict[str, Any]], allow_sha_change: bool = False) -> Dict[str, Any]:
    """The manifest is the contract; fail loudly if the data moved under it."""
    if not os.path.exists(MANIFEST):
        print("!! docs/sft-manifest.json missing; skipping manifest checks")
        return {}
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    train = manifest.get("train", {})
    if not allow_sha_change and train.get("sha256"):
        actual = sha256(DATA)
        if actual != train["sha256"]:
            raise SystemExit(f"sha256 mismatch: manifest {train['sha256'][:12]} != file {actual[:12]}; "
                             f"pass --allow-sha-change if the data was rebuilt on purpose")
    if train.get("lines") and len(rows) != train["lines"]:
        raise SystemExit(f"row count mismatch: manifest {train['lines']} != file {len(rows)}")

    from agent import run_one as R  # noqa: PLC0415 - heavy import, only needed here
    eval_ids = set()
    for split in ("dev", "test"):
        eval_ids |= {r["id"] for r in R.load_records(split)}
    train_ids = {r["id"] for r in rows}
    overlap = eval_ids & train_ids
    if overlap:
        raise SystemExit(f"leak: {len(overlap)} training ids appear in dev/test: {sorted(overlap)[:5]}")
    return manifest


# --------------------------------------------------------------------------
# tokenisation
# --------------------------------------------------------------------------
def encode_example(tokenizer, row: Dict[str, Any], max_seq_len: int) -> Optional[Dict[str, List[int]]]:
    """prompt tokens get label -100; only the answer contributes to the loss."""
    messages = [{"role": "user", "content": row["prompt"]}]
    templated = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    # transformers 5 returns a string even with tokenize=True in some versions
    if isinstance(templated, str):
        prompt_ids = tokenizer(templated, add_special_tokens=False)["input_ids"]
    elif hasattr(templated, "keys"):
        prompt_ids = list(templated["input_ids"])
    else:
        prompt_ids = list(templated)
    answer_ids = tokenizer(row["completion"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = list(prompt_ids) + list(answer_ids)
    if len(input_ids) > max_seq_len:
        # never truncate the answer: a cut-off solution is worse than no sample
        return None
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return {"input_ids": input_ids, "labels": labels,
            "n_prompt": len(prompt_ids), "n_answer": len(answer_ids),
            "n_total": len(input_ids), "n_answer_kept": len(answer_ids)}


def collate(batch: List[Dict[str, List[int]]], pad_token_id: int) -> Dict[str, Any]:
    import torch  # noqa: PLC0415

    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_token_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "n_answer": [len(b["labels"]) - sum(1 for x in b["labels"] if x == -100) for b in batch],
    }


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def build_model(cfg: Dict[str, Any]):
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    choice = str(cfg.get("dtype", "auto")).lower()
    if choice == "fp32":
        dtype = torch.float32
    elif choice == "fp16":
        dtype = torch.float16
    elif choice == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = dict(device_map={"": 0}, trust_remote_code=True, attn_implementation="sdpa")
    if cfg.get("load_4bit"):
        from transformers import BitsAndBytesConfig  # noqa: PLC0415
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, **kwargs)
    except TypeError:                       # older transformers
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=dtype, **kwargs)
    if cfg.get("load_4bit"):
        from peft import prepare_model_for_kbit_training  # noqa: PLC0415
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if not cfg.get("load_4bit"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if cfg.get("init_adapter"):
        from peft import PeftModel  # noqa: PLC0415
        model = PeftModel.from_pretrained(model, cfg["init_adapter"], is_trainable=True)
        model.print_trainable_parameters()
        return model, tokenizer, dtype

    lora = LoraConfig(
        r=int(cfg["lora_rank"]), lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]), bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer, dtype


def _length_stats(encs: List[Dict[str, int]]) -> Dict[str, Any]:
    def block(key: str) -> Dict[str, float]:
        vals = sorted(e[key] for e in encs)
        if not vals:
            return {"n": 0}
        return {"mean": round(sum(vals) / len(vals), 1),
                "median": vals[len(vals) // 2],
                "p90": vals[min(len(vals) - 1, int(0.9 * len(vals)))],
                "max": vals[-1]}
    return {"prompt": block("n_prompt"), "answer": block("n_answer"),
            "total": block("n_total")}


def train(cfg: Dict[str, Any], rows: List[Dict[str, Any]], *, smoke: int = 0,
          steps: int = 0, out_dir: Optional[str] = None) -> Dict[str, Any]:
    import torch  # noqa: PLC0415

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    model, tokenizer, dtype = build_model(cfg)
    examples = []
    lengths = []
    skipped = 0
    for row in rows:
        enc = encode_example(tokenizer, row, int(cfg["max_seq_len"]))
        if enc is None:
            skipped += 1
        else:
            examples.append(enc)
            lengths.append(enc)
    if smoke:
        examples = examples[:smoke]
    print(f"examples={len(examples)} skipped_too_long={skipped}")

    device = torch.device("cuda")
    # the model was loaded with device_map={"": 0}; an extra .to(cuda) on top of
    # accelerate hooks can silently duplicate weights
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(cfg["lr"]),
                                  weight_decay=float(cfg["weight_decay"]))
    batch_size, accum = int(cfg["batch"]), int(cfg["grad_accum"])
    steps_per_epoch = math.ceil(len(examples) / (batch_size * accum))
    total_steps = steps_per_epoch * int(cfg["epochs"]) if not steps else steps
    warmup = max(1, int(total_steps * float(cfg["warmup_ratio"])))

    def lr_at(step: int) -> float:
        if step < warmup:
            return float(cfg["lr"]) * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return float(cfg["lr"]) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    run_dir = out_dir or os.path.join(
        OUT_ROOT, f"sft_lora_r{cfg['lora_rank']}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    epochs = int(cfg["epochs"])
    save_every = max(1, int(cfg.get("save_every", 2)))
    checkpoints: List[str] = []

    def save_checkpoint(tag: str) -> str:
        target = os.path.join(run_dir, tag)
        os.makedirs(target, exist_ok=True)
        model.save_pretrained(target)
        tokenizer.save_pretrained(target)
        rel = os.path.relpath(target, PROJECT_ROOT)
        checkpoints.append(rel)
        print(f"saved checkpoint {tag} -> {rel}", flush=True)
        return rel

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    history: List[Dict[str, float]] = []
    epoch_history: List[Dict[str, Any]] = []
    step = 0
    micro = 0
    running = 0.0
    epoch_loss = 0.0
    epoch_micro = 0
    order = list(range(len(examples)))
    epoch = 0
    while step < total_steps:
        epoch += 1
        epoch_loss = 0.0
        epoch_micro = 0
        random.shuffle(order)
        for start in range(0, len(order), batch_size):
            if step >= total_steps:
                break
            raw = collate([examples[i] for i in order[start:start + batch_size]], tokenizer.pad_token_id)
            n_answer = raw.pop("n_answer")
            batch = {k: v.to(device) for k, v in raw.items()}
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            if batch_size == 1:
                # Only the answer tokens need logits (seq x vocab is the biggest
                # tensor). logits[t] predicts token t+1, so keep one extra
                # position and drop it, exactly like the built-in shifted loss:
                #   logits[L-n-1 : L-1]  vs  labels[L-n : L]
                n_ans = max(1, n_answer[0])
                keep = min(int(cfg["max_seq_len"]), n_ans + 1)
                out = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"], logits_to_keep=keep)
                logits = out.logits[0][: keep - 1].float()
                labels = batch["labels"][0, -(keep - 1):]
                loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-100)
            else:
                loss = model(**batch).loss
            loss = loss / accum
            loss.backward()
            running += float(loss.detach()) * accum
            epoch_loss += float(loss.detach()) * accum
            epoch_micro += 1
            del out, loss
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg["max_grad_norm"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total_steps:
                    avg = running / micro
                    peak = torch.cuda.max_memory_allocated() / 2 ** 30
                    print(f"step {step}/{total_steps} loss={avg:.4f} "
                          f"lr={lr_at(step):.2e} peak={peak:.2f}GiB", flush=True)
                    history.append({"step": step, "loss": round(avg, 4), "lr": lr_at(step),
                                    "peak_gib": round(peak, 2)})
                    running, micro = 0.0, 0
        if epoch_micro:
            avg_epoch = epoch_loss / epoch_micro
            entry = {"epoch": epoch, "step": step, "loss": round(avg_epoch, 4),
                     "lr": lr_at(max(1, step))}
            epoch_history.append(entry)
            print(f"epoch {epoch}/{epochs}: loss={avg_epoch:.4f} "
                  f"lr={lr_at(max(1, step)):.2e} step={step}/{total_steps}", flush=True)
        if steps:                       # smoke mode: one epoch is enough
            break
        if epoch >= epochs:
            break
        if epoch % save_every == 0:
            save_checkpoint(f"ep{epoch}")

    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 30

    out_dir = run_dir
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    meta = {
        "model": cfg["model"],
        "out_dir": os.path.relpath(out_dir, PROJECT_ROOT),
        "n_examples": len(examples),
        "skipped_too_long": skipped,
        "epochs": int(cfg["epochs"]),
        "steps": step,
        "batch": batch_size,
        "grad_accum": accum,
        "max_seq_len": int(cfg["max_seq_len"]),
        "lora": {"r": int(cfg["lora_rank"]), "alpha": int(cfg["lora_alpha"]),
                 "dropout": float(cfg["lora_dropout"]),
                 "trainable_params": int(sum(p.numel() for p in trainable))},
        "lr": float(cfg["lr"]),
        "wall_seconds": round(wall, 1),
        "seconds_per_step": round(wall / max(1, step), 2),
        "peak_alloc_gib": round(peak_alloc, 2),
        "peak_reserved_gib": round(peak_reserved, 2),
        "dtype": str(cfg.get("dtype", "auto")),
        "gpu": torch.cuda.get_device_name(0),
        "token_lengths": _length_stats(lengths),
        "smoke": bool(smoke or steps),
        "history": history[-40:],
        "epoch_history": epoch_history,
        "checkpoints": checkpoints,
        "init_adapter": cfg.get("init_adapter") or None,
        "save_every": save_every,
    }
    os.makedirs(JSON_DIR, exist_ok=True)
    with open(META_OUT, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG_FILE)
    ap.add_argument("--smoke", type=int, default=0, help="only N examples")
    ap.add_argument("--steps", type=int, default=0, help="stop after N optimizer steps")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=0)
    ap.add_argument("--dtype", default="", choices=["", "auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--load-4bit", action="store_const", const=True, default=None)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--allow-sha-change", action="store_true")
    ap.add_argument("--data", default="", help="alternative jsonl (default: the 689 single-turn set)")
    ap.add_argument("--skip-contract", action="store_true",
                    help="skip the manifest sha/lines/leak checks (needed for derived datasets)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key, value in (("epochs", args.epochs), ("lr", args.lr), ("lora_rank", args.rank),
                       ("batch", args.batch), ("grad_accum", args.grad_accum),
                       ("max_seq_len", args.max_seq_len), ("dtype", args.dtype)):
        if value:
            cfg[key] = value
    if args.load_4bit is not None:
        cfg["load_4bit"] = args.load_4bit
    if args.save_every:
        cfg["save_every"] = args.save_every
    if args.init_adapter:
        cfg["init_adapter"] = args.init_adapter

    data_path = args.data or DATA
    rows = load_rows(data_path)
    if args.skip_contract:
        manifest = {}
        print(f"rows={len(rows)} (contract checks skipped for {data_path})")
    else:
        manifest = assert_contract(rows, allow_sha_change=args.allow_sha_change)
        print(f"rows={len(rows)} manifest_rows={manifest.get('train', {}).get('lines')} "
              f"sha_ok={manifest.get('train', {}).get('sha256', '')[:12]}")

    meta = train(cfg, rows, smoke=args.smoke, steps=args.steps, out_dir=args.out_dir or None)
    print(json.dumps({k: meta[k] for k in ("out_dir", "n_examples", "steps", "wall_seconds",
                                          "seconds_per_step", "peak_alloc_gib",
                                          "peak_reserved_gib", "lora")}, ensure_ascii=False, indent=2))
    print(f"wrote {META_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())