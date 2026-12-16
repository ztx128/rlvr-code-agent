#!/usr/bin/env python3
"""Build the unified jsonl dataset from CodeContests.

    # staged runs (see scripts/run_p2_stages.sh)
    python3 data/build.py --split train --target 200  --out-dir data/processed/stage200
    python3 data/build.py --split train --target 1000 --out-dir data/processed/stage1000
    python3 data/build.py --split train --target 3000 --out-dir data/processed

Pipeline per problem:
    bucket filter -> format filters -> test caps -> reference selection ->
    sandbox verification (one batch per reference) -> reward/holdout split.

Selection order: problems whose cf_rating is in 800-1600 are processed first;
only if the target is not reached do the remaining problems get a second pass.

Resumability: --shard-offset N continues at shard N, --append keeps existing
rows. Progress is written to <out-dir>/progress_<split>.json after every chunk,
so `tail -f` or `jq` can watch a long run without attaching to the process.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from common import (  # noqa: E402
    DIFFICULTY_NAMES,
    PROCESSED_DIR,
    SOURCE_NAMES,
    iter_rows,
    shard_paths,
    solution_pairs,
    struct_pairs,
)
from dedup import LeakIndex  # noqa: E402
from batch_verify import runnable, verify_refs_batched  # noqa: E402
from sandbox.judge import effective_time_limit  # noqa: E402

DEFAULT_TIME_LIMIT = 2.0
DEFAULT_MEM_MB = 256
PRIORITY_BUCKET = "800-1600"


def make_id(row: Dict) -> str:
    src = SOURCE_NAMES.get(row.get("source"), "UNKNOWN").lower()
    contest = row.get("cf_contest_id") or 0
    if contest:
        base = f"{src}_{contest}_{row.get('cf_index') or 'x'}"
    else:
        slug = "".join(ch if ch.isalnum() else "_" for ch in (row.get("name") or "noname").lower())[:40]
        base = f"{src}_{slug}"
    digest = zlib.crc32(((row.get("name") or "") + "|" + (row.get("description") or "")[:200]).encode("utf-8"))
    return f"{base}_{digest:08x}"


def rating_bucket(rating: int) -> str:
    if not rating:
        return "unrated"
    if 800 <= rating <= 1600:
        return "800-1600"
    return "other_rated"


def limits_of(row: Dict) -> tuple:
    tl = row.get("time_limit") or {}
    seconds = float(tl.get("seconds") or 0) + float(tl.get("nanos") or 0) / 1e9
    if seconds <= 0:
        seconds = DEFAULT_TIME_LIMIT
    seconds = max(0.5, min(3.0, seconds))
    mem = int(row.get("memory_limit_bytes") or 0)
    if mem <= 0:
        mem = DEFAULT_MEM_MB * 1024 * 1024
    mem_mb = int(max(64, min(1024, mem / (1024 * 1024))))
    return round(seconds, 3), mem_mb


def pick_references(row: Dict, want: int = 2) -> tuple:
    """At most *want* references, Python 3 first, then C++17."""
    sols = [s for s in solution_pairs(row.get("solutions")) if runnable(s)]
    py3 = [s for s in sols if s["lang"] == "PYTHON3"]
    cpp = [s for s in sols if s["lang"] == "CPP"]
    if len(py3) >= want:
        refs = py3[:want]
    elif py3 and cpp:
        refs = [py3[0], cpp[0]]
    elif len(cpp) >= want:
        refs = cpp[:want]
    elif py3:
        refs = py3[:1]
    elif cpp:
        refs = cpp[:1]
    else:
        refs = []
    notes = [f"refs={'+'.join(r['lang'] for r in refs)}" if refs else "refs=none"]
    return refs, notes


def _fits(test: Dict[str, str], max_in: int, max_out: int) -> bool:
    return (
        len(test["input"].encode("utf-8")) <= max_in
        and len(test["output"].encode("utf-8")) <= max_out
    )


def collect_tests(row: Dict, cfg, rng: random.Random) -> tuple:
    """Return (sample_tests, picked_eval_tests, notes, drop_reason)."""
    notes: List[str] = []
    public = struct_pairs(row.get("public_tests"))
    private = struct_pairs(row.get("private_tests"))
    generated = struct_pairs(row.get("generated_tests"))

    def keep(tests, label):
        kept, dropped = [], 0
        for t in tests:
            if _fits(t, cfg.max_input_bytes, cfg.max_output_bytes):
                kept.append(t)
            else:
                dropped += 1
        if dropped:
            notes.append(f"{label}_over_size_cap:{dropped}")
        return kept

    public = keep(public, "public")
    private = keep(private, "private")
    generated = keep(generated, "generated")

    sample = public[: cfg.public_cap]
    if len(public) > cfg.public_cap:
        notes.append(f"public_truncated:{len(public) - cfg.public_cap}")
    if not sample:
        return [], [], notes, "no_public_sample"

    # A hidden test whose input duplicates a public sample is free reward.
    public_inputs = {t["input"] for t in public}
    candidates: List[Dict[str, str]] = []
    seen_inputs = set(public_inputs)
    dup_public = dup_internal = 0
    for group, src in ((private, "official"), (generated, "synthetic")):
        for t in group:
            if t["input"] in public_inputs:
                dup_public += 1
                continue
            if t["input"] in seen_inputs:
                dup_internal += 1
                continue
            seen_inputs.add(t["input"])
            candidates.append({**t, "source": src})
    if dup_public:
        notes.append(f"eval_dup_of_sample:{dup_public}")
    if dup_internal:
        notes.append(f"eval_dup_internal:{dup_internal}")

    need = cfg.reward_max + cfg.holdout_max if cfg.split_allows_reward else cfg.holdout_max
    if len(candidates) < cfg.min_tests:
        return sample, [], notes, f"too_few_eval_tests:{len(candidates)}"

    official = [c for c in candidates if c["source"] == "official"]
    synthetic = [c for c in candidates if c["source"] == "synthetic"]
    rng.shuffle(official)
    rng.shuffle(synthetic)
    target = min(need, len(official) + len(synthetic))
    take_off = min(len(official), max(1, target // 2) if official else 0)
    take_syn = min(len(synthetic), target - take_off)
    if take_off + take_syn < target:
        take_off = min(len(official), target - take_syn)
    picked = official[:take_off] + synthetic[:take_syn]
    rng.shuffle(picked)
    dropped = len(official) + len(synthetic) - len(picked)
    if dropped:
        notes.append(f"eval_tests_truncated:{dropped}")
    return sample, picked, notes, None


def split_eval(candidates: List[Dict[str, str]], cfg, split: str) -> tuple:
    if split == "train":
        return candidates[: cfg.reward_max], candidates[cfg.reward_max: cfg.reward_max + cfg.holdout_max]
    return [], candidates[: cfg.holdout_max]


def process_row(row: Dict, cfg, split: str, leak_index: Optional[LeakIndex]) -> Dict:
    pid = make_id(row)
    rating = int(row.get("cf_rating") or 0)
    bucket = rating_bucket(rating)

    if cfg.bucket_filter == PRIORITY_BUCKET and bucket != PRIORITY_BUCKET:
        return {"status": "skipped"}
    if cfg.bucket_filter == "other" and bucket == PRIORITY_BUCKET:
        return {"status": "skipped"}

    description = (row.get("description") or "").strip()
    if len(description) < cfg.min_statement_chars:
        return {"status": "dropped", "id": pid, "reason": "statement_too_short", "bucket": bucket}

    if cfg.leak_check and leak_index is not None:
        score, other = leak_index.most_similar(description)
        if score >= cfg.jaccard:
            return {"status": "dropped", "id": pid, "reason": "leaks_into_holdout_split", "bucket": bucket,
                    "detail": {"jaccard": round(score, 3), "match": other}}

    if row.get("input_file") or row.get("output_file"):
        return {"status": "dropped", "id": pid, "reason": "uses_files_not_stdio", "bucket": bucket}

    rng = random.Random(zlib.crc32(pid.encode("utf-8")) ^ cfg.seed)
    sample, candidates, notes, drop = collect_tests(row, cfg, rng)
    if drop:
        return {"status": "dropped", "id": pid, "reason": drop, "bucket": bucket}

    refs, ref_notes = pick_references(row)
    notes.extend(ref_notes)
    if len(refs) < 2:
        return {"status": "dropped", "id": pid, "reason": f"insufficient_references:{len(refs)}", "bucket": bucket}

    time_limit_s, mem_limit_mb = limits_of(row)
    reward, holdout = split_eval(candidates, cfg, split)
    if split == "train" and (not reward or not holdout):
        return {"status": "dropped", "id": pid, "reason": "empty_reward_or_holdout", "bucket": bucket}

    if cfg.verify:
        all_tests = sample + reward + holdout
        ok, details = verify_refs_batched(refs, all_tests, time_limit_s, mem_limit_mb, cfg.float_tol)
        if not ok:
            failed = details[-1] if details else {}
            return {
                "status": "dropped", "id": pid, "reason": "reference_not_ac", "bucket": bucket,
                "detail": {
                    "verdict": failed.get("verdict"),
                    "ref_lang": failed.get("lang"),
                    "reason": (failed.get("reason") or failed.get("compile_error") or "")[:200],
                    "passed": failed.get("passed"),
                    "total": failed.get("total"),
                },
            }
        notes.append(f"verified_on:{len(all_tests)}_tests")
        slowest = 0.0
        for detail, ref in zip(details, refs):
            lang = "python" if ref["lang"] == "PYTHON3" else "cpp"
            budget_ms = effective_time_limit(lang, time_limit_s) * 1000.0
            ratio = detail["time_ms"] / budget_ms if budget_ms else 0.0
            slowest = max(slowest, ratio)
            if ratio > cfg.slow_ref_margin:
                return {
                    "status": "dropped", "id": pid, "reason": "reference_too_slow", "bucket": bucket,
                    "detail": {"lang": ref["lang"], "time_ms": detail["time_ms"],
                               "budget_ms": round(budget_ms, 1), "ratio": round(ratio, 3)},
                }
        notes.append(f"ref_time_ratio:{slowest:.2f}")

    record = {
        "id": pid,
        "statement": description,
        "sample_tests": [{"input": t["input"], "output": t["output"]} for t in sample],
        "reward_tests": [{"input": t["input"], "output": t["output"], "source": t["source"]} for t in reward],
        "holdout_tests": [{"input": t["input"], "output": t["output"], "source": t["source"]} for t in holdout],
        "rating": rating or None,
        "tags": list(row.get("cf_tags") or []),
        "ref_solutions": [{"lang": r["lang"], "code": r["code"]} for r in refs],
        "split": split,
        "filter_notes": notes,
        "source": SOURCE_NAMES.get(row.get("source"), "UNKNOWN"),
        "rating_bucket": bucket,
        "difficulty": DIFFICULTY_NAMES.get(row.get("difficulty"), "UNKNOWN"),
        "time_limit_s": time_limit_s,
        "mem_limit_mb": mem_limit_mb,
        "n_tests": len(sample) + len(reward) + len(holdout),
        "float_tol": cfg.float_tol,
    }
    return {"status": "kept", "id": pid, "record": record, "bucket": bucket}


def load_leak_index(cfg) -> Optional[LeakIndex]:
    docs = []
    for split in ("valid", "test"):
        if not shard_paths(split):
            print(f"[leak] no local {split} shard, skipped")
            continue
        for row in iter_rows(split, columns=["name", "description"], log=lambda *_: None):
            docs.append((make_id(row), row.get("description") or ""))
    print(f"[leak] indexed {len(docs)} held-out statements")
    return LeakIndex(docs) if docs else None


def safe_process(row: Dict, cfg, split: str, leak_index) -> Dict:
    try:
        return process_row(row, cfg, split, leak_index)
    except Exception as exc:  # noqa: BLE001 - one bad row must not kill the run
        return {"status": "dropped", "id": "unknown", "reason": "exception",
                "detail": f"{type(exc).__name__}: {exc}"}


def write_progress(path: str, payload: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, path)


def run_split(split: str, cfg, leak_index: Optional[LeakIndex], state: Dict) -> None:
    out_path = os.path.join(cfg.out_dir, f"{split}.jsonl")
    drop_path = os.path.join(cfg.out_dir, f"dropped_{split}.jsonl")
    prog_path = os.path.join(cfg.out_dir, f"progress_{split}.json")
    t0 = state.setdefault("t0", time.perf_counter())
    seen_ids = state.setdefault("seen_ids", set())
    if cfg.append and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    seen_ids.add(json.loads(line)["id"])
                except Exception:  # noqa: BLE001
                    pass
        print(f"[{split}] resume: {len(seen_ids)} existing records in {out_path}")

    mode = "a" if cfg.append else "w"
    pending: List[Dict] = []

    with open(out_path, mode, encoding="utf-8") as fout, open(drop_path, mode, encoding="utf-8") as fdrop:

        def flush(batch):
            with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                results = list(pool.map(lambda r: safe_process(r, cfg, split, leak_index), batch))
            for res in results:
                if res["status"] == "kept":
                    rec = res["record"]
                    if rec["id"] in seen_ids:
                        state["reasons"]["duplicate_id"] += 1
                        continue
                    seen_ids.add(rec["id"])
                    state["kept"] += 1
                    state["buckets"][rec["rating_bucket"]] += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif res["status"] == "skipped":
                    state["skipped"] += 1
                else:
                    state["reasons"][res["reason"].split(":")[0]] += 1
                    fdrop.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()

            elapsed = time.perf_counter() - t0
            rate = state["scanned"] / elapsed if elapsed > 0 else 0.0
            remain = max(0, cfg.target - state["kept"]) if state["stage_target"] else 0
            eta = remain / rate if rate > 0 else 0.0
            payload = {
                "split": split,
                "stage_target": state["stage_target"],
                "target": cfg.target,
                "bucket_filter": cfg.bucket_filter,
                "scanned": state["scanned"],
                "kept": state["kept"],
                "skipped": state["skipped"],
                "buckets": dict(state["buckets"]),
                "drop_reasons": dict(state["reasons"]),
                "elapsed_s": round(elapsed, 1),
                "rows_per_s": round(rate, 2),
                "eta_s": round(eta, 1),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            write_progress(prog_path, payload)
            print(
                f"[{split}] target={cfg.target} stage={cfg.bucket_filter} scanned={state['scanned']} "
                f"kept={state['kept']} ({rate:.1f} rows/s, eta {eta / 60:.0f} min)",
                flush=True,
            )

        rows = iter_rows(
            split,
            batch_size=64,
            limit_shards=cfg.max_shards,
            shard_offset=cfg.shard_offset,
            log=lambda msg: print(msg) if cfg.limit == 0 else None,
        )
        for row in rows:
            if cfg.target and state["kept"] >= cfg.target:
                break
            if cfg.limit and state["scanned"] >= cfg.limit:
                break
            state["scanned"] += 1
            pending.append(row)
            if len(pending) >= cfg.chunk:
                flush(pending)
                pending = []
                if cfg.target and state["kept"] >= cfg.target:
                    break
        if pending:
            flush(pending)

    print(f"[{split}] finished bucket={cfg.bucket_filter}: scanned={state['scanned']} kept={state['kept']} "
          f"skipped={state['skipped']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "valid", "test", "all"])
    ap.add_argument("--target", type=int, default=3000, help="stop once this many problems are kept")
    ap.add_argument("--limit", type=int, default=0, help="max raw rows to scan (0 = all)")
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing non-empty <split>.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--min-tests", type=int, default=4)
    ap.add_argument("--reward-max", type=int, default=20)
    ap.add_argument("--holdout-max", type=int, default=10)
    ap.add_argument("--public-cap", type=int, default=3)
    ap.add_argument("--max-input-bytes", type=int, default=16 * 1024)
    ap.add_argument("--max-output-bytes", type=int, default=32 * 1024)
    ap.add_argument("--min-statement-chars", type=int, default=120)
    ap.add_argument("--jaccard", type=float, default=0.80)
    ap.add_argument("--slow-ref-margin", type=float, default=0.5)
    ap.add_argument("--float-tol", type=float, default=0.0)
    ap.add_argument("--no-priority", action="store_true", help="do not process 800-1600 first")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-leak-check", action="store_true")
    cfg = ap.parse_args()
    cfg.verify = not cfg.no_verify
    cfg.leak_check = not cfg.no_leak_check
    cfg.priority = not cfg.no_priority

    splits = ["train", "valid", "test"] if cfg.split == "all" else [cfg.split]
    os.makedirs(cfg.out_dir, exist_ok=True)

    leak_index = None
    if cfg.leak_check and "train" in splits:
        leak_index = load_leak_index(cfg)

    for split in splits:
        out_path = os.path.join(cfg.out_dir, f"{split}.jsonl")
        if (
            os.path.exists(out_path)
            and os.path.getsize(out_path) > 0
            and not cfg.force
            and not cfg.append
        ):
            raise SystemExit(
                f"refusing to overwrite {out_path} ({os.path.getsize(out_path)} bytes).\n"
                "  pass --force to rebuild from scratch, or --append to extend it."
            )
        cfg.split_allows_reward = split == "train"
        state = {
            "scanned": 0,
            "kept": 0,
            "skipped": 0,
            "buckets": collections.Counter(),
            "reasons": collections.Counter(),
            "stage_target": cfg.target,
        }
        state["t0"] = time.perf_counter()
        cfg.bucket_filter = "all"
        cfg.append = cfg.append
        if split == "train" and cfg.priority:
            cfg.bucket_filter = PRIORITY_BUCKET
            run_split(split, cfg, leak_index, state)
            if not cfg.target or state["kept"] < cfg.target:
                cfg.bucket_filter = "other"
                cfg.append = True
                run_split(split, cfg, leak_index, state)
        else:
            run_split(split, cfg, leak_index, state)

        elapsed = time.perf_counter() - state["t0"]
        report = {
            "split": split,
            "target": cfg.target,
            "scanned": state["scanned"],
            "kept": state["kept"],
            "skipped": state["skipped"],
            "drop_reasons": dict(state["reasons"]),
            "rating_buckets": dict(state["buckets"]),
            "wall_seconds": round(elapsed, 1),
            "rows_per_second": round(state["scanned"] / elapsed, 2) if elapsed else 0,
            "config": {k: v for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool))},
            "output": os.path.join(cfg.out_dir, f"{split}.jsonl"),
        }
        with open(os.path.join(cfg.out_dir, f"build_report_{split}.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\n[{split}] done: scanned={state['scanned']} kept={state['kept']} in {elapsed:.1f}s")
        print(f"[{split}] buckets: {json.dumps(dict(state['buckets']), ensure_ascii=False)}")
        print(f"[{split}] drops  : {json.dumps(dict(state['reasons']), ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())