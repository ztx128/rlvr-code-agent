#!/usr/bin/env python3
"""Re-verify a random sample of processed problems through the sandbox.

    python3 data/verify_sample.py --n 20 --seed 7

Every reference solution of every sampled problem is re-run against that
problem's reward_tests + holdout_tests. Any non-AC verdict fails the script,
which is the acceptance check for "the shipped data really is judgeable".
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import PROCESSED_DIR, read_jsonl  # noqa: E402
from verify import verify_reference  # noqa: E402


def check_problem(rec: dict) -> dict:
    tests = list(rec.get("reward_tests") or []) + list(rec.get("holdout_tests") or [])
    tl = float(rec.get("time_limit_s") or 2.0)
    mem = int(rec.get("mem_limit_mb") or 256)
    tol = float(rec.get("float_tol") or 0.0)
    rows = []
    ok = True
    for i, ref in enumerate(rec.get("ref_solutions") or []):
        res = verify_reference(ref, tests, tl, mem, float_tol=tol)
        rows.append(
            {
                "ref": i,
                "lang": ref["lang"],
                "verdict": res["verdict"],
                "passed": res["passed"],
                "total": res["total"],
                "time_ms": round(res["time_ms"], 1),
                "mem_mb": round(res["mem_mb"], 2),
                "reason": (res["first_fail"] or {}).get("reason", "")[:80],
            }
        )
        if res["verdict"] != "AC":
            ok = False
    return {"id": rec["id"], "tests": len(tests), "ok": ok, "rows": rows,
            "bucket": rec.get("rating_bucket"), "rating": rec.get("rating")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=PROCESSED_DIR)
    ap.add_argument("--suffix", default="", help="read <split><suffix>.jsonl")
    args = ap.parse_args()

    path = os.path.join(args.out_dir, f"{args.split}{args.suffix}.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run data/build.py first")
    records = list(read_jsonl(path))
    if len(records) < args.n:
        print(f"only {len(records)} records available, checking all of them")
    rng = random.Random(args.seed)
    sample = rng.sample(records, min(args.n, len(records)))

    print(f"re-verifying {len(sample)} problems from {path} (seed={args.seed})")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(check_problem, sample))
    wall = time.perf_counter() - t0

    print("-" * 100)
    print(f"{'id':46s} {'bucket':11s} {'tests':>5s}  refs")
    for r in results:
        refs = "  ".join(f"{x['lang']}:{x['verdict']}({x['passed']}/{x['total']},{x['time_ms']}ms)"
                         for x in r["rows"])
        flag = "OK " if r["ok"] else "FAIL"
        print(f"{flag} {r['id']:43s} {str(r['bucket']):11s} {r['tests']:5d}  {refs}")
        if not r["ok"]:
            for x in r["rows"]:
                if x["verdict"] != "AC":
                    print(f"      -> {x['lang']} {x['verdict']}: {x['reason']}")
    bad = [r for r in results if not r["ok"]]
    print("-" * 100)
    print(f"{len(results) - len(bad)}/{len(results)} problems re-verified AC in {wall:.1f}s")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())