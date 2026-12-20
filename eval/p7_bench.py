"""P7 end-to-end benchmark: FastAPI /solve -> vLLM -> sandbox judge.

Measures what a user of the demo actually experiences:

    TTFT        time from POST to the first streamed token (SSE)
    latency     time to the final "done" event (includes every retry + judging)
    rounds      how many attempts the single-turn loop used
    QPS         requests/sec for the whole run (sequential and concurrent modes)

    python eval/p7_bench.py --n 10 --concurrency 1
    python eval/p7_bench.py --n 10 --concurrency 2 --tag c2

Writes runs/p7_bench_<tag>.json. Numbers must come from a live service
(`bash scripts/start_all.sh`).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402


def pick_problems(n: int, split: str, seed: int) -> List[Dict[str, Any]]:
    import random
    records = R.load_records(split)
    picked = random.Random(seed).sample(records, min(n, len(records)))
    out = []
    for rec in picked:
        out.append({
            "id": rec["id"],
            "rating": rec.get("rating"),
            "statement": rec["statement"],
            "samples": rec.get("sample_tests") or [],
        })
    return out


def solve_once(base_url: str, item: Dict[str, Any], max_iter: int,
               timeout: float) -> Dict[str, Any]:
    import requests  # noqa: PLC0415

    session = requests.Session()
    session.trust_env = False          # never route localhost through a proxy
    started = time.perf_counter()
    ttft_ms: Optional[float] = None
    first_round: Optional[int] = None
    events = 0
    done: Dict[str, Any] = {}
    try:
        resp = session.post(
            f"{base_url}/solve",
            json={"statement": item["statement"], "samples": item["samples"],
                  "max_iter": max_iter, "lang": "python"},
            stream=True, timeout=timeout)
        if resp.status_code != 200:
            return {"id": item["id"], "error": f"HTTP {resp.status_code}"}
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            events += 1
            if event.get("type") == "token" and ttft_ms is None:
                ttft_ms = round((time.perf_counter() - started) * 1000.0, 1)
                first_round = event.get("round")
            if event.get("type") in ("done", "error"):
                done = event
                break
    except Exception as exc:  # noqa: BLE001
        return {"id": item["id"], "error": f"{type(exc).__name__}: {exc}"}

    wall_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return {
        "id": item["id"],
        "rating": item.get("rating"),
        "ttft_ms": ttft_ms,
        "wall_ms": wall_ms,
        "rounds": done.get("rounds"),
        "verdict": done.get("verdict"),
        "passed": done.get("passed"),
        "total": done.get("total"),
        "events": events,
    }


def pct(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(p / 100.0 * (len(ordered) - 1)))))
    return ordered[idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-iter", type=int, default=3)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    try:
        import requests  # noqa: F401,PLC0415
        _s = requests.Session()
        _s.trust_env = False
        health = _s.get(f"{base_url}/health", timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        print(f"service not reachable at {base_url}: {exc}", file=sys.stderr)
        return 2
    print(f"health: {json.dumps(health, ensure_ascii=False)[:300]}", flush=True)

    items = pick_problems(args.n, args.split, args.seed)
    print(f"problems={len(items)} concurrency={args.concurrency} max_iter={args.max_iter}",
          flush=True)

    started = time.perf_counter()
    if args.concurrency <= 1:
        rows = [solve_once(base_url, item, args.max_iter, args.timeout) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(
                lambda item: solve_once(base_url, item, args.max_iter, args.timeout), items))
    wall = time.perf_counter() - started

    ok = [r for r in rows if "error" not in r]
    latencies = [r["wall_ms"] for r in ok]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms")]
    solved = [r for r in ok if r.get("verdict") == "AC"]
    summary = {
        "base_url": base_url,
        "n": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "concurrency": args.concurrency,
        "max_iter": args.max_iter,
        "split": args.split,
        "seed": args.seed,
        "wall_s": round(wall, 2),
        "qps": round(len(ok) / wall, 3) if wall else None,
        "latency_ms": {"p50": pct(latencies, 50), "p95": pct(latencies, 95),
                       "mean": round(statistics.mean(latencies), 1) if latencies else None},
        "ttft_ms": {"p50": pct(ttfts, 50), "p95": pct(ttfts, 95),
                    "mean": round(statistics.mean(ttfts), 1) if ttfts else None},
        "ac": len(solved),
        "ac_rate": round(100.0 * len(solved) / len(ok), 1) if ok else None,
        "avg_rounds": round(statistics.mean([r["rounds"] for r in ok if r.get("rounds")]), 2)
        if ok else None,
        "rows": rows,
    }
    tag = f"_{args.tag}" if args.tag else ""
    out = args.out or os.path.join(PROJECT_ROOT, "runs", f"p7_bench{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"\nwall={summary['wall_s']}s  QPS={summary['qps']}  AC={summary['ac']}/{summary['ok']}")
    print(f"latency  p50={summary['latency_ms']['p50']}ms  p95={summary['latency_ms']['p95']}ms")
    print(f"TTFT     p50={summary['ttft_ms']['p50']}ms  p95={summary['ttft_ms']['p95']}ms")
    print(f"avg rounds={summary['avg_rounds']}  errors={summary['errors']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())