"""Fast checkpoint screen: A+B sanity + a 4-problem train recall probe.

Deliberately cheap: one attempt per problem (max_iter=1), greedy, short output.
This is a *ranking* tool — it answers "did this checkpoint keep basic coding and
start to fit the training data", not "what is its true pass rate".

    python eval/screen_checkpoints.py
    python eval/screen_checkpoints.py --extra outputs/sft_lora_r16_20261219-191020/ep4

Writes runs/p6_ckpt_screen.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent import tools  # noqa: E402
from agent.extract import extract_code  # noqa: E402
from agent.graph import AgentConfig  # noqa: E402
from agent.hf_client import HFLocalClient  # noqa: E402
from agent.prompting import single_turn_prompt  # noqa: E402

POOL = os.path.join(PROJECT_ROOT, "data", "processed", "buckets", "grpo_800_1600.jsonl")
RUN_DIR = os.path.join(PROJECT_ROOT, "outputs", "sft_lora_r16_20261219-191020")  # default
OUT = os.path.join(PROJECT_ROOT, "runs", "p6_ckpt_screen.json")

AB_STATEMENT = "输入两个整数 a 和 b（同一行或分行均可），输出它们的和。"
AB_SAMPLES = [{"input": "1 2\n", "output": "3\n"}, {"input": "10\n20\n", "output": "30\n"}]

# first four ids of the seed=7 train-recall sample, so the probe is comparable
PROBE_IDS = ["codeforces_1089_L_937b4ca2", "codeforces_1102_C_68a4dac2",
             "codeforces_1119_B_75a7fce2", "codeforces_1144_C_d5666e00"]


def screen(name: str, adapter: str, pool: Dict[str, Any]) -> Dict[str, Any]:
    client = HFLocalClient("Qwen/Qwen2.5-Coder-1.5B-Instruct", adapter, max_new_tokens=768)
    cfg = AgentConfig(max_iter=1, enable_reflect=True, enable_stress=False)

    resp = client.chat([{"role": "user", "content": single_turn_prompt(AB_STATEMENT, AB_SAMPLES)}])
    code = extract_code(resp.text, "python")
    ab = tools.judge(code, AB_SAMPLES, "python", 2.0, 256) if code.strip() else \
        {"verdict": "CE", "passed": 0, "total": 0}
    print(f"[{name}] A+B -> {ab['verdict']} {ab['passed']}/{ab['total']}", flush=True)

    probe: List[Dict[str, Any]] = []
    for pid in PROBE_IDS:
        try:
            out = R.evaluate_one(pool[pid], client, cfg, eval_tests="reward", pipeline="single_turn")
            row = out["row"]
            probe.append({"id": pid, "verdict": row["eval_verdict"],
                          "passed": row["eval_passed"], "total": row["eval_total"],
                          "elapsed_s": row["elapsed_s"]})
            print(f"    {pid} -> {row['eval_verdict']} ({row['eval_passed']}/{row['eval_total']}) "
                  f"{row['elapsed_s']}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - one flaky judge must not kill the screen
            probe.append({"id": pid, "verdict": "ERROR", "passed": 0, "total": 20,
                          "elapsed_s": 0.0, "error": str(exc)[:120]})
            print(f"    {pid} -> ERROR {type(exc).__name__}: {str(exc)[:100]}", flush=True)

    client.close()
    return {
        "name": name,
        "adapter": os.path.relpath(adapter, PROJECT_ROOT),
        "ab": {"verdict": ab["verdict"], "passed": ab["passed"], "total": ab["total"]},
        "probe": probe,
        "probe_passed": sum(1 for p in probe if p["passed"]),
        "probe_total": sum(p["total"] for p in probe),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="", help="training run dir (default: the 10-epoch one)")
    ap.add_argument("--include-final", action="store_true", help="also screen the run dir itself")
    ap.add_argument("--extra", nargs="*", default=[], help="extra checkpoint dirs")
    args = ap.parse_args()

    pool = {rec["id"]: rec for rec in
            (json.loads(line) for line in open(POOL, encoding="utf-8") if line.strip())}

    run_dir = args.run_dir or RUN_DIR
    checkpoints = []
    if args.include_final and os.path.exists(os.path.join(run_dir, "adapter_config.json")):
        checkpoints.append(("final", run_dir))
    for suffix in ("ep2", "ep4", "ep6", "ep8"):
        path = os.path.join(run_dir, suffix)
        if os.path.exists(os.path.join(path, "adapter_config.json")):
            checkpoints.append((suffix, path))
    for extra in args.extra:
        checkpoints.append((os.path.basename(extra.rstrip("/")), extra))
    if not checkpoints:
        raise SystemExit("no checkpoints found")

    results = []
    for name, path in checkpoints:
        results.append(screen(name, path, pool))

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"checkpoints": results, "probe_ids": PROBE_IDS}, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"{'ckpt':6s} {'A+B':10s} {'probe pass':>10s} {'probe tests':>11s}")
    for r in results:
        print(f"{r['name']:6s} {r['ab']['verdict'] + ' ' + str(r['ab']['passed']) + '/' + str(r['ab']['total']):10s} "
              f"{r['probe_passed']:>10d} {r['probe_total']:>11d}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())