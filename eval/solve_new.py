#!/usr/bin/env python3
"""Solve ONE new problem (not in the dataset) with the multi-turn agent graph.

The workflow is exactly `agent/graph.py` (analyze -> plan -> code -> run_samples
-> reflect -> plan|code), the same one P4 evaluated; only the problem source is
new. The graph judges each attempt against the **sample tests you provide**, so
no holdout/reward tests are needed.

Typical use (paid, strong model from .env):

    python eval/solve_new.py --problem /tmp/my_problem.json
    python eval/solve_new.py --statement-file /tmp/stmt.txt \
        --samples-json '[{"input":"1 2\\n","output":"3\\n"}]'

Free dry run against the local vLLM server (no API cost):

    python eval/solve_new.py --problem /tmp/my_problem.json --backend vllm

Problem JSON shape:

    {"statement": "...", "samples": [{"input": "1 2\n", "output": "3\n"}]}

Writes a full trace to runs/new_problem/<slug>.json and prints, per round, the
plan, the code, the sample-test verdict, then token usage and the estimated cost
(¥, using LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M from .env).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.graph import AgentConfig, run_agent  # noqa: E402

OUT_DIR = os.path.join(ROOT, "runs", "new_problem")


# --------------------------------------------------------------------------
def load_dotenv(path: str = os.path.join(ROOT, ".env")) -> dict:
    """Minimal .env loader (no dependency); values are never printed."""
    loaded = {}
    if not os.path.exists(path):
        return loaded
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def read_problem(args) -> tuple:
    if args.problem:
        with open(args.problem, encoding="utf-8") as fh:
            data = json.load(fh)
        statement = data["statement"]
        samples = data.get("samples") or data.get("sample_tests") or []
    else:
        if args.statement_file:
            statement = open(args.statement_file, encoding="utf-8").read()
        else:
            statement = args.statement
        samples = json.loads(args.samples_json) if args.samples_json else []
    statement = (statement or "").strip()
    if not statement:
        raise SystemExit("empty statement")
    cleaned = []
    for s in samples:
        cleaned.append({"input": str(s.get("input", "")), "output": str(s.get("output", ""))})
    if not cleaned:
        raise SystemExit("at least one sample test is required (the graph judges against them)")
    return statement, cleaned


def make_client(args):
    if args.backend == "vllm":
        from agent.vllm_client import VLLMClient  # noqa: PLC0415
        client = VLLMClient(args.vllm_url, args.vllm_model, max_tokens=args.max_tokens)
        # the local 1.5B is greedy by default; keep it deterministic for a dry run
        client.temperature = 0.0
        return client
    from agent.llm import OpenAICompatClient  # noqa: PLC0415
    client = OpenAICompatClient.from_env("strong")
    if args.thinking != "" and hasattr(client, "enable_thinking"):
        client.enable_thinking = args.thinking == "1"
    if hasattr(client, "max_tokens"):
        client.max_tokens = args.max_tokens
    return client


def slugify(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", text.lower())[:6]
    return "-".join(words) or "problem"


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("problem input (one of)")
    src.add_argument("--problem", default="", help="JSON file: {statement, samples}")
    src.add_argument("--statement", default="", help="statement text inline")
    src.add_argument("--statement-file", default="", help="statement text file")
    src.add_argument("--samples-json", default="", help='[{"input":"...","output":"..."}]')

    cfg = ap.add_argument_group("agent workflow")
    cfg.add_argument("--max-iter", type=int, default=3, help="reflect/retry rounds (3-5)")
    cfg.add_argument("--no-reflect", action="store_true")
    cfg.add_argument("--stress", action="store_true", help="enable the stress-test node")
    cfg.add_argument("--lang", default="python", choices=["python", "cpp"])
    cfg.add_argument("--time-limit", type=float, default=2.0)
    cfg.add_argument("--mem-limit", type=int, default=256)

    model = ap.add_argument_group("model")
    model.add_argument("--backend", default="strong", choices=["strong", "vllm"])
    model.add_argument("--thinking", default="1", choices=["1", "0"])
    model.add_argument("--max-tokens", type=int, default=8192)
    model.add_argument("--vllm-url", default=os.environ.get("VLLM_URL",
                                                           "http://127.0.0.1:8001/v1"))
    model.add_argument("--vllm-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")

    ap.add_argument("--out", default="", help="trace path (default runs/new_problem/<slug>.json)")
    args = ap.parse_args()

    if not args.problem and not args.statement and not args.statement_file:
        ap.error("provide --problem or --statement/--statement-file")

    load_dotenv()
    statement, samples = read_problem(args)
    client = make_client(args)

    cfg_obj = AgentConfig(max_iter=max(1, args.max_iter),
                          enable_reflect=not args.no_reflect,
                          enable_stress=args.stress,
                          lang=args.lang,
                          time_limit_s=args.time_limit,
                          mem_limit_mb=args.mem_limit)

    print("=" * 72)
    print(f"backend : {args.backend}"
          + (f"  model={getattr(client, 'model', '?')}" if args.backend == "strong"
             else f"  model={args.vllm_model}"))
    print(f"pipeline: multi_turn (analyze -> plan -> code -> samples -> reflect)"
          f"  max_iter={cfg_obj.max_iter} reflect={cfg_obj.enable_reflect}"
          f" stress={cfg_obj.enable_stress}")
    print(f"samples : {len(samples)} 个（判题只用这些样例）")
    print(f"statement: {len(statement)} 字符")
    print("=" * 72)

    started = time.perf_counter()
    final = run_agent(client, cfg_obj, statement, samples)
    elapsed = time.perf_counter() - started

    # ---- per-round view ---------------------------------------------------
    rounds = {}
    for entry in final.get("trace", []):
        node = entry.get("node")
        if node in ("analyze", "plan", "code", "run_samples", "stress", "reflect"):
            it = int(entry.get("iteration") or 1)
            rounds.setdefault(it, []).append(entry)

    for it in sorted(rounds):
        print(f"\n───────── 第 {it} 轮 ─────────")
        for entry in rounds[it]:
            node = entry.get("node")
            if node == "plan":
                print("[思路/plan]")
                print((entry.get("response") or "").strip()[:1200])
            elif node == "code":
                code = entry.get("code") or ""
                print(f"[代码] {len(code)} 字符")
                print(code[:1200] + ("\n... (truncated)" if len(code) > 1200 else ""))
            elif node == "run_samples":
                print(f"[样例判题] {entry.get('verdict')} "
                      f"{entry.get('passed')}/{entry.get('total')}")
            elif node == "stress":
                print("[stress] 生成对拍数据:", str(entry.get("counterexample"))[:120])
            elif node == "reflect":
                print("[反思]", (entry.get("response") or "").strip()[:400])
            else:
                print(f"[{node}] ok")

    # ---- summary ----------------------------------------------------------
    usage = final.get("usage_total") or {}
    summary = client.summary() if hasattr(client, "summary") else {}
    prompt_tokens = usage.get("prompt_tokens", summary.get("prompt_tokens", 0))
    completion_tokens = usage.get("completion_tokens", summary.get("completion_tokens", 0))
    price_in = float(os.environ.get("LLM_PRICE_IN_PER_M", 0) or 0)
    price_out = float(os.environ.get("LLM_PRICE_OUT_PER_M", 0) or 0)
    cost = None
    if price_in or price_out:
        cost = prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out

    print("\n" + "=" * 72)
    print(f"最终结果 : {final.get('verdict')}  solved={final.get('solved')}  "
          f"轮数={final.get('iteration')}  stop={final.get('stop_reason')}  "
          f"耗时={elapsed:.1f}s")
    print(f"token 用量: prompt={prompt_tokens}  completion={completion_tokens}  "
          f"total={prompt_tokens + completion_tokens}")
    if cost is None:
        print("费用      : 未配置单价（LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M），无法估算")
    elif args.backend == "vllm":
        print(f"费用      : 本地推理，**不产生实际费用**（按强模型单价折算约 ¥{cost:.4f}）")
    else:
        print(f"费用      : ¥{cost:.4f}  "
              f"(单价 ¥{price_in}/M 输入, ¥{price_out}/M 输出)")
    print("=" * 72)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = args.out or os.path.join(OUT_DIR, f"{slugify(statement)}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "statement": statement,
            "samples": samples,
            "backend": args.backend,
            "config": {"max_iter": cfg_obj.max_iter, "reflect": cfg_obj.enable_reflect,
                       "stress": cfg_obj.enable_stress, "lang": cfg_obj.lang,
                       "thinking": args.thinking, "max_tokens": args.max_tokens},
            "verdict": final.get("verdict"),
            "solved": final.get("solved"),
            "iteration": final.get("iteration"),
            "stop_reason": final.get("stop_reason"),
            "code": final.get("code"),
            "plan": final.get("plan"),
            "analysis": final.get("analysis"),
            "trace": final.get("trace"),
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens},
            "cost_estimate": cost,
            "elapsed_s": round(elapsed, 1),
        }, fh, ensure_ascii=False, indent=2)
    print(f"完整轨迹已保存: {os.path.relpath(out, ROOT)}")
    return 0 if final.get("solved") else 1


if __name__ == "__main__":
    sys.exit(main())