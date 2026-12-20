"""P4 batch jobs: concurrency benchmark, 270-problem scale-up, 4-pair ablation.

Everything reuses the P3 pieces unchanged: `agent.graph.run_agent` for the
workflow, `agent.run_one.evaluate_one` / `run_records` for one problem and for
scheduling, `sandbox.judge_many` for scoring, `agent.run_one.bootstrap_ci` for
the CI. This module only adds: a job registry, resumable result files, and the
paired (McNemar) analysis.

    python eval/p4.py jobs
    python eval/p4.py run --job t1_serial --concurrency 1
    python eval/p4.py run --job scale --concurrency 4
    python eval/p4.py report

Every job appends one JSON line per finished problem to
`runs/p4/<job>/results.jsonl` and writes `runs/p4/<job>/traces/<id>.json`.
Re-running a job skips ids that already have a result, so a dropped SSH
session costs at most one problem.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
for _p in (HERE, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import run_one as R  # noqa: E402
from agent.caching import CachingClient  # noqa: E402
from agent.graph import AgentConfig  # noqa: E402
from agent.llm import MockClient, OpenAICompatClient, mask_key  # noqa: E402
from eval import stats  # noqa: E402

RUNS = os.environ.get("CPAGENT_P4_RUNS") or os.path.join(PROJECT_ROOT, "runs", "p4")
DOCS = os.path.join(PROJECT_ROOT, "docs")

# Baseline decoding = the P3 report's口径 (thinking off, 4096, max_iter 3).
BASE_THINKING = False
BASE_MAX_TOKENS = 4096
BASE_CFG = {"max_iter": 3, "enable_reflect": True, "enable_stress": False}

# --------------------------------------------------------------------------
# registries
# --------------------------------------------------------------------------
_REGISTRY: Dict[Tuple[str, str], Dict[str, Any]] = {}
_SPLITS: Dict[str, List[Dict[str, Any]]] = {}


def registry() -> Dict[Tuple[str, str], Dict[str, Any]]:
    global _REGISTRY, _SPLITS
    if not _REGISTRY:
        for split in ("dev", "test", "valid"):
            records = R.load_records(split)
            _SPLITS[split] = records
            for rec in records:
                _REGISTRY[(split, rec["id"])] = rec
    return _REGISTRY


def ids_for(split: str) -> List[str]:
    registry()
    return [r["id"] for r in _SPLITS[split]]


def ids_valid20() -> List[str]:
    """The exact 20 problems used in the P3 report (seed 3)."""
    registry()
    rng = random.Random(3)
    return [r["id"] for r in rng.sample(_SPLITS["valid"], 20)]


def ids_dev40() -> List[str]:
    """Fixed ablation subset: 40 dev problems, seed 7, sorted ids."""
    ids = sorted(ids_for("dev"))
    return sorted(random.Random(7).sample(ids, 40))


def ids_test_800_1600() -> List[str]:
    registry()
    return sorted(r["id"] for r in _SPLITS["test"] if r.get("rating_bucket") == "800-1600")


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {
    # ---- task 1: serial vs concurrent on the identical P3 sample ----------
    "t1_serial": {
        "desc": "task1: 20 valid problems, serial (concurrency 1)",
        "sets": [("valid", ids_valid20)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 1,
    },
    "t1_concurrent": {
        "desc": "task1: same 20 problems, concurrent (records the replay cache)",
        "sets": [("valid", ids_valid20)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 4, "record_cache": True,
    },
    "t1_replay_serial": {
        "desc": "task1: replay t1_concurrent responses serially (no API calls)",
        "sets": [("valid", ids_valid20)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 1, "replay_from": "t1_concurrent",
    },
    "t1_replay_concurrent": {
        "desc": "task1: replay the same responses concurrently (no API calls)",
        "sets": [("valid", ids_valid20)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 4, "replay_from": "t1_concurrent",
    },
    # ---- task 2: scale-up -------------------------------------------------
    "scale": {
        "desc": "task2: dev 200 + test 800-1600 (50) + valid 20 = 270, baseline decoding",
        "sets": [("dev", lambda: sorted(ids_for("dev"))),
                 ("test", ids_test_800_1600),
                 ("valid", ids_valid20)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 4,
    },
    # ---- task 3b: replication of the thinking pair on a different set ----
    "repl_thinking_off": {
        "desc": "replication: test 800-1600 (50 problems), thinking OFF / 4096 / reflect on / stress off",
        "sets": [("test", ids_test_800_1600)],
        "cfg": dict(BASE_CFG), "thinking": False, "max_tokens": 4096,
        "concurrency": 6,
    },
    "repl_thinking_on": {
        "desc": "replication: the same 50 test problems, thinking ON / 8192",
        "sets": [("test", ids_test_800_1600)],
        "cfg": dict(BASE_CFG), "thinking": True, "max_tokens": 8192,
        "concurrency": 6,
    },
    # ---- task 3: ablation, same 40 dev problems, fixed seed --------------
    "abl_base": {
        "desc": "task3 baseline: 40 dev problems (seed 7), thinking off / 4096 / reflect on / stress off",
        "sets": [("dev", ids_dev40)],
        "cfg": dict(BASE_CFG), "thinking": BASE_THINKING, "max_tokens": BASE_MAX_TOKENS,
        "concurrency": 4,
    },
    "abl_thinking_on": {
        "desc": "task3: thinking ON, 8192 tokens (budget held equal with abl_tokens_8192)",
        "sets": [("dev", ids_dev40)],
        "cfg": dict(BASE_CFG), "thinking": True, "max_tokens": 8192,
        "concurrency": 4,
    },
    "abl_tokens_8192": {
        "desc": "task3: thinking OFF, max_tokens 8192 (vs baseline 4096)",
        "sets": [("dev", ids_dev40)],
        "cfg": dict(BASE_CFG), "thinking": False, "max_tokens": 8192,
        "concurrency": 4,
    },
    "abl_reflect_off": {
        "desc": "task3: reflect OFF (retry code directly), everything else baseline",
        "sets": [("dev", ids_dev40)],
        "cfg": dict(BASE_CFG, enable_reflect=False), "thinking": BASE_THINKING,
        "max_tokens": BASE_MAX_TOKENS, "concurrency": 4,
    },
    "abl_stress_on": {
        "desc": "task3: stress ON (differential testing after samples pass)",
        "sets": [("dev", ids_dev40)],
        "cfg": dict(BASE_CFG, enable_stress=True), "thinking": BASE_THINKING,
        "max_tokens": BASE_MAX_TOKENS, "concurrency": 4,
    },
}

PAIRS = [
    ("thinking", "abl_base", "abl_thinking_on"),
    ("max_tokens", "abl_base", "abl_tokens_8192"),
    ("reflect", "abl_base", "abl_reflect_off"),
    ("stress", "abl_base", "abl_stress_on"),
]

# Independent replication of the thinking pair on a set the dev40 subset never saw.
REPLICATION_PAIRS = [
    ("thinking_replication", "repl_thinking_off", "repl_thinking_on"),
]

JOB_ORDER = ["t1_serial", "t1_concurrent", "t1_replay_serial", "t1_replay_concurrent",
             "scale", "abl_base", "abl_thinking_on", "abl_tokens_8192",
             "abl_reflect_off", "abl_stress_on",
             "repl_thinking_off", "repl_thinking_on"]


def job_records(name: str) -> List[Dict[str, Any]]:
    spec = JOBS[name]
    reg = registry()
    out: List[Dict[str, Any]] = []
    for split, id_source in spec["sets"]:
        ids = id_source() if callable(id_source) else id_source
        for i in ids:
            rec = dict(reg[(split, i)])
            # dev_heldout records still carry split="train" (they were carved out
            # of it). Stamp the split the job actually evaluated, so per-split
            # reporting cannot silently attribute dev results to train.
            rec["split"] = split
            out.append(rec)
    return out


# --------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------
def job_dir(name: str) -> str:
    return os.path.join(RUNS, name)


def results_path(name: str) -> str:
    return os.path.join(job_dir(name), "results.jsonl")


def cache_path(name: str) -> str:
    return os.path.join(job_dir(name), "cache.jsonl")


def done_ids(name: str) -> set:
    path = results_path(name)
    out = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.add(json.loads(line)["id"])
                    except (ValueError, KeyError):
                        continue
    return out


def load_dotenv(path: str) -> None:
    """Populate os.environ from .env for values that are not already set.

    Same contract as scripts/run_agent_val.sh: the file is only read, never
    printed, and an exported variable always wins.
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_client(spec: Dict[str, Any], name: str, backend: str) -> Any:
    if backend == "mock":
        client: Any = MockClient(["mock 分析", "mock 计划", "```python\nprint(0)\n```"], repeat_last=True)
    else:
        client = OpenAICompatClient.from_env("strong")
        client.enable_thinking = bool(spec["thinking"])
        client.max_tokens = int(spec["max_tokens"])
    if backend != "mock":
        print(f"model={client.model} key={mask_key(client.api_key)} "
              f"thinking={client.enable_thinking} max_tokens={client.max_tokens}")
    if spec.get("record_cache"):
        client = CachingClient(client, cache_path(name), mode="record")
        print(f"cache: recording -> {cache_path(name)}")
    elif spec.get("replay_from"):
        src = cache_path(spec["replay_from"])
        if not os.path.exists(src):
            raise SystemExit(f"missing replay cache {src}; run --job {spec['replay_from']} first")
        client = CachingClient(client, src, mode="replay")
        print(f"cache: replaying <- {src} ({len(client)} responses)")
    return client


def run_job(name: str, concurrency: Optional[int] = None, backend: str = "strong",
            limit: int = 0, progress: bool = True) -> Dict[str, Any]:
    if name not in JOBS:
        raise SystemExit(f"unknown job {name}; known: {', '.join(JOB_ORDER)}")
    spec = JOBS[name]
    records = job_records(name)
    if limit:
        records = records[:limit]
    done = done_ids(name)
    todo = [r for r in records if r["id"] not in done]
    os.makedirs(job_dir(name), exist_ok=True)
    os.makedirs(os.path.join(job_dir(name), "traces"), exist_ok=True)

    print(f"== job {name}: {spec['desc']}")
    print(f"   problems={len(records)} already_done={len(records) - len(todo)} todo={len(todo)}")
    if not todo:
        print("   nothing to do")
        return {"job": name, "skipped": True}

    client = build_client(spec, name, backend)
    cfg = AgentConfig(**spec["cfg"])
    conc = int(concurrency if concurrency is not None else spec.get("concurrency", 4))
    if backend == "mock":
        conc = min(conc, 4)

    def persist(row: Dict[str, Any]) -> None:
        payload = {"id": row["id"], "job": name, "ts": time.time(), "row": row,
                   "config": vars(cfg), "thinking": spec["thinking"],
                   "max_tokens": spec["max_tokens"]}
        with open(results_path(name), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()

    summary = R.run_records(todo, client, cfg,
                            out_dir=os.path.join(job_dir(name), "traces"),
                            concurrency=conc, eval_tests="holdout",
                            progress=progress, label=name, on_result=persist)
    summary["job"] = name
    summary["description"] = spec["desc"]
    summary["thinking"] = spec["thinking"]
    summary["max_tokens"] = spec["max_tokens"]
    summary["todo"] = len(todo)
    # A resumed job's wall clock only covers the problems left over, so it must
    # not be used for the serial-vs-concurrent speedup.
    summary["resumed"] = len(todo) < len(records)
    if hasattr(client, "close"):
        client.close()
    with open(os.path.join(job_dir(name), "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    R.print_summary(summary)
    return summary


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def load_rows(name: str) -> List[Dict[str, Any]]:
    path = results_path(name)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line)["row"])
    return rows


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in rows if not r.get("error")]
    n = len(scored)
    passed = sum(1 for r in scored if r["passed_eval"])
    lo, hi = R.bootstrap_ci(passed, n)
    lat = [r["elapsed_s"] for r in scored]
    return {
        "n": n,
        "errors": len(rows) - n,
        "passed": passed,
        "pass_rate": round(100.0 * passed / n, 1) if n else 0.0,
        "ci95": [lo, hi],
        "verdicts": stats.verdict_distribution([r["eval_verdict"] for r in rows]),
        "avg_iterations": round(sum(r["iterations"] for r in scored) / n, 2) if n else 0.0,
        "avg_prompt_tokens": round(sum(r["usage"]["prompt_tokens"] for r in scored) / n, 1) if n else 0.0,
        "avg_completion_tokens": round(sum(r["usage"]["completion_tokens"] for r in scored) / n, 1) if n else 0.0,
        "avg_reasoning_tokens": round(sum(r["usage"]["reasoning_tokens"] for r in scored) / n, 1) if n else 0.0,
        "latency_median_s": round(stats.percentile(lat, 0.5), 1) if lat else 0.0,
        "latency_p95_s": round(stats.percentile(lat, 0.95), 0) if lat else 0.0,
        "latency_max_s": round(max(lat), 1) if lat else 0.0,
        "truncated_steps": sum(int(r.get("truncated_steps") or 0) for r in scored),
        "samples_ac_but_eval_fail": sum(1 for r in scored if r["solved_in_graph"] and not r["passed_eval"]),
        "iters_not_ac_but_eval_pass": sum(1 for r in scored if not r["solved_in_graph"] and r["passed_eval"]),
    }


def bucket_table(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for bucket in sorted({r.get("rating_bucket") or "-" for r in rows}):
        sub = [r for r in rows if (r.get("rating_bucket") or "-") == bucket]
        agg = aggregate(sub)
        out[bucket] = {"n": agg["n"], "passed": agg["passed"], "pass_rate": agg["pass_rate"],
                       "ci95": agg["ci95"]}
    return out


def split_table(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for split in sorted({r.get("split") or "-" for r in rows}):
        sub = [r for r in rows if (r.get("split") or "-") == split]
        agg = aggregate(sub)
        out[split] = {"n": agg["n"], "passed": agg["passed"], "pass_rate": agg["pass_rate"],
                      "ci95": agg["ci95"]}
    return out


def trace_code(name: str, problem_id: str) -> str:
    path = os.path.join(job_dir(name), "traces", f"{problem_id}.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get("final_code") or ""
    except (OSError, ValueError):
        return ""


def compare_jobs(a: str, b: str) -> Dict[str, Any]:
    """Per-problem comparison of two jobs that share the same id set."""
    ra = {r["id"]: r for r in load_rows(a)}
    rb = {r["id"]: r for r in load_rows(b)}
    common = sorted(set(ra) & set(rb))
    verdict_same = sum(1 for i in common if ra[i]["eval_verdict"] == rb[i]["eval_verdict"])
    code_same = sum(1 for i in common if trace_code(a, i) == trace_code(b, i))
    pass_same = sum(1 for i in common if ra[i]["passed_eval"] == rb[i]["passed_eval"])
    diffs = [
        {
            "id": i,
            "a": {"verdict": ra[i]["eval_verdict"], "passed": ra[i]["passed_eval"],
                  "iters": ra[i]["iterations"]},
            "b": {"verdict": rb[i]["eval_verdict"], "passed": rb[i]["passed_eval"],
                  "iters": rb[i]["iterations"]},
        }
        for i in common if ra[i]["eval_verdict"] != rb[i]["eval_verdict"]
    ]
    return {
        "a": a, "b": b, "n_common": len(common),
        "verdict_agreement_pct": round(100.0 * verdict_same / len(common), 1) if common else 0.0,
        "pass_agreement_pct": round(100.0 * pass_same / len(common), 1) if common else 0.0,
        "code_identical_pct": round(100.0 * code_same / len(common), 1) if common else 0.0,
        "verdict_diffs": diffs,
    }


def ablation_pair(base: str, variant: str) -> Dict[str, Any]:
    rb = {r["id"]: r for r in load_rows(base)}
    rv = {r["id"]: r for r in load_rows(variant)}
    ids = sorted(set(rb) & set(rv))
    if not ids:
        return None
    base_flags = [rb[i]["passed_eval"] for i in ids]
    var_flags = [rv[i]["passed_eval"] for i in ids]
    res = stats.paired_diff(base_flags, var_flags)
    res.update({
        "base": base, "variant": variant,
        "base_pass": sum(base_flags), "variant_pass": sum(var_flags),
        "avg_iters_base": round(sum(rb[i]["iterations"] for i in ids) / len(ids), 2) if ids else 0,
        "avg_iters_variant": round(sum(rv[i]["iterations"] for i in ids) / len(ids), 2) if ids else 0,
        "avg_completion_base": round(sum(rb[i]["usage"]["completion_tokens"] for i in ids) / len(ids), 1) if ids else 0,
        "avg_completion_variant": round(sum(rv[i]["usage"]["completion_tokens"] for i in ids) / len(ids), 1) if ids else 0,
        "avg_latency_base": round(sum(rb[i]["elapsed_s"] for i in ids) / len(ids), 1) if ids else 0,
        "avg_latency_variant": round(sum(rv[i]["elapsed_s"] for i in ids) / len(ids), 1) if ids else 0,
    })
    return res


def build_report() -> Dict[str, Any]:
    report: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}
    for name in JOB_ORDER:
        rows = load_rows(name)
        if not rows:
            continue
        summary_path = os.path.join(job_dir(name), "summary.json")
        wall = None
        concurrency = None
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as fh:
                s = json.load(fh)
            wall, concurrency = s.get("wall_seconds"), s.get("concurrency")
            client_meter = s.get("client_summary") or {}
            if s.get("resumed"):
                wall = None
        report["jobs"][name] = {
            "description": JOBS[name]["desc"],
            "aggregate": aggregate(rows),
            "by_split": split_table(rows),
            "by_bucket": bucket_table(rows),
            "wall_seconds": wall,
            "concurrency": concurrency,
            "client_summary": client_meter,
        }

    report["task1"] = {}
    if "t1_serial" in report["jobs"] and "t1_concurrent" in report["jobs"]:
        a = report["jobs"]["t1_serial"]
        b = report["jobs"]["t1_concurrent"]
        speedup = None
        if a["wall_seconds"] and b["wall_seconds"]:
            speedup = round(a["wall_seconds"] / b["wall_seconds"], 2)
        report["task1"] = {
            "serial_wall_s": a["wall_seconds"], "concurrent_wall_s": b["wall_seconds"],
            "speedup": speedup,
            "serial_s_per_problem": round(a["wall_seconds"] / a["aggregate"]["n"], 1) if a["wall_seconds"] else None,
            "concurrent_s_per_problem": round(b["wall_seconds"] / b["aggregate"]["n"], 1) if b["wall_seconds"] else None,
            "live_serial_vs_concurrent": compare_jobs("t1_serial", "t1_concurrent"),
        }
    if "t1_replay_serial" in report["jobs"] and "t1_replay_concurrent" in report["jobs"]:
        report["task1"]["replay_serial_vs_concurrent"] = compare_jobs("t1_replay_serial", "t1_replay_concurrent")

    pairs = {}
    for name, base, var in PAIRS:
        result = ablation_pair(base, var)
        if result is not None:
            pairs[name] = result
    replication = {}
    for name, base, var in REPLICATION_PAIRS:
        result = ablation_pair(base, var)
        if result is not None:
            replication[name] = result
    report["task3"] = {"pairs": pairs, "replication": replication}
    if "abl_base" in report["jobs"] and "scale" in report["jobs"]:
        # Same problems, same config, different run: measures run-to-run noise.
        report["task3"]["noise_floor"] = compare_jobs("abl_base", "scale")
    return report


def _fmt_ci(ci) -> str:
    return f"{ci[0]}-{ci[1]}"


def print_report(report: Dict[str, Any]) -> None:
    print(f"\n# P4 report (generated from {RUNS}/*/results.jsonl)\n")
    print("## Task 1 - serial vs concurrent\n")
    print("| job | concurrency | n | wall s | s/problem | pass@1 | 95% CI |")
    print("|---|---|---|---|---|---|---|")
    for job in ("t1_serial", "t1_concurrent", "t1_replay_serial", "t1_replay_concurrent"):
        j = report["jobs"].get(job)
        if not j:
            continue
        agg = j["aggregate"]
        wall = j["wall_seconds"]
        per = round(wall / max(1, agg["n"]), 1) if wall else None
        n_label = f"{agg['n']}" + (f" (+{agg['errors']} err)" if agg["errors"] else "")
        print(f"| {job} | {j['concurrency']} | {n_label} | {wall if wall else 'n/a (resumed)'} | "
              f"{per if per else '-'} | {agg['pass_rate']}% | {_fmt_ci(agg['ci95'])}% |")
    print("\n`n` counts scored problems; a row with an error is excluded from `n` and shown "
          "as `(+k err)`. The comparison lines below count every id present in both files.")
    t1 = report.get("task1", {})
    if t1.get("speedup"):
        print(f"\nspeedup (serial/concurrent) = **{t1['speedup']}x**")
    for key in ("live_serial_vs_concurrent", "replay_serial_vs_concurrent"):
        cmp = t1.get(key)
        if cmp:
            print(f"\n{key}: n={cmp['n_common']} verdict_agreement={cmp['verdict_agreement_pct']}% "
                  f"pass_agreement={cmp['pass_agreement_pct']}% code_identical={cmp['code_identical_pct']}%")
            for d in cmp["verdict_diffs"][:10]:
                print(f"  diff {d['id']}: {d['a']} vs {d['b']}")

    print("\n## Task 2 - scale-up\n")
    for job in ("scale",):
        j = report["jobs"].get(job)
        if not j:
            continue
        agg = j["aggregate"]
        print(f"n={agg['n']} errors={agg['errors']} pass@1={agg['pass_rate']}% "
              f"(95% CI {_fmt_ci(agg['ci95'])}%)")
        print(f"verdicts={agg['verdicts']}")
        print(f"avg_iters={agg['avg_iterations']} prompt={agg['avg_prompt_tokens']} "
              f"completion={agg['avg_completion_tokens']}")
        print(f"latency median={agg['latency_median_s']}s p95={agg['latency_p95_s']}s max={agg['latency_max_s']}s")
        print(f"truncated_steps={agg['truncated_steps']} "
              f"samples_ac_but_eval_fail={agg['samples_ac_but_eval_fail']} "
              f"not_ac_but_pass={agg['iters_not_ac_but_eval_pass']}")
        print("\n| split | n | passed | pass@1 | 95% CI |")
        print("|---|---|---|---|---|")
        for split, v in j["by_split"].items():
            print(f"| {split} | {v['n']} | {v['passed']} | {v['pass_rate']}% | {_fmt_ci(v['ci95'])}% |")
        print("\n| bucket | n | passed | pass@1 | 95% CI |")
        print("|---|---|---|---|---|")
        for bucket, v in j["by_bucket"].items():
            print(f"| {bucket} | {v['n']} | {v['passed']} | {v['pass_rate']}% | {_fmt_ci(v['ci95'])}% |")

    print("\n## Task 3 - ablation (paired, same 40 dev problems)\n")
    if not report["task3"]["pairs"]:
        print("(no ablation job has results yet)\n")
    print("| pair | base | variant | Δpp | 95% CI | base_only | var_only | McNemar p | iters | completion tok |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in ("thinking", "max_tokens", "reflect", "stress"):
        p = report["task3"]["pairs"].get(name)
        if not p:
            continue
        print(f"| {name} | {p['base_pass']}/{p['n']} | {p['variant_pass']}/{p['n']} | {p['delta_pp']} | "
              f"{_fmt_ci(p['ci95'])} | {p['base_only']} | {p['var_only']} | {p['mcnemar_p']} | "
              f"{p['avg_iters_base']}->{p['avg_iters_variant']} | "
              f"{p['avg_completion_base']}->{p['avg_completion_variant']} |")
    repl = report["task3"].get("replication") or {}
    if repl:
        print("\n### Replication (test 800-1600, n=50, independent of the dev40 subset)\n")
        print("| pair | off | on | Δpp | 95% CI | off_only | on_only | McNemar p | iters | completion tok |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, p in repl.items():
            print(f"| {name} | {p['base_pass']}/{p['n']} | {p['variant_pass']}/{p['n']} | "
                  f"{p['delta_pp']} | {_fmt_ci(p['ci95'])} | {p['base_only']} | {p['var_only']} | "
                  f"{p['mcnemar_p']} | {p['avg_iters_base']}->{p['avg_iters_variant']} | "
                  f"{p['avg_completion_base']}->{p['avg_completion_variant']} |")
    nf = report["task3"].get("noise_floor")
    if nf:
        print(f"\nnoise floor (abl_base vs scale on the same 40 dev problems, same config): "
              f"verdict_agreement={nf['verdict_agreement_pct']}% pass_agreement={nf['pass_agreement_pct']}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("jobs")
    run = sub.add_parser("run")
    run.add_argument("--job", required=True)
    run.add_argument("--concurrency", type=int, default=0)
    run.add_argument("--backend", default="strong", choices=["strong", "mock"])
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--quiet", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--out", default=os.path.join(DOCS, "p4-stats.json"))
    rep.add_argument("--tables", default=os.path.join(DOCS, "p4-tables.md"))
    args = ap.parse_args()

    if args.cmd == "jobs":
        for name in JOB_ORDER:
            spec = JOBS[name]
            print(f"{name:22s} concurrent={spec.get('concurrency')} "
                  f"thinking={spec['thinking']} max_tokens={spec['max_tokens']} :: {spec['desc']}")
        return 0

    if args.cmd == "run":
        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
        run_job(args.job, concurrency=(args.concurrency or None), backend=args.backend,
                limit=args.limit, progress=not args.quiet)
        return 0

    report = build_report()
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print_report(report)
    text = buffer.getvalue()
    print(text)
    with open(args.tables, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"wrote {args.out}")
    print(f"wrote {args.tables}")
    return 0


if __name__ == "__main__":
    sys.exit(main())