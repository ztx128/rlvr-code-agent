"""Tests for the P4 additions: replay cache, concurrent scheduler, paired stats.

All offline: the mock backend returns one constant answer, so the scripted
response does not depend on call order and a serial run is directly comparable
to a concurrent one.

    python -m unittest tests.test_p4 -v
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import run_one as R  # noqa: E402
from agent.caching import CachingClient  # noqa: E402
from agent.graph import AgentConfig  # noqa: E402
from agent.llm import MockClient  # noqa: E402
from eval import p4, stats  # noqa: E402

CONSTANT = "```python\nprint(0)\n```"
SAMPLES = [{"input": "1 2\n", "output": "3\n"}]


def rec(i: int):
    return {
        "id": f"probe_{i}",
        "split": "valid",
        "statement": f"输入两个整数，输出和。({i})",
        "sample_tests": SAMPLES,
        "holdout_tests": SAMPLES,
        "rating": 800 + i,
        "rating_bucket": "800-1600",
    }


class TestCaching(unittest.TestCase):
    def test_record_then_replay_is_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.jsonl")
            rec_client = CachingClient(MockClient([CONSTANT]), path, mode="record")
            first = [rec_client.chat([{"role": "user", "content": f"q{i}"}]) for i in range(3)]
            rec_client.close()

            replay = CachingClient(MockClient([CONSTANT]), path, mode="replay")
            second = [replay.chat([{"role": "user", "content": f"q{i}"}]) for i in range(3)]
            self.assertEqual([r.text for r in first], [r.text for r in second])
            self.assertEqual([r.usage.total_tokens for r in first],
                             [r.usage.total_tokens for r in second])
            self.assertEqual(len(replay), 3)

    def test_key_depends_on_decoding_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.jsonl")
            inner = MockClient([CONSTANT])
            inner.max_tokens = 100
            inner.enable_thinking = False
            rec_client = CachingClient(inner, path, mode="record")
            rec_client.chat([{"role": "user", "content": "q"}])
            rec_client.close()

            other = MockClient([CONSTANT])
            other.max_tokens = 200          # different budget => different key
            other.enable_thinking = False
            replay = CachingClient(other, path, mode="replay")
            with self.assertRaises(KeyError):
                replay.chat([{"role": "user", "content": "q"}])

    def test_missing_key_is_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.jsonl")
            open(path, "w").close()
            replay = CachingClient(MockClient([CONSTANT]), path, mode="replay")
            with self.assertRaises(KeyError):
                replay.chat([{"role": "user", "content": "never recorded"}])


class TestConcurrency(unittest.TestCase):
    def _run(self, concurrency: int, out_dir: str):
        client = MockClient([CONSTANT], repeat_last=True)
        cfg = AgentConfig(max_iter=2, enable_reflect=True, enable_stress=False)
        records = [rec(i) for i in range(6)]
        summary = R.run_records(records, client, cfg, out_dir=out_dir,
                                concurrency=concurrency, progress=False)
        return summary, records

    def _normalise(self, rows):
        out = []
        for row in rows:
            cleaned = {k: v for k, v in row.items() if k not in ("elapsed_s",)}
            out.append(cleaned)
        return out

    def test_serial_and_concurrent_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            serial, records = self._run(1, os.path.join(tmp, "serial"))
            concurrent, _ = self._run(4, os.path.join(tmp, "concurrent"))

            self.assertEqual(self._normalise(serial["rows"]),
                             self._normalise(concurrent["rows"]))
            self.assertEqual(serial["passed"], concurrent["passed"])
            self.assertEqual(serial["avg_iterations"], concurrent["avg_iterations"])

            # every problem wrote exactly one well-formed trace, none clobbered
            trace_dir = os.path.join(tmp, "concurrent")
            files = sorted(f for f in os.listdir(trace_dir) if f.endswith(".json"))
            self.assertEqual(len(files), len(records))
            for f in files:
                with open(os.path.join(trace_dir, f), encoding="utf-8") as fh:
                    doc = json.load(fh)
                self.assertIn("graph", doc)
                self.assertIn("eval", doc)

    def test_result_order_follows_input_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, records = self._run(4, os.path.join(tmp, "order"))
            self.assertEqual([r["id"] for r in summary["rows"]],
                             [r["id"] for r in records])

    def test_errors_do_not_kill_the_batch(self):
        class Exploding:
            model = "boom"

            def chat(self, messages, **kwargs):
                raise RuntimeError("network down")

            def summary(self):
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AgentConfig(max_iter=1)
            summary = R.run_records([rec(0), rec(1)], Exploding(), cfg,
                                    out_dir=os.path.join(tmp, "err"), concurrency=2,
                                    progress=False)
            self.assertEqual(summary["n_errors"], 2)
            self.assertEqual(summary["n"], 0)


class TestStats(unittest.TestCase):
    def test_mcnemar_known_values(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        # 6 vs 0 discordant pairs: 2 * (1/64) = 0.03125
        self.assertAlmostEqual(stats.mcnemar_exact(6, 0), 0.03125, places=6)
        # symmetric
        self.assertAlmostEqual(stats.mcnemar_exact(0, 6), 0.03125, places=6)
        # 3 vs 3 is maximally unremarkable
        self.assertAlmostEqual(stats.mcnemar_exact(3, 3), 1.0, places=6)

    def test_paired_diff_counts(self):
        base = [True, True, False, False, True]
        var = [True, False, True, False, True]
        out = stats.paired_diff(base, var, iters=200)
        self.assertEqual(out["base_only"], 1)
        self.assertEqual(out["var_only"], 1)
        self.assertEqual(out["both"], 2)
        self.assertEqual(out["neither"], 1)
        self.assertEqual(out["delta_pp"], 0.0)

    def test_percentile(self):
        self.assertEqual(stats.percentile([1, 2, 3, 4, 5], 0.5), 3.0)
        self.assertEqual(stats.percentile([1, 2, 3, 4, 5], 0.0), 1.0)
        self.assertEqual(stats.percentile([1, 2, 3, 4, 5], 1.0), 5.0)
        self.assertEqual(stats.percentile([], 0.5), 0.0)

    def test_agreement(self):
        self.assertEqual(stats.agreement([1, 2, 3], [1, 2, 4]), 100.0 * 2 / 3)
        self.assertEqual(stats.agreement([], []), 0.0)


class TestP4Jobs(unittest.TestCase):
    def test_valid20_matches_p3_sample(self):
        ids = p4.ids_valid20()
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), 20)
        self.assertEqual(ids, p4.ids_valid20())      # deterministic

    def test_dev40_is_fixed_and_unique(self):
        ids = p4.ids_dev40()
        self.assertEqual(len(ids), 40)
        self.assertEqual(len(set(ids)), 40)
        self.assertEqual(ids, p4.ids_dev40())

    def test_test_bucket_is_50(self):
        self.assertEqual(len(p4.ids_test_800_1600()), 50)

    def test_every_job_references_known_ids(self):
        reg = p4.registry()
        for name in p4.JOB_ORDER:
            records = p4.job_records(name)
            self.assertTrue(records, name)
            for r in records:
                self.assertIn((r["split"], r["id"]), reg)

    def test_aggregate_on_synthetic_rows(self):
        rows = [
            {"id": "a", "split": "dev", "rating_bucket": "800-1600", "passed_eval": True,
             "eval_verdict": "AC", "iterations": 1, "elapsed_s": 2.0, "truncated_steps": 0,
             "solved_in_graph": True, "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                                "reasoning_tokens": 0}, "error": None},
            {"id": "b", "split": "dev", "rating_bucket": "800-1600", "passed_eval": False,
             "eval_verdict": "WA", "iterations": 3, "elapsed_s": 8.0, "truncated_steps": 1,
             "solved_in_graph": True, "usage": {"prompt_tokens": 30, "completion_tokens": 15,
                                                "reasoning_tokens": 0}, "error": None},
        ]
        agg = p4.aggregate(rows)
        self.assertEqual(agg["n"], 2)
        self.assertEqual(agg["passed"], 1)
        self.assertEqual(agg["pass_rate"], 50.0)
        self.assertEqual(agg["avg_iterations"], 2.0)
        self.assertEqual(agg["avg_prompt_tokens"], 20.0)
        self.assertEqual(agg["truncated_steps"], 1)
        self.assertEqual(agg["samples_ac_but_eval_fail"], 1)
        self.assertEqual(agg["verdicts"], {"AC": 1, "WA": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)