"""Tests for the P5 rejection-sampling helpers (offline, no API, no sandbox).

    python -m unittest tests.test_p5 -v
"""
from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval import p5_sft  # noqa: E402


def row(**kw):
    base = {
        "id": "probe", "eval_verdict": "AC", "passed_eval": True,
        "truncated_steps": 0, "error": None, "iterations": 1, "elapsed_s": 10.0,
        "usage": {"prompt_tokens": 100, "completion_tokens": 200, "reasoning_tokens": 150},
    }
    base.update(kw)
    return base


class TestSelect(unittest.TestCase):
    def test_ac_without_truncation_is_kept(self):
        self.assertEqual(p5_sft.select(row()), (True, "ac"))

    def test_wrong_answer_is_dropped(self):
        keep, reason = p5_sft.select(row(eval_verdict="WA", passed_eval=False))
        self.assertFalse(keep)
        self.assertEqual(reason, "not_ac_wa")

    def test_truncated_answer_is_dropped_even_if_ac(self):
        # P3 rule: a run that needed a doubled budget is still usable only if the
        # final answer was not truncated; truncated_steps counts the ones that were.
        keep, reason = p5_sft.select(row(truncated_steps=2))
        self.assertFalse(keep)
        self.assertEqual(reason, "truncated")

    def test_error_is_dropped(self):
        keep, reason = p5_sft.select(row(error="RuntimeError: boom", passed_eval=False))
        self.assertFalse(keep)
        self.assertEqual(reason, "error")


class TestCodeStep(unittest.TestCase):
    def test_last_code_step_wins(self):
        trace = {"graph": [
            {"node": "code", "prompt": "p1", "response": "r1"},
            {"node": "run_samples", "verdict": "WA"},
            {"node": "code", "prompt": "p2", "response": "r2"},
        ]}
        step = p5_sft.code_step(trace)
        self.assertEqual(step["prompt"], "p2")

    def test_no_code_step(self):
        self.assertEqual(p5_sft.code_step({"graph": [{"node": "analyze"}]}), {})


class TestBudget(unittest.TestCase):
    def test_over_budget(self):
        self.assertFalse(p5_sft.over_budget(4.99, 5.0))
        self.assertTrue(p5_sft.over_budget(5.0, 5.0))
        self.assertTrue(p5_sft.over_budget(5.01, 5.0))

    def test_budget_known_only(self):
        self.assertFalse(p5_sft.over_budget(None, 5.0))      # no price configured
        self.assertFalse(p5_sft.over_budget(100.0, None))    # no budget configured


class TestSummarise(unittest.TestCase):
    def test_counts_and_reasons(self):
        class FakeClient:
            model = "fake"

            def summary(self):
                return {"cost_estimate": 0.42, "priced": True}

        rows = [
            dict(row(id="a")),
            dict(row(id="b")),
            dict(row(id="c", eval_verdict="WA", passed_eval=False, keep=False,
                     reason="not_ac_wa")),
        ]
        rows[0]["keep"], rows[0]["reason"] = True, "ac"
        rows[1]["keep"], rows[1]["reason"] = True, "ac"
        summary = p5_sft.summarise(rows, 30.0, FakeClient(), stopped=False, out_dir="/tmp/x")
        self.assertEqual(summary["n_attempted"], 3)
        self.assertEqual(summary["n_kept"], 2)
        self.assertEqual(summary["keep_rate"], 66.7)
        self.assertEqual(summary["pass_rate"], 66.7)
        self.assertEqual(summary["drop_reasons"], {"ac": 2, "not_ac_wa": 1})
        self.assertEqual(summary["total_completion_tokens"], 600)   # all 3 rows, incl. the drop
        self.assertEqual(summary["client_summary"]["cost_estimate"], 0.42)


if __name__ == "__main__":
    unittest.main(verbosity=2)