"""Tests for the single-turn pipeline (offline, mock backend).

    python -m unittest tests.test_single_turn -v
"""
from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent.graph import AgentConfig  # noqa: E402
from agent.llm import MockClient  # noqa: E402
from agent.prompting import INSTRUCTION, single_turn_prompt  # noqa: E402
from agent.single_turn import run_single_turn  # noqa: E402

SAMPLES = [{"input": "1 2\n", "output": "3\n"}]
STATEMENT = "输入两个整数 a 和 b，输出它们的和。"
GOOD = "思路：读入两个数相加\n\n```python\nimport sys\nnums=sys.stdin.read().split()\nprint(int(nums[0])+int(nums[1]))\n```"
BAD = "思路：写错了\n\n```python\nimport sys\nnums=sys.stdin.read().split()\nprint(int(nums[0])-int(nums[1]))\n```"


def cfg(**kw):
    base = dict(max_iter=3, enable_reflect=True, enable_stress=False, lang="python",
                time_limit_s=2.0, mem_limit_mb=256)
    base.update(kw)
    return AgentConfig(**base)


class TestPromptUse(unittest.TestCase):
    def test_first_call_uses_the_training_prompt_verbatim(self):
        client = MockClient([GOOD])
        run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        sent = client.calls[0]["messages"][-1]["content"]
        self.assertEqual(sent, single_turn_prompt(STATEMENT, SAMPLES))
        self.assertIn(INSTRUCTION, sent)

    def test_retry_appends_feedback_after_the_same_prefix(self):
        client = MockClient([BAD, GOOD])
        final = run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        self.assertEqual(final["iteration"], 2)
        first = client.calls[0]["messages"][-1]["content"]
        second = client.calls[1]["messages"][-1]["content"]
        self.assertTrue(second.startswith(first))
        self.assertIn("上一轮失败信息", second)


class TestLanguageRouting(unittest.TestCase):
    """The UI can ask for Python or C++17; both must reach prompt + extractor."""

    CPP_GOOD = (
        "思路：读入两个整数相加\n\n```cpp\n#include <iostream>\n"
        "int main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<'\\n';}\n```"
    )

    def test_cpp_prompt_asks_for_cpp17(self):
        client = MockClient([self.CPP_GOOD])
        run_single_turn(client, cfg(lang="cpp"), STATEMENT, SAMPLES)
        sent = client.calls[0]["messages"][-1]["content"]
        self.assertIn("C++17", sent)
        self.assertNotIn(INSTRUCTION, sent)

    def test_python_prompt_unchanged(self):
        client = MockClient([GOOD])
        run_single_turn(client, cfg(lang="python"), STATEMENT, SAMPLES)
        sent = client.calls[0]["messages"][-1]["content"]
        self.assertEqual(sent, single_turn_prompt(STATEMENT, SAMPLES))
        self.assertIn("Python 3", sent)

    def test_cpp_code_block_is_extracted_and_judged(self):
        client = MockClient([self.CPP_GOOD])
        seen = {}

        def fake_judge(code, samples, lang, tl, mem):
            seen["code"], seen["lang"] = code, lang
            return {"verdict": "AC", "passed": 1, "total": 1}

        final = run_single_turn(client, cfg(lang="cpp"), STATEMENT, SAMPLES,
                                judge=fake_judge)
        self.assertTrue(final["solved"])
        self.assertIn("#include <iostream>", final["code"])
        self.assertEqual(seen["lang"], "cpp")


class TestLoop(unittest.TestCase):
    def test_single_call_when_first_answer_passes(self):
        client = MockClient([GOOD])
        final = run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        self.assertEqual(final["iteration"], 1)
        self.assertEqual(final["stop_reason"], "passed")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual([s["node"] for s in final["trace"]], ["code", "run_samples"])

    def test_retries_until_success(self):
        client = MockClient([BAD, BAD, GOOD])
        final = run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        self.assertEqual(final["iteration"], 3)
        self.assertEqual(len(client.calls), 3)

    def test_stops_at_max_iter(self):
        client = MockClient([BAD], repeat_last=True)
        final = run_single_turn(client, cfg(max_iter=2), STATEMENT, SAMPLES)
        self.assertFalse(final["solved"])
        self.assertEqual(final["iteration"], 2)
        self.assertEqual(final["stop_reason"], "max_iter")
        self.assertEqual(len(client.calls), 2)

    def test_no_code_counts_as_ce_and_retries(self):
        client = MockClient(["这道题用贪心即可。", GOOD])
        final = run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        self.assertEqual(final["trace"][1]["verdict"], "CE")
        # the CE note is fed back into the *next* prompt, not the first one
        self.assertIn("没有给出可提取的代码块", client.calls[1]["messages"][-1]["content"])

    def test_trace_shape_matches_the_graph_runner(self):
        client = MockClient([GOOD])
        final = run_single_turn(client, cfg(), STATEMENT, SAMPLES)
        for key in ("code", "verdict", "iteration", "solved", "stop_reason", "trace"):
            self.assertIn(key, final)
        code_step = final["trace"][0]
        for key in ("node", "prompt", "response", "code", "usage", "latency_ms"):
            self.assertIn(key, code_step)
        self.assertEqual(final["pipeline"], "single_turn")


class TestPipelineSwitch(unittest.TestCase):
    def test_evaluate_one_dispatches(self):
        from agent import run_one as R

        rec = {"id": "probe", "split": "valid", "statement": STATEMENT,
               "sample_tests": SAMPLES, "holdout_tests": SAMPLES,
               "rating": 800, "rating_bucket": "800-1600"}
        client = MockClient([GOOD], repeat_last=True)
        out = R.evaluate_one(rec, client, cfg(), eval_tests="holdout", pipeline="single_turn")
        self.assertEqual(out["trace"]["pipeline"], "single_turn")
        self.assertEqual(out["row"]["eval_verdict"], "AC")

    def test_default_is_still_the_graph(self):
        from agent import run_one as R

        rec = {"id": "probe", "split": "valid", "statement": STATEMENT,
               "sample_tests": SAMPLES, "holdout_tests": SAMPLES,
               "rating": 800, "rating_bucket": "800-1600"}
        good = "```python\nprint(int(3))\n```"
        client = MockClient([good], repeat_last=True)
        out = R.evaluate_one(rec, client, cfg())      # no pipeline argument
        self.assertEqual(out["trace"]["pipeline"], "graph")


if __name__ == "__main__":
    unittest.main(verbosity=2)