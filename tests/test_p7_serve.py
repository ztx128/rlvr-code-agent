"""Tests for the P7 serving features that do not need a GPU or an API key.

    python -m unittest tests.test_p7_serve -v
"""
from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent.envloader import estimate_cost, price_pair  # noqa: E402
from agent.graph import AgentConfig, run_agent  # noqa: E402
from agent.llm import MockClient  # noqa: E402

SAMPLES = [{"input": "1 2\n", "output": "3\n"}]
STATEMENT = "输入两个整数 a 和 b，输出它们的和。"

ANALYSIS = "题意：读入两个数并相加。"
PLAN = "思路：读取全部输入，取前两个整数相加输出。"
CODE = ("思路：读入两个数相加\n\n```python\nimport sys\n"
        "nums = sys.stdin.read().split()\nprint(int(nums[0]) + int(nums[1]))\n```")


class TestGraphEvents(unittest.TestCase):
    """The API streams the multi-turn graph through `on_event`."""

    def test_run_agent_emits_progress_events(self):
        client = MockClient([ANALYSIS, PLAN, CODE])
        events = []
        final = run_agent(client, AgentConfig(max_iter=1, enable_reflect=True),
                          STATEMENT, SAMPLES, on_event=events.append)
        kinds = [e["type"] for e in events]
        for expected in ("analyze", "plan", "code", "judge"):
            self.assertIn(expected, kinds)
        judge = [e for e in events if e["type"] == "judge"][-1]
        self.assertEqual(judge["verdict"], "AC")
        self.assertEqual(judge["passed"], 1)
        self.assertTrue(final["solved"])

    def test_events_are_optional(self):
        client = MockClient([ANALYSIS, PLAN, CODE])
        final = run_agent(client, AgentConfig(max_iter=1), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])


class TestMultiTurnLanguage(unittest.TestCase):
    """The multi-turn graph must ask the model for the selected language."""

    CPP_ANSWER = ("思路：读入两个数相加\n\n```cpp\n#include <iostream>\n"
                  "int main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<'\\n';}\n```")

    def _prompts(self, lang: str):
        client = MockClient([ANALYSIS, PLAN, self.CPP_ANSWER])
        final = run_agent(client, AgentConfig(max_iter=1, lang=lang), STATEMENT, SAMPLES)
        return client, final

    def test_cpp_code_prompt_asks_for_cpp(self):
        client, final = self._prompts("cpp")
        code_prompt = client.calls[2]["messages"][-1]["content"]
        self.assertIn("C++17", code_prompt)
        self.assertIn("```cpp", code_prompt)
        self.assertNotIn("sys.stdin", code_prompt)

    def test_cpp_plan_prompt_mentions_target_language(self):
        client, _ = self._prompts("cpp")
        plan_prompt = client.calls[1]["messages"][-1]["content"]
        self.assertIn("C++17", plan_prompt)

    def test_python_prompts_stay_python(self):
        client, _ = self._prompts("python")
        code_prompt = client.calls[2]["messages"][-1]["content"]
        self.assertIn("Python 3", code_prompt)
        self.assertIn("```python", code_prompt)
        self.assertNotIn("C++17", code_prompt)

    def test_cpp_code_block_is_extracted(self):
        _, final = self._prompts("cpp")
        self.assertIn("#include <iostream>", final["code"])
        self.assertTrue(final["solved"])


class TestCostEstimate(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in
                       ("LLM_PRICE_IN_PER_M", "LLM_PRICE_OUT_PER_M")}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_cost_uses_configured_prices(self):
        os.environ["LLM_PRICE_IN_PER_M"] = "2"
        os.environ["LLM_PRICE_OUT_PER_M"] = "8"
        self.assertEqual(price_pair(), (2.0, 8.0))
        # 1M in + 1M out = 2 + 8 = ¥10
        self.assertAlmostEqual(estimate_cost(1_000_000, 1_000_000), 10.0, places=6)
        # the measured A+B strong run: 678 prompt + 2341 completion -> ~¥0.0201
        self.assertAlmostEqual(estimate_cost(678, 2341), 0.020084, places=6)

    def test_cost_is_none_without_prices(self):
        os.environ.pop("LLM_PRICE_IN_PER_M", None)
        os.environ.pop("LLM_PRICE_OUT_PER_M", None)
        self.assertIsNone(estimate_cost(1000, 1000))


if __name__ == "__main__":
    unittest.main()