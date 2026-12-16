"""Unit tests for the agent, driven entirely by the mock LLM backend.

    python3 -m unittest discover -s tests -v

No network, no API key, no sandbox-heavy work: every conditional edge of the
LangGraph workflow is exercised with scripted model responses.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.extract import extract_code, extract_two  # noqa: E402
from agent.graph import AgentConfig, parse_kind, run_agent  # noqa: E402
from agent.llm import MockClient, Usage, mask_key  # noqa: E402

SAMPLES = [{"input": "1 2\n", "output": "3\n"}]
STATEMENT = "输入两个整数 a 和 b，输出它们的和。"

GOOD = "```python\nimport sys\nnums = sys.stdin.read().split()\nprint(int(nums[0]) + int(nums[1]))\n```"
BAD = "```python\nimport sys\nnums = sys.stdin.read().split()\nprint(int(nums[0]) - int(nums[1]))\n```"
ANALYSIS = "输入：一行两个整数。输出：和。复杂度 O(1)。"
PLAN = "1. 读入两个数\n2. 相加\n复杂度：O(1)"


class TestExtract(unittest.TestCase):
    def test_tagged_python(self):
        self.assertIn("print(1)", extract_code("说明\n```python\nprint(1)\n```\n尾部文字"))

    def test_last_block_wins(self):
        text = "```python\nprint('draft')\n```\n改一版：\n```python\nprint('final')\n```"
        self.assertIn("final", extract_code(text))
        self.assertNotIn("draft", extract_code(text))

    def test_untagged_block(self):
        self.assertIn("print(2)", extract_code("```\nprint(2)\n```"))

    def test_no_fence_but_code(self):
        self.assertIn("print(3)", extract_code("print(3)"))

    def test_prose_only_returns_empty(self):
        self.assertEqual(extract_code("这道题用贪心即可。"), "")

    def test_extract_two_blocks(self):
        brute, gen = extract_two("```python\nprint(0)\n```\n```python\nprint(1)\n```")
        self.assertIn("print(0)", brute)
        self.assertIn("print(1)", gen)

    def test_parse_kind(self):
        self.assertEqual(parse_kind('{"kind": "rethink", "reason": "算法不对"}'), "rethink")
        self.assertEqual(parse_kind("建议 rethink 一下"), "rethink")
        self.assertEqual(parse_kind("无法判断"), "fix")


class TestGraphEdges(unittest.TestCase):
    def _cfg(self, **kw):
        base = dict(max_iter=3, enable_stress=False, enable_reflect=True)
        base.update(kw)
        return AgentConfig(**base)

    def test_happy_path_passes_on_first_iteration(self):
        client = MockClient([ANALYSIS, PLAN, GOOD])
        final = run_agent(client, self._cfg(enable_reflect=False), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        self.assertEqual(final["verdict"], "AC")
        self.assertEqual(final["iteration"], 1)
        self.assertEqual(final["stop_reason"], "passed")
        nodes = [s["node"] for s in final["trace"]]
        self.assertEqual(nodes, ["analyze", "plan", "code", "run_samples"])

    def test_failure_triggers_reflect_then_fix(self):
        client = MockClient([ANALYSIS, PLAN, BAD, '{"kind": "fix", "reason": "符号写反"}', GOOD])
        final = run_agent(client, self._cfg(), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        self.assertEqual(final["iteration"], 2)
        nodes = [s["node"] for s in final["trace"]]
        self.assertIn("reflect", nodes)
        self.assertEqual(nodes.count("code"), 2)
        self.assertEqual(nodes[-1], "run_samples")

    def test_rethink_routes_back_to_plan(self):
        client = MockClient([ANALYSIS, PLAN, BAD, '{"kind": "rethink"}', PLAN, GOOD])
        final = run_agent(client, self._cfg(), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        nodes = [s["node"] for s in final["trace"]]
        self.assertEqual(nodes.count("plan"), 2)
        order = [n for n in nodes if n in ("plan", "code", "reflect")]
        self.assertEqual(order, ["plan", "code", "reflect", "plan", "code"])

    def test_max_iteration_stops_without_solving(self):
        client = MockClient([ANALYSIS, PLAN, BAD], repeat_last=True)
        final = run_agent(client, self._cfg(max_iter=2, enable_reflect=False), STATEMENT, SAMPLES)
        self.assertFalse(final["solved"])
        self.assertEqual(final["iteration"], 2)
        self.assertEqual(final["stop_reason"], "max_iter")
        self.assertEqual([s["node"] for s in final["trace"]].count("code"), 2)

    def test_reflect_disabled_retries_code_directly(self):
        client = MockClient([ANALYSIS, PLAN, BAD, GOOD])
        final = run_agent(client, self._cfg(enable_reflect=False), STATEMENT, SAMPLES)
        self.assertTrue(final["solved"])
        nodes = [s["node"] for s in final["trace"]]
        self.assertNotIn("reflect", nodes)
        self.assertEqual(nodes.count("code"), 2)

    def test_stress_runs_after_samples_pass(self):
        stress_reply = "```python\nprint(0)\n```\n```python\nprint(1)\n```"
        client = MockClient([ANALYSIS, PLAN, GOOD, stress_reply])
        final = run_agent(client, self._cfg(max_iter=2, enable_reflect=False, enable_stress=True),
                          STATEMENT, SAMPLES)
        nodes = [s["node"] for s in final["trace"]]
        self.assertIn("stress", nodes)
        stress_step = [s for s in final["trace"] if s["node"] == "stress"][0]
        self.assertTrue(stress_step["brute_found"])
        self.assertIsNotNone(stress_step.get("counterexample"))
        # the counterexample forces another code iteration, then max_iter stops it
        self.assertEqual(final["stop_reason"], "max_iter")

    def test_prompts_never_contain_hidden_tests(self):
        client = MockClient([ANALYSIS, PLAN, GOOD])
        run_agent(client, self._cfg(enable_reflect=False), STATEMENT, SAMPLES)
        joined = "\n".join(c["messages"][-1]["content"] for c in client.calls)
        self.assertIn(STATEMENT, joined)
        for forbidden in ("holdout_tests", "reward_tests", "private_tests"):
            self.assertNotIn(forbidden, joined)

    def test_trace_records_usage_per_step(self):
        client = MockClient([ANALYSIS, PLAN, GOOD])
        final = run_agent(client, self._cfg(enable_reflect=False), STATEMENT, SAMPLES)
        llm_steps = [s for s in final["trace"] if "usage" in s]
        self.assertEqual(len(llm_steps), 3)
        for step in llm_steps:
            self.assertGreater(step["usage"]["total_tokens"], 0)
            self.assertEqual(step["usage"]["prompt_tokens"] + step["usage"]["completion_tokens"],
                             step["usage"]["total_tokens"])


class TestClient(unittest.TestCase):
    def test_mock_records_calls(self):
        client = MockClient(["a", "b"])
        client.chat([{"role": "user", "content": "x"}])
        client.chat([{"role": "user", "content": "y"}])
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.summary()["calls"], 2)

    def test_mock_repeat_last(self):
        client = MockClient(["only"])
        for _ in range(3):
            self.assertEqual(client.chat([{"role": "user", "content": "x"}]).text, "only")

    def test_mask_key_never_leaks(self):
        self.assertEqual(mask_key(""), "<unset>")
        self.assertNotIn("abcd1234efgh", mask_key("abcd1234efgh"))
        self.assertEqual(mask_key("abc"), "***")

    def test_usage_add(self):
        a = Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        a.add(Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30, reasoning_tokens=5))
        self.assertEqual((a.prompt_tokens, a.completion_tokens, a.total_tokens), (11, 22, 33))
        self.assertEqual(a.reasoning_tokens, 5)

    def test_meter_cost_without_prices(self):
        client = MockClient(["x" * 40])
        client.chat([{"role": "user", "content": "y" * 40}])
        summary = client.summary()
        self.assertIsNone(summary["cost_estimate"])
        self.assertFalse(summary["priced"])


if __name__ == "__main__":
    unittest.main(verbosity=2)