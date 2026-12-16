"""Sandboxed code execution and judging for the cp-agent project.

Public API:
    from sandbox import judge, judge_many, judge_batch, TestCase
    result = judge(code, "python", tests, time_limit_s=2.0, mem_limit_mb=256)
    # one sandbox for all tests (preferred for anything above a few tests):
    result = judge_many(code, "python", tests)
"""
from .judge import judge, judge_batch
from .batched import judge_many, run_many
from .types import TestCase, VERDICTS
from .compare import compare_output
from . import ns_guard

__all__ = ["judge", "judge_batch", "judge_many", "run_many", "TestCase", "VERDICTS",
           "compare_output", "ns_guard"]
__version__ = "0.1.0"