"""Sandboxed code execution and judging for the cp-agent project.

Public API:
    from sandbox import judge, judge_batch, TestCase
    result = judge(code, "python", tests, time_limit_s=2.0, mem_limit_mb=256)
"""
from .judge import judge, judge_batch
from .types import TestCase, VERDICTS
from .compare import compare_output

__all__ = ["judge", "judge_batch", "TestCase", "VERDICTS", "compare_output"]
__version__ = "0.1.0"