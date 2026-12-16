"""Default knobs for the sandbox.

Every value can be overridden through an environment variable so batch
experiments and ablations do not need code changes. Values here are defaults,
not promises: see sandbox/README.md for which limits are hard and which are
approximate.
"""
from __future__ import annotations

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# ---- time ----
DEFAULT_TIME_LIMIT_S = _env_float("CPAGENT_TIME_LIMIT_S", 2.0)
# Python is slower than C++ for the same algorithm; the user asked for a
# configurable multiplier (default x3).
PY_TIME_MULT = _env_float("CPAGENT_PY_TIME_MULT", 3.0)
CPP_TIME_MULT = _env_float("CPAGENT_CPP_TIME_MULT", 1.0)
# Extra wall-clock slack before the hard kill. The CPU rlimit is the real
# backstop; this slack only avoids killing a process that is already exiting.
WALL_GRACE_S = _env_float("CPAGENT_WALL_GRACE_S", 0.25)

# ---- memory ----
DEFAULT_MEM_LIMIT_MB = _env_int("CPAGENT_MEM_LIMIT_MB", 256)
# RLIMIT_AS is deliberately loose ("only stop runaway"): mem_limit * AS_FACTOR
# with a floor, so legitimate large virtual reservations (JIT, Python arenas)
# are not killed. Real enforcement is RSS polling, which is approximate.
AS_FACTOR = _env_float("CPAGENT_AS_FACTOR", 4.0)
AS_FLOOR_MB = _env_int("CPAGENT_AS_FLOOR_MB", 512)
POLL_INTERVAL_S = _env_float("CPAGENT_POLL_INTERVAL_S", 0.005)

# ---- process / output ----
OUTPUT_LIMIT_BYTES = _env_int("CPAGENT_OUTPUT_LIMIT_BYTES", 8 * 1024 * 1024)
# RLIMIT_NPROC is only set inside the sandbox (user namespace). Applying it in
# fallback mode would count the caller's real user and can wedge the session.
NPROC = _env_int("CPAGENT_NPROC", 64)
# WSL2 degrades badly when many namespaces are created at once (measured:
# 0/300 failures sequentially, 400/400 at 8-way concurrency, and the failure
# persists for minutes). Cap concurrent sandbox processes process-wide.
MAX_CONCURRENT_RUNS = _env_int("CPAGENT_MAX_CONCURRENT_RUNS", 4)
# WSL2 caps the total user namespaces a session can create (62892 on this
# box) and drains the counter slowly. Stay well under it; ns_guard slows
# down near the budget and pauses on failure.
NS_BUDGET = _env_int("CPAGENT_NS_BUDGET", 40000)

# ---- compile ----
COMPILE_TIMEOUT_S = _env_float("CPAGENT_COMPILE_TIMEOUT_S", 30.0)
COMPILE_MEM_MB = _env_int("CPAGENT_COMPILE_MEM_MB", 2048)
CPP_STANDARD = os.environ.get("CPAGENT_CPP_STANDARD", "-std=c++17")
CPP_OPT = os.environ.get("CPAGENT_CPP_OPT", "-O2")

# ---- behaviour ----
STOP_ON_FIRST_FAIL = _env_bool("CPAGENT_STOP_ON_FIRST_FAIL", True)
ISOLATE = _env_bool("CPAGENT_ISOLATE", True)
# If bwrap is missing/broken: still run (with a loud warning) instead of
# failing every judge call. Set CPAGENT_ALLOW_FALLBACK=0 to make it fatal.
ALLOW_FALLBACK = _env_bool("CPAGENT_ALLOW_FALLBACK", True)

CACHE_DIR = os.environ.get("CPAGENT_SANDBOX_CACHE") or os.path.join(
    os.path.expanduser("~"), ".cache", "cpagent", "sandbox"
)

PYTHON_BIN = os.environ.get("CPAGENT_PYTHON") or "/usr/bin/python3"

DEFAULTS = {
    "time_limit_s": DEFAULT_TIME_LIMIT_S,
    "mem_limit_mb": DEFAULT_MEM_LIMIT_MB,
    "py_time_mult": PY_TIME_MULT,
    "float_tol": 0.0,
    "stop_on_first_fail": STOP_ON_FIRST_FAIL,
    "isolate": ISOLATE,
}