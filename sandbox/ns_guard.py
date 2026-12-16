"""Namespace budget guard.

WSL2 only lets a session create a bounded total number of user namespaces
(user.max_user_namespaces = 62892) and the counter drains very slowly: once it
is exhausted every `bwrap` call fails with

    bwrap: Creating new namespace failed: No space left on device

and the host needs roughly 25 idle minutes to recover. Measured on this box:
300 sequential runs -> 0 failures; sustained runs of ~60k creations -> hard
failure, independent of how many run concurrently.

So the sandbox tracks how many namespaces it has asked for and, when a failure
shows up, stops hammering: it enters a cool-down, probes with a single cheap
bwrap run until it succeeds again, and only then lets work resume. Callers that
use the batched judge interface (one namespace per submission) stay far below
the cap.
"""
from __future__ import annotations

import logging
import threading
import time

from . import config, isolation

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SPAWNS = 0
_FAILURES = 0
_COOLDOWN_UNTIL = 0.0

# Warn/slow down when we approach the budget.
_SOFT_LIMIT = max(1, int(config.NS_BUDGET * 0.75))
_HARD_LIMIT = max(1, int(config.NS_BUDGET))


def stats() -> dict:
    with _LOCK:
        return {
            "spawns": _SPAWNS,
            "budget": _HARD_LIMIT,
            "consecutive_failures": _FAILURES,
            "cooldown_s": max(0.0, round(_COOLDOWN_UNTIL - time.time(), 1)),
        }


def before_spawn() -> None:
    """Block while the host is in a namespace-exhausted cool-down."""
    global _SPAWNS
    with _LOCK:
        _SPAWNS += 1
        n = _SPAWNS
    if n % 500 == 0:
        log.info("sandbox spawns: %d/%d", n, _HARD_LIMIT)

    _wait_for_cooldown()

    if n > _SOFT_LIMIT:
        # Getting close to the cap: slow down instead of racing into it.
        time.sleep(0.05 if n < _HARD_LIMIT else 0.5)


def report_success() -> None:
    global _FAILURES
    with _LOCK:
        _FAILURES = 0


def report_infra_failure(message: str) -> None:
    """A bwrap namespace error was observed: enter (or extend) a cool-down."""
    global _FAILURES, _COOLDOWN_UNTIL
    with _LOCK:
        _FAILURES += 1
        backoff = min(900.0, 30.0 * (2 ** (_FAILURES - 1)))
        _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, time.time() + backoff)
        failures = _FAILURES
        cooldown = backoff
    log.warning(
        "sandbox infrastructure failure #%d (%s); cooling down %.0fs "
        "(total spawns %d/%d)",
        failures, message[:120], cooldown, _SPAWNS, _HARD_LIMIT,
    )


def _wait_for_cooldown() -> None:
    """Sleep through the cool-down, then probe until a sandbox can be created."""
    while True:
        with _LOCK:
            remaining = _COOLDOWN_UNTIL - time.time()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 5.0))
        with _LOCK:
            if _COOLDOWN_UNTIL <= time.time():
                break
    # Cool-down elapsed: verify with a single cheap namespace before resuming.
    while True:
        ok, detail = isolation.probe()
        if ok:
            log.info("sandbox recovered after cool-down")
            return
        log.warning("sandbox still unavailable (%s); waiting 30s", detail[:120])
        time.sleep(30.0)