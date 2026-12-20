"""Paired statistics for the P4 ablation and scale-up.

Everything here is deterministic (fixed bootstrap seed) so re-running the
report on the same results file gives the same numbers.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile; q in [0, 1]."""
    vals = sorted(values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return float(vals[lo] * (1 - frac) + vals[hi] * frac)


def mcnemar_exact(base_only: int, var_only: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes.

    base_only = base passed, variant failed
    var_only  = base failed, variant passed
    """
    n = base_only + var_only
    if n == 0:
        return 1.0
    k = min(base_only, var_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired_diff(base: Sequence[bool], variant: Sequence[bool],
                iters: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Paired difference (variant - base) in percentage points + 95% CI.

    The CI is a percentile bootstrap that resamples *problems*, i.e. it keeps
    the pairing.
    """
    if len(base) != len(variant):
        raise ValueError("paired samples must have the same length")
    n = len(base)
    if n == 0:
        return {"n": 0, "delta_pp": 0.0, "ci95": [0.0, 0.0], "base_only": 0,
                "var_only": 0, "both": 0, "neither": 0, "mcnemar_p": 1.0}

    diffs = [(1 if v else 0) - (1 if b else 0) for b, v in zip(base, variant)]
    point = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(100.0 * total / n)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[min(iters - 1, int(0.975 * iters))]

    base_only = sum(1 for b, v in zip(base, variant) if b and not v)
    var_only = sum(1 for b, v in zip(base, variant) if v and not b)
    both = sum(1 for b, v in zip(base, variant) if b and v)
    neither = n - both - base_only - var_only
    return {
        "n": n,
        "delta_pp": round(point, 1),
        "ci95": [round(lo, 1), round(hi, 1)],
        "base_only": base_only,
        "var_only": var_only,
        "both": both,
        "neither": neither,
        "mcnemar_p": round(mcnemar_exact(base_only, var_only), 4),
    }


def agreement(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return 100.0 * sum(1 for x, y in zip(a, b) if x == y) / len(a)


def verdict_distribution(verdicts: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in verdicts:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def min_detectable_n(discordant_rate: float = 0.2, target_power: float = 0.8) -> Optional[int]:
    """Rough sample size where exact McNemar can reach p<0.05.

    Used only to state a limitation, not to compute any result: with n pairs and
    a discordant rate r, you need about 6-9 discordant pairs in one direction
    before the exact two-sided test can go below 0.05, i.e. n >= 6/r.
    """
    if discordant_rate <= 0:
        return None
    return int(math.ceil(6.0 / discordant_rate))