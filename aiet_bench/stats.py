"""Statistics helpers: Wilson intervals and latency distribution summaries."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

Z95 = 1.959963984540054

# benchmark.md §4.2 review comment: p99 from a short run is unstable. Below this many
# samples the report marks p99 (and p99 - p50) as unreliable instead of hiding it.
P99_MIN_SAMPLES = 100


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Never Wald (benchmark.md §6.1)."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def proportion(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else math.nan, "ci95": [lo, hi]}


def summarize(values: Iterable[float]) -> dict:
    """Distribution summary used for every timing metric.

    Jitter is reported three ways (benchmark.md §4.2): std, IQR, and the tail excursion
    p99 - p50, which is the one that breaks control loops.
    """
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0}
    p = np.percentile(arr, [25, 50, 75, 95, 99])
    return {
        "n": n,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "min": float(arr.min()),
        "p25": float(p[0]),
        "p50": float(p[1]),
        "p75": float(p[2]),
        "p95": float(p[3]),
        "p99": float(p[4]),
        "max": float(arr.max()),
        "iqr": float(p[2] - p[0]),
        "p99_minus_p50": float(p[4] - p[1]),
        "p99_reliable": n >= P99_MIN_SAMPLES,
    }


def median_iqr(values: Iterable[float]) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    q = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "p25": float(q[0]), "median": float(q[1]), "p75": float(q[2])}
