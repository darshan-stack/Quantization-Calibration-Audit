"""Small, dependency-light metric primitives."""
from __future__ import annotations

import math
from collections.abc import Sequence


def validate_finite(values: Sequence[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if not result:
        raise ValueError(f"{name} must contain at least one observation")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} contains NaN or infinite values")
    return result


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Return reproducible nearest-rank latency percentiles in milliseconds."""
    values = sorted(validate_finite(latencies_ms, "latencies_ms"))
    if any(value < 0 for value in values):
        raise ValueError("latencies_ms cannot contain negative values")

    def nearest_rank(percentile: float) -> float:
        index = max(0, math.ceil(percentile * len(values)) - 1)
        return values[index]

    return {
        "count": float(len(values)),
        "mean_ms": sum(values) / len(values),
        "p50_ms": nearest_rank(0.50),
        "p95_ms": nearest_rank(0.95),
        "p99_ms": nearest_rank(0.99),
        "min_ms": values[0],
        "max_ms": values[-1],
    }


def accuracy_drop(reference: float, candidate: float) -> float:
    """Return absolute accuracy drop in percentage points."""
    for name, value in (("reference", reference), ("candidate", candidate)):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} accuracy must be finite and in [0, 1]")
    return (reference - candidate) * 100.0


def evaluate_max_drop(observed_drop_pp: float, max_drop_pp: float) -> bool:
    if not math.isfinite(observed_drop_pp) or not math.isfinite(max_drop_pp):
        raise ValueError("drop and threshold must be finite")
    if max_drop_pp < 0:
        raise ValueError("max_drop_pp cannot be negative")
    return observed_drop_pp <= max_drop_pp
