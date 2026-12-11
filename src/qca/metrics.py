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
    """Return latency percentiles, mean and population dispersion in milliseconds."""
    values = sorted(validate_finite(latencies_ms, "latencies_ms"))
    if any(value < 0 for value in values):
        raise ValueError("latencies_ms cannot contain negative values")

    def nearest_rank(percentile: float) -> float:
        index = max(0, math.ceil(percentile * len(values)) - 1)
        return values[index]

    mean = sum(values) / len(values)
    standard_deviation = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    return {
        "count": float(len(values)),
        "mean_ms": mean,
        "stddev_ms": standard_deviation,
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


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return a two-sided Wilson score interval without external dependencies."""
    if total < 1 or successes < 0 or successes > total:
        raise ValueError("Require total >= 1 and 0 <= successes <= total")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    # Two-sided normal critical values for commonly used confidence levels.
    z_values = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
    if confidence not in z_values:
        raise ValueError("confidence must be one of 0.90, 0.95, or 0.99")
    z = z_values[confidence]
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denominator
    margin = z * math.sqrt((p * (1.0 - p) / total) + z2 / (4.0 * total * total)) / denominator
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return min(lower, p), max(upper, p)


def exact_mcnemar_pvalue(fp32_only_correct: int, int8_only_correct: int) -> float:
    """Two-sided exact McNemar binomial p-value for paired discordant predictions."""
    if fp32_only_correct < 0 or int8_only_correct < 0:
        raise ValueError("Discordant counts cannot be negative")
    n = fp32_only_correct + int8_only_correct
    if n == 0:
        return 1.0
    k = min(fp32_only_correct, int8_only_correct)
    # P[X <= k] for X ~ Binomial(n, 0.5); symmetry gives the two-sided value.
    term = 2.0 ** (-n)
    cumulative = term
    for i in range(1, k + 1):
        term *= (n - i + 1) / i
        cumulative += term
    return min(1.0, 2.0 * cumulative)
