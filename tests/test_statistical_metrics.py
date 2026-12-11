from __future__ import annotations

import pytest

from qca.metrics import exact_mcnemar_pvalue, wilson_interval


@pytest.mark.parametrize(
    ("successes", "total"),
    [(0, 1), (1, 1), (0, 10), (10, 10), (5, 10)],
)
def test_wilson_interval_is_bounded_and_contains_observed_rate(successes, total):
    lower, upper = wilson_interval(successes, total)
    observed = successes / total
    assert 0.0 <= lower <= observed <= upper <= 1.0


def test_wilson_interval_for_one_sample_is_not_overconfident():
    lower, upper = wilson_interval(1, 1)
    assert lower < 1.0
    assert upper == 1.0


def test_wilson_interval_rejects_invalid_counts_and_confidence():
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    with pytest.raises(ValueError):
        wilson_interval(1, 1, 0.8)


def test_exact_mcnemar_handles_no_discordance_and_symmetric_counts():
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(4, 4) == 1.0
    assert exact_mcnemar_pvalue(10, 0) < 0.01


def test_exact_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        exact_mcnemar_pvalue(-1, 2)
