import pytest

from qca.metrics import accuracy_drop, evaluate_max_drop, latency_summary


def test_latency_summary_percentiles():
    result = latency_summary([5, 1, 3, 2, 4])
    assert result["count"] == 5
    assert result["mean_ms"] == 3
    assert result["stddev_ms"] == pytest.approx(2**0.5)
    assert result["p50_ms"] == 3
    assert result["p95_ms"] == 5
    assert result["p99_ms"] == 5


def test_latency_rejects_invalid_data():
    with pytest.raises(ValueError):
        latency_summary([1, float("nan")])
    with pytest.raises(ValueError):
        latency_summary([-1, 2])


def test_accuracy_drop_is_percentage_points():
    assert accuracy_drop(0.95, 0.935) == pytest.approx(1.5)
    assert evaluate_max_drop(0.5, 1.0)
    assert not evaluate_max_drop(1.2, 1.0)


def test_accuracy_validates_range():
    with pytest.raises(ValueError):
        accuracy_drop(1.2, 0.9)


def test_latency_dispersion_is_zero_for_constant_measurements():
    result = latency_summary([4.0, 4.0, 4.0])
    assert result["stddev_ms"] == 0.0
