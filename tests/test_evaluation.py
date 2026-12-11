from __future__ import annotations

import pytest

from qca.evaluation import compare_evaluations


def _result(*, split="validation", accuracy=0.9, latency=10.0, size=1000):
    return {
        "split": split,
        "sample_count": 20,
        "top1_accuracy": accuracy,
        "latency_ms": {"mean_ms": latency},
        "model_size_bytes": size,
    }


def test_compare_reports_accuracy_latency_and_size_deltas():
    result = compare_evaluations(
        _result(accuracy=0.95, latency=20.0, size=1000),
        _result(accuracy=0.94, latency=10.0, size=600),
    )
    assert result["accuracy_drop_pp"] == pytest.approx(1.0)
    assert result["speedup"] == pytest.approx(2.0)
    assert result["model_size_reduction_percent"] == pytest.approx(40.0)
    assert result["mean_latency_change_percent"] == pytest.approx(-50.0)


def test_compare_rejects_different_splits():
    with pytest.raises(ValueError, match="same evaluation split"):
        compare_evaluations(_result(split="validation"), _result(split="test"))


def test_compare_rejects_different_sample_counts():
    candidate = _result()
    candidate["sample_count"] = 19
    with pytest.raises(ValueError, match="sample counts differ"):
        compare_evaluations(_result(), candidate)
