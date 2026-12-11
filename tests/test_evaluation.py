from __future__ import annotations

import pytest

from qca.evaluation import compare_evaluations


def _result(
    *,
    split: str = "validation",
    accuracy: float = 0.9,
    latency: float = 10.0,
    size: int = 1000,
    sample_ids: list[str] | None = None,
) -> dict:
    ids = sample_ids or [f"id-{index:03d}" for index in range(20)]
    return {
        "split": split,
        "sample_count": len(ids),
        "sample_ids": ids,
        "top1_accuracy": accuracy,
        "correctness": [index < round(accuracy * len(ids)) for index in range(len(ids))],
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
    candidate = _result(sample_ids=["different"])
    with pytest.raises(ValueError, match="sample IDs/order differ"):
        compare_evaluations(_result(), candidate)


def test_compare_rejects_same_count_but_different_sample_order():
    reference = _result(sample_ids=["a", "b", "c"])
    candidate = _result(sample_ids=["b", "a", "c"])
    with pytest.raises(ValueError, match="sample IDs/order differ"):
        compare_evaluations(reference, candidate)
