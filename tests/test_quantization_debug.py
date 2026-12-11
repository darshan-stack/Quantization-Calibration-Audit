import numpy as np
import pytest

from qca.config import AuditConfig
from qca.quantization_debug import _activation_error


def test_activation_error_reports_zero_for_identical_tensors():
    tensor = np.arange(12, dtype=np.float32).reshape(3, 4)
    metrics = _activation_error(tensor, tensor.copy())
    assert metrics["shape_mismatch"] == 0
    assert metrics["max_absolute_error"] == 0.0
    assert metrics["mean_absolute_error"] == 0.0
    assert metrics["normalized_rmse"] == 0.0


def test_activation_error_reports_quantization_delta():
    reference = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    candidate = np.array([0.0, 0.9, 2.1], dtype=np.float32)
    metrics = _activation_error(reference, candidate)
    assert metrics["max_absolute_error"] == pytest.approx(0.1)
    assert metrics["mean_absolute_error"] == pytest.approx(0.0666667, rel=1e-5)
    assert metrics["normalized_rmse"] > 0


def test_activation_error_detects_shape_mismatch():
    metrics = _activation_error(np.zeros((2,)), np.zeros((3,)))
    assert metrics["shape_mismatch"] == 1
    assert metrics["normalized_rmse"] is None


def test_activation_error_marks_non_finite_data_unavailable():
    metrics = _activation_error(np.array([np.nan]), np.array([0.0]))
    assert metrics["max_absolute_error"] is None
    assert metrics["normalized_rmse"] is None



def test_activation_error_ranking_aggregates_by_tensor_and_sorts():
    from qca.quantization_debug import _rank_activation_errors

    ranked = _rank_activation_errors([
        {
            "tensor": "early",
            "producer_op": "Conv",
            "normalized_rmse": 0.2,
            "mean_absolute_error": 0.1,
        },
        {
            "tensor": "early",
            "producer_op": "Conv",
            "normalized_rmse": 0.4,
            "mean_absolute_error": 0.2,
        },
        {
            "tensor": "late",
            "producer_op": "Relu",
            "normalized_rmse": 0.1,
            "mean_absolute_error": 0.05,
        },
    ])

    assert [item["tensor"] for item in ranked] == ["early", "late"]
    assert ranked[0]["producer_op"] == "Conv"
    assert ranked[0]["sample_count"] == 2
    assert ranked[0]["mean_normalized_rmse"] == pytest.approx(0.3)
    assert ranked[0]["max_normalized_rmse"] == pytest.approx(0.4)



def test_activation_debug_is_opt_in_and_rejects_negative_sample_count():
    assert AuditConfig().activation_debug_samples == 0
    with pytest.raises(ValueError):
        AuditConfig(activation_debug_samples=-1)
