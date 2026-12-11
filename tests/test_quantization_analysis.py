from __future__ import annotations

import numpy as np
import pytest
import onnx
from onnx import TensorProto, helper, numpy_helper

from qca.quantization_analysis import analyze_quantization_graph


def _write_pair(tmp_path):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    weights = numpy_helper.from_array(
        np.asarray([[1.0, -2.0], [0.5, 0.0]], dtype=np.float32),
        name="weights",
    )
    source = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["input", "weights"], ["output"])],
            "source",
            [x],
            [y],
            initializer=[weights],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    source_path = tmp_path / "source.onnx"
    onnx.save(source, source_path)

    qweights = numpy_helper.from_array(
        np.asarray([[10, -20], [5, 0]], dtype=np.int8),
        name="weights_quantized",
    )
    scales = numpy_helper.from_array(np.asarray(0.1, dtype=np.float32), name="weights_scale")
    zero = numpy_helper.from_array(np.asarray(0, dtype=np.int8), name="weights_zero_point")
    quantized = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "DequantizeLinear",
                    ["weights_quantized", "weights_scale", "weights_zero_point"],
                    ["weights_dequantized"],
                ),
                helper.make_node("MatMul", ["input", "weights_dequantized"], ["output"]),
            ],
            "quantized",
            [x],
            [y],
            initializer=[qweights, scales, zero],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    quantized_path = tmp_path / "quantized.onnx"
    onnx.save(quantized, quantized_path)
    return source_path, quantized_path


def test_analyze_quantization_graph_reports_weight_distribution_and_qparams(tmp_path):
    source, quantized = _write_pair(tmp_path)
    result = analyze_quantization_graph(source, quantized)

    assert result["source_weight_tensor_count"] == 1
    weight = result["source_weight_distributions"][0]
    assert weight["tensor"] == "weights"
    assert weight["distribution"]["abs_max"] == 2.0
    assert weight["distribution"]["zero_fraction"] == 0.25

    assert result["quantized_weight_tensor_count"] == 1
    parameter = result["qdq_parameters"][0]
    assert parameter["is_weight"] is True
    assert parameter["scale_count"] == 1
    assert parameter["scale_min"] == pytest.approx(0.1)
    assert parameter["zero_point_min"] == 0
    assert result["operator_quantization_coverage"]["qdq_adjacent_operator_counts"] == {
        "MatMul": 1
    }


def test_analysis_rejects_invalid_tensor_limit(tmp_path):
    source, quantized = _write_pair(tmp_path)
    try:
        analyze_quantization_graph(source, quantized, max_weight_tensors=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("Expected invalid tensor limit to fail")
