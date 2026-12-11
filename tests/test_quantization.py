from __future__ import annotations

import pytest

from qca.quantization import validate_quantization_opset

onnx = pytest.importorskip("onnx")
helper = onnx.helper
TensorProto = onnx.TensorProto


def _write_model(path, opset):
    x = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3])
    node = helper.make_node("Relu", ["features"], ["scores"])
    graph = helper.make_graph([node], "opset-fixture", [x], [y])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    onnx.save(model, path)


def test_accepts_opset_13_for_per_channel_quantization(tmp_path):
    path = tmp_path / "opset13.onnx"
    _write_model(path, 13)
    assert validate_quantization_opset(path, per_channel=True) == 13


def test_rejects_opset_7_before_quantization(tmp_path):
    path = tmp_path / "opset7.onnx"
    _write_model(path, 7)
    with pytest.raises(ValueError, match="opset 10 or newer is required"):
        validate_quantization_opset(path, per_channel=True)


def test_rejects_per_channel_before_opset_13(tmp_path):
    path = tmp_path / "opset12.onnx"
    _write_model(path, 12)
    with pytest.raises(ValueError, match="axis is unavailable"):
        validate_quantization_opset(path, per_channel=True)


def test_allows_per_tensor_quantization_at_opset_10(tmp_path):
    path = tmp_path / "opset10.onnx"
    _write_model(path, 10)
    assert validate_quantization_opset(path, per_channel=False) == 10
