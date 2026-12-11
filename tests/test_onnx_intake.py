from __future__ import annotations

import pytest

onnx = pytest.importorskip("onnx")
TensorProto = onnx.TensorProto
helper = onnx.helper

from qca.onnx_intake import ModelIntakeError, inspect_onnx_model


def _write_model(path):
    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 10])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [3, 10], [0.1] * 30)
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [10], [0.0] * 10)
    flatten = helper.make_node("Flatten", ["image"], ["image_flat"], axis=1)
    node = helper.make_node("Gemm", ["image_flat", "weight", "bias"], ["scores"])
    graph = helper.make_graph([flatten, node], "tiny-classifier", [x], [y], [weight, bias])
    model = helper.make_model(
        graph, producer_name="qca-tests",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.save(model, path)


def test_inspect_valid_model_returns_hash_interface_and_operator_counts(tmp_path):
    path = tmp_path / "tiny.onnx"
    _write_model(path)
    manifest = inspect_onnx_model(path)
    assert len(manifest.model_sha256) == 64
    assert manifest.model_size_bytes == path.stat().st_size
    assert manifest.graph_name == "tiny-classifier"
    assert manifest.opsets == {"ai.onnx": 13}
    assert manifest.operator_counts == {"Flatten": 1, "Gemm": 1}
    assert manifest.inputs[0].name == "image"
    assert manifest.inputs[0].shape == [1, 3, 32, 32]
    assert manifest.outputs[0].name == "scores"


def test_rejects_missing_model(tmp_path):
    with pytest.raises(ModelIntakeError, match="does not exist"):
        inspect_onnx_model(tmp_path / "missing.onnx")


def test_rejects_wrong_extension(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"not an onnx model")
    with pytest.raises(ModelIntakeError, match="Expected a .onnx"):
        inspect_onnx_model(path)


def test_rejects_corrupt_onnx(tmp_path):
    path = tmp_path / "corrupt.onnx"
    path.write_bytes(b"not a protobuf")
    with pytest.raises(ModelIntakeError, match="validation failed"):
        inspect_onnx_model(path)
