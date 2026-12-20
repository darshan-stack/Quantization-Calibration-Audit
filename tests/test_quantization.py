from __future__ import annotations

import numpy as np
import pytest

from qca.config import AuditConfig
from qca.quantization import quantize_onnx_model, validate_quantization_opset

onnx = pytest.importorskip("onnx")
helper = onnx.helper
TensorProto = onnx.TensorProto


class _OneSampleReader:
    def __init__(self) -> None:
        self._done = False

    def get_next(self):
        if self._done:
            return None
        self._done = True
        return {"images": np.ones((1, 1, 4, 4), dtype=np.float32)}

    def summary(self):
        return {"sample_count": 1, "sample_ids": ["ones"]}


def _write_conv_bn_model(path) -> None:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 1, 4, 4])
    nodes = [
        helper.make_node("Conv", ["images", "weights", "bias"], ["conv"], kernel_shape=[1, 1]),
        helper.make_node(
            "BatchNormalization",
            ["conv", "scale", "offset", "mean", "variance"],
            ["scores"],
        ),
    ]
    initializers = [
        onnx.numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "weights"),
        onnx.numpy_helper.from_array(np.zeros((1,), dtype=np.float32), "bias"),
        onnx.numpy_helper.from_array(np.ones((1,), dtype=np.float32), "scale"),
        onnx.numpy_helper.from_array(np.zeros((1,), dtype=np.float32), "offset"),
        onnx.numpy_helper.from_array(np.zeros((1,), dtype=np.float32), "mean"),
        onnx.numpy_helper.from_array(np.ones((1,), dtype=np.float32), "variance"),
    ]
    graph = helper.make_graph(nodes, "conv-bn-fixture", [x], [y], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, path)


def test_quantization_folds_batch_normalization_before_qdq(tmp_path):
    source = tmp_path / "conv_bn.onnx"
    destination = tmp_path / "conv_bn.int8.onnx"
    _write_conv_bn_model(source)

    info = quantize_onnx_model(source, destination, _OneSampleReader(), AuditConfig())

    assert info["graph_preprocessing"]["status"] == "applied"
    quantized = onnx.load(str(destination))
    assert not any(node.op_type == "BatchNormalization" for node in quantized.graph.node)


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
