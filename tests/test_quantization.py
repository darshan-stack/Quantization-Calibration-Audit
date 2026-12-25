from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qca.config import AuditConfig
from qca.quantization import (
    _verify_prepared_model_equivalence,
    quantize_onnx_model,
    validate_quantization_opset,
    verify_opset_conversion_equivalence,
)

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

    def rewind(self) -> None:
        self._done = False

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


def test_prepared_graph_equivalence_uses_and_rewinds_calibration_samples(tmp_path):
    source = tmp_path / "source.onnx"
    _write_conv_bn_model(source)
    reader = _OneSampleReader()

    result = _verify_prepared_model_equivalence(source, source, reader)

    assert result["status"] == "passed"
    assert result["samples_tested"] == 1
    assert result["mismatched_pairs"] == 0
    # The PTQ reader must still provide its complete deterministic stream.
    assert reader.get_next() is not None
    assert reader.get_next() is None


def test_prepared_graph_equivalence_rejects_changed_outputs(tmp_path):
    source = tmp_path / "source.onnx"
    prepared = tmp_path / "prepared.onnx"
    _write_conv_bn_model(source)
    model = onnx.load(str(source))
    bias = next(item for item in model.graph.initializer if item.name == "bias")
    bias.CopyFrom(onnx.numpy_helper.from_array(np.array([5.0], dtype=np.float32), "bias"))
    onnx.save(model, prepared)

    result = _verify_prepared_model_equivalence(source, prepared, _OneSampleReader())

    assert result["status"] == "failed"
    assert result["mismatched_pairs"] > 0


def test_non_rewindable_reader_skips_preprocessing_verification(tmp_path):
    source = tmp_path / "source.onnx"
    _write_conv_bn_model(source)

    class NonRewindableReader:
        def get_next(self):
            return {"images": np.ones((1, 1, 4, 4), dtype=np.float32)}

    result = _verify_prepared_model_equivalence(source, source, NonRewindableReader())

    assert result["status"] == "skipped"
    assert "not rewindable" in result["reason"]


def test_quantization_falls_back_to_source_when_graph_parity_fails(tmp_path, monkeypatch):
    import onnxruntime.quantization as ort_quant

    import qca.quantization as qca_quantization

    source = tmp_path / "conv_bn.onnx"
    destination = tmp_path / "conv_bn.int8.onnx"
    _write_conv_bn_model(source)
    observed = {}

    def reject_prepared_graph(*args, **kwargs):
        return {"status": "failed", "reason": "deliberate test mismatch"}

    def fake_quantize_static(**kwargs):
        observed["model_input"] = kwargs["model_input"]
        Path(kwargs["model_output"]).write_bytes(b"fake-quantized-model")

    monkeypatch.setattr(
        qca_quantization, "_verify_prepared_model_equivalence", reject_prepared_graph
    )
    monkeypatch.setattr(ort_quant, "quantize_static", fake_quantize_static)

    info = quantize_onnx_model(source, destination, _OneSampleReader(), AuditConfig())

    assert info["graph_preprocessing"]["status"] == "fallback"
    assert info["graph_preprocessing"]["verification"]["status"] == "failed"
    assert observed["model_input"] == str(source.resolve())
    assert destination.is_file()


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



@pytest.mark.parametrize("num_samples", [0, -1, True, 1.5])
def test_opset_equivalence_rejects_invalid_sample_count_before_model_loading(num_samples):
    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        verify_opset_conversion_equivalence(
            "missing-source.onnx",
            "missing-converted.onnx",
            num_samples=num_samples,
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("rtol", -1.0),
        ("rtol", float("nan")),
        ("atol", float("inf")),
        ("atol", True),
    ],
)
def test_opset_equivalence_rejects_invalid_tolerances_before_model_loading(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a finite non-negative number"):
        verify_opset_conversion_equivalence(
            "missing-source.onnx",
            "missing-converted.onnx",
            **{name: value},
        )
