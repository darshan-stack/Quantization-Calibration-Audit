"""Native ORT PTQ integration test for a YOLOv8-shaped detector fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from qca.config import AuditConfig
from qca.detection_runner import evaluate_yolov8_onnx_pair
from qca.quantization import quantize_onnx_model


class _CalibrationReader:
    """Small rewindable calibration stream for the detector's exact input."""

    def __init__(self) -> None:
        self._index = 0
        self._samples = [
            {"images": np.full((1, 3, 32, 32), value, dtype=np.float32)}
            for value in (0.2, 0.4, 0.6, 0.8)
        ]

    def get_next(self):
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def rewind(self) -> None:
        self._index = 0

    def summary(self):
        return {
            "sample_count": len(self._samples),
            "sample_ids": ["cal-0", "cal-1", "cal-2", "cal-3"],
        }


def _write_detector(path: Path) -> None:
    image = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    output = helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 6, 1])
    weights = np.full((6, 3, 1, 1), 0.001, dtype=np.float32)
    bias = np.asarray([15.999, 15.999, 7.999, 7.999, 0.999, 0.001], dtype=np.float32)
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
        helper.make_node("Conv", ["pooled", "weights", "bias"], ["conv"], kernel_shape=[1, 1]),
        helper.make_node(
            "Reshape",
            ["conv", "output_shape"],
            ["detections"],
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "qca_yolov8_ptq_fixture",
        [image],
        [output],
        initializer=[
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(bias, "bias"),
            numpy_helper.from_array(
                np.asarray([1, 6, 1], dtype=np.int64),
                "output_shape",
            ),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="qca-ort-ptq-integration-test",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _dataset(tmp_path: Path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (32, 32), (120, 80, 40)).save(image_root / "one.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "one.png", "width": 32, "height": 32}],
                "categories": [{"id": 3, "name": "robot"}, {"id": 8, "name": "person"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 3, "bbox": [12, 12, 8, 8]}
                ],
            }
        ),
        encoding="utf-8",
    )
    return annotations, image_root


def test_ort_static_ptq_detector_runs_through_paired_evaluator(tmp_path):
    source = tmp_path / "detector.fp32.onnx"
    quantized = tmp_path / "detector.ort-ptq.int8.onnx"
    _write_detector(source)

    quantization = quantize_onnx_model(
        source,
        quantized,
        _CalibrationReader(),
        AuditConfig(
            quant_format="QDQ",
            activation_type="QUInt8",
            weight_type="QInt8",
            calibration_method="MinMax",
            per_channel=True,
            calibration_samples=4,
        ),
    )
    assert quantization["calibration"]["sample_count"] == 4
    assert quantized.is_file() and quantized.stat().st_size > 0

    quantized_graph = onnx.load(quantized)
    operator_types = [node.op_type for node in quantized_graph.graph.node]
    assert "QuantizeLinear" in operator_types
    assert "DequantizeLinear" in operator_types
    assert any(
        initializer.data_type == TensorProto.INT8
        for initializer in quantized_graph.graph.initializer
    )

    annotations, image_root = _dataset(tmp_path)
    result = evaluate_yolov8_onnx_pair(
        source,
        quantized,
        annotations,
        image_root,
        layout="BCN",
        category_ids=[3, 8],
        input_width=32,
        input_height=32,
        warmup_runs=1,
        repeats=2,
        provider="CPUExecutionProvider",
    )

    assert all(result["protocol"].values())
    assert result["fp32"]["prediction_count"] == 1
    assert result["int8"]["prediction_count"] == 1
    assert result["fp32"]["runtime"]["active_providers"][0] == "CPUExecutionProvider"
    assert result["int8"]["runtime"]["active_providers"][0] == "CPUExecutionProvider"
    assert result["delta"]["map_absolute"] == pytest.approx(0.0)
    assert result["delta"]["map_50_95_absolute"] == pytest.approx(0.0)
    assert result["fp32"]["model"]["sha256"] != result["int8"]["model"]["sha256"]
