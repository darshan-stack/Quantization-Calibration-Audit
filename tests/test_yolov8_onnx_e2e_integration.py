"""Native ONNX Runtime integration coverage for the YOLOv8 detection pipeline."""
import json

import numpy as np
import pytest
from PIL import Image

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper

from qca.detection_runner import (
    evaluate_yolov8_onnx_detection,
    evaluate_yolov8_onnx_pair,
)


def _write_detector(path, *, doc_string: str) -> None:
    """Build a tiny real ONNX graph with one deterministic YOLOv8 raw candidate.

    The output is [1, 6, 1] BCN: cx, cy, width, height, class-0, class-1.
    A zero-valued reduction keeps the image input connected to the graph while
    preserving deterministic predictions for every input image.
    """
    image = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, [1, 3, 32, 32]
    )
    output = helper.make_tensor_value_info(
        "detections", TensorProto.FLOAT, [1, 6, 1]
    )
    initializers = [
        numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), "spatial_axes"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), "channel_axis"),
        numpy_helper.from_array(np.zeros((1, 3), dtype=np.float32), "zero"),
        numpy_helper.from_array(
            np.asarray([[[16.0], [16.0], [8.0], [8.0], [0.9], [0.1]]],
                       dtype=np.float32),
            "raw_candidate",
        ),
    ]
    nodes = [
        helper.make_node(
            "ReduceMean", ["images", "spatial_axes"], ["pooled"], keepdims=0
        ),
        helper.make_node("Mul", ["pooled", "zero"], ["zeroed"]),
        helper.make_node(
            "ReduceSum", ["zeroed", "channel_axis"], ["zero_scalar"], keepdims=1
        ),
        helper.make_node("Add", ["raw_candidate", "zero_scalar"], ["detections"]),
    ]
    graph = helper.make_graph(
        nodes, "qca_yolov8_e2e_fixture", [image], [output], initializer=initializers
    )
    model = helper.make_model(
        graph,
        producer_name="qca-integration-test",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 9
    model.doc_string = doc_string
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _dataset(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (32, 32), (120, 80, 40)).save(image_root / "one.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "one.png",
                        "width": 32,
                        "height": 32,
                    }
                ],
                "categories": [
                    {"id": 3, "name": "robot"},
                    {"id": 8, "name": "person"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 3,
                        "bbox": [12, 12, 8, 8],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return annotations, image_root


def _kwargs():
    return {
        "layout": "BCN",
        "category_ids": [3, 8],
        "input_width": 32,
        "input_height": 32,
        "warmup_runs": 1,
        "repeats": 2,
        "provider": "CPUExecutionProvider",
    }


def test_native_onnxruntime_yolov8_runner_executes_full_pipeline(tmp_path):
    model = tmp_path / "detector.onnx"
    _write_detector(model, doc_string="single-model-integration-fixture")
    annotations, image_root = _dataset(tmp_path)

    result = evaluate_yolov8_onnx_detection(
        model, annotations, image_root, **_kwargs()
    )

    assert result["model"]["input"]["shape"] == (1, 3, 32, 32)
    assert result["model"]["output"]["shape"] == (1, 6, 1)
    assert result["runtime"]["name"] == "onnxruntime"
    assert result["runtime"]["active_providers"][0] == "CPUExecutionProvider"
    assert result["prediction_count"] == 1
    assert result["metrics"]["mean_average_precision"] == pytest.approx(1.0)
    assert result["coco_style_metrics"]["map_50_95"] == pytest.approx(1.0)
    assert result["benchmark"]["timed_invocations"] == 2
    assert len(result["model"]["sha256"]) == 64
    assert len(result["preprocessing"]["fingerprint"]) == 64


def test_native_onnxruntime_yolov8_pair_preserves_shared_protocol(tmp_path):
    fp32 = tmp_path / "detector.fp32.onnx"
    int8 = tmp_path / "detector.int8.onnx"
    _write_detector(fp32, doc_string="fp32-named-semantically-identical-fixture")
    _write_detector(int8, doc_string="int8-named-semantically-identical-fixture")
    annotations, image_root = _dataset(tmp_path)

    result = evaluate_yolov8_onnx_pair(
        fp32, int8, annotations, image_root, **_kwargs()
    )

    assert all(result["protocol"].values())
    assert result["fp32"]["prediction_count"] == 1
    assert result["int8"]["prediction_count"] == 1
    assert result["delta"]["map_absolute"] == pytest.approx(0.0)
    assert result["delta"]["map_50_95_absolute"] == pytest.approx(0.0)
    assert result["fp32"]["model"]["sha256"] != result["int8"]["model"]["sha256"]
    assert result["fp32"]["runtime"]["active_providers"][0] == "CPUExecutionProvider"
    assert result["int8"]["runtime"]["active_providers"][0] == "CPUExecutionProvider"
