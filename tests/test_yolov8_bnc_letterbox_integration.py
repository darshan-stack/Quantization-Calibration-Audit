"""Native ORT coverage for BNC output decoding with letterbox coordinate recovery."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from qca.detection_runner import evaluate_yolov8_onnx_detection


def _write_bnc_detector(path):
    image = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, [1, 3, 32, 32]
    )
    output = helper.make_tensor_value_info(
        "detections", TensorProto.FLOAT, [1, 1, 6]
    )
    initializers = [
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), "channel_axis"),
        numpy_helper.from_array(np.zeros((1, 3), dtype=np.float32), "zero"),
        numpy_helper.from_array(
            np.asarray([[[16.0], [16.0], [8.0], [8.0], [0.9], [0.1]]], dtype=np.float32),
            "raw_candidate",
        ),
    ]
    nodes = [
        helper.make_node(
            "ReduceMean", ["images"], ["pooled"], axes=[2, 3], keepdims=0
        ),
        helper.make_node("Mul", ["pooled", "zero"], ["zeroed"]),
        helper.make_node(
            "ReduceSum", ["zeroed", "channel_axis"], ["zero_scalar"], keepdims=1
        ),
        helper.make_node("Add", ["raw_candidate", "zero_scalar"], ["bcn"]),
        helper.make_node("Transpose", ["bcn"], ["detections"], perm=[0, 2, 1]),
    ]
    graph = helper.make_graph(
        nodes, "qca_yolov8_bnc_letterbox_fixture", [image], [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="qca-integration-test",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _write_landscape_dataset(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (32, 16), (80, 120, 40)).save(image_root / "landscape.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "landscape.png",
                        "width": 32,
                        "height": 16,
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
                        "bbox": [12, 4, 8, 8],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return annotations, image_root


def test_native_onnxruntime_bnc_letterbox_restores_original_coordinates(tmp_path):
    model = tmp_path / "detector-bnc.onnx"
    _write_bnc_detector(model)
    annotations, image_root = _write_landscape_dataset(tmp_path)

    result = evaluate_yolov8_onnx_detection(
        model,
        annotations,
        image_root,
        layout="BNC",
        category_ids=[3, 8],
        input_width=32,
        input_height=32,
        resize_mode="letterbox",
        letterbox_pad_value=114,
        warmup_runs=1,
        repeats=2,
        provider="CPUExecutionProvider",
    )

    assert result["model"]["output"]["shape"] == (1, 1, 6)
    assert result["decoder"]["layout"] == "BNC"
    assert result["preprocessing"]["resize_mode"] == "letterbox"
    assert result["prediction_count"] == 1
    assert result["metrics"]["mean_average_precision"] == pytest.approx(1.0)
    assert result["coco_style_metrics"]["map_50_95"] == pytest.approx(1.0)
