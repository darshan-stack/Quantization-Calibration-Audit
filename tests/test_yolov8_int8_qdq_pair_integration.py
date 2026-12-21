"""Native ORT integration test for paired FP32 and genuine INT8 Q/DQ detector graphs."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from qca.detection_runner import evaluate_yolov8_onnx_pair


def _write_detector(path, *, quantized: bool):
    image = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, [1, 3, 32, 32]
    )
    output = helper.make_tensor_value_info(
        "detections", TensorProto.FLOAT, [1, 6, 1]
    )
    candidate = np.asarray(
        [[[16.0], [16.0], [8.0], [8.0], [1.0], [0.0]]], dtype=np.float32
    )
    initializers = [
        numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), "spatial_axes"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), "channel_axis"),
        numpy_helper.from_array(np.zeros((1, 3), dtype=np.float32), "zero"),
    ]
    nodes = [
        helper.make_node(
            "ReduceMean", ["images"], ["pooled"], axes=[2, 3], keepdims=0
        ),
        helper.make_node("Mul", ["pooled", "zero"], ["zeroed"]),
        helper.make_node(
            "ReduceSum", ["zeroed", "channel_axis"], ["zero_scalar"], keepdims=1
        ),
    ]
    if quantized:
        initializers.extend(
            [
                numpy_helper.from_array(candidate, "raw_candidate"),
                numpy_helper.from_array(np.asarray(0.25, dtype=np.float32), "scale"),
                numpy_helper.from_array(np.asarray(0, dtype=np.int8), "zero_point"),
            ]
        )
        nodes.extend(
            [
                helper.make_node(
                    "QuantizeLinear",
                    ["raw_candidate", "scale", "zero_point"],
                    ["candidate_int8"],
                ),
                helper.make_node(
                    "DequantizeLinear",
                    ["candidate_int8", "scale", "zero_point"],
                    ["candidate_dequantized"],
                ),
                helper.make_node(
                    "Add",
                    ["candidate_dequantized", "zero_scalar"],
                    ["detections"],
                ),
            ]
        )
    else:
        initializers.append(numpy_helper.from_array(candidate, "raw_candidate"))
        nodes.append(
            helper.make_node(
                "Add", ["raw_candidate", "zero_scalar"], ["detections"]
            )
        )

    graph = helper.make_graph(
        nodes, "qca_yolov8_qdq_fixture", [image], [output],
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


def test_native_ort_pair_evaluates_fp32_against_int8_qdq_graph(tmp_path):
    fp32 = tmp_path / "detector.fp32.onnx"
    int8 = tmp_path / "detector.int8-qdq.onnx"
    _write_detector(fp32, quantized=False)
    _write_detector(int8, quantized=True)

    qdq_model = onnx.load(int8)
    operators = [node.op_type for node in qdq_model.graph.node]
    assert operators.count("QuantizeLinear") == 1
    assert operators.count("DequantizeLinear") == 1
    assert any(
        initializer.data_type == TensorProto.INT8
        for initializer in qdq_model.graph.initializer
    )

    annotations, image_root = _dataset(tmp_path)
    result = evaluate_yolov8_onnx_pair(
        fp32,
        int8,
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
