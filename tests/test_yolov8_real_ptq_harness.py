"""Integration coverage for the real-dataset YOLOv8 PTQ orchestration harness."""

from __future__ import annotations

import json

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from qca.detection_ptq import DetectionCalibrationReader, run_yolov8_ptq_benchmark


def _write_detector(path):
    image = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    output = helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 6, 1])
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
            helper.make_node("Conv", ["pooled", "weights", "bias"], ["conv"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", ["conv", "output_shape"], ["detections"]),
        ],
        "qca_yolov8_harness_fixture",
        [image],
        [output],
        initializer=[
            numpy_helper.from_array(np.full((6, 3, 1, 1), 0.001, dtype=np.float32), "weights"),
            numpy_helper.from_array(
                np.asarray([15.999, 15.999, 7.999, 7.999, 0.9, 0.1], dtype=np.float32),
                "bias",
            ),
            numpy_helper.from_array(np.asarray([1, 6, 1], dtype=np.int64), "output_shape"),
        ],
    )
    model = helper.make_model(
        graph, producer_name="qca-yolov8-harness-test",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 9
    import onnx

    onnx.checker.check_model(model)
    onnx.save(model, path)


def _dataset(root, color=(120, 80, 40)):
    root.mkdir(parents=True)
    image_root = root / "images"
    image_root.mkdir()
    Image.new("RGB", (32, 32), color).save(image_root / "one.png")
    annotations = root / "instances.json"
    annotations.write_text(
        json.dumps({
            "images": [{"id": 1, "file_name": "one.png", "width": 32, "height": 32}],
            "categories": [{"id": 3, "name": "robot"}, {"id": 8, "name": "person"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 3, "bbox": [12, 12, 8, 8]}
            ],
        }),
        encoding="utf-8",
    )
    return annotations, image_root



@pytest.mark.parametrize("sample_limit", [True, False, 0, -1, 1.5])
def test_calibration_reader_rejects_invalid_sample_limits(tmp_path, sample_limit):
    with pytest.raises(ValueError, match="sample_limit"):
        DetectionCalibrationReader({}, tmp_path, object(), "images", sample_limit)


@pytest.mark.parametrize("category_ids", [[3.0, 8.0], [True, 8], [-1, 8], [3, 3]])
def test_real_ptq_harness_rejects_invalid_category_ids_before_loading_model(
    tmp_path, category_ids
):
    with pytest.raises(ValueError, match="category_ids"):
        run_yolov8_ptq_benchmark(
            tmp_path / "missing.onnx",
            tmp_path / "calibration.json",
            tmp_path / "calibration-images",
            tmp_path / "evaluation.json",
            tmp_path / "evaluation-images",
            tmp_path / "runs",
            layout="BCN",
            category_ids=category_ids,
            input_width=32,
            input_height=32,
        )


def test_real_ptq_harness_refuses_to_overwrite_existing_benchmark_report(tmp_path):
    source = tmp_path / "detector.fp32.onnx"
    _write_detector(source)
    calibration_annotations, calibration_root = _dataset(tmp_path / "calibration")
    evaluation_annotations, evaluation_root = _dataset(
        tmp_path / "evaluation", color=(40, 80, 120)
    )
    output = tmp_path / "runs"
    output.mkdir()
    report = output / "benchmark.json"
    report.write_text('{"preserve": "previous-run"}', encoding="utf-8")

    with pytest.raises(FileExistsError, match="existing benchmark report"):
        run_yolov8_ptq_benchmark(
            source,
            calibration_annotations,
            calibration_root,
            evaluation_annotations,
            evaluation_root,
            output,
            layout="BCN",
            category_ids=[3, 8],
            input_width=32,
            input_height=32,
        )

    assert report.read_text(encoding="utf-8") == '{"preserve": "previous-run"}'
    assert not (output / "detector.ort-ptq.int8.onnx").exists()


def test_real_ptq_harness_uses_disjoint_calibration_partition(tmp_path):
    source = tmp_path / "detector.fp32.onnx"
    _write_detector(source)
    calibration_annotations, calibration_root = _dataset(tmp_path / "calibration")
    evaluation_annotations, evaluation_root = _dataset(
        tmp_path / "evaluation", color=(40, 80, 120)
    )

    result = run_yolov8_ptq_benchmark(
        source, calibration_annotations, calibration_root,
        evaluation_annotations, evaluation_root, tmp_path / "runs",
        layout="BCN", category_ids=[3, 8], input_width=32, input_height=32,
        warmup_runs=1, repeats=2,
    )

    assert result["partitions"]["identical_image_content_overlap"] == 0
    assert result["partitions"]["calibration"]["image_count"] == 1
    assert all(result["paired_evaluation"]["protocol"].values())
    assert result["quantization"]["graph_evidence"]["quantize_linear_nodes"] > 0
    assert result["quantization"]["graph_evidence"]["dequantize_linear_nodes"] > 0
    assert result["model"]["fp32_sha256"] != result["model"]["int8_sha256"]
    report = json.loads((tmp_path / "runs" / "benchmark.json").read_text(encoding="utf-8"))
    assert report["task"] == "yolov8_static_ptq_benchmark"


def test_real_ptq_harness_rejects_identical_calibration_and_evaluation_images(tmp_path):
    source = tmp_path / "detector.fp32.onnx"
    _write_detector(source)
    annotations, image_root = _dataset(tmp_path / "shared")
    with pytest.raises(ValueError, match="identical image content"):
        run_yolov8_ptq_benchmark(
            source, annotations, image_root, annotations, image_root, tmp_path / "runs",
            layout="BCN", category_ids=[3, 8], input_width=32, input_height=32,
            warmup_runs=0, repeats=1,
        )
