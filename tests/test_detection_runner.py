"""Tests for the ONNX Runtime YOLOv8 detection runner."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from qca.detection_runner import (
    DetectionRunnerError,
    evaluate_yolov8_onnx_detection,
    evaluate_yolov8_onnx_pair,
)


class _Input:
    name = "images"
    type = "tensor(float)"
    shape = [1, 3, 32, 32]


class _Output:
    name = "output0"
    type = "tensor(float)"
    shape = [1, 6, 1]


class _Session:
    def __init__(self, *_args, providers=None, **_kwargs):
        self.providers = providers or ["CPUExecutionProvider"]

    def get_inputs(self):
        return [_Input()]

    def get_outputs(self):
        return [_Output()]

    def get_providers(self):
        return self.providers

    def run(self, _names, _feeds):
        # BCN: cx, cy, width, height, class-0 score, class-1 score.
        return [np.asarray([[[16], [16], [8], [8], [0.9], [0.1]]], dtype=np.float32)]


def _fixtures(tmp_path, monkeypatch):
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (32, 32), (120, 80, 40)).save(image_root / "one.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "one.png", "width": 32, "height": 32}],
        "categories": [{"id": 3, "name": "robot"}, {"id": 8, "name": "person"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3,
                         "bbox": [12, 12, 8, 8]}],
    }), encoding="utf-8")
    model_a, model_b = tmp_path / "fp32.onnx", tmp_path / "int8.onnx"
    model_a.write_bytes(b"fp32-fixture")
    model_b.write_bytes(b"int8-fixture")
    ort = SimpleNamespace(
        __version__="test-ort",
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(
            intra_op_num_threads=0, inter_op_num_threads=0,
            enable_profiling=False, profile_file_prefix="",
        ),
        InferenceSession=_Session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return model_a, model_b, annotations, image_root


def _kwargs():
    return {
        "layout": "BCN", "category_ids": [3, 8],
        "input_width": 32, "input_height": 32,
        "warmup_runs": 1, "repeats": 2,
    }


def test_evaluates_single_detector_and_reports_provenance(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    result = evaluate_yolov8_onnx_detection(
        model, annotations, image_root, **_kwargs()
    )
    assert result["metrics"]["mean_average_precision"] == 1.0
    assert result["coco_style_metrics"]["map_50_95"] == 1.0
    assert result["benchmark"]["timed_invocations"] == 2
    assert result["runtime"]["active_providers"] == ["CPUExecutionProvider"]
    assert result["runtime"]["name"] == "onnxruntime"
    assert result["runtime"]["version"] == "test-ort"
    assert result["runtime"]["onnxruntime_version"] == "test-ort"
    assert result["model"]["sha256"]
    assert result["dataset"]["annotation_sha256"]


def test_paired_evaluation_uses_same_protocol(tmp_path, monkeypatch):
    fp32, int8, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    result = evaluate_yolov8_onnx_pair(
        fp32, int8, annotations, image_root, **_kwargs()
    )
    assert all(result["protocol"].values())
    assert result["delta"]["map_absolute"] == 0.0
    assert result["delta"]["map_50_95_absolute"] == 0.0
    assert np.isfinite(result["delta"]["p95_latency_ms"])
    assert set(result["slice_deltas"]["by_object_area"]) == {"small", "medium", "large"}
    assert result["slice_deltas"]["by_class"]["3"]["class_name"] == "robot"
    assert result["quality_gates"]["decision"] == "not_configured"


def test_paired_evaluation_can_gate_a_supported_class_slice(tmp_path, monkeypatch):
    fp32, int8, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    result = evaluate_yolov8_onnx_pair(
        fp32,
        int8,
        annotations,
        image_root,
        max_class_map_drop_pp=0.0,
        min_detection_slice_ground_truths=1,
        **_kwargs(),
    )

    assert result["quality_gates"]["decision"] == "passed"
    assert result["quality_gates"]["overall_passed"] is True
    assert len(result["quality_gates"]["gates"]) == 1
    assert result["quality_gates"]["gates"][0]["slice"] == "robot"


def test_letterbox_preprocessing_restores_predictions_to_original_coordinates(
    tmp_path, monkeypatch
):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    Image.new("RGB", (32, 16), (20, 40, 60)).save(image_root / "one.png")
    annotations.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "one.png", "width": 32, "height": 16}],
        "categories": [{"id": 3, "name": "robot"}, {"id": 8, "name": "person"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3,
                         "bbox": [12, 4, 8, 8]}],
    }), encoding="utf-8")

    result = evaluate_yolov8_onnx_detection(
        model, annotations, image_root,
        **{**_kwargs(), "resize_mode": "letterbox"},
    )

    assert result["metrics"]["mean_average_precision"] == 1.0
    assert result["coco_style_metrics"]["map_50_95"] == 1.0
    assert result["preprocessing"]["method"] == "letterbox"
    assert result["preprocessing"]["letterbox_pad_value"] == 114
    assert result["preprocessing"]["letterbox_alignment"] == "center"


def test_resize_mode_changes_preprocessing_fingerprint(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    stretch = evaluate_yolov8_onnx_detection(
        model, annotations, image_root, **_kwargs()
    )
    letterbox = evaluate_yolov8_onnx_detection(
        model, annotations, image_root,
        **{**_kwargs(), "resize_mode": "letterbox"},
    )
    assert stretch["preprocessing"]["fingerprint"] != letterbox["preprocessing"]["fingerprint"]


def test_rejects_invalid_letterbox_pad_value(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    with pytest.raises(DetectionRunnerError, match="letterbox_pad_value"):
        evaluate_yolov8_onnx_detection(
            model, annotations, image_root,
            **{**_kwargs(), "resize_mode": "letterbox", "letterbox_pad_value": 300},
        )


def test_rejects_wrong_input_shape(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)

    class BadSession(_Session):
        def get_inputs(self):
            item = _Input()
            item.shape = [1, 3, 64, 64]
            return [item]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        __version__="test-ort",
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(
            intra_op_num_threads=0, inter_op_num_threads=0,
            enable_profiling=False, profile_file_prefix="",
        ),
        InferenceSession=BadSession,
    ))
    with pytest.raises(DetectionRunnerError, match="input axis"):
        evaluate_yolov8_onnx_detection(model, annotations, image_root, **_kwargs())


def test_rejects_category_mapping_mismatch(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    kwargs = {**_kwargs(), "category_ids": [3, 99]}
    with pytest.raises(DetectionRunnerError, match="every COCO category"):
        evaluate_yolov8_onnx_detection(model, annotations, image_root, **kwargs)



def test_runner_rejects_non_integer_category_ids_before_runtime_creation(
    tmp_path, monkeypatch
):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    kwargs = {**_kwargs(), "category_ids": [3.0, 8.0]}
    with pytest.raises(DetectionRunnerError, match="category_ids"):
        evaluate_yolov8_onnx_detection(model, annotations, image_root, **kwargs)


def test_runner_rejects_global_optimal_matching_for_ap(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    with pytest.raises(DetectionRunnerError, match="confidence-ranked average precision"):
        evaluate_yolov8_onnx_detection(
            model, annotations, image_root, **{**_kwargs(), "match_policy": "optimal"}
        )



def test_report_contains_explicit_deterministic_preprocessing_contract(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    result = evaluate_yolov8_onnx_detection(
        model, annotations, image_root, **_kwargs()
    )
    contract = result["preprocessing"]
    assert contract["augmentation_policy"] == "none"
    assert contract["deterministic"] is True
    assert len(contract["fingerprint"]) == 64


def test_runner_rejects_stochastic_augmentation_policy(tmp_path, monkeypatch):
    model, _, annotations, image_root = _fixtures(tmp_path, monkeypatch)
    with pytest.raises(DetectionRunnerError, match="augmentation_policy"):
        evaluate_yolov8_onnx_detection(
            model, annotations, image_root,
            **{**_kwargs(), "augmentation_policy": "random_horizontal_flip"},
        )
