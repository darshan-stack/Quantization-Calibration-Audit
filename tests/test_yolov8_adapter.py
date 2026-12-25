"""Tests for YOLOv8 raw output decoder."""
import numpy as np
import pytest

from qca.detector_adapters.yolov8 import (
    DetectorOutputError,
    class_aware_nms,
    decode_yolov8_raw_output,
)


def _decode(rows, **kwargs):
    args = {
        "image_id": "img-1", "category_ids": [10, 20],
        "original_width": 100, "original_height": 100,
        "input_width": 100, "input_height": 100, "layout": "BNC",
    }
    args.update(kwargs)
    return decode_yolov8_raw_output(np.asarray([rows], dtype=np.float32), **args)



@pytest.mark.parametrize("threshold", [True, False, "0.5", float("nan"), float("inf"), 0, 1.01])
def test_nms_rejects_invalid_iou_thresholds(threshold):
    boxes = np.asarray([[0, 0, 10, 10]], dtype=float)
    with pytest.raises(DetectorOutputError, match="iou_threshold"):
        class_aware_nms(
            boxes, np.asarray([0.9]), np.asarray([1]), iou_threshold=threshold
        )


@pytest.mark.parametrize("max_detections", [True, False, 0, -1, 1.5])
def test_nms_requires_positive_integer_detection_limit(max_detections):
    boxes = np.asarray([[0, 0, 10, 10]], dtype=float)
    with pytest.raises(DetectorOutputError, match="max_detections"):
        class_aware_nms(
            boxes, np.asarray([0.9]), np.asarray([1]), max_detections=max_detections
        )


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("score_threshold", True, "score_threshold"),
        ("score_threshold", "0.5", "score_threshold"),
        ("score_threshold", float("nan"), "score_threshold"),
        ("score_threshold", float("inf"), "score_threshold"),
        ("iou_threshold", True, "iou_threshold"),
        ("iou_threshold", "0.5", "iou_threshold"),
        ("iou_threshold", float("nan"), "iou_threshold"),
        ("iou_threshold", float("inf"), "iou_threshold"),
    ],
)
def test_decoder_rejects_invalid_threshold_values(parameter, value, message):
    with pytest.raises(DetectorOutputError, match=message):
        _decode([[50, 50, 20, 10, 0.9, 0.1]], **{parameter: value})


@pytest.mark.parametrize("max_detections", [True, False, 0, -1, 1.5])
def test_decoder_requires_positive_integer_detection_limit(max_detections):
    with pytest.raises(DetectorOutputError, match="max_detections"):
        _decode([[50, 50, 20, 10, 0.9, 0.1]], max_detections=max_detections)


@pytest.mark.parametrize("dtype", [np.int32, np.complex128, np.bool_])
def test_decoder_rejects_non_floating_output_tensor_dtypes(dtype):
    output = np.asarray([[[50, 50, 20, 10, 1, 0]]], dtype=dtype)
    with pytest.raises(DetectorOutputError, match="real floating-point"):
        decode_yolov8_raw_output(
            output,
            image_id="img-1",
            category_ids=[10, 20],
            original_width=100,
            original_height=100,
            input_width=100,
            input_height=100,
            layout="BNC",
        )


def test_decodes_boxes_and_maps_class_ids():
    result = _decode([[50, 50, 20, 10, 0.9, 0.1]])
    assert result[0]["class_id"] == 10
    assert result[0]["box"] == [40.0, 45.0, 60.0, 55.0]
    assert result[0]["score"] == pytest.approx(0.9)


def test_bcn_layout():
    output = np.asarray([[[50], [50], [20], [10], [0.9], [0.1]]], dtype=np.float32)
    result = decode_yolov8_raw_output(
        output, image_id="x", category_ids=[10, 20],
        original_width=100, original_height=100, input_width=100, input_height=100,
        layout="BCN",
    )
    assert result[0]["class_id"] == 10


def test_inverts_letterbox_padding():
    result = _decode(
        [[50, 60, 20, 20, 0.9, 0.1]],
        original_width=100, original_height=50, input_width=100, input_height=100,
        scale_x=1, scale_y=1, pad_y=25,
    )
    assert result[0]["box"] == [40.0, 25.0, 60.0, 45.0]


def test_nms_preserves_different_classes():
    boxes = np.asarray([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    kept = class_aware_nms(boxes, np.asarray([0.9, 0.8]), np.asarray([1, 2]))
    assert kept.tolist() == [0, 1]


def test_nms_suppresses_same_class():
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=float)
    kept = class_aware_nms(boxes, np.asarray([0.9, 0.8]), np.asarray([1, 1]))
    assert kept.tolist() == [0]


@pytest.mark.parametrize("layout", ["guess", ""])
def test_layout_must_be_explicit(layout):
    with pytest.raises(DetectorOutputError, match="explicitly declared"):
        _decode([[50, 50, 20, 10, 0.9, 0.1]], layout=layout)


def test_wrong_class_dimension_rejected():
    with pytest.raises(DetectorOutputError, match="requires 6 channels"):
        _decode([[50, 50, 20, 10, 0.9]], layout="BNC")


def test_logits_rejected():
    with pytest.raises(DetectorOutputError, match="post-sigmoid"):
        _decode([[50, 50, 20, 10, 4.2, 0.1]])


def test_nonfinite_output_rejected():
    with pytest.raises(DetectorOutputError, match="finite numeric"):
        _decode([[50, 50, 20, 10, float("nan"), 0.1]])


def test_low_confidence_returns_empty():
    assert _decode([[50, 50, 20, 10, 0.1, 0.2]]) == []


def test_nms_equal_scores_preserve_original_candidate_order():
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=float)
    kept = class_aware_nms(
        boxes, np.asarray([0.9, 0.9]), np.asarray([1, 1])
    )
    assert kept.tolist() == [0]


def test_nms_respects_global_max_detections_cap():
    boxes = np.asarray(
        [[0, 0, 5, 5], [10, 10, 15, 15], [20, 20, 25, 25]],
        dtype=float,
    )
    kept = class_aware_nms(
        boxes,
        np.asarray([0.7, 0.9, 0.8]),
        np.asarray([1, 1, 1]),
        max_detections=2,
    )
    assert kept.tolist() == [1, 2]


def test_decoder_clips_partial_boxes_and_drops_boxes_outside_image():
    result = _decode(
        [
            [0, 50, 20, 20, 0.9, 0.1],
            [-20, 50, 10, 10, 0.8, 0.2],
        ],
    )
    assert len(result) == 1
    assert result[0]["box"] == [0.0, 40.0, 10.0, 60.0]


def test_decoder_rejects_batch_size_greater_than_one():
    output = np.zeros((2, 6, 1), dtype=np.float32)
    with pytest.raises(DetectorOutputError, match="batch size 1"):
        decode_yolov8_raw_output(
            output,
            image_id="x",
            category_ids=[10, 20],
            original_width=100,
            original_height=100,
            input_width=100,
            input_height=100,
            layout="BCN",
        )


def test_decoder_accepts_empty_candidate_tensor():
    output = np.empty((1, 6, 0), dtype=np.float32)
    result = decode_yolov8_raw_output(
        output,
        image_id="x",
        category_ids=[10, 20],
        original_width=100,
        original_height=100,
        input_width=100,
        input_height=100,
        layout="BCN",
    )
    assert result == []


@pytest.mark.parametrize("layout", ["BNC", "BCN"])
def test_yolov5_objectness_output_is_rejected_for_yolov8_contract(layout):
    """YOLOv8 contract is 4 box channels + C class scores, no objectness."""
    output = (
        np.zeros((1, 1, 7), dtype=np.float32)
        if layout == "BNC"
        else np.zeros((1, 7, 1), dtype=np.float32)
    )
    with pytest.raises(DetectorOutputError, match="6 channels"):
        decode_yolov8_raw_output(
            output,
            image_id="x",
            category_ids=[10, 20],
            original_width=100,
            original_height=100,
            input_width=100,
            input_height=100,
            layout=layout,
        )


@pytest.mark.parametrize("layout", ["BNC", "BCN"])
def test_yolov8_export_contract_rejects_wrong_rank(layout):
    output = np.zeros((6,), dtype=np.float32)
    with pytest.raises(DetectorOutputError, match="rank 2 or rank 3"):
        decode_yolov8_raw_output(
            output,
            image_id="x",
            category_ids=[10, 20],
            original_width=100,
            original_height=100,
            input_width=100,
            input_height=100,
            layout=layout,
        )


@pytest.mark.parametrize(
    ("scale_x", "scale_y"),
    [(0.0, 1.0), (-1.0, 1.0), (1.0, float("inf"))],
)
def test_invalid_preprocessing_transform_is_rejected(scale_x, scale_y):
    with pytest.raises(DetectorOutputError, match="positive scales"):
        _decode(
            [[50, 50, 20, 10, 0.9, 0.1]],
            scale_x=scale_x,
            scale_y=scale_y,
        )


@pytest.mark.parametrize("class_scores", [[0.0, 1.0], [1.0, 0.0]])
def test_post_sigmoid_score_boundaries_are_accepted(class_scores):
    result = _decode([[50, 50, 20, 10, *class_scores]])
    assert len(result) == 1
    assert result[0]["score"] in {0.0, 1.0}
