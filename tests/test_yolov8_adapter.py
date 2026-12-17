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
