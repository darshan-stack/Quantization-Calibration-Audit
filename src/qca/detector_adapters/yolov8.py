"""Explicit YOLOv8 raw ONNX detection output decoder."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


class DetectorOutputError(ValueError):
    """Invalid detector output or export contract."""


def _finite_real(value: Any) -> bool:
    """Return whether value is a finite real scalar, excluding booleans."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    wh = np.maximum(hi - lo, 0.0)
    inter = wh[:, 0] * wh[:, 1]
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def class_aware_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray,
    *, iou_threshold: float = 0.45, max_detections: int = 300,
) -> np.ndarray:
    """Greedy deterministic NMS; overlapping boxes of different classes survive."""
    if not _finite_real(iou_threshold) or not 0 < float(iou_threshold) <= 1:
        raise DetectorOutputError("NMS iou_threshold must be a finite number in (0, 1]")
    if (
        isinstance(max_detections, (bool, np.bool_))
        or not isinstance(max_detections, (int, np.integer))
        or max_detections < 1
    ):
        raise DetectorOutputError("NMS max_detections must be a positive integer")
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise DetectorOutputError("boxes must have shape [N, 4]")
    if scores.ndim != 1 or class_ids.ndim != 1:
        raise DetectorOutputError("scores and class_ids must be one-dimensional")
    if len(boxes) != len(scores) or len(scores) != len(class_ids):
        raise DetectorOutputError("NMS arrays must have equal lengths")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise DetectorOutputError("NMS inputs must be finite")
    if np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise DetectorOutputError("NMS boxes must have positive area")
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    kept: list[int] = []
    while order and len(kept) < max_detections:
        current = order.pop(0)
        kept.append(current)
        rest = []
        for candidate in order:
            if class_ids[candidate] != class_ids[current]:
                rest.append(candidate)
            elif _iou(boxes[current], boxes[[candidate]])[0] <= iou_threshold:
                rest.append(candidate)
        order = rest
    return np.asarray(kept, dtype=np.int64)


def decode_yolov8_raw_output(
    output: np.ndarray, *, image_id: str, category_ids: Sequence[int],
    original_width: int, original_height: int, input_width: int, input_height: int,
    layout: str, score_threshold: float = 0.25, iou_threshold: float = 0.45,
    max_detections: int = 300, scale_x: float | None = None,
    scale_y: float | None = None, pad_x: float = 0.0, pad_y: float = 0.0,
) -> list[dict[str, Any]]:
    """Decode [1,4+C,N] BCN or [1,N,4+C] BNC cxcywh + post-sigmoid class scores.

    The caller must verify output layout, class ordering and preprocessing from
    the exact ONNX export. This adapter does not guess, sigmoid logits, or support
    YOLOv5 objectness, end-to-end NMS exports, segmentation, pose or rotated boxes.
    """
    dims = (original_width, original_height, input_width, input_height)
    if not image_id or any(type(v) is not int or v <= 0 for v in dims):
        raise DetectorOutputError("image_id and positive integer dimensions are required")
    if layout not in {"BCN", "BNC"}:
        raise DetectorOutputError("layout must be explicitly declared as BCN or BNC")
    if not category_ids or any(type(v) is not int or v < 0 for v in category_ids):
        raise DetectorOutputError("category_ids must be non-empty non-negative integers")
    if len(set(category_ids)) != len(category_ids):
        raise DetectorOutputError("category_ids must be unique")
    if not _finite_real(score_threshold) or not 0 <= float(score_threshold) <= 1:
        raise DetectorOutputError("score_threshold must be a finite number in [0, 1]")
    if not _finite_real(iou_threshold) or not 0 < float(iou_threshold) <= 1:
        raise DetectorOutputError("iou_threshold must be a finite number in (0, 1]")
    if (
        isinstance(max_detections, (bool, np.bool_))
        or not isinstance(max_detections, (int, np.integer))
        or max_detections < 1
    ):
        raise DetectorOutputError("max_detections must be a positive integer")
    scale_x = input_width / original_width if scale_x is None else scale_x
    scale_y = input_height / original_height if scale_y is None else scale_y
    if not np.isfinite([scale_x, scale_y, pad_x, pad_y]).all() or scale_x <= 0 or scale_y <= 0:
        raise DetectorOutputError("Preprocessing transform must be finite with positive scales")

    tensor = np.asarray(output)
    if tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise DetectorOutputError("Only batch size 1 is supported")
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise DetectorOutputError("Output must be rank 2 or rank 3 with batch size 1")
    channels = 4 + len(category_ids)
    if layout == "BCN":
        if tensor.shape[0] != channels:
            raise DetectorOutputError(f"BCN requires {channels} channels")
        tensor = tensor.T
    elif tensor.shape[1] != channels:
        raise DetectorOutputError(f"BNC requires {channels} channels")
    if not np.issubdtype(tensor.dtype, np.floating) or not np.isfinite(tensor).all():
        raise DetectorOutputError("Output must contain finite numeric real floating-point values")
    if not len(tensor):
        return []
    centers = tensor[:, :2].astype(np.float64)
    sizes = tensor[:, 2:4].astype(np.float64)
    class_scores = tensor[:, 4:].astype(np.float64)
    if np.any(sizes <= 0):
        raise DetectorOutputError("Predicted widths and heights must be positive")
    if np.any(class_scores < 0) or np.any(class_scores > 1):
        raise DetectorOutputError("Expected post-sigmoid class scores in [0, 1]")
    class_indices = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(tensor)), class_indices]
    selected = scores >= score_threshold
    if not np.any(selected):
        return []
    centers, sizes = centers[selected], sizes[selected]
    scores, class_indices = scores[selected], class_indices[selected]
    boxes = np.column_stack((
        centers[:, 0] - sizes[:, 0] / 2, centers[:, 1] - sizes[:, 1] / 2,
        centers[:, 0] + sizes[:, 0] / 2, centers[:, 1] + sizes[:, 1] / 2,
    ))
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale_x
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale_y
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_height)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, class_indices = boxes[valid], scores[valid], class_indices[valid]
    if not len(boxes):
        return []
    labels = np.asarray(category_ids, dtype=np.int64)[class_indices]
    keep = class_aware_nms(
        boxes, scores, labels, iou_threshold=iou_threshold,
        max_detections=max_detections,
    )
    return [
        {"image_id": image_id, "class_id": int(labels[i]),
         "box": [float(v) for v in boxes[i]], "score": float(scores[i])}
        for i in keep
    ]
