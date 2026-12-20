"""Deterministic segmentation mask metrics for already-decoded masks or polygons.

Model-specific mask decoding and thresholding are intentionally outside this
module. Masks are boolean arrays in (height, width) order.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def polygon_to_mask(
    polygon: Sequence[Sequence[float]], width: int, height: int
) -> np.ndarray:
    """Rasterize a COCO-style pixel-space polygon with pixel-center sampling."""
    if width < 1 or height < 1:
        raise ValueError("width and height must be positive")
    if len(polygon) < 3:
        raise ValueError("polygon must contain at least three points")
    points: list[tuple[float, float]] = []
    for point in polygon:
        if len(point) != 2:
            raise ValueError("polygon points must contain x and y")
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("polygon coordinates must be finite")
        points.append((x, y))
    ys, xs = np.mgrid[0:height, 0:width]
    px = xs.astype(np.float64) + 0.5
    py = ys.astype(np.float64) + 0.5
    inside = np.zeros((height, width), dtype=bool)
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True):
        if y1 == y2:
            continue
        crosses = (y1 > py) != (y2 > py)
        x_intersect = (x2 - x1) * (py - y1) / (y2 - y1) + x1
        inside ^= crosses & (px < x_intersect)
    return inside


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Return intersection-over-union for two boolean masks of equal shape."""
    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("masks must be two-dimensional")
    if a.shape != b.shape:
        raise ValueError("masks must have the same shape")
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return intersection / union if union > 0 else 0.0


def _segmentation_record(
    record: Mapping[str, Any],
    index: int,
    *,
    predictions: bool,
    mask_shape: tuple[int, int] | None,
) -> dict[str, Any]:
    image_id = str(record.get("image_id", ""))
    if not image_id:
        raise ValueError(f"Record {index} is missing image_id")
    try:
        class_id = int(record["class_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Record {index} has an invalid class_id") from exc
    if class_id < 0:
        raise ValueError(f"Record {index} class_id cannot be negative")
    item: dict[str, Any] = {"image_id": image_id, "class_id": class_id}
    if "mask" in record:
        mask = np.asarray(record["mask"], dtype=bool)
        if mask.ndim != 2 or mask.size == 0:
            raise ValueError(f"Record {index} mask must be a non-empty 2D array")
        item["mask"] = mask
    elif "polygon" in record:
        if mask_shape is None:
            raise ValueError("mask_shape is required when records use polygon")
        item["mask"] = polygon_to_mask(record["polygon"], mask_shape[1], mask_shape[0])
    else:
        raise ValueError(f"Record {index} must provide mask or polygon")
    if predictions:
        try:
            score = float(record["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Prediction {index} has an invalid score") from exc
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Prediction {index} score must be finite and in [0, 1]")
        item["score"] = score
    return item


def evaluate_segmentation_map(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    recall_points: int = 101,
    mask_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute class-wise interpolated mask AP and macro mAP.

    Records use image_id, integer class_id and either a boolean ``mask`` or a
    pixel-space ``polygon`` (with ``mask_shape=(height, width)``). Predictions
    also use a confidence ``score``. Matching is one-to-one and scoped to image
    and class, in descending score order.
    """
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    if recall_points < 2:
        raise ValueError("recall_points must be at least 2")
    truths = [
        _segmentation_record(item, index, predictions=False, mask_shape=mask_shape)
        for index, item in enumerate(ground_truth)
    ]
    detections = [
        _segmentation_record(item, index, predictions=True, mask_shape=mask_shape)
        for index, item in enumerate(predictions)
    ]
    if not truths:
        raise ValueError("At least one ground-truth mask is required")
    # Ensure every mask shares one shape so predictions can be compared to truths.
    shapes = {item["mask"].shape for item in truths + detections}
    if len(shapes) > 1:
        raise ValueError("all masks must have the same shape")

    gt_by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    pred_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for truth in truths:
        gt_by_key[(truth["image_id"], truth["class_id"])].append(truth)
    for detection in detections:
        pred_by_class[detection["class_id"]].append(detection)

    class_ids = sorted({item["class_id"] for item in truths})
    per_class: dict[str, Any] = {}
    aps: list[float] = []
    for class_id in class_ids:
        total_gt = sum(len(items) for (_, label), items in gt_by_key.items()
                       if label == class_id)
        ranked = sorted(
            pred_by_class.get(class_id, []),
            key=lambda item: (-item["score"], item["image_id"]),
        )
        matched: dict[tuple[str, int], set[int]] = defaultdict(set)
        tp: list[float] = []
        fp: list[float] = []
        for detection in ranked:
            key = (detection["image_id"], class_id)
            best_index = -1
            best_iou = 0.0
            for gt_index, truth in enumerate(gt_by_key.get(key, [])):
                if gt_index in matched[key]:
                    continue
                overlap = mask_iou(detection["mask"], truth["mask"])
                if overlap > best_iou:
                    best_iou, best_index = overlap, gt_index
            if best_index >= 0 and best_iou >= iou_threshold:
                matched[key].add(best_index)
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)
        cumulative_tp = cumulative_fp = 0.0
        recalls: list[float] = []
        precisions: list[float] = []
        for true_positive, false_positive in zip(tp, fp, strict=True):
            cumulative_tp += true_positive
            cumulative_fp += false_positive
            recalls.append(cumulative_tp / total_gt)
            precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
        sampled = []
        for step in range(recall_points):
            level = step / (recall_points - 1)
            sampled.append(
                max(
                    (
                        precision
                        for recall, precision in zip(recalls, precisions, strict=True)
                        if recall >= level
                    ),
                    default=0.0,
                )
            )
        ap = sum(sampled) / recall_points
        aps.append(ap)
        per_class[str(class_id)] = {
            "average_precision": ap,
            "ground_truth_count": total_gt,
            "prediction_count": len(ranked),
            "true_positives": int(sum(tp)),
            "false_positives": int(sum(fp)),
            "final_recall": recalls[-1] if recalls else 0.0,
            "final_precision": precisions[-1] if precisions else 0.0,
        }

    return {
        "metric": f"mask_mAP@{iou_threshold:g}",
        "iou_threshold": iou_threshold,
        "recall_points": recall_points,
        "mean_average_precision": sum(aps) / len(aps),
        "evaluated_class_count": len(aps),
        "per_class": per_class,
        "limitations": [
            "Inputs must be decoded binary masks or pixel-space polygons; model-specific "
            "mask decoding and thresholding are not performed.",
            "Polygons are rasterized with pixel-center sampling in pixel coordinates.",
            "Classes absent from ground truth are excluded from macro mAP.",
            "This is single-IoU-threshold AP, not COCO mask mAP@[.50:.95].",
        ],
    }
