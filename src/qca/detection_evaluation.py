"""Deterministic object-detection metrics for normalized xyxy boxes.

Inputs are already-decoded detections. Model-specific output decoding and NMS
are intentionally outside this module.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def _box(value: Sequence[float], *, context: str) -> tuple[float, float, float, float]:
    if len(value) != 4:
        raise ValueError(f"{context} must contain exactly four xyxy coordinates")
    coords = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in coords):
        raise ValueError(f"{context} coordinates must be finite")
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{context} must have positive width and height")
    return x1, y1, x2, y2


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Return intersection-over-union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = _box(first, context="first box")
    bx1, by1, bx2, by2 = _box(second, context="second box")
    width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


def _records(records: Sequence[Mapping[str, Any]], *, predictions: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        image_id = str(record.get("image_id", ""))
        if not image_id:
            raise ValueError(f"Record {index} is missing image_id")
        try:
            class_id = int(record["class_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Record {index} has an invalid class_id") from exc
        if class_id < 0:
            raise ValueError(f"Record {index} class_id cannot be negative")
        item: dict[str, Any] = {
            "image_id": image_id,
            "class_id": class_id,
            "box": _box(record.get("box", ()), context=f"record {index} box"),
        }
        if predictions:
            try:
                score = float(record["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Prediction {index} has an invalid score") from exc
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Prediction {index} score must be finite and in [0, 1]")
            item["score"] = score
        result.append(item)
    return result


def _hungarian_max(weights: list[list[float]]) -> list[int]:
    """Return a max-weight one-to-one assignment for an n x m matrix."""
    rows = len(weights)
    if rows == 0:
        return []
    cols = len(weights[0]) if weights else 0
    size = max(rows, cols)
    cost = [[0.0] * size for _ in range(size)]
    for row in range(rows):
        for col in range(cols):
            cost[row][col] = -weights[row][col]
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        p[0] = row
        col0 = 0
        minv = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[col0] = True
            row0 = p[col0]
            delta = math.inf
            col1 = 0
            for col in range(1, size + 1):
                if not used[col]:
                    current = cost[row0 - 1][col - 1] - u[row0] - v[col]
                    if current < minv[col]:
                        minv[col] = current
                        way[col] = col0
                    if minv[col] < delta:
                        delta = minv[col]
                        col1 = col
            for col in range(size + 1):
                if used[col]:
                    u[p[col]] += delta
                    v[col] -= delta
                else:
                    minv[col] -= delta
            col0 = col1
            if p[col0] == 0:
                break
        while True:
            col1 = way[col0]
            p[col0] = p[col1]
            col0 = col1
            if col0 == 0:
                break
    result = [-1] * rows
    for col in range(1, size + 1):
        row = p[col]
        if 1 <= row <= rows and col <= cols:
            result[row - 1] = col - 1
    return result


def _match_predictions(
    ranked: list[dict[str, Any]],
    gt_by_key: dict[tuple[str, int], list[dict[str, Any]]],
    class_id: int,
    iou_threshold: float,
    match_policy: str,
) -> list[bool]:
    """Return TP/FP flags for ranked detections of one class."""
    if match_policy == "greedy":
        matched: dict[tuple[str, int], set[int]] = defaultdict(set)
        flags: list[bool] = []
        for detection in ranked:
            key = (detection["image_id"], class_id)
            candidates = gt_by_key.get(key, [])
            best_index = -1
            best_iou = 0.0
            for gt_index, truth in enumerate(candidates):
                if gt_index in matched[key]:
                    continue
                overlap = box_iou(detection["box"], truth["box"])
                if overlap > best_iou:
                    best_iou, best_index = overlap, gt_index
            is_true_positive = best_index >= 0 and best_iou >= iou_threshold
            if is_true_positive:
                matched[key].add(best_index)
            flags.append(is_true_positive)
        return flags

    # Optimal policy: per image, maximize total (1 + IoU) over eligible pairs.
    flags = [False] * len(ranked)
    by_image: dict[str, list[int]] = defaultdict(list)
    for index, detection in enumerate(ranked):
        by_image[detection["image_id"]].append(index)
    for image_id, indices in by_image.items():
        truths = gt_by_key.get((image_id, class_id), [])
        if not truths:
            continue
        weights: list[list[float]] = []
        overlaps: list[list[float]] = []
        for index in indices:
            row: list[float] = []
            overlap_row: list[float] = []
            for truth in truths:
                overlap = box_iou(ranked[index]["box"], truth["box"])
                overlap_row.append(overlap)
                row.append((1.0 + overlap) if overlap >= iou_threshold else 0.0)
            weights.append(row)
            overlaps.append(overlap_row)
        assignment = _hungarian_max(weights)
        for local_index, gt_index in enumerate(assignment):
            if gt_index >= 0 and overlaps[local_index][gt_index] >= iou_threshold:
                flags[indices[local_index]] = True
    return flags


def evaluate_detection_map(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    recall_points: int = 101,
    match_policy: str = "greedy",
) -> dict[str, Any]:
    """Compute class-wise interpolated AP and macro mAP for decoded detections.

    Records use image_id, integer class_id and xyxy box; predictions also use
    confidence score. Matching is one-to-one and scoped to image and class.
    ``greedy`` assigns each detection in score order to its highest-IoU unused
    ground truth; ``optimal`` maximizes total matched IoU per image with the
    Hungarian algorithm. Classes without ground truth are excluded.
    """
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    if recall_points < 2:
        raise ValueError("recall_points must be at least 2")
    if match_policy not in {"greedy", "optimal"}:
        raise ValueError("match_policy must be 'greedy' or 'optimal'")
    truths = _records(ground_truth, predictions=False)
    detections = _records(predictions, predictions=True)
    if not truths:
        raise ValueError("At least one ground-truth box is required")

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
        total_gt = sum(len(items) for (_, label), items in gt_by_key.items() if label == class_id)
        ranked = sorted(
            pred_by_class.get(class_id, []),
            key=lambda item: (-item["score"], item["image_id"], item["box"]),
        )
        flags = _match_predictions(ranked, gt_by_key, class_id, iou_threshold, match_policy)
        tp = [1.0 if flag else 0.0 for flag in flags]
        fp = [0.0 if flag else 1.0 for flag in flags]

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
        "metric": f"mAP@{iou_threshold:g}",
        "iou_threshold": iou_threshold,
        "match_policy": match_policy,
        "recall_points": recall_points,
        "mean_average_precision": sum(aps) / len(aps),
        "evaluated_class_count": len(aps),
        "per_class": per_class,
        "limitations": [
            (
                "Inputs must be decoded xyxy detections; model-specific decoding "
                "and NMS are not performed."
            ),
            "Classes absent from ground truth are excluded from macro mAP.",
            "This is single-IoU-threshold AP, not COCO mAP@[.50:.95].",
        ],
    }
