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


def _image_id_sort_key(image_id: str) -> tuple[int, int | str]:
    """Match COCOeval's ascending image-id accumulation order where possible."""
    try:
        return (0, int(image_id))
    except ValueError:
        return (1, image_id)


def _detection_ranking_key(
    item: Mapping[str, Any],
) -> tuple[float, tuple[int, int | str], int]:
    """Sort by confidence, COCO image order, then stable input order."""
    return (
        -float(item["score"]),
        _image_id_sort_key(str(item["image_id"])),
        int(item["_input_order"]),
    )


def _records(records: Sequence[Mapping[str, Any]], *, predictions: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        image_id = str(record.get("image_id", ""))
        if not image_id:
            raise ValueError(f"Record {index} is missing image_id")
        try:
            raw_class_id = record["class_id"]
            if isinstance(raw_class_id, bool):
                raise TypeError("boolean class IDs are invalid")
            class_id = int(raw_class_id)
            if isinstance(raw_class_id, float) and (
                not math.isfinite(raw_class_id) or raw_class_id != class_id
            ):
                raise ValueError("class IDs must be integer-valued")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Record {index} has an invalid class_id") from exc
        if class_id < 0:
            raise ValueError(f"Record {index} class_id cannot be negative")
        item: dict[str, Any] = {
            "image_id": image_id,
            "class_id": class_id,
            "box": _box(record.get("box", ()), context=f"record {index} box"),
        }
        box = item["box"]
        item["area"] = (box[2] - box[0]) * (box[3] - box[1])
        if not predictions:
            raw_area = record.get("area", item["area"])
            if isinstance(raw_area, bool) or not isinstance(raw_area, (int, float)):
                raise ValueError(f"Ground-truth record {index} has an invalid area")
            area = float(raw_area)
            if not math.isfinite(area) or area < 0:
                raise ValueError(
                    f"Ground-truth record {index} area must be finite and non-negative"
                )
            item["area"] = area
            for flag in ("iscrowd", "ignore"):
                value = record.get(flag, False)
                if not isinstance(value, bool):
                    raise ValueError(f"Ground-truth {flag} flag must be boolean")
                item[flag] = value
        if predictions:
            try:
                raw_score = record["score"]
                if isinstance(raw_score, bool):
                    raise TypeError("boolean prediction scores are invalid")
                score = float(raw_score)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Prediction {index} has an invalid score") from exc
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Prediction {index} score must be finite and in [0, 1]")
            item["score"] = score
            # Stable tie ordering follows the original prediction-list order
            # within an image, as in COCOeval's mergesort-based evaluation.
            item["_input_order"] = index
        result.append(item)
    return result


def _match_predictions(
    ranked: list[dict[str, Any]],
    gt_by_key: dict[tuple[str, int], list[dict[str, Any]]],
    class_id: int,
    iou_threshold: float,
) -> list[bool | None]:
    """Return TP flags; None marks detections ignored by COCO crowd/ignore rules."""
    matched: dict[tuple[str, int], set[int]] = defaultdict(set)
    flags: list[bool | None] = []
    for detection in ranked:
        key = (detection["image_id"], class_id)
        candidates = gt_by_key.get(key, [])
        # COCOeval stable-sorts ground truths by the ignore flag only:
        # regular GT first, then ignored/crowd GT in their original order.
        # Explicit QCA ignore flags share the ignored group with crowd GT.
        best_index = -1
        best_iou = -1.0
        for ignored_group in (False, True):
            for gt_index, truth in enumerate(candidates):
                is_crowd = truth["iscrowd"]
                is_ignored = truth["ignore"] or is_crowd
                if is_ignored != ignored_group:
                    continue
                # Ordinary and explicitly ignored GT are one-to-one; crowd GT
                # can absorb repeated detections, matching COCO bbox behavior.
                if gt_index in matched[key] and not is_crowd:
                    continue
                overlap = (
                    box_iou_crowd(detection["box"], truth["box"])
                    if is_crowd else box_iou(detection["box"], truth["box"])
                )
                if overlap < iou_threshold:
                    continue
                # COCOeval's comparison accepts equal IoU, so the later
                # ground truth in stable order wins an exact tie.
                if best_index < 0 or overlap >= best_iou:
                    best_iou, best_index = overlap, gt_index
            if best_index >= 0:
                break
        if best_index < 0:
            flags.append(False)
            continue
        truth = candidates[best_index]
        if truth["ignore"] or truth["iscrowd"]:
            flags.append(None)
            if not truth["iscrowd"]:
                matched[key].add(best_index)
        else:
            matched[key].add(best_index)
            flags.append(True)
    return flags


def box_iou_crowd(detection: Sequence[float], crowd: Sequence[float]) -> float:
    """COCO crowd overlap: intersection divided by detection area."""
    dx1, dy1, dx2, dy2 = _box(detection, context="detection box")
    cx1, cy1, cx2, cy2 = _box(crowd, context="crowd box")
    width = max(0.0, min(dx2, cx2) - max(dx1, cx1))
    height = max(0.0, min(dy2, cy2) - max(dy1, cy1))
    intersection = width * height
    detection_area = (dx2 - dx1) * (dy2 - dy1)
    return intersection / detection_area if detection_area > 0 else 0.0


def evaluate_detection_map(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    recall_points: int = 101,
    match_policy: str = "greedy",
    max_detections_per_image_category: int | None = None,
    area_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute class-wise interpolated AP and macro mAP for decoded detections.

    Records use image_id, integer class_id and xyxy box; predictions also use
    confidence score. Matching is one-to-one and scoped to image and class.
    Detections are processed in descending confidence order and each is
    assigned to its highest-IoU unmatched ground truth in the same image/class.
    Global assignment is intentionally unsupported because it can reassign
    matches across confidence ranks and distort the precision-recall curve.
    Classes without non-ignored ground truth are excluded. COCO crowd and
    ignore annotations do not contribute to the positive denominator; detections
    matched to them are ignored rather than counted as true/false positives.
    When configured, the highest-scoring detections are retained independently
    for each image/class, matching COCOeval's per-image, per-category maxDets cap.
    """
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(iou_threshold)
        or not 0 < iou_threshold <= 1
    ):
        raise ValueError("iou_threshold must be a finite number in (0, 1]")
    if (
        isinstance(recall_points, bool)
        or not isinstance(recall_points, int)
        or recall_points < 2
    ):
        raise ValueError("recall_points must be an integer of at least 2")
    if max_detections_per_image_category is not None and (
        isinstance(max_detections_per_image_category, bool)
        or not isinstance(max_detections_per_image_category, int)
        or max_detections_per_image_category < 1
    ):
        raise ValueError("max_detections_per_image_category must be a positive integer")
    if area_range is not None:
        if not isinstance(area_range, (tuple, list)) or len(area_range) != 2:
            raise ValueError("area_range must be a (minimum, maximum) pair")
        area_min, area_max = area_range
        if (
            not isinstance(area_min, (int, float))
            or isinstance(area_min, bool)
            or not isinstance(area_max, (int, float))
            or isinstance(area_max, bool)
            or not math.isfinite(area_min)
            or not math.isfinite(area_max)
            or area_min < 0
            or area_max <= area_min
        ):
            raise ValueError("area_range bounds must be finite with 0 <= min < max")
        area_range = (float(area_min), float(area_max))
    if match_policy != "greedy":
        raise ValueError(
            "match_policy must be 'greedy'; global assignment is not valid for "
            "confidence-ranked average precision"
        )
    truths = _records(ground_truth, predictions=False)
    detections = _records(predictions, predictions=True)
    if not truths:
        raise ValueError("At least one ground-truth box is required")

    gt_by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    pred_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for truth in truths:
        prepared_truth = dict(truth)
        if area_range is not None:
            prepared_truth["ignore"] = (
                truth["ignore"]
                or truth["area"] < area_range[0]
                or truth["area"] > area_range[1]
            )
        gt_by_key[(truth["image_id"], truth["class_id"])].append(prepared_truth)
    for detection in detections:
        pred_by_class[detection["class_id"]].append(detection)

    class_ids = sorted({
        item["class_id"]
        for items in gt_by_key.values()
        for item in items
        if not item["ignore"] and not item["iscrowd"]
    })
    if not class_ids:
        raise ValueError("At least one non-ignored ground-truth box is required")
    per_class: dict[str, Any] = {}
    aps: list[float] = []
    for class_id in class_ids:
        total_gt = sum(
            1
            for (_, label), items in gt_by_key.items()
            if label == class_id
            for item in items
            if not item["ignore"] and not item["iscrowd"]
        )
        # COCOeval sorts image ids before accumulation and uses stable score
        # sorting, preserving input order for equal-score detections per image.
        ranked = sorted(pred_by_class.get(class_id, []), key=_detection_ranking_key)
        if max_detections_per_image_category is not None:
            retained_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for detection in ranked:
                image_detections = retained_by_image[detection["image_id"]]
                if len(image_detections) < max_detections_per_image_category:
                    image_detections.append(detection)
            ranked = sorted(
                (detection for items in retained_by_image.values() for detection in items),
                key=_detection_ranking_key,
            )
        flags = _match_predictions(ranked, gt_by_key, class_id, iou_threshold)
        if area_range is not None:
            # COCOeval ignores out-of-range detections only when they remain
            # unmatched; a match to an in-range GT remains a valid TP.
            flags = [
                None if flag is False and (
                    detection["area"] < area_range[0]
                    or detection["area"] > area_range[1]
                ) else flag
                for detection, flag in zip(ranked, flags, strict=True)
            ]
        tp = [1.0 if flag is True else 0.0 for flag in flags]
        fp = [1.0 if flag is False else 0.0 for flag in flags]
        ignored_count = sum(flag is None for flag in flags)

        cumulative_tp = cumulative_fp = 0.0
        recalls: list[float] = []
        precisions: list[float] = []
        for true_positive, false_positive, ignored in zip(
            tp, fp, flags, strict=True
        ):
            if ignored is None:
                continue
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
            "ignored_detections": ignored_count,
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
        "max_detections_per_image_category": max_detections_per_image_category,
        "area_range": list(area_range) if area_range is not None else None,
        "mean_average_precision": sum(aps) / len(aps),
        "evaluated_class_count": len(aps),
        "per_class": per_class,
        "limitations": [
            (
                "Inputs must be decoded xyxy detections; model-specific decoding "
                "and NMS are not performed."
            ),
            "Classes absent from ground truth are excluded from macro mAP.",
            (
                "This single-threshold API is distinct from the QCA COCO-style multi-IoU metric; "
                "neither claims full COCOeval parity."
            ),
        ],
    }


COCO_STYLE_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * index, 2) for index in range(10))


def evaluate_detection_map_coco_style(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    recall_points: int = 101,
    max_detections_per_image_category: int = 100,
) -> dict[str, Any]:
    """Compute COCO-style bbox AP and COCO AR summaries over IoU/area ranges.

    Ground-truth area uses COCO annotation area when supplied; otherwise QCA
    falls back to bbox area for backward-compatible bbox-only records.
    Detection area is always the decoded bbox area. Range endpoints are
    inclusive, matching COCOeval's outside-range comparisons. AR@1, AR@10
    and AR@100 are averaged over IoU thresholds and valid classes; area-specific
    AR values use maxDets=100, matching the standard COCO summary layout.
    """
    if (
        isinstance(max_detections_per_image_category, bool)
        or not isinstance(max_detections_per_image_category, int)
        or max_detections_per_image_category < 1
    ):
        raise ValueError("max_detections_per_image_category must be a positive integer")
    if (
        isinstance(recall_points, bool)
        or not isinstance(recall_points, int)
        or recall_points < 2
    ):
        raise ValueError("recall_points must be an integer of at least 2")
    area_ranges = {
        "all": (0.0, 1e10),
        "small": (0.0, 32.0 ** 2),
        "medium": (32.0 ** 2, 96.0 ** 2),
        "large": (96.0 ** 2, 1e10),
    }

    def evaluate_area(area_range: tuple[float, float]) -> dict[str, Any]:
        validated_truths = _records(ground_truth, predictions=False)
        has_valid_ground_truth = any(
            not item["ignore"]
            and not item["iscrowd"]
            and area_range[0] <= item["area"] <= area_range[1]
            for item in validated_truths
        )
        if not has_valid_ground_truth:
            return {
                "map_50": None,
                "map_75": None,
                "map_50_95": None,
                "average_recall": None,
                "per_class_average_recall": {},
                "evaluated_class_count": 0,
                "per_class": {},
                "per_iou_threshold": {},
            }
        per_threshold = {
            f"{threshold:.2f}": evaluate_detection_map(
                ground_truth,
                predictions,
                iou_threshold=threshold,
                recall_points=recall_points,
                max_detections_per_image_category=max_detections_per_image_category,
                area_range=area_range,
            )
            for threshold in COCO_STYLE_IOU_THRESHOLDS
        }
        map_50 = per_threshold["0.50"]["mean_average_precision"]
        map_75 = per_threshold["0.75"]["mean_average_precision"]
        map_50_95 = sum(
            result["mean_average_precision"] for result in per_threshold.values()
        ) / len(per_threshold)
        class_ids = sorted(per_threshold["0.50"]["per_class"], key=int)
        per_class = {
            class_id: {
                "average_precision_50": per_threshold["0.50"]["per_class"][class_id][
                    "average_precision"
                ],
                "average_precision_75": per_threshold["0.75"]["per_class"][class_id][
                    "average_precision"
                ],
                "average_precision_50_95": sum(
                    result["per_class"][class_id]["average_precision"]
                    for result in per_threshold.values()
                ) / len(per_threshold),
                "ground_truth_count": per_threshold["0.50"]["per_class"][class_id][
                    "ground_truth_count"
                ],
            }
            for class_id in class_ids
        }
        per_class_average_recall = {
            class_id: sum(
                result["per_class"][class_id]["final_recall"]
                for result in per_threshold.values()
            ) / len(per_threshold)
            for class_id in class_ids
        }
        return {
            "map_50": map_50,
            "map_75": map_75,
            "map_50_95": map_50_95,
            "average_recall": sum(per_class_average_recall.values())
            / len(per_class_average_recall),
            "per_class_average_recall": per_class_average_recall,
            "evaluated_class_count": len(class_ids),
            "per_class": per_class,
            "per_iou_threshold": per_threshold,
        }

    per_area = {
        label: evaluate_area(bounds) for label, bounds in area_ranges.items()
    }
    all_area = per_area["all"]

    def evaluate_recall_at_limit(
        limit: int, area_range: tuple[float, float]
    ) -> dict[str, Any]:
        # COCOeval leaves recall undefined (-1) when no non-ignored positives
        # exist in the selected range. Return null summaries instead of
        # invoking the single-threshold API, which correctly rejects that case.
        has_valid_ground_truth = any(
            not item["ignore"]
            and not item["iscrowd"]
            and area_range[0] <= item["area"] <= area_range[1]
            for item in _records(ground_truth, predictions=False)
        )
        if not has_valid_ground_truth:
            return {
                "max_detections": limit,
                "average_recall": None,
                "evaluated_class_count": 0,
                "per_class": {},
                "per_iou_threshold": {},
            }
        per_threshold = {
            f"{threshold:.2f}": evaluate_detection_map(
                ground_truth,
                predictions,
                iou_threshold=threshold,
                recall_points=recall_points,
                max_detections_per_image_category=limit,
                area_range=area_range,
            )
            for threshold in COCO_STYLE_IOU_THRESHOLDS
        }
        class_ids = sorted(per_threshold["0.50"]["per_class"], key=int)
        per_class = {
            class_id: sum(
                result["per_class"][class_id]["final_recall"]
                for result in per_threshold.values()
            ) / len(per_threshold)
            for class_id in class_ids
        }
        return {
            "max_detections": limit,
            "average_recall": sum(per_class.values()) / len(per_class),
            "evaluated_class_count": len(class_ids),
            "per_class": per_class,
            "per_iou_threshold": {
                threshold: {
                    class_id: result["per_class"][class_id]["final_recall"]
                    for class_id in class_ids
                }
                for threshold, result in per_threshold.items()
            },
        }

    recall_summaries = {
        "1": evaluate_recall_at_limit(1, area_ranges["all"]),
        "10": evaluate_recall_at_limit(10, area_ranges["all"]),
        "100": evaluate_recall_at_limit(100, area_ranges["all"]),
    }
    for label, bounds in area_ranges.items():
        per_area[label]["average_recall_100"] = (
            evaluate_recall_at_limit(100, bounds)["average_recall"]
            if per_area[label]["evaluated_class_count"]
            else None
        )
    return {
        "metric": "QCA_COCO_STYLE_mAP@[.50:.95]",
        "iou_thresholds": list(COCO_STYLE_IOU_THRESHOLDS),
        "recall_points": recall_points,
        "max_detections_per_image_category": max_detections_per_image_category,
        "map_50": all_area["map_50"],
        "map_75": all_area["map_75"],
        "map_50_95": all_area["map_50_95"],
        "mean_average_precision": all_area["map_50_95"],
        "map_small": per_area["small"]["map_50_95"],
        "map_medium": per_area["medium"]["map_50_95"],
        "map_large": per_area["large"]["map_50_95"],
        "average_recall_1": recall_summaries["1"]["average_recall"],
        "average_recall_10": recall_summaries["10"]["average_recall"],
        "average_recall_100": recall_summaries["100"]["average_recall"],
        "average_recall_small": per_area["small"]["average_recall_100"],
        "average_recall_medium": per_area["medium"]["average_recall_100"],
        "average_recall_large": per_area["large"]["average_recall_100"],
        "recall_summaries": recall_summaries,
        "evaluated_class_count": all_area["evaluated_class_count"],
        "per_class": all_area["per_class"],
        "per_area": per_area,
        "per_iou_threshold": all_area["per_iou_threshold"],
        "compatibility": {
            "full_cocoeval_parity": False,
            "excluded_semantics": [
                "complete COCOeval image/category accumulation details",
            ],
        },
    }
