"""Tests for deterministic detection metrics."""

import pytest

from qca.detection_evaluation import (
    box_iou,
    evaluate_detection_map,
    evaluate_detection_map_coco_style,
)



@pytest.mark.parametrize("class_id", [True, 1.5, float("inf")])
def test_invalid_class_ids_are_rejected(class_id):
    with pytest.raises(ValueError, match="class_id"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": class_id, "box": [0, 0, 1, 1]}],
            [],
        )


@pytest.mark.parametrize("score", [True, False])
def test_boolean_prediction_scores_are_rejected(score):
    with pytest.raises(ValueError, match="score"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1], "score": score}],
        )


@pytest.mark.parametrize("threshold", [True, False, "0.5", float("nan"), float("inf")])
def test_invalid_iou_threshold_types_and_values_are_rejected(threshold):
    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            iou_threshold=threshold,
        )


@pytest.mark.parametrize("recall_points", [True, False, 2.0, 2.5, 1, 0, -1])
def test_invalid_recall_point_counts_are_rejected(recall_points):
    truth = [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}]
    with pytest.raises(ValueError, match="recall_points"):
        evaluate_detection_map(truth, [], recall_points=recall_points)
    with pytest.raises(ValueError, match="recall_points"):
        evaluate_detection_map_coco_style(truth, [], recall_points=recall_points)


def test_box_iou_for_identical_and_disjoint_boxes() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_map_perfect_detection() -> None:
    result = evaluate_detection_map(
        [{"image_id": "a", "class_id": 1, "box": [0, 0, 10, 10]}],
        [{"image_id": "a", "class_id": 1, "box": [0, 0, 10, 10], "score": 0.9}],
    )
    assert result["mean_average_precision"] == 1.0
    assert result["per_class"]["1"]["true_positives"] == 1


def test_duplicate_detection_counts_as_false_positive() -> None:
    truth = [{"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]}]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.9},
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.8},
    ]
    result = evaluate_detection_map(truth, predictions)
    assert result["per_class"]["0"]["true_positives"] == 1
    assert result["per_class"]["0"]["false_positives"] == 1


def test_false_positive_before_true_positive_reduces_ap() -> None:
    truth = [{"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]}]
    predictions = [
        {"image_id": "b", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.99},
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.8},
    ]
    result = evaluate_detection_map(truth, predictions)
    assert result["mean_average_precision"] < 1.0
    assert result["per_class"]["0"]["false_positives"] == 1


@pytest.mark.parametrize("box", [[0, 0, 0, 1], [0, 0, 1], [0, 0, float("nan"), 1]])
def test_invalid_boxes_are_rejected(box: list[float]) -> None:
    with pytest.raises(ValueError):
        box_iou(box, [0, 0, 1, 1])


def test_invalid_prediction_score_is_rejected() -> None:
    with pytest.raises(ValueError, match="score"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1], "score": 1.2}],
        )


def test_invalid_iou_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            iou_threshold=0,
        )


def test_classes_without_ground_truth_are_not_included() -> None:
    result = evaluate_detection_map(
        [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
        [{"image_id": "a", "class_id": 8, "box": [0, 0, 1, 1], "score": 0.9}],
    )
    assert result["evaluated_class_count"] == 1
    assert "8" not in result["per_class"]


def test_score_ordered_matching_does_not_reassign_high_confidence_detection():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "a", "class_id": 0, "box": [4, 0, 14, 10]},
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [1, 0, 11, 10], "score": 0.9},
        {"image_id": "a", "class_id": 0, "box": [0.5, 0, 10.5, 10], "score": 0.8},
    ]
    result = evaluate_detection_map(truth, predictions, iou_threshold=0.5)
    # The first detection claims its best-IoU truth. The second cannot be
    # reassigned to a lower-IoU truth merely to maximize total matches.
    assert result["per_class"]["0"]["true_positives"] == 1
    assert result["per_class"]["0"]["false_positives"] == 1
    assert result["match_policy"] == "greedy"


def test_invalid_match_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="match_policy"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            match_policy="optimal",
        )


def test_coco_style_map_averages_ten_iou_thresholds():
    truth = [{"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]}]
    predictions = [{
        "image_id": "a", "class_id": 0, "box": [3.2, 0, 13.2, 10], "score": 0.9,
    }]
    result = evaluate_detection_map_coco_style(truth, predictions)
    assert result["iou_thresholds"] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    assert result["map_50"] == 1.0
    assert result["map_75"] == 0.0
    assert result["map_50_95"] == pytest.approx(0.1)
    assert result["mean_average_precision"] == result["map_50_95"]
    assert result["compatibility"]["full_cocoeval_parity"] is False



def test_coco_max_dets_cap_is_per_image_and_category():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "b", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "a", "class_id": 1, "box": [0, 0, 10, 10]},
    ]
    predictions = []
    for index in range(3):
        predictions.append({
            "image_id": "a", "class_id": 0,
            "box": [0, 0, 10, 10], "score": 0.9 - index * 0.1,
        })
    predictions.extend([
        {"image_id": "b", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.8},
        {"image_id": "a", "class_id": 1, "box": [0, 0, 10, 10], "score": 0.7},
    ])

    result = evaluate_detection_map(
        truth, predictions, max_detections_per_image_category=1
    )
    assert result["per_class"]["0"]["prediction_count"] == 2
    assert result["per_class"]["0"]["true_positives"] == 2
    assert result["per_class"]["1"]["prediction_count"] == 1
    assert result["max_detections_per_image_category"] == 1


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_max_dets_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="max_detections_per_image_category"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            max_detections_per_image_category=limit,
        )



def test_crowd_and_ignored_ground_truth_absorb_detections_without_fp():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {
            "image_id": "a", "class_id": 0, "box": [20, 20, 30, 30],
            "iscrowd": True,
        },
        {
            "image_id": "a", "class_id": 0, "box": [40, 40, 50, 50],
            "ignore": True,
        },
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.99},
        {"image_id": "a", "class_id": 0, "box": [22, 22, 27, 27], "score": 0.90},
        {"image_id": "a", "class_id": 0, "box": [23, 23, 28, 28], "score": 0.85},
        {"image_id": "a", "class_id": 0, "box": [40, 40, 50, 50], "score": 0.80},
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.70},
    ]

    result = evaluate_detection_map(truth, predictions)
    metrics = result["per_class"]["0"]
    assert metrics["ground_truth_count"] == 1
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["ignored_detections"] == 3
    assert metrics["prediction_count"] == 5
    assert result["mean_average_precision"] == pytest.approx(1.0)


def test_ignored_ground_truth_is_not_a_positive_class():
    truth = [{
        "image_id": "a", "class_id": 0, "box": [0, 0, 10, 10],
        "iscrowd": True,
    }]
    with pytest.raises(ValueError, match="non-ignored ground-truth"):
        evaluate_detection_map(truth, [])



def test_regular_ground_truth_takes_precedence_over_higher_iou_ignored_box():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {
            "image_id": "a", "class_id": 0, "box": [0, 0, 11, 10],
            "ignore": True,
        },
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 11, 10], "score": 0.9}
    ]
    result = evaluate_detection_map(truth, predictions)
    metrics = result["per_class"]["0"]
    assert metrics["true_positives"] == 1
    assert metrics["ignored_detections"] == 0
    assert metrics["ground_truth_count"] == 1


def test_area_range_ignores_out_of_range_ground_truth_and_unmatched_detections():
    truth = [
        {"image_id": "small", "class_id": 0, "box": [0, 0, 10, 10], "area": 100},
        {"image_id": "medium", "class_id": 0, "box": [0, 0, 40, 40], "area": 1600},
        {"image_id": "large", "class_id": 0, "box": [0, 0, 100, 100], "area": 10000},
    ]
    predictions = [
        {"image_id": "small", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.9},
        {"image_id": "medium", "class_id": 0, "box": [0, 0, 40, 40], "score": 0.8},
        {"image_id": "large", "class_id": 0, "box": [0, 0, 100, 100], "score": 0.7},
        {"image_id": "small", "class_id": 0, "box": [20, 20, 60, 60], "score": 0.95},
    ]
    small = evaluate_detection_map(truth, predictions, area_range=(0, 1024))
    medium = evaluate_detection_map(truth, predictions, area_range=(1024, 9216))
    assert small["per_class"]["0"]["ground_truth_count"] == 1
    assert small["per_class"]["0"]["ignored_detections"] == 3
    assert small["per_class"]["0"]["false_positives"] == 0
    assert small["mean_average_precision"] == pytest.approx(1.0)
    assert medium["per_class"]["0"]["ground_truth_count"] == 1
    assert medium["per_class"]["0"]["false_positives"] == 1


def test_area_range_uses_coco_annotation_area_and_inclusive_boundaries():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "area": 1500},
        {"image_id": "b", "class_id": 0, "box": [0, 0, 32, 32], "area": 1024},
        {"image_id": "c", "class_id": 0, "box": [0, 0, 96, 96], "area": 9216},
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.9},
        {"image_id": "b", "class_id": 0, "box": [0, 0, 32, 32], "score": 0.8},
        {"image_id": "c", "class_id": 0, "box": [0, 0, 96, 96], "score": 0.7},
    ]
    small = evaluate_detection_map(truth, predictions, area_range=(0, 1024))
    medium = evaluate_detection_map(truth, predictions, area_range=(1024, 9216))
    assert small["per_class"]["0"]["ground_truth_count"] == 1
    assert medium["per_class"]["0"]["ground_truth_count"] == 3
    large = evaluate_detection_map(truth, predictions, area_range=(9216, 1e10))
    assert large["per_class"]["0"]["ground_truth_count"] == 1


@pytest.mark.parametrize("area_range", [(0, 0), (-1, 2), (2, 1), (0, float("inf")), (0,)])
def test_invalid_area_range_is_rejected(area_range):
    with pytest.raises(ValueError, match="area_range"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            area_range=area_range,
        )


def test_coco_style_metric_reports_small_medium_and_large_ap():
    truth = [
        {"image_id": "s", "class_id": 0, "box": [0, 0, 10, 10], "area": 100},
        {"image_id": "m", "class_id": 0, "box": [0, 0, 40, 40], "area": 1600},
        {"image_id": "l", "class_id": 0, "box": [0, 0, 100, 100], "area": 10000},
    ]
    predictions = [
        {"image_id": image_id, "class_id": 0, "box": box, "score": score}
        for image_id, box, score in [
            ("s", [0, 0, 10, 10], 0.9),
            ("m", [0, 0, 40, 40], 0.8),
            ("l", [0, 0, 100, 100], 0.7),
        ]
    ]
    result = evaluate_detection_map_coco_style(truth, predictions)
    assert result["map_small"] == pytest.approx(1.0)
    assert result["map_medium"] == pytest.approx(1.0)
    assert result["map_large"] == pytest.approx(1.0)
    assert set(result["per_area"]) == {"all", "small", "medium", "large"}


def test_coco_style_area_metric_is_null_when_no_ground_truth_in_range():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 40, 40], "area": 1600}
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 40, 40], "score": 0.9}
    ]
    result = evaluate_detection_map_coco_style(truth, predictions)
    assert result["map_small"] is None
    assert result["average_recall_small"] is None
    assert result["per_area"]["small"]["average_recall_100"] is None
    assert result["per_area"]["small"]["evaluated_class_count"] == 0
    assert result["map_medium"] == pytest.approx(1.0)


def test_coco_style_reports_average_recall_at_max_dets_1_10_and_100():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "a", "class_id": 0, "box": [20, 20, 30, 30]},
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [50, 50, 60, 60], "score": 0.99},
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.90},
        {"image_id": "a", "class_id": 0, "box": [20, 20, 30, 30], "score": 0.80},
    ]
    result = evaluate_detection_map_coco_style(truth, predictions)
    assert result["average_recall_1"] == pytest.approx(0.0)
    assert result["average_recall_10"] == pytest.approx(1.0)
    assert result["average_recall_100"] == pytest.approx(1.0)
    assert result["recall_summaries"]["1"]["max_detections"] == 1
    assert result["recall_summaries"]["10"]["max_detections"] == 10
    assert result["recall_summaries"]["100"]["max_detections"] == 100
    assert result["average_recall_small"] == pytest.approx(1.0)


def test_coco_area_ar_uses_standard_max_dets_even_when_ap_cap_is_overridden():
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "a", "class_id": 0, "box": [20, 20, 30, 30]},
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [50, 50, 60, 60], "score": 0.99},
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.90},
        {"image_id": "a", "class_id": 0, "box": [20, 20, 30, 30], "score": 0.80},
    ]
    result = evaluate_detection_map_coco_style(
        truth, predictions, max_detections_per_image_category=1
    )
    assert result["max_detections_per_image_category"] == 1
    assert result["average_recall_1"] == pytest.approx(0.0)
    assert result["average_recall_10"] == pytest.approx(1.0)
    assert result["average_recall_100"] == pytest.approx(1.0)
    assert result["average_recall_small"] == pytest.approx(1.0)
