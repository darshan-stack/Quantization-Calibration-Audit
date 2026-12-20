"""Tests for deterministic detection metrics."""

import pytest

from qca.detection_evaluation import box_iou, evaluate_detection_map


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


def test_optimal_match_policy_recovers_one_to_one_assignment() -> None:
    truth = [
        {"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]},
        {"image_id": "a", "class_id": 0, "box": [4, 0, 14, 10]},
    ]
    predictions = [
        {"image_id": "a", "class_id": 0, "box": [1, 0, 11, 10], "score": 0.9},
        {"image_id": "a", "class_id": 0, "box": [0.5, 0, 10.5, 10], "score": 0.8},
    ]
    greedy = evaluate_detection_map(truth, predictions, match_policy="greedy")
    optimal = evaluate_detection_map(truth, predictions, match_policy="optimal")
    assert greedy["per_class"]["0"]["true_positives"] == 1
    assert optimal["per_class"]["0"]["true_positives"] == 2
    assert optimal["mean_average_precision"] > greedy["mean_average_precision"]
    assert optimal["match_policy"] == "optimal"


def test_invalid_match_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="match_policy"):
        evaluate_detection_map(
            [{"image_id": "a", "class_id": 0, "box": [0, 0, 1, 1]}],
            [],
            match_policy="random",
        )
