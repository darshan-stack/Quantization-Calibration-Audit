"""Tests for deterministic segmentation mask metrics."""

import numpy as np
import pytest

from qca.segmentation_evaluation import (
    evaluate_segmentation_map,
    mask_iou,
    polygon_to_mask,
)


def test_polygon_to_mask_rasterizes_square() -> None:
    mask = polygon_to_mask([[0, 0], [4, 0], [4, 4], [0, 4]], 4, 4)
    assert mask.shape == (4, 4)
    assert bool(mask.all())
    assert mask_iou(mask, np.ones((4, 4), dtype=bool)) == 1.0


def test_mask_iou_disjoint_and_shape_validation() -> None:
    first = np.zeros((2, 2), dtype=bool)
    first[0, 0] = True
    second = np.zeros((2, 2), dtype=bool)
    second[1, 1] = True
    assert mask_iou(first, second) == 0.0
    with pytest.raises(ValueError, match="same shape"):
        mask_iou(first, np.ones((3, 3), dtype=bool))


def test_segmentation_map_perfect_and_duplicate() -> None:
    mask = [[True, True], [False, False]]
    truth = [{"image_id": "a", "class_id": 0, "mask": mask}]
    perfect = evaluate_segmentation_map(
        truth, [{"image_id": "a", "class_id": 0, "mask": mask, "score": 0.9}]
    )
    assert perfect["mean_average_precision"] == 1.0
    duplicate = evaluate_segmentation_map(
        truth,
        [
            {"image_id": "a", "class_id": 0, "mask": mask, "score": 0.9},
            {"image_id": "a", "class_id": 0, "mask": mask, "score": 0.8},
        ],
    )
    assert duplicate["per_class"]["0"]["true_positives"] == 1
    assert duplicate["per_class"]["0"]["false_positives"] == 1


def test_segmentation_map_polygon_requires_shape_and_valid_threshold() -> None:
    with pytest.raises(ValueError, match="mask_shape"):
        evaluate_segmentation_map(
            [{"image_id": "a", "class_id": 0, "polygon": [[0, 0], [2, 0], [2, 2]]}], []
        )
    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate_segmentation_map(
            [{"image_id": "a", "class_id": 0, "mask": [[True]]}], [], iou_threshold=0
        )
