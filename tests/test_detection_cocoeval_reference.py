"""Reference checks against pycocotools.COCOeval for supported bbox AP summaries.

These tests verify a deliberately narrow common subset; they do not establish
full COCOeval parity for QCA's broader evaluator surface.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO

import pytest

pycocotools = pytest.importorskip("pycocotools")
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from qca.detection_evaluation import evaluate_detection_map_coco_style


def test_qca_ap_matches_cocoeval_on_standard_bbox_fixture() -> None:
    """Compare all-area AP, AP50 and AP75 on a deterministic one-class fixture."""
    images = [
        {"id": 1, "width": 100, "height": 100},
        {"id": 2, "width": 100, "height": 100},
        {"id": 3, "width": 100, "height": 100},
    ]
    boxes = [
        (1, [0, 0, 10, 10]),
        (2, [20, 20, 40, 40]),
        (3, [50, 50, 60, 60]),
    ]
    annotations = [
        {
            "id": index,
            "image_id": image_id,
            "category_id": 1,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "area": (x2 - x1) * (y2 - y1),
            "iscrowd": 0,
        }
        for index, (image_id, (x1, y1, x2, y2)) in enumerate(boxes, start=1)
    ]
    predictions = [
        # A high-confidence false positive precedes the three true positives.
        {"image_id": 3, "category_id": 1, "bbox": [0, 50, 10, 10], "score": 0.99},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.95},
        {"image_id": 2, "category_id": 1, "bbox": [20, 20, 20, 20], "score": 0.80},
        {"image_id": 3, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.70},
    ]

    coco = COCO()
    coco.dataset = {
        "info": {"description": "QCA deterministic COCOeval reference fixture"},
        "licenses": [],
        "images": images,
        "categories": [{"id": 1, "name": "object"}],
        "annotations": annotations,
    }
    with redirect_stdout(StringIO()):
        coco.createIndex()
        detections = coco.loadRes(predictions)
        evaluator = COCOeval(coco, detections, "bbox")
        evaluator.params.imgIds = [1, 2, 3]
        evaluator.params.catIds = [1]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    qca_truth = [
        {
            "image_id": str(item["image_id"]),
            "class_id": item["category_id"],
            "box": [
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "area": item["area"],
        }
        for item in annotations
    ]
    qca_predictions = [
        {
            "image_id": str(item["image_id"]),
            "class_id": item["category_id"],
            "box": [
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "score": item["score"],
        }
        for item in predictions
    ]
    qca = evaluate_detection_map_coco_style(qca_truth, qca_predictions)

    # COCOeval stats: AP@[.50:.95], AP50 and AP75, all area / maxDets=100.
    assert qca["map_50_95"] == pytest.approx(float(evaluator.stats[0]), abs=1e-12)
    assert qca["map_50"] == pytest.approx(float(evaluator.stats[1]), abs=1e-12)
    assert qca["map_75"] == pytest.approx(float(evaluator.stats[2]), abs=1e-12)
    assert qca["compatibility"]["full_cocoeval_parity"] is False
