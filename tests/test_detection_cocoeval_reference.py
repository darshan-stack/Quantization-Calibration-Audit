"""Reference checks against pycocotools.COCOeval for supported bbox AP summaries.

These tests verify a deliberately narrow common subset; they do not establish
full COCOeval parity for QCA's broader evaluator surface.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO

import pytest

from qca.detection_evaluation import evaluate_detection_map_coco_style

pycocotools = pytest.importorskip("pycocotools")
COCO = import_module("pycocotools.coco").COCO
COCOeval = import_module("pycocotools.cocoeval").COCOeval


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

    assert qca["map_50_95"] == pytest.approx(float(evaluator.stats[0]), abs=1e-12)
    assert qca["map_50"] == pytest.approx(float(evaluator.stats[1]), abs=1e-12)
    assert qca["map_75"] == pytest.approx(float(evaluator.stats[2]), abs=1e-12)
    assert qca["compatibility"]["full_cocoeval_parity"] is False



def test_qca_area_ap_and_max_dets_recall_match_cocoeval() -> None:
    """Compare area AP and AR@1/10/100 plus area AR with COCOeval."""
    images = [
        {"id": 1, "width": 256, "height": 256},
        {"id": 2, "width": 256, "height": 256},
        {"id": 3, "width": 256, "height": 256},
    ]
    # Two small objects in image 1 ensure AR@1 exercises the per-image cap.
    boxes = [
        (1, [0, 0, 10, 10]),
        (1, [20, 20, 30, 30]),
        (2, [0, 0, 40, 40]),
        (3, [0, 0, 100, 100]),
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
        {
            "image_id": image_id,
            "category_id": 1,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": 0.99 - index * 0.01,
        }
        for index, (image_id, (x1, y1, x2, y2)) in enumerate(boxes)
    ]

    coco = COCO()
    coco.dataset = {
        "info": {"description": "QCA area and maxDets reference fixture"},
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

    # COCOeval stats: AP small/medium/large, AR maxDets 1/10/100,
    # then AR small/medium/large. The all-area AP subset is covered above.
    for qca_key, coco_index in (
        ("map_small", 3),
        ("map_medium", 4),
        ("map_large", 5),
        ("average_recall_1", 6),
        ("average_recall_10", 7),
        ("average_recall_100", 8),
        ("average_recall_small", 9),
        ("average_recall_medium", 10),
        ("average_recall_large", 11),
    ):
        assert qca[qca_key] == pytest.approx(
            float(evaluator.stats[coco_index]), abs=1e-12
        ), qca_key
    assert qca["average_recall_1"] == pytest.approx(0.75)
    assert qca["average_recall_10"] == pytest.approx(1.0)
    assert qca["average_recall_small"] == pytest.approx(1.0)
    assert qca["compatibility"]["full_cocoeval_parity"] is False
