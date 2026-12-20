"""Reference parity tests against pycocotools for the supported bbox subset."""

import numpy as np
import pytest

from qca.detection_evaluation import (
    COCO_STYLE_IOU_THRESHOLDS,
    evaluate_detection_map_coco_style,
)


def test_qca_coco_style_ap_matches_pycocotools_on_supported_subset() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()

    images = [
        {"id": 1, "file_name": "one.jpg", "width": 64, "height": 64},
        {"id": 2, "file_name": "two.jpg", "width": 64, "height": 64},
        {"id": 3, "file_name": "three.jpg", "width": 64, "height": 64},
    ]
    categories = [
        {"id": 3, "name": "robot"},
        {"id": 8, "name": "person"},
        {"id": 11, "name": "cone"},
    ]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10]},
        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10]},
        {"id": 3, "image_id": 2, "category_id": 3, "bbox": [0, 0, 10, 10]},
        {"id": 4, "image_id": 2, "category_id": 8, "bbox": [30, 30, 8, 8]},
        {"id": 5, "image_id": 3, "category_id": 11, "bbox": [5, 5, 12, 12]},
    ]
    predictions = [
        {
            "image_id": 3,
            "category_id": 3,
            "bbox": [40, 40, 8, 8],
            "score": 0.98,
        },
        {
            "image_id": 1,
            "category_id": 3,
            "bbox": [0, 0, 10, 10],
            "score": 0.95,
        },
        {
            "image_id": 2,
            "category_id": 8,
            "bbox": [30, 30, 8, 8],
            "score": 0.92,
        },
        {
            "image_id": 2,
            "category_id": 3,
            "bbox": [0, 0, 10, 10],
            "score": 0.89,
        },
        {
            "image_id": 1,
            "category_id": 3,
            "bbox": [0, 0, 10, 10],
            "score": 0.83,
        },
        {
            "image_id": 1,
            "category_id": 3,
            "bbox": [20, 20, 10, 10],
            "score": 0.78,
        },
        {
            "image_id": 2,
            "category_id": 3,
            "bbox": [40, 0, 8, 8],
            "score": 0.50,
        },
    ]

    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {
                **annotation,
                "area": annotation["bbox"][2] * annotation["bbox"][3],
                "iscrowd": 0,
            }
            for annotation in annotations
        ],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(predictions)

    reference = eval_module.COCOeval(coco_gt, coco_dt, iouType="bbox")
    reference.params.imgIds = [image["id"] for image in images]
    reference.params.catIds = [category["id"] for category in categories]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    # The fixture stays below the COCOeval per-image maxDets=100 cap.
    reference.evaluate()
    reference.accumulate()

    precision = reference.eval["precision"]
    reference_per_class: dict[int, float] = {}
    for category_index, category in enumerate(categories):
        values = precision[:, :, category_index, 0, -1]
        valid = values[values > -1]
        reference_per_class[category["id"]] = float(np.mean(valid))

    qca_ground_truth = [
        {
            "image_id": str(item["image_id"]),
            "class_id": item["category_id"],
            "box": [
                item["bbox"][0],
                item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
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
    qca = evaluate_detection_map_coco_style(qca_ground_truth, qca_predictions)

    for category_id, expected_ap in reference_per_class.items():
        actual_ap = qca["per_class"][str(category_id)]["average_precision_50_95"]
        assert actual_ap == pytest.approx(expected_ap, abs=1e-10)

    expected_map = float(np.mean(list(reference_per_class.values())))
    assert qca["map_50_95"] == pytest.approx(expected_map, abs=1e-10)



def test_qca_max_dets_100_matches_pycocotools_per_image_category_cap() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "robot"}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [10, 10, 10, 10]}
    ]
    predictions = [
        {
            "image_id": 1,
            "category_id": 3,
            "bbox": [40, 40, 8, 8],
            "score": 0.99 - index * 0.001,
        }
        for index in range(100)
    ]
    # This true positive is ranked 101st and must be excluded by maxDets=100.
    predictions.append({
        "image_id": 1, "category_id": 3,
        "bbox": [10, 10, 10, 10], "score": 0.5,
    })

    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {**annotation, "area": 100, "iscrowd": 0}
            for annotation in annotations
        ],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(predictions)
    reference = eval_module.COCOeval(coco_gt, coco_dt, iouType="bbox")
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    precision = reference.eval["precision"]
    values = precision[:, :, 0, 0, -1]
    valid = values[values > -1]
    expected_ap = float(np.mean(valid))

    qca = evaluate_detection_map_coco_style(
        [{"image_id": "1", "class_id": 3, "box": [10, 10, 20, 20]}],
        [
            {
                "image_id": str(item["image_id"]),
                "class_id": item["category_id"],
                "box": [
                    item["bbox"][0], item["bbox"][1],
                    item["bbox"][0] + item["bbox"][2],
                    item["bbox"][1] + item["bbox"][3],
                ],
                "score": item["score"],
            }
            for item in predictions
        ],
    )
    assert qca["max_detections_per_image_category"] == 100
    assert qca["per_class"]["3"]["average_precision_50_95"] == pytest.approx(
        expected_ap, abs=1e-10
    )
    assert qca["per_iou_threshold"]["0.50"]["per_class"]["3"]["prediction_count"] == 100



def test_qca_crowd_and_ignore_ap_matches_pycocotools() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "robot"}]
    annotations = [
        {
            "id": 1, "image_id": 1, "category_id": 3,
            "bbox": [0, 0, 10, 10], "iscrowd": 0, "ignore": 0,
        },
        {
            "id": 2, "image_id": 1, "category_id": 3,
            "bbox": [20, 20, 10, 10], "iscrowd": 1, "ignore": 0,
        },
    ]
    predictions = [
        {
            "image_id": 1, "category_id": 3,
            "bbox": [55, 55, 5, 5], "score": 0.99,
        },
        {
            "image_id": 1, "category_id": 3,
            "bbox": [22, 22, 5, 5], "score": 0.90,
        },
        {
            "image_id": 1, "category_id": 3,
            "bbox": [23, 23, 5, 5], "score": 0.85,
        },
        {
            "image_id": 1, "category_id": 3,
            "bbox": [0, 0, 10, 10], "score": 0.70,
        },
    ]

    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {
                **annotation,
                "area": annotation["bbox"][2] * annotation["bbox"][3],
            }
            for annotation in annotations
        ],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(predictions)
    reference = eval_module.COCOeval(coco_gt, coco_dt, iouType="bbox")
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    precision = reference.eval["precision"]
    values = precision[:, :, 0, 0, -1]
    valid = values[values > -1]
    expected_ap = float(np.mean(valid))

    qca_truth = [
        {
            "image_id": "1", "class_id": 3,
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "iscrowd": bool(item["iscrowd"]),
            "ignore": bool(item["ignore"]),
        }
        for item in annotations
    ]
    qca_predictions = [
        {
            "image_id": "1", "class_id": 3,
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "score": item["score"],
        }
        for item in predictions
    ]
    qca = evaluate_detection_map_coco_style(qca_truth, qca_predictions)
    assert qca["map_50_95"] == pytest.approx(expected_ap, abs=1e-10)
    class_metrics = qca["per_iou_threshold"]["0.50"]["per_class"]["3"]
    assert class_metrics["ground_truth_count"] == 1
    assert class_metrics["ignored_detections"] == 2
    assert class_metrics["false_positives"] == 1


def test_qca_area_range_ap_matches_pycocotools() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [
        {"id": 1, "file_name": "small.jpg", "width": 128, "height": 128},
        {"id": 2, "file_name": "medium.jpg", "width": 128, "height": 128},
        {"id": 3, "file_name": "large.jpg", "width": 128, "height": 128},
    ]
    categories = [{"id": 3, "name": "object"}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "area": 100},
        {"id": 2, "image_id": 2, "category_id": 3, "bbox": [0, 0, 40, 40], "area": 1600},
        {"id": 3, "image_id": 3, "category_id": 3, "bbox": [0, 0, 100, 100], "area": 10000},
    ]
    predictions = [
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 2, "category_id": 3, "bbox": [0, 0, 40, 40], "score": 0.8},
        {"image_id": 3, "category_id": 3, "bbox": [0, 0, 100, 100], "score": 0.7},
        {"image_id": 1, "category_id": 3, "bbox": [20, 20, 60, 60], "score": 0.95},
        {"image_id": 3, "category_id": 3, "bbox": [110, 110, 5, 5], "score": 0.85},
    ]
    coco_gt.dataset = {
        "info": {}, "images": images, "categories": categories,
        "annotations": [{**item, "iscrowd": 0} for item in annotations],
    }
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(predictions)
    reference = eval_module.COCOeval(coco_gt, coco_dt, iouType="bbox")
    reference.params.imgIds = [item["id"] for item in images]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()

    qca_truth = [
        {
            "image_id": str(item["image_id"]), "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "area": item["area"],
        }
        for item in annotations
    ]
    qca_predictions = [
        {
            "image_id": str(item["image_id"]), "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "score": item["score"],
        }
        for item in predictions
    ]
    qca = evaluate_detection_map_coco_style(qca_truth, qca_predictions)
    for area_index, label in enumerate(["all", "small", "medium", "large"]):
        values = reference.eval["precision"][:, :, 0, area_index, -1]
        valid = values[values > -1]
        expected = float(np.mean(valid))
        assert qca["per_area"][label]["map_50_95"] == pytest.approx(
            expected, abs=1e-10
        )
        recall_values = reference.eval["recall"][:, 0, area_index, -1]
        valid_recall = recall_values[recall_values > -1]
        expected_recall = float(np.mean(valid_recall))
        assert qca["per_area"][label]["average_recall_100"] == pytest.approx(
            expected_recall, abs=1e-10
        )


def test_qca_max_dets_average_recall_matches_pycocotools() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "robot"}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10]},
        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10]},
    ]
    predictions = [
        {"image_id": 1, "category_id": 3, "bbox": [45, 45, 5, 5], "score": 0.99},
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "score": 0.90},
        {"image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10], "score": 0.80},
    ]
    coco_gt.dataset = {
        "info": {}, "images": images, "categories": categories,
        "annotations": [
            {**item, "area": item["bbox"][2] * item["bbox"][3], "iscrowd": 0}
            for item in annotations
        ],
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(coco_gt, coco_gt.loadRes(predictions), iouType="bbox")
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.params.maxDets = [1, 10, 100]
    reference.evaluate()
    reference.accumulate()

    qca_truth = [
        {
            "image_id": str(item["image_id"]), "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
        }
        for item in annotations
    ]
    qca_predictions = [
        {
            "image_id": str(item["image_id"]), "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "score": item["score"],
        }
        for item in predictions
    ]
    qca = evaluate_detection_map_coco_style(qca_truth, qca_predictions)
    recall = reference.eval["recall"]
    for index, limit in enumerate((1, 10, 100)):
        valid = recall[:, 0, 0, index]
        valid = valid[valid > -1]
        expected = float(np.mean(valid))
        assert qca["recall_summaries"][str(limit)]["average_recall"] == pytest.approx(
            expected, abs=1e-10
        )

def test_qca_equal_score_order_matches_cocoeval_stable_sort() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "robot"}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10]}
    ]
    # The false positive is deliberately first. COCOeval's stable mergesort
    # keeps this order for tied scores; a box-coordinate tie-breaker would not.
    predictions = [
        {"image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "score": 0.9},
    ]
    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {**item, "area": item["bbox"][2] * item["bbox"][3], "iscrowd": 0}
            for item in annotations
        ],
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(
        coco_gt, coco_gt.loadRes(predictions), iouType="bbox"
    )
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    precision = reference.eval["precision"][:, :, 0, 0, -1]
    valid = precision[precision > -1]
    expected_ap = float(np.mean(valid))

    qca = evaluate_detection_map_coco_style(
        [{"image_id": "1", "class_id": 3, "box": [0, 0, 10, 10]}],
        [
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
        ],
    )
    assert qca["map_50_95"] == pytest.approx(expected_ap, abs=1e-10)

def test_qca_equal_iou_ground_truth_tie_matches_cocoeval() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "robot"}]
    # The first detection overlaps both GT boxes at IoU 0.8. COCOeval's
    # >= comparison selects the later GT; the second detection then matches
    # the earlier GT. A strict > comparison incorrectly leaves it unmatched.
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 8]},
        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [0, 2, 10, 8]},
    ]
    predictions = [
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 8], "score": 0.8},
    ]
    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {**item, "area": item["bbox"][2] * item["bbox"][3], "iscrowd": 0}
            for item in annotations
        ],
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(
        coco_gt, coco_gt.loadRes(predictions), iouType="bbox"
    )
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray([0.75], dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    precision = reference.eval["precision"][:, :, 0, 0, -1]
    valid = precision[precision > -1]
    expected_ap = float(np.mean(valid))

    qca = evaluate_detection_map_coco_style(
        [
            {
                "image_id": "1",
                "class_id": item["category_id"],
                "box": [
                    item["bbox"][0],
                    item["bbox"][1],
                    item["bbox"][0] + item["bbox"][2],
                    item["bbox"][1] + item["bbox"][3],
                ],
            }
            for item in annotations
        ],
        [
            {
                "image_id": "1",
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
        ],
    )
    assert qca["map_75"] == pytest.approx(expected_ap, abs=1e-10)

def test_qca_area_range_keeps_out_of_range_detection_when_matched() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "object"}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 32, 32], "area": 1024}
    ]
    # This detection has IoU 0.8 with the small GT, but its own area is 1280,
    # outside the small range. COCOeval still counts it because it matches GT.
    predictions = [
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 40, 32], "score": 0.9}
    ]
    coco_gt.dataset = {
        "info": {}, "images": images, "categories": categories,
        "annotations": [{**item, "iscrowd": 0} for item in annotations],
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(
        coco_gt, coco_gt.loadRes(predictions), iouType="bbox"
    )
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.areaRng = [[0, 32 ** 2]]
    reference.params.areaRngLbl = ["small"]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    values = reference.eval["precision"][:, :, 0, 0, -1]
    valid = values[values > -1]
    expected_ap = float(np.mean(valid))

    qca = evaluate_detection_map_coco_style(
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [0, 0, 32, 32], "area": 1024,
            }
        ],
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [0, 0, 40, 32], "score": 0.9,
            }
        ],
    )
    # COCOeval ignores out-of-range detections only when unmatched. This
    # detection matches the in-range GT at IoU 0.8 and remains a true positive.
    assert qca["per_area"]["small"]["map_50_95"] == pytest.approx(
        expected_ap, abs=1e-10
    )
    class_metrics = qca["per_area"]["small"]["per_iou_threshold"]["0.50"][
        "per_class"
    ]["3"]
    assert class_metrics["true_positives"] == 1
    assert class_metrics["ignored_detections"] == 0


def test_qca_explicit_ignore_and_crowd_share_stable_ignore_order() -> None:
    from qca.detection_evaluation import evaluate_detection_map

    # The explicit-ignore annotation appears first and the crowd annotation
    # second. A bridge detection ties their IoUs, so stable ignore ordering
    # selects the later crowd GT. The next detection can then match the still
    # unmatched explicit-ignore GT instead of becoming a false positive.
    truths = [
        {
            "image_id": "1", "class_id": 3, "box": [8, 0, 18, 10],
            "ignore": True,
        },
        {
            "image_id": "1", "class_id": 3, "box": [0, 0, 10, 10],
            "iscrowd": True,
        },
        {
            "image_id": "1", "class_id": 3, "box": [100, 100, 110, 110],
        },
    ]
    predictions = [
        {
            "image_id": "1", "class_id": 3, "box": [0, 0, 18, 10],
            "score": 0.9,
        },
        {
            "image_id": "1", "class_id": 3, "box": [8, 0, 18, 10],
            "score": 0.8,
        },
        {
            "image_id": "1", "class_id": 3, "box": [100, 100, 110, 110],
            "score": 0.7,
        },
    ]
    result = evaluate_detection_map(truths, predictions, iou_threshold=0.5)
    metrics = result["per_class"]["3"]
    assert metrics["ground_truth_count"] == 1
    assert metrics["ignored_detections"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["true_positives"] == 1


def test_qca_category_isolation_and_macro_average_match_cocoeval() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [
        {"id": 1, "file_name": "one.jpg", "width": 64, "height": 64},
        {"id": 2, "file_name": "two.jpg", "width": 64, "height": 64},
    ]
    categories = [
        {"id": 3, "name": "robot"},
        {"id": 8, "name": "person"},
        {"id": 11, "name": "crowd-only"},
    ]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10]},
        {"id": 2, "image_id": 1, "category_id": 8, "bbox": [20, 20, 10, 10]},
        {"id": 3, "image_id": 2, "category_id": 8, "bbox": [0, 0, 10, 10]},
        {
            "id": 4, "image_id": 2, "category_id": 11,
            "bbox": [40, 40, 10, 10], "iscrowd": 1,
        },
    ]
    predictions = [
        # This overlaps category 8's GT but is category 3, so useCats=1
        # must count it as a false positive for category 3.
        {"image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10], "score": 0.99},
        {"image_id": 1, "category_id": 8, "bbox": [20, 20, 10, 10], "score": 0.95},
        # This overlaps a category 11 crowd GT, but the category mismatch means
        # it remains a false positive for category 8.
        {"image_id": 2, "category_id": 8, "bbox": [40, 40, 10, 10], "score": 0.90},
        # The category 11 crowd match is ignored; that category has no positives.
        {"image_id": 2, "category_id": 11, "bbox": [40, 40, 10, 10], "score": 0.85},
        {"image_id": 2, "category_id": 8, "bbox": [0, 0, 10, 10], "score": 0.80},
    ]

    coco_gt.dataset = {
        "info": {},
        "images": images,
        "categories": categories,
        "annotations": [
            {
                **item,
                "area": item["bbox"][2] * item["bbox"][3],
                "iscrowd": item.get("iscrowd", 0),
            }
            for item in annotations
        ],
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(
        coco_gt, coco_gt.loadRes(predictions), iouType="bbox"
    )
    reference.params.imgIds = [1, 2]
    reference.params.catIds = [3, 8, 11]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()

    qca_ground_truth = [
        {
            "image_id": str(item["image_id"]),
            "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "iscrowd": bool(item.get("iscrowd", 0)),
        }
        for item in annotations
    ]
    qca_predictions = [
        {
            "image_id": str(item["image_id"]),
            "class_id": item["category_id"],
            "box": [
                item["bbox"][0], item["bbox"][1],
                item["bbox"][0] + item["bbox"][2],
                item["bbox"][1] + item["bbox"][3],
            ],
            "score": item["score"],
        }
        for item in predictions
    ]
    qca = evaluate_detection_map_coco_style(qca_ground_truth, qca_predictions)

    expected_per_class: dict[int, float] = {}
    expected_recall: dict[int, float] = {}
    for category_index, category in enumerate(categories):
        precision = reference.eval["precision"][:, :, category_index, 0, -1]
        valid_precision = precision[precision > -1]
        recall = reference.eval["recall"][:, category_index, 0, -1]
        valid_recall = recall[recall > -1]
        if valid_precision.size:
            expected_per_class[category["id"]] = float(np.mean(valid_precision))
        if valid_recall.size:
            expected_recall[category["id"]] = float(np.mean(valid_recall))

    assert set(expected_per_class) == {3, 8}
    assert set(qca["per_class"]) == {"3", "8"}
    for category_id, expected_ap in expected_per_class.items():
        assert qca["per_class"][str(category_id)]["average_precision_50_95"] == pytest.approx(
            expected_ap, abs=1e-10
        )
    assert qca["map_50_95"] == pytest.approx(
        float(np.mean(list(expected_per_class.values()))), abs=1e-10
    )
    threshold_metrics = qca["per_iou_threshold"]["0.50"]["per_class"]
    assert threshold_metrics["3"]["false_positives"] == 1
    assert threshold_metrics["8"]["false_positives"] == 1
    assert qca["per_area"]["all"]["average_recall_100"] == pytest.approx(
        float(np.mean(list(expected_recall.values()))), abs=1e-10
    )


def test_qca_all_crowd_ground_truth_matches_undefined_cocoeval_summaries() -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    eval_module = pytest.importorskip("pycocotools.cocoeval")
    coco_gt = coco_module.COCO()
    images = [{"id": 1, "file_name": "one.jpg", "width": 64, "height": 64}]
    categories = [{"id": 3, "name": "crowd-only"}]
    annotations = [
        {
            "id": 1, "image_id": 1, "category_id": 3,
            "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 1,
        }
    ]
    predictions = [
        {
            "image_id": 1, "category_id": 3,
            "bbox": [12, 12, 10, 10], "score": 0.9,
        }
    ]
    coco_gt.dataset = {
        "info": {}, "images": images, "categories": categories,
        "annotations": annotations,
    }
    coco_gt.createIndex()
    reference = eval_module.COCOeval(
        coco_gt, coco_gt.loadRes(predictions), iouType="bbox"
    )
    reference.params.imgIds = [1]
    reference.params.catIds = [3]
    reference.params.iouThrs = np.asarray(COCO_STYLE_IOU_THRESHOLDS, dtype=np.float64)
    reference.evaluate()
    reference.accumulate()
    assert np.all(reference.eval["precision"] == -1)
    assert np.all(reference.eval["recall"] == -1)

    qca = evaluate_detection_map_coco_style(
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [10, 10, 30, 30], "area": 400, "iscrowd": True,
            }
        ],
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [12, 12, 22, 22], "score": 0.9,
            }
        ],
    )
    assert qca["evaluated_class_count"] == 0
    assert qca["map_50"] is None
    assert qca["map_75"] is None
    assert qca["map_50_95"] is None
    assert qca["average_recall_1"] is None
    assert qca["average_recall_10"] is None
    assert qca["average_recall_100"] is None
    assert qca["recall_summaries"]["1"]["per_iou_threshold"] == {}
    for area_metrics in qca["per_area"].values():
        assert area_metrics["evaluated_class_count"] == 0
        assert area_metrics["average_recall_100"] is None


def test_qca_all_explicitly_ignored_ground_truth_returns_undefined_metrics() -> None:
    qca = evaluate_detection_map_coco_style(
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [10, 10, 30, 30], "ignore": True,
            }
        ],
        [
            {
                "image_id": "1", "class_id": 3,
                "box": [12, 12, 22, 22], "score": 0.9,
            }
        ],
    )
    assert qca["evaluated_class_count"] == 0
    assert qca["map_50_95"] is None
    assert qca["average_recall_100"] is None
    assert qca["recall_summaries"]["100"]["per_class"] == {}

