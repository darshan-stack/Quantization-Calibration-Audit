"""Tests for COCO detection dataset preflight."""
import json

import pytest
from PIL import Image

from qca.detection_dataset import DetectionDatasetError, load_coco_detection_dataset


def _dataset(tmp_path, *, annotations=None, images=None):
    image_root = tmp_path / "images"
    image_root.mkdir(exist_ok=True)
    Image.new("RGB", (100, 80), color=(20, 40, 60)).save(image_root / "frame.jpg")
    payload = {
        "images": images if images is not None else [
            {"id": 7, "file_name": "frame.jpg", "width": 100, "height": 80}
        ],
        "categories": [{"id": 3, "name": "robot"}],
        "annotations": annotations if annotations is not None else [
            {"id": 11, "image_id": 7, "category_id": 3, "bbox": [10, 12, 30, 20]}
        ],
    }
    annotation_file = tmp_path / "annotations.json"
    annotation_file.write_text(json.dumps(payload), encoding="utf-8")
    return annotation_file, image_root


def test_loads_coco_xywh_and_converts_to_xyxy(tmp_path):
    annotation_file, image_root = _dataset(tmp_path)
    result = load_coco_detection_dataset(annotation_file, image_root)
    assert result["ground_truth"] == [
        {
            "image_id": "7", "class_id": 3,
            "box": [10.0, 12.0, 40.0, 32.0],
            "area": 600.0,
            "iscrowd": False, "ignore": False,
        }
    ]
    assert result["image_count"] == 1
    assert len(result["images"][0]["sha256"]) == 64


@pytest.mark.parametrize(
    "annotations, message",
    [
        ([{"id": 1, "image_id": 99, "category_id": 3, "bbox": [0, 0, 2, 2]}], "unknown image"),
        ([{"id": 1, "image_id": 7, "category_id": 99, "bbox": [0, 0, 2, 2]}], "unknown category"),
        ([{"id": 1, "image_id": 7, "category_id": 3, "bbox": [0, 0, 0, 2]}], "positive in-image"),
        ([{"id": 1, "image_id": 7, "category_id": 3, "bbox": [99, 0, 2, 2]}], "outside image"),
    ],
)
def test_rejects_invalid_annotations(tmp_path, annotations, message):
    annotation_file, image_root = _dataset(tmp_path, annotations=annotations)
    with pytest.raises(DetectionDatasetError, match=message):
        load_coco_detection_dataset(annotation_file, image_root)


def test_rejects_duplicate_annotation_ids(tmp_path):
    rows = [
        {"id": 1, "image_id": 7, "category_id": 3, "bbox": [0, 0, 2, 2]},
        {"id": 1, "image_id": 7, "category_id": 3, "bbox": [3, 3, 2, 2]},
    ]
    annotation_file, image_root = _dataset(tmp_path, annotations=rows)
    with pytest.raises(DetectionDatasetError, match="Duplicate COCO annotation id"):
        load_coco_detection_dataset(annotation_file, image_root)


def test_rejects_missing_image_file(tmp_path):
    annotation_file, image_root = _dataset(tmp_path)
    (image_root / "frame.jpg").unlink()
    with pytest.raises(DetectionDatasetError, match="missing"):
        load_coco_detection_dataset(annotation_file, image_root)


def test_rejects_path_traversal(tmp_path):
    annotation_file, image_root = _dataset(
        tmp_path, images=[{"id": 7, "file_name": "../escape.jpg", "width": 100, "height": 80}]
    )
    with pytest.raises(DetectionDatasetError, match="escapes"):
        load_coco_detection_dataset(annotation_file, image_root)




def test_rejects_coco_image_dimensions_that_do_not_match_file(tmp_path):
    annotation_file, image_root = _dataset(
        tmp_path,
        images=[{"id": 7, "file_name": "frame.jpg", "width": 99, "height": 80}],
    )
    with pytest.raises(DetectionDatasetError, match="COCO dimensions"):
        load_coco_detection_dataset(annotation_file, image_root)


def test_rejects_image_files_that_cannot_be_decoded(tmp_path):
    annotation_file, image_root = _dataset(tmp_path)
    (image_root / "frame.jpg").write_bytes(b"not-a-decodable-image")
    with pytest.raises(DetectionDatasetError, match="cannot be decoded"):
        load_coco_detection_dataset(annotation_file, image_root)


def test_rejects_duplicate_image_ids(tmp_path):
    rows = [
        {"id": 7, "file_name": "frame.jpg", "width": 100, "height": 80},
        {"id": 7, "file_name": "frame.jpg", "width": 100, "height": 80},
    ]
    annotation_file, image_root = _dataset(tmp_path, images=rows)
    with pytest.raises(DetectionDatasetError, match="Duplicate COCO image id"):
        load_coco_detection_dataset(annotation_file, image_root)



def test_preserves_coco_crowd_and_ignore_flags(tmp_path):
    rows = [
        {
            "id": 1, "image_id": 7, "category_id": 3,
            "bbox": [0, 0, 10, 10], "iscrowd": 1,
        },
        {
            "id": 2, "image_id": 7, "category_id": 3,
            "bbox": [20, 20, 10, 10], "ignore": 1,
        },
    ]
    annotation_file, image_root = _dataset(tmp_path, annotations=rows)
    result = load_coco_detection_dataset(annotation_file, image_root)
    assert result["ground_truth"][0]["iscrowd"] is True
    assert result["ground_truth"][0]["ignore"] is False
    assert result["ground_truth"][1]["iscrowd"] is False
    assert result["ground_truth"][1]["ignore"] is True


@pytest.mark.parametrize("field", ["iscrowd", "ignore"])
def test_rejects_non_binary_coco_ignore_flags(tmp_path, field):
    annotation = {
        "id": 1, "image_id": 7, "category_id": 3,
        "bbox": [0, 0, 2, 2], field: 0.5,
    }
    annotation_file, image_root = _dataset(tmp_path, annotations=[annotation])
    with pytest.raises(DetectionDatasetError, match=field):
        load_coco_detection_dataset(annotation_file, image_root)


def test_preserves_coco_annotation_area_instead_of_recomputing_bbox_area(tmp_path):
    annotation = {
        "id": 1, "image_id": 7, "category_id": 3,
        "bbox": [0, 0, 10, 10], "area": 1400.5,
    }
    annotation_file, image_root = _dataset(tmp_path, annotations=[annotation])
    result = load_coco_detection_dataset(annotation_file, image_root)
    assert result["ground_truth"][0]["area"] == 1400.5


@pytest.mark.parametrize("area", [-1, float("nan"), float("inf"), "100", True])
def test_rejects_invalid_annotation_area(tmp_path, area):
    annotation = {
        "id": 1, "image_id": 7, "category_id": 3,
        "bbox": [0, 0, 10, 10], "area": area,
    }
    annotation_file, image_root = _dataset(tmp_path, annotations=[annotation])
    with pytest.raises(DetectionDatasetError, match="area"):
        load_coco_detection_dataset(annotation_file, image_root)
