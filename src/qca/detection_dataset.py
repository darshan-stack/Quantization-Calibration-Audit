"""Strict COCO bbox annotation intake for detection evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


class DetectionDatasetError(ValueError):
    """Raised when a COCO detection dataset violates the supported contract."""


def _integer(value: Any, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DetectionDatasetError(f"{field} must be an integer >= {minimum}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_coco_detection_dataset(
    annotation_path: str | Path, image_root: str | Path
) -> dict[str, Any]:
    """Validate COCO annotations and normalize xywh boxes to xyxy.

    COCO image dimensions are checked against decoded image files. Area, crowd
    and ignore metadata are preserved for bbox metrics. Segmentation polygons
    are not interpreted.
    """
    annotation_file = Path(annotation_path).expanduser().resolve(strict=True)
    root = Path(image_root).expanduser().resolve(strict=True)
    if not annotation_file.is_file():
        raise DetectionDatasetError("Annotation path must be a file")
    if not root.is_dir():
        raise DetectionDatasetError("Image root must be a directory")
    try:
        from PIL import Image
    except ImportError as exc:
        raise DetectionDatasetError(
            "Pillow is required for COCO image validation; install the 'onnx' extra"
        ) from exc
    try:
        with annotation_file.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DetectionDatasetError(f"Cannot read COCO annotation JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DetectionDatasetError("COCO annotation root must be a JSON object")
    images, categories, annotations = (
        payload.get("images"), payload.get("categories"), payload.get("annotations")
    )
    if not isinstance(images, list) or not images:
        raise DetectionDatasetError("COCO images must be a non-empty array")
    if not isinstance(categories, list) or not categories:
        raise DetectionDatasetError("COCO categories must be a non-empty array")
    if not isinstance(annotations, list):
        raise DetectionDatasetError("COCO annotations must be an array")

    image_by_id: dict[int, dict[str, Any]] = {}
    seen_paths: set[str] = set()
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise DetectionDatasetError(f"images[{index}] must be an object")
        image_id = _integer(image.get("id"), field=f"images[{index}].id")
        if image_id in image_by_id:
            raise DetectionDatasetError(f"Duplicate COCO image id: {image_id}")
        width = _integer(image.get("width"), field=f"images[{index}].width", minimum=1)
        height = _integer(image.get("height"), field=f"images[{index}].height", minimum=1)
        filename = image.get("file_name")
        if not isinstance(filename, str) or not filename.strip():
            raise DetectionDatasetError(f"images[{index}].file_name must be a non-empty string")
        if "\\" in filename or "\x00" in filename:
            raise DetectionDatasetError(f"Unsafe image path: {filename!r}")
        relative = Path(filename)
        if relative.is_absolute():
            raise DetectionDatasetError(f"Image path must be relative: {filename}")
        normalized = relative.as_posix()
        if normalized in seen_paths:
            raise DetectionDatasetError(f"Duplicate image path: {filename}")
        seen_paths.add(normalized)
        candidate = (root / relative).resolve(strict=False)
        if not candidate.is_relative_to(root):
            raise DetectionDatasetError(f"Image path escapes image root: {filename}")
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise DetectionDatasetError(f"Image file is missing: {filename}") from exc
        if not resolved.is_file():
            raise DetectionDatasetError(f"Image path is not a file: {filename}")
        try:
            with Image.open(resolved) as decoded:
                actual_width, actual_height = decoded.size
                decoded.verify()
        except Exception as exc:
            raise DetectionDatasetError(
                f"Image file cannot be decoded: {filename}"
            ) from exc
        if (actual_width, actual_height) != (width, height):
            raise DetectionDatasetError(
                f"COCO dimensions for image {filename!r} are {width}x{height}, "
                f"but the image file is {actual_width}x{actual_height}"
            )
        image_by_id[image_id] = {
            "image_id": str(image_id), "file_name": normalized,
            "width": width, "height": height, "sha256": _sha256(resolved),
        }

    category_by_id: dict[int, dict[str, Any]] = {}
    for index, category in enumerate(categories):
        if not isinstance(category, dict):
            raise DetectionDatasetError(f"categories[{index}] must be an object")
        category_id = _integer(category.get("id"), field=f"categories[{index}].id")
        name = category.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DetectionDatasetError(f"categories[{index}].name must be a non-empty string")
        if category_id in category_by_id:
            raise DetectionDatasetError(f"Duplicate COCO category id: {category_id}")
        category_by_id[category_id] = {"class_id": category_id, "name": name.strip()}

    ground_truth: list[dict[str, Any]] = []
    annotation_ids: set[int] = set()
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, dict):
            raise DetectionDatasetError(f"annotations[{index}] must be an object")
        annotation_id = _integer(annotation.get("id"), field=f"annotations[{index}].id")
        if annotation_id in annotation_ids:
            raise DetectionDatasetError(f"Duplicate COCO annotation id: {annotation_id}")
        annotation_ids.add(annotation_id)
        image_id = _integer(annotation.get("image_id"), field=f"annotations[{index}].image_id")
        category_id = _integer(
            annotation.get("category_id"), field=f"annotations[{index}].category_id"
        )
        if image_id not in image_by_id:
            raise DetectionDatasetError(
                f"annotations[{index}] references unknown image id {image_id}"
            )
        if category_id not in category_by_id:
            raise DetectionDatasetError(
                f"annotations[{index}] references unknown category id {category_id}"
            )
        iscrowd = annotation.get("iscrowd", 0)
        ignore = annotation.get("ignore", 0)
        if type(iscrowd) not in (int, bool) or iscrowd not in (0, 1):
            raise DetectionDatasetError(
                f"annotations[{index}].iscrowd must be 0 or 1"
            )
        if type(ignore) not in (int, bool) or ignore not in (0, 1):
            raise DetectionDatasetError(
                f"annotations[{index}].ignore must be 0 or 1"
            )
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise DetectionDatasetError(f"annotations[{index}].bbox must be [x, y, width, height]")
        try:
            x, y, box_width, box_height = (float(value) for value in bbox)
        except (TypeError, ValueError) as exc:
            raise DetectionDatasetError(f"annotations[{index}].bbox must contain numbers") from exc
        if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
            raise DetectionDatasetError(f"annotations[{index}].bbox values must be finite")
        if x < 0 or y < 0 or box_width <= 0 or box_height <= 0:
            raise DetectionDatasetError(
                f"annotations[{index}].bbox must have positive in-image area"
            )
        image = image_by_id[image_id]
        x2, y2 = x + box_width, y + box_height
        if x2 > image["width"] or y2 > image["height"]:
            raise DetectionDatasetError(
                f"annotations[{index}].bbox extends outside image {image_id}"
            )
        bbox_area = box_width * box_height
        raw_area = annotation.get("area", bbox_area)
        if isinstance(raw_area, bool) or not isinstance(raw_area, (int, float)):
            raise DetectionDatasetError(
                f"annotations[{index}].area must be a finite non-negative number"
            )
        annotation_area = float(raw_area)
        if not math.isfinite(annotation_area) or annotation_area < 0:
            raise DetectionDatasetError(
                f"annotations[{index}].area must be a finite non-negative number"
            )
        ground_truth.append({
            "image_id": str(image_id), "class_id": category_id,
            "box": [x, y, x2, y2],
            "area": annotation_area,
            "iscrowd": bool(iscrowd),
            "ignore": bool(ignore),
        })

    return {
        "schema_version": "1.0", "format": "coco-bbox",
        "annotation_file": annotation_file.name,
        "annotation_sha256": _sha256(annotation_file),
        "image_count": len(image_by_id), "annotation_count": len(ground_truth),
        "categories": [category_by_id[key] for key in sorted(category_by_id)],
        "images": [image_by_id[key] for key in sorted(image_by_id)],
        "ground_truth": ground_truth,
        "limitations": [
            "Only COCO bounding-box annotations are consumed; segmentation is ignored.",
            (
                "Crowd and ignore flags are retained for bbox evaluation; "
                "segmentation is not interpreted."
            ),
            "Dataset validation does not verify detector class semantics or preprocessing.",
        ],
    }
