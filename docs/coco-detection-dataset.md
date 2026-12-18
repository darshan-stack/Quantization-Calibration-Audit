# COCO detection dataset contract

QCA accepts a narrow COCO-style bounding-box annotation contract through
qca.detection_dataset.load_coco_detection_dataset. It validates image files,
category references, annotation identities and box geometry, then converts COCO
absolute [x, y, width, height] boxes into QCA absolute
[x_min, y_min, x_max, y_max] ground-truth records.

## Python usage

```python
from qca.detection_dataset import load_coco_detection_dataset
from qca.detection_evaluation import evaluate_detection_map

dataset = load_coco_detection_dataset("annotations/instances_val.json", "images/val")
metrics = evaluate_detection_map(dataset["ground_truth"], decoded_predictions)
```

Prediction records must use the same string image IDs, integer category IDs,
absolute pixel coordinate frame and image dimensions returned by the loader.
Detector preprocessing and inverse resize/letterbox mapping must be implemented
by the selected model adapter before predictions reach the metric core.

## Validation rules

- Images, categories and annotations are required arrays.
- Image/category IDs are unique non-negative integers; annotation IDs are unique.
- Image paths are relative, unique, present and contained within image_root,
  including after symlink resolution.
- Image dimensions are positive integers.
- Every annotation references a declared image and category.
- Bounding boxes are finite, positive-area COCO xywh boxes fully contained in
  the declared image dimensions.
- Crowd annotations (iscrowd=1) are rejected; crowd-aware matching is not
  approximated as ordinary object matching.
- Category IDs are preserved, not remapped to contiguous indices.

The result includes annotation and image SHA-256 fingerprints, category metadata,
validated image metadata and normalized ground-truth records.

## Explicit scope

This is annotation intake, not an end-to-end detector evaluator. It does not
decode YOLO/SSD/DETR output tensors, apply confidence thresholds, perform NMS,
invert letterboxing, load image pixels, infer semantic class ordering, or run ONNX
inference. COCO segmentation fields are ignored. The metric core currently
provides single-IoU-threshold interpolated AP, not full COCO evaluation or
mAP@[.50:.95].
