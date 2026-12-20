# Detection metric core

QCA's first detection-focused component is a deterministic metric core for
already-decoded object detections. It intentionally does not infer model output
layouts, decode YOLO/SSD/DETR tensors, resize boxes, or run non-maximum suppression.
Those operations are model-family-specific and must be supplied by a validated
adapter before metrics are computed.

## Record contract

Ground-truth records:

```json
{"image_id":"frame-001","class_id":2,"box":[12,18,90,120]}
```

Prediction records add a confidence score:

```json
{"image_id":"frame-001","class_id":2,"box":[14,20,88,119],"score":0.94}
```

Boxes use absolute or consistently normalized `[x_min, y_min, x_max, y_max]`
coordinates. The evaluator requires positive-area boxes and finite coordinates.
Ground-truth and prediction coordinates must use the same image coordinate frame.

## Metrics

`evaluate_detection_map` performs confidence-ranked, one-to-one matching within
each image and class. Predictions are processed in descending confidence order;
each prediction is assigned to its highest-IoU unmatched ground-truth box if the
IoU meets the configured threshold. This preserves the confidence-ranked
precision-recall curve used by average precision. Global Hungarian assignment is
not supported for AP: it can reassign matches across confidence ranks and produce
an artificially optimistic precision-recall curve. A prediction is a true
positive only when it claims an eligible, previously unmatched ground-truth box.
Duplicate matches, wrong-image detections and below-threshold detections are false
positives.
Per-class AP uses interpolated precision sampled at 101 recall levels by default;
macro mAP averages classes represented in ground truth.

Example:

```python
from qca.detection_evaluation import evaluate_detection_map

metrics = evaluate_detection_map(
    ground_truth,
    predictions,
    iou_threshold=0.5,
)
print(metrics["mean_average_precision"])
```

## Multi-IoU AP

`evaluate_detection_map_coco_style` evaluates the same decoded detections at
IoU thresholds 0.50, 0.55, ..., 0.95 and averages the ten AP values. It reports
`map_50`, `map_75`, and `map_50_95`, including per-class and per-threshold
results. The end-to-end YOLOv8 runner includes this as `coco_style_metrics`
alongside the configurable single-threshold `metrics` result.

This is explicitly **QCA COCO-style IoU-averaged AP**, not full COCOeval parity.
It does not implement COCO area ranges, crowd/ignore matching, or the complete
COCOeval image/category/maxDets accumulation rules.

## Multi-IoU AP

`evaluate_detection_map_coco_style` evaluates decoded detections at IoU
thresholds 0.50, 0.55, ..., 0.95 and averages the ten AP values. It reports
`map_50`, `map_75`, and `map_50_95`, including per-class and per-threshold
results. The YOLOv8 runner includes this as `coco_style_metrics` alongside the
configurable single-threshold `metrics` result.

This is **QCA COCO-style IoU-averaged AP**, not full COCOeval parity. It does not
implement COCO area ranges, crowd/ignore matching, or the complete COCOeval
image/category/maxDets accumulation rules.

## Important limitations

- The base `evaluate_detection_map` API remains single-threshold AP. The separate
  multi-IoU API is COCO-style, not full COCOeval parity.
- Classes with no ground-truth instances are excluded from macro mAP.
- It does not perform NMS or model-specific tensor decoding.
- Segmentation mask metrics live in `qca.segmentation_evaluation`; see
  [`segmentation-metrics.md`](segmentation-metrics.md).
- A valid metric result does not validate dataset class mapping, preprocessing,
  model output semantics or deployment performance.

The next integration step is a versioned detection dataset annotation contract and
explicit adapters for selected ONNX detector families, each tested against
reference outputs before being enabled in end-to-end audits.
