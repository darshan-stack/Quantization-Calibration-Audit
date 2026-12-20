# Detection metric core

QCA's detection metric core evaluates already-decoded object detections. It does
not infer model output layouts, decode YOLO/SSD/DETR tensors, resize boxes, or run
non-maximum suppression. Those operations are model-family-specific and must be
provided by a validated adapter before metrics are computed.

## Record contract

Ground-truth records:

```json
{"image_id":"frame-001","class_id":2,"box":[12,18,90,120]}
```

Prediction records add a confidence score:

```json
{"image_id":"frame-001","class_id":2,"box":[14,20,88,119],"score":0.94}
```

Boxes use absolute or consistently normalized
`[x_min, y_min, x_max, y_max]` coordinates. The evaluator requires positive-area
boxes and finite coordinates. Ground-truth and prediction coordinates must use
the same image coordinate frame.

## Single-threshold AP

`evaluate_detection_map` performs confidence-ranked, one-to-one matching within
each image and class. Predictions are processed in descending confidence order;
each prediction is assigned to its highest-IoU unmatched ground-truth box if the
IoU meets the configured threshold. Global Hungarian assignment is unsupported
because it can reassign matches across confidence ranks and distort the
precision-recall curve. Duplicate matches, wrong-image detections and
below-threshold detections are false positives.

Ground-truth records may include COCO `area` plus boolean `iscrowd` and
`ignore` flags.
Ignored/crowd annotations do not contribute to the positive ground-truth
denominator. Matching prioritizes ordinary ground truths, then processes ignored
and crowd ground truths in their original relative order (the same stable
ignore-flag ordering used by COCOeval). A detection matched to an ignored
annotation is excluded from both true- and false-positive counts. Crowd matching
follows COCO bbox semantics: intersection divided by detection area, and
multiple detections may match the same crowd region. Ordinary non-ignored
ground truths take precedence over ignored/crowd regions when a detection
overlaps both. For area-specific metrics, an out-of-range detection is ignored
only when it remains unmatched; a match to an in-range ground truth remains
valid, matching COCOeval's accumulation rules. The explicit `ignore`
flag is a QCA extension; pycocotools' bbox preparation derives its ignore flag
from `iscrowd`, so explicit-ignore behavior is unit-tested separately rather
than included in the COCOeval parity claim.

Per-class AP uses interpolated precision sampled at 101 recall levels by default.
Macro mAP averages classes represented in ground truth; classes without ground
truth are excluded.

## Multi-IoU AP

`evaluate_detection_map_coco_style` evaluates decoded detections at IoU
thresholds 0.50, 0.55, ..., 0.95 and averages the ten AP values. It reports
`map_50`, `map_75`, and `map_50_95`, including per-class and per-threshold
results. The metric core applies COCOeval's default `maxDets=100` cap
independently for each image/category after confidence ranking. Equal-score
detections preserve input order within an image, while image IDs are ordered
numerically when possible for cross-image accumulation, matching COCOeval's
stable sorting behavior for standard integer COCO image IDs. When a detection
has equal IoU with multiple ground-truth boxes in the same ignore-priority
group, the later ground-truth box in input order wins, matching COCOeval's
tie comparison. The cap is
configurable through `max_detections_per_image_category`; the COCO-style API
defaults it to 100. It also reports COCO average-recall summaries `AR@1`,
`AR@10`, and `AR@100`, averaged over the ten IoU thresholds and valid classes.
Area-specific `AR_small`, `AR_medium`, and `AR_large` use maxDets=100, as in
the standard COCO summary. The YOLOv8 runner includes this as
`coco_style_metrics` alongside the configurable single-threshold `metrics` result.

Category matching follows COCOeval's default `useCats=1` mode: detections are
matched only against ground truths with the same class/category ID. A detection
whose box overlaps another category's ground truth is still a false positive
for its predicted category when it has no same-category match. Macro AP and AR
average only categories with at least one non-ignored ground-truth instance in
the selected area range; categories containing only ignored/crowd instances
are excluded, as they are undefined in COCOeval's accumulated precision/recall
arrays. QCA does not implement proposal-style `useCats=0` evaluation.

The multi-IoU API also reports `map_small`, `map_medium`, and `map_large`
using COCO area ranges: small [0, 32²], medium [32², 96²], and large
[96², 1e10]. Endpoints are inclusive, matching COCOeval's outside-range checks.
Ground-truth filtering uses annotation area when available; for backward-
compatible bbox-only records without area, QCA falls back to bbox area.
Detection filtering always uses decoded bbox area.

This is **QCA COCO-style AP/AR**, not a claim of full COCOeval parity.
An area metric is reported as null when the selected range contains no valid
ground-truth instances. If the entire dataset contains only ignored/crowd
ground truths (or no positive ground truths), AP and AR summaries are null and
the evaluated class count is zero, rather than raising during recall
aggregation. This follows COCOeval's undefined-summary behavior for a zero
positive denominator. The evaluator still does not implement all
image/category accumulation details or every COCOeval edge case.

## Reference validation

The optional `detection-test` dependency installs `pycocotools` for a reference
test that compares QCA's per-class and aggregate multi-IoU AP with
`pycocotools.COCOeval`. The reference fixtures cover bounding boxes, crowd annotations, all-area and
small/medium/large area-range evaluation, deterministic confidence ordering,
the default per-image/category cap of 100, and AR summaries at maxDets 1, 10,
and 100. A crowd fixture includes detections contained within crowd regions
whose ordinary IoU would be below threshold, validating COCO's crowd overlap
denominator and ignored-detection handling. An area-range fixture verifies that
an out-of-range detection remains a true positive when it matches an in-range
ground truth. A separate QCA-extension unit test verifies stable ordering
between explicit-ignore and crowd annotations. Explicit QCA `ignore` flags have
separate unit coverage because their bbox behavior is not equivalent to the
pycocotools `COCOeval` preparation path. These tests do not imply parity for
excluded COCOeval features or arbitrary datasets.

Run the reference test with:

```bash
uv sync --extra dev --extra detection-test
uv run pytest tests/test_detection_reference_parity.py
```

## Important limitations

- The base `evaluate_detection_map` API remains single-threshold AP.
- The multi-IoU API is COCO-style and does not claim full COCOeval parity.
- Category-aware evaluation follows `useCats=1`; proposal-style `useCats=0` is unsupported.
- Categories with no non-ignored ground-truth instances in an area range are excluded from macro AP/AR.
- The metric core does not perform NMS or model-specific tensor decoding.
- Segmentation mask metrics live in `qca.segmentation_evaluation`; see
  [segmentation-metrics.md](segmentation-metrics.md).
- A valid metric result does not validate dataset class mapping, preprocessing,
  model output semantics or deployment performance.

The end-to-end detector path remains specific to the declared YOLOv8 raw-output
contract. Additional detector families and broader COCO semantics require their
own adapters, reference fixtures and explicit compatibility claims.
