# Segmentation mask metrics

`qca.segmentation_evaluation` computes deterministic mask metrics for already-decoded
binary masks or pixel-space polygons.

## Record contract

Ground-truth records use `image_id`, `class_id` and either a boolean 2D `mask`
(`(height, width)`) or a pixel-space `polygon`. Predictions additionally require a
`score` in `[0, 1]`. When polygons are used, pass `mask_shape=(height, width)`.

```python
from qca.segmentation_evaluation import evaluate_segmentation_map, mask_iou

metrics = evaluate_segmentation_map(
    [{"image_id": "img-1", "class_id": 0, "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}],
    [{"image_id": "img-1", "class_id": 0,
      "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]], "score": 0.95}],
    mask_shape=(4, 4),
)
print(metrics["mean_average_precision"])
```

## Metrics

- `polygon_to_mask` rasterizes polygons using pixel-center sampling.
- `mask_iou` computes intersection-over-union of two equal-shape boolean masks.
- `evaluate_segmentation_map` performs confidence-ranked, one-to-one mask-IoU
  matching per image and class and reports interpolated mask AP/mAP.

## Limitations

- Model-specific mask decoding and thresholding are not performed.
- Single-IoU-threshold mask AP only, not COCO mask mAP@[.50:.95].
- Classes absent from ground truth are excluded from macro mAP.
- All masks must share one shape, and polygons must use pixel coordinates.
