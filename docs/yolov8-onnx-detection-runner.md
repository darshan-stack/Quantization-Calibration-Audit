# YOLOv8 ONNX Runtime detection evaluation

QCA now includes a bounded end-to-end inference path for one explicitly declared
YOLOv8 raw detection export. It runs supplied FP32 and INT8 ONNX artifacts on
the same COCO bounding-box image set, decodes the declared raw output, applies
class-aware NMS and reports single-threshold AP, QCA COCO-style IoU-averaged AP,
and session-call latency.

## Supported contract

- One float32 rank-4 image input and one float32 rank-3 raw output.
- Batch size one.
- Explicit input layout (NCHW/NHWC) and output layout (BCN/BNC).
- Raw YOLOv8 output contains cxcywh coordinates in resized model-input pixels
  followed by post-sigmoid class scores in [0, 1]. There is no objectness channel.
- Model class order is supplied as COCO category IDs using --category-ids.
- Image resize policy is explicit: `stretch` (default, backward-compatible) or
  centered `letterbox`. Letterbox uses aspect-ratio-preserving resize, fills
  unused pixels with RGB 114 by default, and records the padding/scale transform
  used to map predictions back to original image coordinates.
- The selected execution provider must be installed and active in the configured
runtime adapter. The default adapter is ONNX Runtime.

This does not infer export semantics from names or dimensions. Verify the exact
export's output layout, class order, activation and preprocessing independently.
YOLOv5, end-to-end/NMS exports, segmentation, pose, oriented boxes, multiple
inputs/outputs and dynamic batches are not supported.

## Run a paired FP32/INT8 evaluation

Install the ONNX dependencies:

```bash
python -m pip install -e ".[dev,onnx]"
```

Example:

```bash
qca evaluate-detection-pair model.fp32.onnx model.int8.onnx \
  annotations/instances_val.json \
  --image-root images/val \
  --layout BCN \
  --category-ids 1,2,3 \
  --input-width 640 --input-height 640 \
  --input-layout NCHW \
  --color-order RGB \
  --scale 0.00392156862745098 \
  --mean 0,0,0 --std 1,1,1 \
  --warmup-runs 10 --repeats 3 \
  --match-policy greedy \
  --provider CPUExecutionProvider \
  --output runs/detection-pair.json
```

`--match-policy` is fixed to `greedy`: predictions are matched in descending
confidence order to the highest-IoU unmatched ground truth. Global Hungarian
assignment is deliberately excluded because it can distort AP's
confidence-ranked precision-recall curve. See
[`detection-metrics.md`](detection-metrics.md).

The category IDs must include every COCO category and be ordered exactly as
the model's class channels. --layout is the detector output layout, while
--input-layout describes the model input tensor. Input width and height must
match any fixed spatial dimensions declared by the model.

The report includes model and annotation SHA-256 hashes, per-image hashes,
runtime/provider metadata (including runtime name/version), the complete preprocessing/decoder contract (including
resize mode, letterbox padding value and alignment in its fingerprint),
single-IoU mAP, QCA COCO-style `map_50`, `map_75`, and `map_50_95`, and
P50/P95/P99 session-call latency. The multi-IoU metric is not full COCOeval
parity. FP32 and INT8 are evaluated separately using the same image set and configuration. The runner does not
quantize either model.

## Measurement and metric caveats

- `metrics` reports configurable single-threshold mAP@0.5 by default.
  `coco_style_metrics` averages AP over IoU thresholds .50:.05:.95. It does
  not implement full COCOeval area-range, crowd/ignore, or maxDets semantics.
- Crowd annotations are rejected by the current COCO dataset loader.
- The benchmark times synchronous session.run only. Image decoding and
  preprocessing are excluded. Throughput is single-stream reciprocal mean
  latency, not concurrent-serving capacity.
- Warmup runs use the first dataset image and are excluded from reported latency.
- Repeats contribute multiple timings per image; predictions from the final
  repeat are used for metric evaluation.
- The requested provider is reported with the active provider list. This is not
  a per-node provider assignment trace, GPU utilization measurement, power
  measurement or real-time guarantee.
- Letterbox scale factors are computed from the actual rounded resized dimensions;
  left/top padding is inverted before clipping boxes to the original image. This
  preserves the exact transform even when integer resize rounding makes horizontal
  and vertical scales differ slightly.
- Paired deltas are meaningful only when the two artifacts implement equivalent
  detector semantics and use a verified matching class/preprocessing contract.

The runner is a first evaluation vertical, not yet integrated into the web
workspace, asynchronous API job queue, report history or optimization search.
