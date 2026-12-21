# Real-model YOLOv8 PTQ benchmark protocol

This protocol defines the evidence required before QCA makes a real-model
YOLOv8 INT8 quality, size or latency statement. It is deliberately a protocol
and reporting contract, not a claim that a benchmark has already been run.

## Current capability and boundary

QCA currently provides:

- `quantize_onnx_model(source, destination, reader, AuditConfig(...))` for
  ONNX Runtime static PTQ.
- `evaluate_yolov8_onnx_pair(fp32, int8, annotations, image_root, ...)`
  for paired evaluation of supplied FP32 and INT8 raw-output YOLOv8 ONNX files.
- A narrow YOLOv8 raw-output contract documented in
  [the adapter guide](yolov8-onnx-adapter.md).

There is not yet a dedicated end-to-end real-dataset YOLOv8 PTQ CLI. The
quantization reader must be supplied by the experiment harness. Do not imply
that `qca evaluate-detection-pair` performs quantization: it only evaluates
two existing artifacts.

## 1. Freeze and identify the FP32 artifact

Before calibration, record:

- Original model source, model family/variant, exporter and exporter version.
- ONNX SHA-256, file size, ONNX opset and graph input/output signatures.
- Exact export arguments, including image size, simplification, dynamic-shape
  settings and NMS/export mode.
- Class names and the exact mapping from output class channels to dataset
  category IDs.

Inspect the ONNX graph and validate the semantics, not just tensor dimensions.
The current adapter requires one float32 rank-4 image input and one float32
rank-3 raw output, with BCN `[1, 4+C, N]` or BNC `[1, N, 4+C]` layout.
Coordinates must be cxcywh in model-input pixels and class scores must already
be post-sigmoid values in [0, 1]. No separate objectness channel or embedded
NMS output is supported.

If export preprocessing or output semantics cannot be established, stop and
add or select an appropriate adapter rather than forcing the output to fit.

## 2. Create disjoint data partitions

Use three explicitly disjoint partitions:

| Partition | Permitted use | Forbidden use |
|---|---|---|
| Calibration | Fit activation ranges for PTQ | Report final quality or select the winning candidate |
| Validation | Choose among predeclared PTQ configurations / diagnose quality | Refit calibration ranges |
| Test | One final, locked FP32-vs-INT8 report | Calibration, tuning, threshold selection or repeated candidate selection |

Record a manifest for each partition with stable sample IDs, relative image
paths, image checksums, label/annotation checksums, split name and source
dataset/version. Verify no image or near-duplicate crosses partitions. Keep
the calibration labels out of the quantization reader; the reader should only
yield preprocessed model input tensors.

Do not use the same images for calibration and final evaluation. If the
dataset has no independent calibration partition, create and document one
before running PTQ.

## 3. Match preprocessing exactly

The calibration reader and detection evaluator must implement the same
preprocessing contract expected by the exported FP32 model:

- input name, shape, layout and dtype;
- RGB/BGR order, scaling, mean and standard deviation;
- interpolation and stretch/letterbox policy;
- letterbox padding value and coordinate transform;
- deterministic ordering and no stochastic augmentation.

Record the QCA preprocessing contract and fingerprint. The FP32 and INT8
evaluation must use identical settings, image IDs, class mapping, decoder,
score threshold, NMS IoU threshold and maximum detections.

## 4. Run static PTQ reproducibly

Use a rewindable reader that yields dictionaries keyed by the exact ONNX input
name, with contiguous float32 arrays of the expected shape. The reader should
expose a deterministic sample count/ID summary and reset to the beginning when
`rewind()` is called. Keep it restricted to the calibration partition.

Start with one predeclared configuration, for example QDQ + QUInt8 activations
+ QInt8 per-channel weights + MinMax. Treat this as a starting point, not an
assumption that it is optimal. Record the complete `AuditConfig`, ORT version,
Python/ONNX versions, provider, calibration method, sample count, sample IDs
(or manifest hash), and generated model hash.

Validate the quantized graph with ONNX checker and inspect that the intended
Q/DQ operators and quantized initializers exist. Confirm the quantized model
loads and runs with the intended provider. Do not silently rewrite the source
model; if an opset conversion or graph preprocessing is needed, save it as a
separate artifact, validate FP32 output equivalence, and record both hashes.

## 5. Evaluate under a locked protocol

Run the FP32 and PTQ-generated INT8 artifacts using the same test annotation
file and image root with `evaluate_yolov8_onnx_pair`. The paired report must
show all protocol equality flags as true.

For a meaningful benchmark:

- Use the same host, runtime version, execution provider and thread settings.
- Warm up both models and collect enough repeated invocations to report stable
  p50, p95 and p99 latency. Keep the same timing method and sample order.
- Run multiple independent benchmark repetitions when reporting latency;
  retain each raw report instead of cherry-picking the best run.
- Record whether preprocessing is excluded (the current detection runner times
  synchronous `session.run` only) and report end-to-end latency separately if
  measured by an external harness.
- Record provider placement evidence where available. A requested provider is
  not by itself proof that every node ran on that provider.

Do not compare latency from different machines, providers, thread settings or
power configurations as if it were a controlled comparison.

## 6. Required result record

Save the raw QCA paired JSON report and a companion experiment manifest. At
minimum include:

| Group | Required fields |
|---|---|
| Model | FP32 and INT8 SHA-256, file sizes, ONNX opset, export provenance |
| Calibration | Partition/manifest hash, sample count, stable IDs, preprocessing fingerprint |
| Evaluation | Test manifest and annotation hashes, image count, category mapping |
| Quantization | Full config, ORT version, Q/DQ inspection result, quantized initializer types |
| Runtime | Host/OS/CPU, Python, ORT, provider requested and active, thread settings |
| Accuracy | FP32 and INT8 AP50, AP50:95, per-class metrics where available, absolute deltas |
| Performance | Warmups, repeats, p50/p95/p99, throughput, measurement scope |
| Footprint | FP32/INT8 file size and percentage change |
| Integrity | Paired protocol flags, command/script revision, timestamps, raw report paths |

A report with a failed protocol flag, missing test data, unexpected provider,
invalid model contract or incomplete provenance is not publishable as a
controlled comparison.

## 7. Interpretation rules

- Report measured values, including regressions. Never imply INT8 is faster,
  smaller or more accurate unless the recorded measurements support it.
- Separate model-file size from peak runtime memory.
- Separate single-stream model execution latency from full application latency.
- A single dataset/model/provider result is a case study, not a universal
  statement about YOLOv8 or INT8.
- Do not claim full COCOeval parity: QCA's COCO-style metrics remain a
  documented subset.
- Preserve the test partition until the PTQ configuration and evaluation
  protocol are frozen.

## Reproduction checklist

- [ ] FP32 artifact and export settings hashed and archived.
- [ ] Model input/output semantics inspected and supported.
- [ ] Calibration, validation and test manifests are disjoint.
- [ ] Calibration reader is deterministic, rewindable and calibration-only.
- [ ] Preprocessing and class mapping match the exact export.
- [ ] PTQ configuration and generated Q/DQ graph recorded.
- [ ] FP32/INT8 paired protocol flags all pass.
- [ ] Accuracy, latency, footprint and runtime evidence retained.
- [ ] Raw reports and environment manifest archived.
- [ ] Claims limited to the tested model, dataset, provider and host.

## Related documentation

- [YOLOv8 raw ONNX export contract](yolov8-onnx-adapter.md)
- [YOLOv8 ONNX detection runner](yolov8-onnx-detection-runner.md)
- [Detection metrics and limitations](detection-metrics.md)
