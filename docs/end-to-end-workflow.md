# End-to-end audit workflow

## Supported workflow

The first complete workflow supports image classification exported to ONNX and ONNX
Runtime static post-training quantization. Run `qca audit configs/audit.yaml` after
creating a configuration from `configs/audit.example.yaml`.

### Required inputs

- FP32 ONNX model file.
- Dataset manifest JSON with unique sample IDs and relative image paths.
- Dataset root containing those images.
- Calibration records with split `calibration`.
- Evaluation records in split `validation` or `test`, each with a class-index label.
- Preprocessing configuration matching the model's training/export pipeline.

Paths are relative to the YAML configuration file. Dataset paths are constrained to
the dataset root; model paths and output paths are resolved relative to the config.

### Dataset manifest format

```json
{
  "version": "1.0",
  "dataset_name": "delivery-camera-v1",
  "samples": [
    {
      "sample_id": "cal-000001",
      "path": "images/frame-000001.png",
      "split": "calibration",
      "slices": {"lighting": "day", "distance": "near"}
    },
    {
      "sample_id": "val-000001",
      "path": "images/frame-000101.png",
      "split": "validation",
      "label": "0",
      "slices": {"lighting": "night", "distance": "far"}
    }
  ]
}
```

For this initial evaluator, labels are integer class indices serialized as strings.
The mapping must match the model output index order. Dataset-level duplicate content
across splits is rejected. Calibration samples are never yielded to evaluation.

### Quantization options

- `quant_format`: `QDQ` or `QOperator`.
- `calibration_method`: `MinMax`, `Entropy` or `Percentile`.
- `activation_type`: `QUInt8` or `QInt8`.
- `weight_type`: `QInt8` or `QUInt8`.
- `per_channel`: enable per-channel weight quantization.
- `reduce_range`: request reduced-range quantization.

The selected combination must be supported by the installed ONNX Runtime version and
model operators. The adapter deliberately fails rather than silently switching formats.

### Slice-level evaluation

If manifest records include `slices` metadata, the evaluator reports paired FP32 and
INT8 top-1 accuracy and accuracy drop for each observed slice (for example,
`lighting=night`). Slice metrics use the exact same evaluation records as the aggregate
comparison. Small slice counts are descriptive only; they are not statistical guarantees
and are not independently used as deployment gates in this release.

### Reports

A run directory contains:

- `model.int8.onnx`: quantized artifact; source model is never overwritten.
- `audit.json`: versioned machine-readable report, gate results, hashes and environment.
- `audit.html`: self-contained human-readable report.
- `config.snapshot.yaml`: exact configuration used for the run.

### Quality gates

Accuracy regression is measured as absolute percentage-point drop:
`(FP32 accuracy - INT8 accuracy) * 100`. The optional p95 latency gate checks the
candidate model's measured p95 against the configured threshold. A negative accuracy
drop (INT8 higher accuracy) passes the maximum-drop gate.

### Measurement limitations

Latency is measured around each synchronous ONNX Runtime session call with Python's
monotonic high-resolution clock. Preprocessing and warmup are excluded. p50/p95/p99 are
calculated over every timed invocation (sample count × benchmark runs), not over one
summary value per image. Throughput is the reciprocal of mean model-call latency and
is therefore a single-stream estimate, not a concurrent-serving capacity measurement.
It is not a hard real-time deadline, sensor-to-actuator latency, power measurement, or
target-hardware guarantee. Record the exact provider and hardware context when comparing
results. Use dedicated target hardware for deployment decisions.


### Calibration representativeness diagnostics

Before quantization, QCA compares the deterministically selected calibration records
with the configured evaluation split. When labels exist on every record in both
sets, the report includes class coverage, category counts and Jensen-Shannon
divergence. For each shared slice metadata key, it reports category coverage and
divergence independently. Missing evaluation categories and unavailable metadata
comparisons are surfaced as warnings.

These checks use manifest metadata only. They cannot determine whether image pixels,
camera characteristics, weather, motion blur, sensor noise or future deployment
conditions are representative. Jensen-Shannon divergence is descriptive and is not
currently a pass/fail gate. Calibration labels remain optional; when they are absent,
class-distribution comparison is explicitly marked unavailable rather than inferred.
