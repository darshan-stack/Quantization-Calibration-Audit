# Real-world CV validation suite (Milestone 1)

This suite turns the existing single-image classification audit into a repeatable
validation protocol for pretrained ONNX classifiers. It does **not** claim that
any model has been benchmarked merely because a config exists.

## Scope and candidate matrix

| Candidate | Intended role | Input contract | Output contract |
| --- | --- | --- | --- |
| MobileNetV2 | Efficient edge baseline | one float32 image tensor, usually 224x224 | class scores/logits |
| ResNet18 | Residual-network baseline | one float32 image tensor, usually 224x224 | class scores/logits |
| ResNet50 | Higher-capacity reference | one float32 image tensor, usually 224x224 | class scores/logits |

QCA currently supports single-input, single-output image classification with
integer class-index labels. Detection (YOLO), segmentation, multi-input networks,
dynamic batching, and task-specific metrics are outside this milestone.

The model input name, dimensions, layout, normalization, color order, and resize
policy must be taken from the exact model export/preprocessing contract. Do not
assume that all ONNX exports use the same input name or preprocessing.

## Dataset contract

Use a labelled ImageFolder-style dataset with identical class directories in each
split:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  validation/
    class_a/*.jpg
    class_b/*.jpg
  test/                 # optional, held out until final confirmation
    class_a/*.jpg
    class_b/*.jpg
```

The manifest builder selects a deterministic, per-class calibration subset from
`train`. Remaining training images are not put into the audit manifest. Validation
and test images remain separate. Class indices are alphabetical and exported to
`classes.json`; verify this mapping against the model's output label order before
running an audit. A mismatch invalidates accuracy results.

From the repository root:

```bash
python scripts/prepare_imagefolder_manifest.py \
  --train-dir /data/cv-dataset/train \
  --validation-dir /data/cv-dataset/validation \
  --test-dir /data/cv-dataset/test \
  --calibration-fraction 0.10 \
  --seed 42 \
  --dataset-name cv-validation-v1 \
  --output-dir /data/cv-dataset/qca
```

The script prints the common dataset root. Use that exact directory as
`dataset_root` in the audit config and point `dataset_manifest` at the generated
`qca/manifest.json`. The generated paths are relative to the common ancestor of
the split directories. QCA's dataset audit should be run before quantization.

## Model preparation

Obtain an FP32 ONNX export from the model publisher or export the reference model
with a documented exporter/opset. Keep the original file unchanged. Store the
model's source URL, license, exporter version, opset, SHA-256, input/output names,
and preprocessing contract alongside the experiment. For external-data ONNX
models, retain all referenced tensor data files beside the model.

Recommended initial comparison matrix:

1. MobileNetV2, 224x224, batch 1.
2. ResNet18, 224x224, batch 1.
3. ResNet50, 224x224, batch 1.

Run each model with the same dataset, calibration seed, calibration count,
quantization format, calibration method, runtime version, CPU provider and thread
settings. Run model-specific preprocessing configs separately. Do not compare
latency across different hosts or providers as if they were controlled tests.

## Run protocol

For every model:

1. Inspect the FP32 ONNX model and record its SHA-256, opset, operators, input and output metadata.
2. Verify the exported class-index order against `classes.json`.
3. Set the exact preprocessing contract in a model-specific YAML config.
4. Run dataset preflight; reject duplicate/cross-split content and unreadable images.
5. Run a baseline FP32 audit config with a conservative calibration count and a held-out validation split. The current pipeline always quantizes before reporting both FP32 and INT8, so preserve the FP32 model as the reference artifact.
6. Record FP32 and INT8 top-1 accuracy, accuracy drop in percentage points, Wilson interval, paired correctness analysis, model sizes, P50/P95/P99 latency, and active provider.
7. Repeat the audit with the same seed/config to check metric stability; do not expect bitwise-identical latency.
8. Only after selecting settings on validation, run the final confirmation using `evaluation_split: test`.

Suggested first-pass settings: QDQ, MinMax, QUInt8 activations, QInt8 weights,
per-channel weights, 256 calibration samples, 10 warmups and 100 timed invocations
per evaluation image. Adjust calibration count to dataset size and report the actual
sample count selected. Do not relax accuracy gates just to make a model pass.

## Acceptance criteria

Milestone 1 is considered empirically complete only when:

- At least two distinct pretrained classifier architectures are audited from real FP32 ONNX artifacts.
- Each audit uses a real labelled image dataset with documented provenance and verified label mapping.
- Calibration and evaluation are disjoint; validation is used for tuning and test remains held out.
- Reports include model/dataset/config hashes, provider and runtime environment, FP32/INT8 accuracy, paired accuracy regression, latency distribution and model-size change.
- The exact commands, model source/license, dataset source/license, preprocessing and reports are retained.
- Failures and unsupported operators are documented; no missing result is represented as a pass.

A successful CI test using a generated toy ONNX graph is an integration test, not
evidence that this acceptance criteria has been met.

## Current limitations

The QCA evaluator currently computes top-1 classification accuracy only. It does
not yet calculate top-5, mAP, IoU, segmentation metrics, per-layer latency, power,
memory use or sustained/batched throughput. Latency excludes image decode and
preprocessing. INT8 speedups are provider/operator dependent and must be measured
on the intended deployment target.
