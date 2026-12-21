# YOLOv8 static PTQ benchmark harness

The Python API `qca.detection_ptq.run_yolov8_ptq_benchmark` connects the
existing ORT static PTQ function to QCA's paired YOLOv8 detection evaluator.
It reads calibration images only for activation calibration, writes a separate
INT8 ONNX artifact, checks the resulting graph, evaluates FP32 and INT8 on a
separate COCO bbox partition, and writes a provenance-oriented JSON report.

## Install

```bash
pip install -e ".[onnx,dev]"
```

## Minimal Python usage

```python
from qca.detection_ptq import run_yolov8_ptq_benchmark

result = run_yolov8_ptq_benchmark(
    fp32_model="models/yolov8n.onnx",
    calibration_annotations="data/calibration/instances.json",
    calibration_image_root="data/calibration/images",
    evaluation_annotations="data/validation/instances.json",
    evaluation_image_root="data/validation/images",
    output_dir="runs/yolov8n-ptq",
    layout="BCN",                 # Confirm from the exact export.
    category_ids=[1, 2, 3],       # Exact output-channel order.
    input_width=640,
    input_height=640,
    input_layout="NCHW",
    color_order="RGB",
    resize_mode="letterbox",
    letterbox_pad_value=114,
    warmup_runs=10,
    repeats=30,
    provider="CPUExecutionProvider",
)
print(result["report_path"])
```

The example values are illustrative. Confirm the model's actual export
contract and category mapping before running. The harness does not infer
YOLOv8 semantics from a filename or tensor shape.

## Inputs and partition rules

- The FP32 ONNX model must satisfy the current QCA YOLOv8 raw-output contract.
- Calibration and evaluation inputs are separate COCO bbox annotation files
  and image roots. Every referenced image is validated by QCA's COCO loader.
- The harness rejects any byte-identical image content shared between the two
  partitions using SHA-256. This does not detect near-duplicates; dataset
  governance must handle those separately.
- Calibration images are preprocessed using the same declared
  `DetectionPreprocessingContract` used for paired evaluation. The calibration
  reader is deterministic and rewindable.
- `evaluation_role` must be declared as `validation` (default) or
  `locked_test`. Only use `locked_test` for a final, frozen confirmation;
  do not use it for iterative candidate selection.
- The harness does not accept a third split or automatically choose a PTQ
  candidate. Keep calibration, validation and test partitions disjoint outside
  this API.

## Outputs

The output directory contains:

- `<model>.ort-ptq.int8.onnx`: QCA/ONNX Runtime generated quantized artifact.
- `benchmark.json`: model hashes and sizes, partition hashes, preprocessing
  fingerprint, PTQ configuration, Q/DQ graph evidence, environment details,
  paired evaluation report and limitations.

Existing quantized output files are never overwritten. Use a fresh output
directory for each run. Preserve the raw JSON and both ONNX artifacts.

## Current limits

- ONNX Runtime static PTQ and the currently supported raw YOLOv8 output only.
- One input tensor, one output tensor, batch size one, float32 input/output.
- COCO bbox evaluation; QCA's COCO-style AP/AR summaries are not full COCOeval
  parity.
- Latency is synchronous `session.run` time and excludes image decode and
  preprocessing. The paired runner records warmups and repeats, but a single
  run is not sufficient evidence of stable performance; repeat the full
  benchmark on a controlled host.
- Provider requested/active information is not proof of every node's placement.
- The harness checks exact image-content overlap, not perceptual near-duplicates.
- It does not download models or datasets, verify model-card licensing, or
  claim real-world performance. The operator must record model source,
  exporter/version, dataset version and license in the experiment record.

See [the benchmark protocol](yolov8-real-model-ptq-benchmark.md) and
[the raw export contract](yolov8-onnx-adapter.md) before publishing results.
