# Quantization Calibration Audit (QCA)

A reproducible quality-assurance pipeline for deciding whether an ONNX model can
meet task-quality and runtime constraints after static INT8 post-training
quantization (PTQ).

> **Current scope:** single-input image classification, ONNX Runtime static PTQ,
> paired FP32/INT8 evaluation, quality gates and audit reports. No real performance
> claims are included in this repository; measurements are generated only from a
> supplied model, dataset and execution environment.

## Decision workflow

```text
FP32 ONNX
   |
   v
Read-only model intake + SHA-256 provenance
   |
   v
Dataset manifest audit (paths, hashes, duplicate/leakage checks)
   |
   v
Deterministic calibration-only sample selection
   |
   v
ONNX Runtime static PTQ (QDQ or QOperator)
   |
   v
FP32 / INT8 evaluation on identical labelled records
   |
   v
Accuracy regression + latency + model footprint
   |
   v
Quality gates -> JSON + self-contained HTML report
```

## Open-source foundations

QCA deliberately integrates existing, maintained components rather than
reimplementing model execution or quantization internals:

- **ONNX Runtime** performs static PTQ and runtime inference.
  https://github.com/microsoft/onnxruntime
- **ONNX Runtime quantization debugging helpers** instrument intermediate tensor
  outputs, collect activations and match tensors for FP32/quantized divergence
  analysis. QCA wraps its public `qdq_loss_debug` APIs.
  https://github.com/microsoft/onnxruntime-inference-examples/tree/main/quantization/image_classification/cpu
- **ONNX** validates and describes the interchange model format.
  https://github.com/onnx/onnx
- **Pillow** decodes and resizes calibration/evaluation images.
  https://github.com/python-pillow/Pillow

QCA owns the audit contracts, deterministic dataset handling, reproducibility
metadata, paired evaluation policy, quality gates and reports. It does not fork
ONNX Runtime or claim to replace its quantization implementation.

## Features

- Read-only ONNX intake, checker validation, model hash, live operator graph, tensor connectivity and inferred intermediate tensor metadata.
- Classifier model/dataset preflight for input dtype/layout/shape, output class count, class-index label ranges, calibration/evaluation splits and dataset integrity.
- COCO bbox annotation preflight with image-path containment, category/reference validation, box geometry checks, image/annotation hashes and xywh-to-xyxy conversion.
- Explicit YOLOv8 raw ONNX decoder plus ONNX Runtime paired FP32/INT8 detection evaluation for declared BCN/BNC exports, COCO bbox metrics, provenance and session-call latency; stretch preprocessing only.
- Non-destructive ONNX preprocessing: shape-inferred and ORT graph-optimized artifacts, source/derived hashes, operator counts and graph deltas.
- Dataset manifest with safe relative paths, file hashes and split leakage checks.
- Explicit preprocessing contract with deterministic fingerprints.
- Calibration-only stable sample selection and rewindable ORT data reader.
- Static PTQ: QDQ/QOperator, MinMax/Entropy/Percentile, int8/uint8 choices,
  per-channel and reduced-range settings.
- Paired top-1 classification evaluation using identical sample IDs and ordering.
- Per-class accuracy; p50/p95/p99 latency; throughput and model-size deltas.
- Accuracy-drop and optional p95 latency gates.
- ONNX graph-level weight distributions, Q/DQ scale and zero-point inspection, and explicitly labelled graph-adjacency quantization coverage.
- Optional intermediate-activation divergence ranking by tensor/producer operator using ONNX Runtime quantization debugging APIs.
- Versioned JSON and standalone HTML audit reports, config snapshots and SHA-256 provenance for models, datasets, preprocessing, configuration and selected calibration records.
- Environment and benchmark provenance, including runtime/provider versions, host metadata, seeds and exact iteration settings.
- Optional ONNX Runtime node-level execution traces for FP32 and INT8, including observed execution-provider and operator event counts; explicitly separate from device-utilization measurements.

## Installation

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,onnx]"
```

The core metrics/report package can be installed without the ONNX extra. Model intake,
PTQ, image evaluation and activation debugging require the ONNX dependencies.

## Quick start

```bash
ruff check .
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -v
qca --help
qca validate-config configs/audit.example.yaml
qca inspect-model path/to/model.fp32.onnx
qca preprocess-model path/to/model.fp32.onnx --output-dir runs/preprocess
qca validate-model path/to/audit.yaml
qca validate-dataset path/to/manifest.json path/to/dataset --evaluation-split validation
qca optimize configs/audit.example.yaml --output-dir runs/search --max-candidates 8
qca validate-detection-dataset annotations/instances_val.json --image-root images/val
qca evaluate-detection-pair model.fp32.onnx model.int8.onnx annotations/instances_val.json --image-root images/val --layout BCN --category-ids 1,2,3 --input-width 640 --input-height 640 --output runs/detection-pair.json
```

`preprocess-model` writes two derived artifacts without modifying the source:
`model.shape-inferred.onnx` and `model.ort-optimized.onnx`, plus a
`preprocessing.json` report containing artifact hashes, graph/operator counts,
runtime versions and the requested execution provider. Use `--provider` to select
an installed ONNX Runtime execution provider. Provider selection during graph
optimization does not prove that every node executes on that provider at inference
time. Evaluate each derived graph for accuracy and latency before deployment.

Run `qca validate-model path/to/your-audit.yaml` to check model I/O, preprocessing, dataset splits and class-index labels before a full audit. See [the model validation contract](docs/model-validation-contract.md).

The example config is a template. Replace its model, manifest and dataset paths
with local assets before running a full audit:

```bash
qca audit path/to/your-audit.yaml
```

The YAML file paths are resolved relative to the configuration file. The dataset
manifest must include calibration records and a separate labelled validation or
test split. See [the workflow guide](docs/end-to-end-workflow.md) and
[manifest/calibration guide](docs/calibration-data-pipeline.md).

## Dataset preflight

Before running an audit, validate the manifest and referenced files:

~~~bash
qca validate-dataset path/to/manifest.json path/to/dataset --evaluation-split validation
~~~

The command checks manifest schema, unique sample IDs and paths, safe relative
paths, file existence, content hashes, cross-split leakage, calibration sample
presence and integer class-index labels on the selected validation or test split.
It emits machine-readable JSON. This local manifest preflight does not decode
image pixels or replace the API's archive-level ZIP/image validation.

## Bounded validation-only PTQ search

Run a deterministic candidate search over the PTQ settings already supported by QCA:

~~~bash
qca optimize path/to/audit.yaml --output-dir runs/search --max-candidates 8
~~~

The search evaluates at most 64 candidates (default 8) through the existing audit
pipeline. It varies quantization format, calibration method, activation/weight
types, per-channel quantization and reduced-range settings. Candidate configs
and outputs are isolated; an existing search output directory is never overwritten.

Optimization is restricted to the validation split. Candidates missing finite
accuracy, finite P95 latency or a positive model size are rejected, and only
candidates passing every configured quality gate enter the Pareto frontier.
The frontier maximizes accuracy while minimizing P95 latency and model size.
This is a validation-stage recommendation, not a deployment guarantee; repeat
finalists on the target hardware and reserve the test split for final confirmation.

## Quantization intelligence and debugging

Every audit includes static ONNX graph diagnostics in `diagnostics.quantization_intelligence`. To collect measured intermediate activation differences on a bounded calibration subset, set `activation_debug_samples` to a positive integer in the audit YAML. The default `0` keeps this more expensive diagnostic disabled. See [quantization intelligence](docs/quantization-intelligence.md) and [quantization debugging](docs/quantization-debugging.md).

## Baseline registry and regression gates

Register a completed audit as a baseline, then compare future runs against it.
Baselines are keyed by model hash, dataset manifest hash, preprocessing
fingerprint, provider, thread counts and quantization settings, so a comparison
only matches runs from an otherwise identical configuration.

```bash
qca baseline register runs/<run-id>/audit.json --name mobilenet-v1
qca baseline list
qca baseline compare runs/<new-run>/audit.json \
    --accuracy-threshold-pp 1.0 --latency-threshold-pct 10 \
    --output ci-gate.json
```

`qca baseline compare` prints a regression analysis and exits non-zero on
request only when you wire the exit code yourself; the emitted
`ci-gate.json` contains `ci_gate_decision: PASS|FAIL` for CI consumption.

## Debugging quantization loss

Prepare intermediate-tensor instrumented model artifacts:

```bash
qca debug-quantization model.fp32.onnx model.int8.onnx --output-dir runs/debug
```

This CLI mode prepares artifacts; measured activation comparison requires passing
a rewindable calibration reader through the Python API. See
[quantization debugging](docs/quantization-debugging.md).

## Example report artifacts

Every successful execution writes a unique run directory:

- `model.int8.onnx`: quantized candidate; the source model is never overwritten.
- `audit.json`: versioned, machine-readable audit and gate outcomes.
- `audit.html`: self-contained human-readable report.
- `config.snapshot.yaml`: input configuration snapshot.

An audit can complete with a **failed** quality gate: the report is still written
so the regression can be inspected. Execution errors raise an exception and do
not produce a passed report. Do not treat a failed gate as a deployment approval.

## Measurement caveats

Latency percentiles are calculated over every timed synchronous ONNX Runtime
session invocation; preprocessing and warmup are excluded. Throughput is the
reciprocal of mean single-stream model-call latency, not concurrent-serving
capacity. These measurements do not represent power, memory bandwidth,
sensor-to-actuator time, hard real-time guarantees or an unmeasured target device.
INT8 is not guaranteed to be faster: provider/operator support and
quantize/dequantize overhead matter. Always benchmark on the deployment target.

Use validation for iterative policy decisions and reserve test for final confirmation.
The initial classification evaluator remains task-specific. A separate YOLOv8 raw-output detection path reports single-IoU AP and does not yet support segmentation. Neither evaluator profiles power or accelerator memory.

## Experimental web laboratory

A React + TypeScript frontend and FastAPI execution service live in [`apps/web`](apps/web/README.md). Install the API with `python -m pip install -e ".[dev,onnx,api]"`, start it with `qca-api`, then run the UI with `cd apps/web && npm install && npm run dev`. The UI inspects uploaded ONNX models, renders a graph from actual ONNX operators and tensor producer/consumer links, lists inferred tensor shapes and dtypes, accepts editable quantization/benchmark settings, submits audits from a JSON manifest plus dataset ZIP, streams job stages, and downloads JSON/HTML reports. Benchmark visualizations consume saved report metrics; no synthetic scores are generated.

## Release artifacts

- `requirements.lock`: resolved direct dependency versions for reproducible environments.
- `scripts/generate_sbom.py`: emits a CycloneDX 1.5 JSON SBOM of the installed
  environment (`python scripts/generate_sbom.py --output sbom.cdx.json`).
  Regenerate inside the deployment virtualenv so the inventory matches reality.

## Documentation

- [Architecture](docs/architecture.md)
- [End-to-end workflow](docs/end-to-end-workflow.md)
- [Calibration data pipeline](docs/calibration-data-pipeline.md)
- [ONNX model intake](docs/onnx-model-intake.md)
- [Quantization debugging](docs/quantization-debugging.md)
- [COCO detection dataset contract](docs/coco-detection-dataset.md)
- [YOLOv8 raw ONNX output adapter](docs/yolov8-onnx-adapter.md)
- [YOLOv8 ONNX Runtime detection evaluation](docs/yolov8-onnx-detection-runner.md)
- [Production roadmap](docs/production-roadmap.md)
- [Engineering reference: NVIDIA, Intel and ONNX Runtime](docs/ENGINEERING_REFERENCE.md)

## License

MIT.

## Runtime execution profiling

Set `enable_runtime_profiling: true` in the audit YAML to collect separate ONNX Runtime traces for the FP32 and INT8 sessions. Reports include observed provider/operator node-event counts and aggregated node-event durations. This is useful for identifying provider assignment and operator-level execution traces, but it is not a GPU-utilization, power, memory-bandwidth or end-to-end latency measurement. Profiling adds overhead and should be enabled for diagnostic runs, not mixed into unprofiled latency comparisons. See [runtime profiling](docs/runtime-profiling.md).

## Benchmark interpretation

Completed audit reports retain paired FP32/INT8 measurements from the same evaluation records. The report includes top-1 accuracy and its Wilson interval, per-invocation P50/P95/P99 latency, mean latency, population standard deviation, throughput derived as the reciprocal of mean model-call latency, serialized ONNX model size, and paired prediction analysis.

The Benchmarks workspace compares latency, accuracy and throughput in separate scales and lists the measured report history with model SHA-256, active ONNX Runtime provider, evaluation sample count and quality/performance metrics. It can export the available report history as CSV. Runs from different model hashes, providers, hosts or thread configurations should not be treated as controlled head-to-head comparisons.

Latency measures synchronous session.run wall-clock time only. Image decoding, preprocessing, data transfer outside the runtime call, power, thermal behavior, accelerator utilization and end-to-end application latency are not included. Throughput is the reciprocal of mean single-invocation latency, not a batched or sustained production throughput measurement. Use a representative held-out dataset and the intended deployment hardware before making deployment claims.
