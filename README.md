# Quantization Calibration Audit

A reproducible audit system for evaluating post-training quantization (PTQ) quality, calibration coverage, inference behavior, and regression risk before deploying models to edge devices.

> Status: architecture/bootstrap stage. Metrics must be produced by real runs; example values are never presented as measured results.

## Goals

- Compare a floating-point reference model with a quantized candidate.
- Keep calibration and evaluation datasets separate.
- Track aggregate and slice-level task quality.
- Record model size, runtime, latency distributions, memory and environment metadata.
- Apply explicit quality gates and emit a machine-readable audit report.
- Make experiments reproducible through versioned configuration and manifests.

## Current supported path

The first implementation targets **ONNX Runtime static post-training quantization**. PyTorch/TorchAO exporters and additional runtimes are future adapters, not silently mixed into the ONNX path.

## Architecture

```text
                 Project config + dataset manifest
                              |
                              v
  FP32 ONNX --> Validation --> Calibration dataset audit
      |                               |
      |                               v
      |                    ONNX Runtime static PTQ
      |                               |
      +------------+------------------+
                   v
          FP32 / INT8 evaluation
                   |
       +-----------+------------+
       |           |            |
   Task metrics  Runtime     Slice metrics
       |        benchmarks       |
       +-----------+-------------+
                   v
          Regression / quality gates
                   |
          JSON + HTML audit report
```

## Repository layout

```text
src/qca/
  config.py           # Strict configuration and path validation
  contracts.py        # Typed report and experiment contracts
  metrics.py          # Quality and latency metric primitives
  reporting.py        # Deterministic JSON report serialization
  cli.py              # Command-line entry point
tests/
  test_metrics.py
  test_reporting.py
configs/
  example.yaml
docs/
  architecture.md
  production-roadmap.md
```

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
qca --help
```

## Engineering principles

1. No data leakage: calibration, validation, and test splits are distinct.
2. No fabricated measurements: reports must identify missing values as unavailable.
3. Reproducibility: capture seeds, versions, hashes, quantization parameters, device and runtime provider.
4. Quality before speed: a faster model that violates task-quality gates is a failed candidate.
5. Hardware-aware interpretation: INT8 speedups are not assumed; actual target hardware must be benchmarked.
6. Safe artifacts: never overwrite source models; write runs to unique output directories.
7. Explainability: every gate failure includes the metric, observed value, threshold and relevant slice.

## Scope boundaries

The initial release focuses on image classification and ONNX Runtime CPU static PTQ. Other task types (detection, segmentation, NLP), CUDA-specific formats, QAT, mixed precision and target-specific accelerators are staged separately.

## License

MIT.