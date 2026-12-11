# Architecture and subsystem boundaries

## Core domain

The audit engine owns experiment identity, dataset manifests, measurements, quality gates, and report contracts. Framework/runtime adapters perform operations but do not define report semantics.

## Pipeline

1. Inspect and validate FP32 ONNX model inputs, outputs, opset and graph.
2. Load calibration samples through a deterministic reader; record sample IDs and preprocessing fingerprint.
3. Quantize to a new artifact using ONNX Runtime static PTQ.
4. Validate quantized graph and runtime loadability.
5. Evaluate reference and candidate on the same held-out evaluation records.
6. Measure warm latency separately from timed iterations; record provider, device, thread settings and batch size.
7. Group metrics by declared data slices without using evaluation labels during calibration.
8. Evaluate configured gates and write JSON/HTML reports plus artifact hashes.

## Design rules

- Keep orchestration separate from backend adapters.
- Keep data loading separate from task metrics.
- Use explicit protocols for model runners and evaluators.
- A missing metric is null with an explanation, never zero.
- Preserve raw observations so percentile calculations can be recomputed.
- A run directory is immutable after completion; write a new run for every change.
