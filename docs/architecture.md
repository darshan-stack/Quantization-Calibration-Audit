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

## Experiment provenance

Each completed report records content fingerprints for the raw configuration snapshot,
normalized configuration, dataset manifest, source and quantized ONNX models,
preprocessing contract, and ordered calibration sample IDs. The provenance section
also records the seed, calibration/evaluation settings, quantization parameters,
benchmark iteration counts, active execution provider, package versions, and
descriptive host metadata.

Fingerprints make accidental input/configuration drift detectable and help identify
which run artifacts belong together. They do not guarantee bitwise reproducibility:
runtime builds, hardware, execution providers, threading, and nondeterministic
kernels can change numerical results. Host metadata is descriptive, not proof that
the run occurred on a deployment target.


## Hardware-aware benchmark controls

The ONNX Runtime evaluator accepts explicit intra-op and inter-op thread counts.
A value of `0` delegates thread selection to ONNX Runtime; positive values pin
the respective thread-pool setting for controlled comparisons. Both FP32 and INT8
runs receive the same settings, and the values are recorded in the report's
provenance and per-model session metadata.

Latency remains synchronous model-call wall-clock time with preprocessing and
warmup excluded. It is not end-to-end pipeline latency, concurrent-serving
capacity, power, thermal behavior, or a hard real-time guarantee. Compare runs
only when provider, host, runtime, thread settings, batch/input shape and
measurement protocol are suitably aligned.


## Execution-provider evidence

QCA records three distinct facts: providers reported as available by the installed
ONNX Runtime build, providers registered on the inference session, and provider
labels observed on node events in an ONNX Runtime profiling trace. The first two
are capability/configuration signals; neither proves that a provider executed
model nodes.

When runtime profiling is enabled, QCA summarizes observed node-event counts by
provider for FP32 and INT8 separately. If profiling is disabled, execution
placement is reported as not profiled rather than inferred from session
registration. Observed provider event counts are trace events, not unique graph
nodes, utilization percentages, or proof of device-wide performance. A CPU
provider registered as a fallback is reported separately from CPU node events
actually observed in the trace.

## Runtime adapter boundary

Inference engines are accessed through `qca.runtime_adapters`. The runtime-neutral
session protocol exposes metadata, provider identity, synchronous inference and
an explicit profiling lifecycle. The initial ONNX Runtime adapter owns ORT session
creation and thread/profiling configuration. Evaluators retain task semantics and
provenance; quantization backends remain separate. ORT trace parsing and NVML
telemetry remain explicitly runtime-specific evidence.
