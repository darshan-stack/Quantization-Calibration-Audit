# Runtime adapter contract

QCA separates inference execution engines from quantization backends and task
evaluation. A runtime adapter creates an inference session; it does not convert
or quantize a model and it does not define classification, detection or
segmentation metrics.

## Contract

`qca.runtime_adapters.base` defines the runtime-neutral `RuntimeAdapter` and
`RuntimeSession` protocols plus `RuntimeSessionConfig` and `ModelMetadata`.
The session contract exposes runtime name/version, requested/active provider
identity, input/output tensor metadata, synchronous inference, profiling
capability/finalization and session close semantics. Runtime-specific options
remain adapter-owned.

## Initial implementation: ONNX Runtime

`ONNXRuntimeAdapter` retains ORT provider selection, intra/inter-op thread
configuration and optional profiling setup. ORT trace parsing and NVML
observations remain explicitly runtime-specific diagnostics; they are not
presented as universal runtime metrics.

The adapter rejects unavailable providers and rejects silent fallback when the
requested provider is not first in the active provider list. Tensor metadata is
copied into immutable QCA values rather than leaking ORT NodeArg objects across
the boundary.

## Boundaries and future work

- Quantization adapters remain separate: ORT static PTQ, TensorRT engine build,
  TorchAO and AIMET artifacts are not interchangeable.
- Task-specific decoding remains in model/task adapters.
- Another runtime requires fixture-backed tests and explicit unsupported-feature
  behavior before performance comparisons are enabled.
- Cross-runtime latency comparisons require compatible hardware, precision,
  input shape, threads, runtime versions and measurement protocol.

The classification evaluator now consumes this contract through
`evaluate_classifier(..., runtime_adapter=...)`. The optional adapter argument
is additive and defaults to `ONNXRuntimeAdapter`; existing call sites remain
compatible. Existing classification metrics and report fields are preserved,
with runtime name/version added to the runtime profile. ORT trace parsing
remains explicitly ORT-specific.

The YOLOv8 detection runner also accepts the additive
`runtime_adapter=...` argument and defaults to `ONNXRuntimeAdapter`. Model
metadata, provider registration, inference calls and session cleanup flow
through the shared contract. Its YOLOv8 decoding and COCO metric semantics
remain task-specific. No non-ORT runtime is claimed as supported.
