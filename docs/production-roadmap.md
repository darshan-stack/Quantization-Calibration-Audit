# Production roadmap

## Implemented in the current branch

- [x] Strict YAML configuration and typed report contracts
- [x] Accuracy-drop and latency metric primitives
- [x] Atomic JSON report writer and self-contained HTML report
- [x] ONNX model intake, checker validation, graph metadata and provenance hash
- [x] Dataset manifest validation, safe paths, duplicate detection and split leakage checks
- [x] Deterministic calibration selection, preprocessing fingerprint and ORT reader
- [x] ONNX Runtime static PTQ adapter: QDQ/QOperator and calibration/type options
- [x] Paired FP32/INT8 classification evaluation on identical sample IDs
- [x] Per-class accuracy, p50/p95/p99 latency, throughput and model footprint
- [x] Accuracy and optional latency gates, JSON/HTML artifacts and config snapshot
- [x] CLI: validate-config, inspect-model and audit
- [x] ONNX Runtime activation-level quantization-loss debugging adapter
- [x] Documentation and multi-version CI workflow

## Next engineering milestones

1. **Reliable integration tests**
   - Tiny deterministic ONNX classifier fixture.
   - Full CI smoke test covering model intake -> PTQ -> evaluation -> report.
   - Verify ORT API compatibility across the supported version range.
2. **Data-slice quality**
   - Slice metrics from manifest metadata (lighting, weather, distance, class).
   - Minimum slice support thresholds and confidence intervals.
3. **Runtime profiling**
   - Peak RSS and accelerator memory where runtime exposes it.
   - Hardware/provider/thread/OS fingerprints; warmup and repetitions.
   - Optional power measurement only where a real supported sensor interface exists.
4. **Baseline and regression system**
   - Baseline registry keyed by model, dataset, preprocessing, runtime and target.
   - Compare two audit runs and export CI gate results.
5. **Broader task adapters**
   - Object detection metrics and matching policy.
   - Segmentation metrics.
   - Keep each runtime and quantization stack isolated behind its own adapter.
6. **Release engineering**
   - Dependency lock, SBOM, vulnerability scan and release automation.
   - Reproducible example dataset/model fixture with appropriate licensing.

## Explicit non-goals

- No hard real-time guarantees from shared CI runners.
- No universal claim that INT8 is faster or smaller for all graphs/providers.
- No comparing latency values from different hardware/provider/thread configurations.
- No blending ONNX Runtime, TorchAO, AIMET and TensorRT quantization representations
  into one adapter.
- No calibration against validation or test records.
