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
- [x] CLI: validate-config, inspect-model, audit and debug-quantization
- [x] ONNX Runtime activation-level quantization-loss debugging adapter
- [x] Documentation and multi-version CI workflow
- [x] Deterministic ONNX classifier fixture (`qca.fixtures`) for integration tests
- [x] Slice-level Wilson confidence intervals on paired slice accuracy
- [x] Runtime profiling: process RSS/VM memory, system memory, CPU topology,
      provider fingerprints captured per evaluation (`runtime_profile`)
- [x] Baseline registry keyed by model, dataset, preprocessing, provider,
      thread and quantization settings (`qca.baseline`)
- [x] Baseline comparison with accuracy/latency regression gates and CI gate
      JSON export (`qca baseline register|list|compare|delete`)
- [x] Direct dependency lock file (`requirements.lock`)
- [x] CycloneDX 1.5 SBOM generator (`scripts/generate_sbom.py`)

## Next engineering milestones

1. **Accelerator profiling**
   - Peak accelerator memory where the runtime exposes it.
   - Optional power measurement only where a real supported sensor interface exists.
2. **Slice minimum-support gates**
   - Configurable minimum sample count below which a slice is flagged, not gated.
3. **Broader task adapters**
   - YOLOv8 raw-output object detection runner is implemented (single-IoU AP).
   - Richer detection matching policy and segmentation metrics.
   - Keep each runtime and quantization stack isolated behind its own adapter.
4. **Release automation**
   - Vulnerability scan wired into CI alongside the SBOM step.
   - Reproducible example dataset/model fixture with appropriate licensing.

## Explicit non-goals

- No hard real-time guarantees from shared CI runners.
- No universal claim that INT8 is faster or smaller for all graphs/providers.
- No comparing latency values from different hardware/provider/thread configurations.
- No blending ONNX Runtime, TorchAO, AIMET and TensorRT quantization representations
  into one adapter.
- No calibration against validation or test records.
