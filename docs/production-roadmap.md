# Production roadmap

## Implemented in the current branch

- [x] Strict YAML configuration and typed report contracts
- [x] Accuracy-drop and latency metric primitives
- [x] Atomic JSON report writer and self-contained HTML report
- [x] ONNX model intake, checker validation, graph metadata and provenance hash
- [x] Dataset manifest validation, safe paths, duplicate detection and split leakage checks
- [x] Deterministic calibration selection, preprocessing fingerprint and ORT reader
- [x] ONNX Runtime static PTQ adapter: QDQ/QOperator and calibration/type options
- [x] Quantization graph preprocessing: ORT graph optimization fuses
      BatchNormalization into Conv before static PTQ; recorded per report in
      `model.quantization.graph_preprocessing`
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
- [x] Runtime provider execution evidence: distinguish ORT-available and session-registered
      providers from node-provider events observed in optional profiling traces
- [x] Operator-level runtime diagnostics: provider/operator event counts, accumulated
      trace durations, missing-duration accounting and top-20 slowest node events
- [x] Paired FP32/INT8 runtime intelligence: provider-placement deltas, CPU event
      changes, provider/operator trace-duration comparisons and separate model-only
      latency deltas with explicit trace interpretation limits
- [x] Baseline registry keyed by model, dataset, preprocessing, provider,
      thread and quantization settings (`qca.baseline`)
- [x] Baseline comparison with accuracy/latency regression gates and CI gate
      JSON export (`qca baseline register|list|compare|delete`)
- [x] Direct dependency lock file (`requirements.lock`)
- [x] CycloneDX 1.5 SBOM generator (`scripts/generate_sbom.py`)
- [x] Accelerator profiling via optional NVML (`qca[accelerator]`): peak GPU
      memory and power when a CUDA-class provider is requested; CPU runs report
      `not_applicable`, never fabricated values
- [x] Slice minimum-support flagging (`min_slice_samples`): short slices are
      reported in diagnostics and warnings but do not change gate pass/fail
- [x] Detection matching policies: `greedy` and `optimal` (Hungarian one-to-one)
- [x] QCA COCO-style multi-IoU AP/AR summaries across IoU 0.50:0.05:0.95,
      including AP/AR by area and maxDets summaries (explicitly not full COCOeval parity)
- [x] YOLOv8 ONNX runner stretch and centered letterbox preprocessing with
      transform-aware box recovery and preprocessing fingerprints
- [x] YOLOv8 static PTQ benchmark orchestration API with a rewindable calibration
      reader, calibration/evaluation image-content overlap guard, Q/DQ graph
      evidence and paired evaluation report; real dataset results remain unclaimed
- [x] Segmentation metrics: polygon rasterization, mask IoU and mask mAP
      (`qca.segmentation_evaluation`)
- [x] CI vulnerability scan (`pip-audit`) alongside SBOM generation and upload
- [x] Tracked reproducible example fixture with CC0-1.0 licensing
      (`fixtures/example`, `scripts/generate_example_fixture.py`)

## Next engineering milestones

1. **Broader runtime adapters**
   - [x] Define the initial runtime-neutral adapter/session contract and ONNX Runtime implementation.
   - [x] Migrate classification evaluation onto the shared contract without changing metric or report semantics.
   - [x] Migrate YOLOv8 detection evaluation onto the shared contract without changing metric and report semantics.
   - [x] Complete native OpenVINO CPU validation against the deterministic QCA ONNX classifier fixture; this validates one model/device path, not general runtime parity.
   - Additional quantizers and accelerator runtimes stay isolated behind their own adapters; segmentation model decoding remains model-specific.
2. **Richer detection policies**
   - Additional detector-specific resize/augmentation contracts and broader
     COCO evaluation semantics, each with adapter-specific reference fixtures.
   - [x] Add an optional pycocotools.COCOeval reference regression for the shared
     all-area bbox AP/AP50/AP75 subset; this is not a full parity claim.
   - [x] Introduce immutable, fingerprinted YOLOv8 preprocessing contracts for
     resize, interpolation, channel order, normalization and deterministic
     evaluation; stochastic augmentation remains explicitly unsupported.
   - [x] Document the supported YOLOv8 raw ONNX output contract, export verification
     checklist and unsupported output families in `yolov8-onnx-adapter.md`.

3. **Real-model detection PTQ evidence**
   - [x] Add a reproducible real-model YOLOv8 static PTQ benchmark harness with disjoint calibration and evaluation partitions; validation/test role is explicit, while split governance remains caller-owned.
   - [ ] Capture export provenance, preprocessing/class mapping, generated Q/DQ graph, paired accuracy, controlled latency and model footprint.
   - [ ] Publish at least one real-model result only after the full protocol is executed on a declared dataset and runtime; synthetic fixtures do not satisfy this milestone.
   - [x] Document the required real-model benchmark protocol and evidence record; this is documentation only and does not claim a benchmark has been run.

## Explicit non-goals

- No hard real-time guarantees from shared CI runners.
- No universal claim that INT8 is faster or smaller for all graphs/providers.
- No comparing latency values from different hardware/provider/thread configurations.
- No blending ONNX Runtime, TorchAO, AIMET and TensorRT quantization representations
  into one adapter.
- No calibration against validation or test records.

## Runtime adapter contract slice

The initial protocol and ONNX Runtime adapter are implemented in
`qca.runtime_adapters`. Classification evaluation and the YOLOv8 detection
runner consume the shared session contract. OpenVINO adds a narrow optional
inference adapter; no non-ORT quantization backend or universal runtime feature
parity is claimed.
