# Production roadmap

## Stage 0 - Bootstrap (current)
- [x] Strict configuration model and safe YAML loading
- [x] Experiment/report contracts
- [x] Accuracy-drop and latency metric primitives
- [x] Atomic JSON report writer
- [x] Basic unit tests

## Stage 1 - Dataset and model intake
- [ ] Model metadata and graph validation
- [ ] Dataset manifest with split isolation and file hashes
- [ ] Deterministic preprocessing contract
- [ ] Calibration sample coverage and class/slice distribution audit
- [ ] Data leakage and duplicate detection

## Stage 2 - ONNX Runtime PTQ
- [ ] CalibrationDataReader implementation
- [ ] Static quantization adapter (QDQ baseline)
- [ ] Configurable MinMax, Entropy and Percentile calibration
- [ ] Target-aware activation/weight types and per-channel configuration
- [ ] Unsupported operator report and graph validation

## Stage 3 - Evaluation
- [ ] Task evaluator plugin interface
- [ ] FP32/INT8 paired evaluation
- [ ] Slice-level metrics and confidence intervals
- [ ] Latency p50/p95/p99, throughput and memory
- [ ] Warm-up, synchronization and repeatability rules

## Stage 4 - Regression and reporting
- [ ] Threshold policy and explainable gate results
- [ ] Baseline registry keyed by model/data/runtime/hardware fingerprints
- [ ] JSON schema versioning and HTML report
- [ ] Artifact hashes and reproducibility manifest
- [ ] Compare two audit runs

## Stage 5 - Production process
- [ ] CLI commands for validate, calibrate, quantize, evaluate, audit
- [ ] CI smoke tests on small deterministic fixture model
- [ ] Scheduled regression benchmark (hardware-tagged runners)
- [ ] Supply-chain checks, pinned lockfiles, SBOM and vulnerability scan
- [ ] Documentation, examples and release process

## Explicit non-goals for initial release
- Do not promise hard latency guarantees from shared CI hardware.
- Do not compare speed numbers across different hardware/provider/thread settings.
- Do not claim universal INT8 acceleration.
- Do not mix PyTorch eager/PT2E, TorchAO and ONNX Runtime quantization formats in one adapter.
- Do not calibrate against validation/test data.
