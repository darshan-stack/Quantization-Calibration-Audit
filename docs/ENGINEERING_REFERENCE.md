# QCA Engineering Reference: ONNX Optimization Systems

Status: architecture research and implementation contract  
Scope: public-source engineering study of NVIDIA Model Optimizer, Intel Neural Compressor, and ONNX Runtime. This document records design patterns and QCA implementation boundaries; it is not a claim of feature parity.

## 1. What the reference systems actually do

### ONNX Runtime
The ONNX Runtime quantization workflow is more than a call to `quantize_static`. Its documented workflow separates:
1. Model preprocessing: symbolic shape inference where appropriate, graph optimization, and ONNX shape inference.
2. Quantization: static or dynamic quantization with calibration where required.
3. Debugging: matching float and quantized tensors to identify where numerical error enters.
4. Execution: provider-specific inference and measurement.

QCA already has an ORT static PTQ adapter, configurable calibration, a graph explorer, paired FP32/INT8 evaluation, activation comparison, graph-level Q/DQ inspection and runtime trace capture. The next gap is making preprocessing and quantization decisions explicit, observable and reproducible rather than silently rewriting source models.

### NVIDIA Model Optimizer
The public ONNX PTQ workflow exposes quantization as a configurable optimization stage, with model and calibration-data preparation, multiple precision/algorithm choices, export, and downstream TensorRT validation. The public examples include INT8, FP8 and INT4 modes; requirements vary by format and runtime. Its deployment guidance makes clear that an exported ONNX graph and a built TensorRT engine are different artifacts and must be validated separately.

QCA should adopt the *workflow separation* and explicit target/deployment contracts. It must not label an ONNX Q/DQ graph as TensorRT-accelerated unless an engine was actually built and benchmarked.

### Intel Neural Compressor
The public project emphasizes a broad optimization toolbox: static/dynamic quantization, mixed precision, accuracy-aware tuning, SmoothQuant, pruning, distillation and weight-only approaches across supported frameworks and hardware. Its breadth is not a reason for QCA to claim those methods today. The useful pattern is an experiment/tuning loop with a declared objective, constraints, candidate configurations and measured outcomes.

QCA should begin with a bounded ONNX classification search space, record every candidate, and select only from measured validation results. Advanced methods should be separate adapters with their own capability checks and tests.

## 2. Current QCA baseline observed in source

- `src/qca/quantization.py`: ONNX Runtime static PTQ adapter; QDQ/QOperator; UINT8/INT8 activations and weights; MinMax/Entropy/Percentile; per-channel and reduce-range.
- `src/qca/pipeline.py`: paired FP32/INT8 classification evaluation, confidence intervals, quality gates, representativeness checks, activation diagnostics, graph diagnostics, profiling and JSON/HTML reports.
- `src/qca/quantization_analysis.py`: source weight distributions, serialized Q/DQ parameters, graph operator counts and explicitly heuristic Q/DQ adjacency coverage.
- `src/qca/evaluation.py` (referenced by pipeline): provider-specific classifier evaluation and latency statistics.
- Dataset contracts validate paths, sample identity and cross-split duplicate content. The CLI preflight is being developed separately.

Important limitations to preserve in product language:
- Graph adjacency is not proof of an INT8 kernel being executed.
- An ORT profiling trace is not a measurement of GPU utilization, power, memory bandwidth or production throughput.
- A model that passes an accuracy gate on one dataset is not generally deployment-safe.
- Classification-only evaluation does not validate object detection, segmentation, pose, tracking or robotics perception.
- A successful ONNX export is not a compiled TensorRT engine.
- Provider availability is not proof that all nodes execute on that provider; fallback and partitioning must be reported.

## 2.1 Provider placement evidence in QCA

QCA reports available execution providers separately from the providers registered
on an inference session. Session registration order is not evidence that all
operators execute on the first provider. With ONNX Runtime profiling enabled,
QCA additionally summarizes node-event provider labels, including the requested
provider's event share and other observed providers. Without a trace, placement is
explicitly marked `not_profiled`. Trace counts are event counts, not unique graph
nodes or accelerator-utilization measurements. CPU fallback registration and
observed CPU node events are kept as separate facts. Profile summaries also group node-event counts and accumulated durations by operator and provider, and retain the 20 slowest duration-bearing node events. These are trace-event durations, not isolated kernel timings; overlapping events can make their sum exceed wall-clock latency.

## 3. QCA target architecture

### A. Intake and static analysis
1. Validate ONNX protobuf and external tensor references.
2. Record opset imports, IR version, input/output names, symbolic/static dimensions, dtypes, initializer sizes and graph hashes.
3. Run shape inference as a separate, opt-in derived artifact. Never overwrite the original model.
4. Run ONNX Runtime preprocessing/graph optimization into a new artifact and compare graph hashes, nodes and shapes.
5. Produce operator and tensor compatibility findings for each requested execution provider.

### B. Calibration and dataset intelligence
1. Enforce calibration/validation/test separation and content-leakage checks.
2. Make preprocessing (layout, channel order, resize, scale, mean/std) part of the signed experiment configuration.
3. Report class and slice balance, sample count, image decode errors and calibration representativeness.
4. Support deterministic calibration selection with stable sample IDs and hashes.
5. Warn when calibration and evaluation distributions diverge; do not silently treat a small calibration subset as representative.

### C. Optimization experiment engine
Each candidate is immutable and independently reproducible:
- Candidate ID and parent/source model hash.
- Quantization format, precision, calibration method, per-channel/reduce-range settings.
- Preprocessing and calibration subset hashes.
- ORT/runtime/provider versions and provider options.
- Accuracy, latency distributions, throughput definition, model size and quality-gate outcomes.
- Warnings, unsupported operators, fallback evidence and artifact hashes.

Initial search space: QDQ vs QOperator where supported; MinMax/Entropy/Percentile; signed/unsigned activation and weight choices where supported; per-channel on/off; reduce-range on/off. Use a bounded search budget. Optimize on validation only; preserve test for final confirmation. Do not rank candidates using a single noisy latency sample.

### D. Runtime and deployment validation
1. Benchmark unprofiled runs separately from profiling runs.
2. Capture provider list, actual session providers, device/runtime versions, thread settings and relevant provider options.
3. Report per-node/provider trace evidence with a clear distinction between observed and inferred execution.
4. Add optional TensorRT engine build/benchmark as a separate adapter. Record engine build flags, TensorRT/CUDA versions, GPU architecture and engine hash.
5. Compare CPU, CUDA and TensorRT only under documented, controlled conditions. Never compare numbers from different machines as if they were a controlled experiment.

### E. Evidence and release
Every run should export a machine-readable report, human-readable report, config snapshot, environment manifest, model/dataset hashes, calibration sample IDs and generated artifacts. A deployment recommendation must state target hardware and the exact evidence supporting it.

## 4. Implementation order

1. Stabilize CLI dataset preflight and CI.
2. Add non-destructive ONNX preprocessing artifacts (shape inference and ORT graph optimization), with before/after graph diffs.
3. Add provider capability and fallback reporting.
4. Add bounded accuracy-aware candidate search using validation data, with immutable candidate records and a Pareto frontier (accuracy, latency, size).
5. Add robust repeated benchmarking and bootstrap/paired uncertainty summaries.
6. Add optional NVIDIA Model Optimizer adapter behind dependency/version/capability checks; keep it optional and isolated from the default ORT install.
7. Add TensorRT engine build and measurement as a separate optional deployment adapter.
8. Expand task adapters beyond image classification only after task-specific metrics and dataset contracts exist.
9. Add worker isolation, quotas, cancellation, retention, authentication and deployment hardening before accepting untrusted public uploads.

## 5. Non-goals and engineering rules

- Do not copy upstream implementation code. Use public APIs, documented algorithms and independently written adapters.
- Do not vendor NVIDIA/Intel code or imply affiliation/endorsement.
- Do not silently upgrade ONNX opsets or mutate source models.
- Do not call a heuristic a hardware measurement.
- Do not call a model optimized until the target runtime and target device have been measured.
- Every optional backend must fail with an actionable capability/dependency message and must not break the core ONNX Runtime CPU path.
- Accuracy gates are constraints, not proof of statistical equivalence or safety.

## 6. Primary public references

- NVIDIA Model Optimizer: https://github.com/NVIDIA/Model-Optimizer
- NVIDIA ONNX PTQ example: https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/onnx_ptq
- NVIDIA ONNX quantization guide: https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/guides/_onnx_quantization.rst
- Intel Neural Compressor: https://github.com/intel/neural-compressor
- ONNX Runtime quantization guide: https://onnxruntime.ai/docs/how-to/quantization.html
- ONNX Runtime transformer optimization: https://onnxruntime.ai/docs/performance/transformers-optimization.html
