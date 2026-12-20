<div align="center">

<img src="docs/assets/hero-3d.svg" alt="QCA — animated 3D quantization pipeline" width="100%" />

# Quantization Calibration Audit

### Ship INT8 models with evidence, not vibes.

[![CI](https://github.com/darshan-stack/Quantization-Calibration-Audit/actions/workflows/ci.yml/badge.svg)](https://github.com/darshan-stack/Quantization-Calibration-Audit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.18%2B-0078D4?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=111111)](https://react.dev/)

**QCA is a reproducible, evidence-first auditing toolkit for ONNX post-training quantization (PTQ).**  
It converts an FP32 ONNX classifier to INT8, evaluates both models on the same samples and preprocessing, profiles what changed, and gates the result with confidence intervals, paired statistics and machine-readable regression checks.

<p>
<a href="#-quick-start"><b>Quick Start</b></a> ·
<a href="#-cli-reference"><b>CLI Reference</b></a> ·
<a href="#-baseline-registry--regression-gates"><b>Baseline Gates</b></a> ·
<a href="#-web-laboratory"><b>Web Lab</b></a> ·
<a href="docs/"><b>Documentation</b></a>
</p>

</div>

---

## 🔁 How QCA Works

<img src="docs/assets/pipeline-3d.svg" alt="Animated QCA pipeline: Intake → Dataset → Calibrate → Static PTQ → Paired Eval → Gates → Reports" width="100%" />

Every stage is **deterministic and auditable**. The same config, model hash, dataset manifest hash, preprocessing fingerprint and sample ordering are recorded so a result can be reproduced and compared later.

| Stage | What QCA checks or produces |
|---|---|
| **Model intake** | SHA-256 model hash, ONNX opset validation, input/output contract inspection, optional non-destructive preprocessing and opset conversion |
| **Dataset audit** | Manifest schema, file existence, checksum integrity, split leakage, class coverage and label validity |
| **Calibration** | Deterministic calibration sample selection with coverage and representativeness analysis |
| **Static PTQ** | ONNX Runtime static quantization — `QDQ` or `QOperator`, `MinMax` / `Entropy` / `Percentile`, per-channel, `QUInt8`/`QInt8` |
| **Paired evaluation** | Identical preprocessing and sample order for FP32 and INT8; nearest-rank latency percentiles; paired accuracy comparison |
| **Statistics** | Wilson 95% confidence intervals on overall and per-slice accuracy; exact McNemar pair analysis; per-slice sample counts |
| **Quality gates** | Configurable max accuracy drop and optional latency gates with explicit `PASS` / `FAIL` decisions |
| **Reports** | `audit.json`, standalone `audit.html`, config snapshot, quantized model, baseline registry and CI gate JSON |

---

## ✨ Why QCA?

- **Reproducible by construction** — hashes, config snapshots, paired sample ordering and environment fingerprints travel with every result.
- **Statistically honest** — Wilson confidence intervals and exact McNemar tests instead of single-number accuracy claims.
- **Hardware-aware profiling** — process RSS/VMS, system memory, CPU topology, execution providers and optional ONNX Runtime profiling traces.
- **Provider-placement evidence** — distinguishes available and session-registered providers from node providers actually observed in optional ONNX Runtime traces; no execution claims are inferred when profiling is disabled.
- **Regression gates built in** — register a baseline, compare a candidate run, export a CI-ready gate decision.
- **Bounded PTQ search** — validation-only candidate search that never tunes on the test split.
- **Debugging tools included** — instrumented FP32/INT8 graph comparison and activation diffing to find where quantization loss starts.
- **Detection support** — YOLOv8 raw-output ONNX adapter, COCO annotation validation and FP32-vs-INT8 detection pair evaluation.
- **Interactive web laboratory** — a React + Vite dashboard for exploring runs, graphs, metrics and logs.

---

## 📦 Requirements

| Requirement | Version | Notes |
|---|---|---|
| **Python** | 3.11 – 3.12 | CI tests both supported versions |
| **OS** | Linux, macOS or Windows | Wheels available for ONNX Runtime on all three |
| **Package manager** | `pip` ≥ 23 or [`uv`](https://docs.astral.sh/uv/) | `uv` is used in CI |
| **ONNX Runtime** | ≥ 1.18 | CPU execution provider by default; other EPs supported by ORT |
| **ONNX** | ≥ 1.16 | Installed via the `onnx` extra |
| **Pillow** | ≥ 13.0.0 | Image loading and preprocessing |
| **Node.js + npm** | Node 20+ / npm 10+ | **Only for the experimental web laboratory** (`apps/web`) |
| **Disk** | ~0.5 GB+ | Virtualenv, models, datasets and run artifacts |

### Optional extras

| Extra | Installs | When you need it |
|---|---|---|
| *(core)* | Pydantic, NumPy, PyYAML, psutil | Config validation and core types |
| `onnx` | `onnx`, `onnxruntime`, `Pillow` | Quantization, evaluation and model tooling |
| `api` | `fastapi`, `uvicorn[standard]`, `python-multipart` | REST API and web laboratory backend |
| `dev` | `pytest`, `pytest-cov`, `ruff`, `mypy`, `httpx2` | Tests, linting and type checking |
| `accelerator` | `pynvml` | Optional NVML memory/power profiling for CUDA-class providers |

Pinned direct dependencies are also available in [`requirements.lock`](requirements.lock) (and [`requirements.txt`](requirements.txt)).

---

## 🚀 Quick Start

<img src="docs/assets/terminal-demo.svg" alt="Animated terminal demo of qca validate-model and qca audit" width="100%" />

### 1 · Clone and install

```bash
git clone https://github.com/darshan-stack/Quantization-Calibration-Audit.git
cd Quantization-Calibration-Audit

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -e ".[onnx,api,dev]"
qca --help
```

<details>
<summary><b>Prefer uv?</b></summary>

```bash
uv sync --extra onnx --extra dev --extra api
uv run qca --help
```

</details>

### 2 · Prepare a config and dataset

Start from [`configs/audit.example.yaml`](configs/audit.example.yaml). Paths in the YAML are resolved **relative to the YAML file**:

```yaml
project_name: MobileNetV2 INT8 Calibration Audit

model_path: ../examples/models/mobilenetv2.onnx
dataset_manifest: ../examples/dataset/manifest.json
dataset_root: ../examples/dataset
output_dir: ../runs

max_accuracy_drop_pp: 1.0
warmup_runs: 5
benchmark_runs: 30
calibration_samples: 125
activation_debug_samples: 0
enable_runtime_profiling: false
seed: 42

quant_format: QDQ              # QDQ | QOperator
activation_type: QUInt8        # QUInt8 | QInt8
weight_type: QInt8
calibration_method: Entropy    # MinMax | Entropy | Percentile
per_channel: true
reduce_range: false

execution_provider: CPUExecutionProvider
evaluation_split: validation

preprocessing:
  input_name: data
  height: 224
  width: 224
  layout: NCHW
  color_order: RGB
  scale: 0.00392156862745098
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  interpolation: bilinear
  resize_mode: shortest_edge_center_crop
  shortest_edge: 256
```

### 3 · Preflight, then audit

```bash
# 1. Validate config, model contract and dataset before spending compute
qca validate-config configs/audit.example.yaml
qca validate-model  configs/audit.example.yaml

# 2. Run the complete FP32 → INT8 audit
qca audit configs/audit.example.yaml
```

A completed run writes to `runs/<timestamp>-<run-id>/`:

| Artifact | Description |
|---|---|
| `audit.json` | Full experiment report: metrics, slices, CIs, gates, provenance, runtime profile |
| `audit.html` | Self-contained human-readable report |
| `config.snapshot.yaml` | Exact configuration used for the run |
| `model.int8.onnx` | Quantized model artifact |

> **Real-world note:** On a default MinMax configuration a model can legitimately show a large accuracy drop and a `FAIL` gate. That is the tool working correctly — tune calibration method, per-channel settings or quantization scheme before shipping.

**Reproducible smoke fixture:** `configs/audit.fixture.yaml` runs the full pipeline on the tracked
[`fixtures/example`](fixtures/example) model and dataset. Regenerate it with
`python scripts/generate_example_fixture.py`; its synthetic contents are CC0-1.0 licensed.

---

## 🧭 CLI Reference

```text
qca <command> [options]
```

| Command | Purpose | Example |
|---|---|---|
| `validate-config` | Validate an experiment YAML | `qca validate-config configs/audit.example.yaml` |
| `validate-dataset` | Check manifest, files, splits and labels | `qca validate-dataset configs/audit.example.yaml` |
| `inspect-model` | Describe ONNX inputs, outputs and ops | `qca inspect-model examples/models/mobilenetv2.onnx` |
| `preprocess-model` | Create shape-inferred / ORT-optimized artifacts | `qca preprocess-model model.onnx --output-dir runs/preprocessed` |
| `validate-model` | Preflight classifier I/O, preprocessing and labels | `qca validate-model configs/audit.example.yaml` |
| `audit` | Run the full classification audit | `qca audit configs/audit.example.yaml` |
| `optimize` | Bounded validation-only PTQ candidate search | `qca optimize configs/audit.example.yaml --output-dir runs/search --max-candidates 3` |
| `debug-quantization` | Instrument graphs or diff FP32/INT8 activations | `qca debug-quantization fp32.onnx int8.onnx --output-dir runs/debug --sample-limit 8` |
| `validate-detection-dataset` | Validate COCO-style detection annotations and images | `qca validate-detection-dataset annotations.json --image-root images` |
| `evaluate-detection-pair` | Compare FP32 and INT8 YOLOv8 raw ONNX models (`--match-policy greedy\|optimal`) | `qca evaluate-detection-pair fp32.onnx int8.onnx annotations.json --image-root images --layout BCN --category-ids 0 --input-width 640 --input-height 640` |
| `baseline register` | Register an audit report as a baseline | `qca baseline register runs/<id>/audit.json --name mobv2-prod` |
| `baseline list` | List registered baselines | `qca baseline list` |
| `baseline compare` | Gate a candidate report against a baseline | `qca baseline compare runs/<id>/audit.json --output gate.json` |
| `baseline delete` | Remove a registered baseline | `qca baseline delete <key>` |

Run `qca <command> --help` for the full flag list.

---

## 📉 Baseline Registry & Regression Gates

Baselines are keyed by a versioned SHA-256 fingerprint over the model hash, dataset manifest hash, preprocessing fingerprint, requested and active execution providers, thread settings, quantization configuration, ONNX Runtime / Python / NumPy versions, and the recorded host fingerprint (platform, OS release, CPU architecture / processor metadata and logical CPU count). This prevents automatic comparisons across materially different recorded runtimes or hosts. Host metadata is descriptive—not proof of identical hardware, accelerator model, power limits or execution behavior. The key format is validated before registry file access. Existing baselines created with the previous key scheme will not auto-match; register them again under the new version.

```bash
# Register the approved run
qca baseline register runs/<run-id>/audit.json --name mobilenetv2-int8-v1

# Inspect the registry (default: ~/.local/share/qca/baselines)
qca baseline list

# Compare a new candidate against its matching baseline
qca baseline compare runs/<new-run-id>/audit.json \
  --accuracy-threshold-pp 1.0 \
  --latency-threshold-pct 5.0 \
  --output gate.json

# Inspect the CI gate decision
cat gate.json
```

The comparison JSON contains `accuracy`, `latency`, `model_size`, `overall_passed` and `ci_gate_decision` (`PASS` / `FAIL`). Override the registry location with `QCA_BASELINE_REGISTRY=/path/to/dir`. Missing metrics fail closed; an unmeasured gate is never treated as passing.

---

## 🧪 What an Audit Measures

| Area | Details |
|---|---|
| **Accuracy** | FP32 vs INT8 top-1, accuracy drop in percentage points, per-slice breakdowns |
| **Uncertainty** | Wilson 95% confidence interval on overall and per-slice accuracy |
| **Paired analysis** | Exact McNemar test over identically ordered samples |
| **Latency** | Nearest-rank p50 / p95 / p99, mean and sample counts for both models |
| **Model footprint** | Serialized FP32 vs INT8 size and reduction percentage |
| **Runtime profile** | Process RSS/VMS, system memory, CPU topology, platform, active/available providers; optional ORT trace event summary; NVML accelerator memory/power when a CUDA-class provider is active (otherwise `not_applicable`) |
| **Quality gates** | Accuracy-drop gate (always) and optional latency gate, with explicit pass/fail state; slices below `min_slice_samples` are flagged, not gated |
| **Segmentation metrics** | `qca.segmentation_evaluation`: polygon rasterization, mask IoU and mask mAP for decoded masks |
| **Provenance** | Model, dataset and preprocessing hashes; config snapshot; sample ordering; environment fingerprint |

### Debugging a quality drop

Use `debug-quantization` to find where loss begins:

```bash
qca debug-quantization fp32.onnx int8.onnx --output-dir runs/debug --sample-limit 8
```

You can create an instrumented copy of each graph with ONNX Runtime quantization debug artifacts and compare intermediate activations tensor by tensor. See [`docs/quantization-debugging.md`](docs/quantization-debugging.md) for the full workflow.

### Bounded PTQ search

`qca optimize` evaluates a bounded set of candidate quantization configurations **only on the validation split**, ranks them, and writes a search report. It never tunes on the test split and does not modify the source model.

---

## 🌐 Web Laboratory

The experimental UI lives in [`apps/web`](apps/web) (React 19 + TypeScript + Vite 6 + Tailwind 4, with `@xyflow/react`, Recharts and Motion).

```bash
# Terminal 1 — FastAPI backend (default http://127.0.0.1:8000)
qca-api

# Terminal 2 — React dev server
cd apps/web
npm install
npm run dev
```

| Variable | Default | Purpose |
|---|---|---|
| `QCA_API_HOST` | `127.0.0.1` | API bind host |
| `QCA_API_PORT` | `8000` | API bind port |

Production build:

```bash
cd apps/web
npm run build
```

The laboratory API exposes run submission, job progress/events, graph inspection, report download and model upload endpoints. The web lab is **experimental**; the CLI remains the source of truth for audit results.

---

## 🐍 Python API

```python
from pathlib import Path

from qca.baseline import BaselineRegistry
from qca.config import load_config
from qca.contracts import ExperimentReport
from qca.pipeline import run_audit

config_path = Path("configs/audit.example.yaml")
config = load_config(config_path)

run_dir = run_audit(config, config_path)
print(f"Report written to: {run_dir}")

report = ExperimentReport.model_validate_json(
    (run_dir / "audit.json").read_text(encoding="utf-8")
)
registry = BaselineRegistry(Path.home() / ".local/share/qca/baselines")
registry.register_baseline(report, name="mobilenetv2-int8-v1")
```

---

## 📁 Project Structure

```text
Quantization-Calibration-Audit/
├── apps/web/                  # Experimental React + Vite laboratory
├── benchmarks/                # Benchmark helpers
├── configs/                   # Auditable YAML experiment configs
├── docs/                      # Architecture, contracts, metrics and workflows
│   └── assets/                # Animated 3D SVG artwork used in this README
├── examples/                  # Local sample model/dataset (gitignored)
├── fixtures/example/          # Tracked reproducible CC0-1.0 smoke fixture
├── scripts/generate_sbom.py   # CycloneDX 1.5 SBOM generator
├── scripts/generate_example_fixture.py  # Rebuild the tracked fixture
├── src/qca/
│   ├── cli.py                 # `qca` command-line interface
│   ├── pipeline.py            # End-to-end audit orchestration
│   ├── evaluation.py          # Paired classification evaluation + profiling
│   ├── detection_*.py         # YOLOv8 detection runner and metrics
│   ├── segmentation_evaluation.py  # Mask/polygon IoU and mask mAP
│   ├── quantization.py        # Static PTQ via ONNX Runtime
│   ├── calibration.py         # Deterministic calibration selection
│   ├── optimization_search.py # Bounded validation-only PTQ search
│   ├── baseline.py            # Baseline registry and regression gates
│   ├── api.py                 # FastAPI backend for the web lab
│   ├── config.py              # Strict Pydantic configuration contracts
│   └── fixtures.py            # Deterministic integration-test fixture
├── tests/                     # Unit and end-to-end integration tests
├── .github/workflows/ci.yml   # Test (3.11–3.12), lint and build CI
├── pyproject.toml
├── requirements.lock
└── LICENSE                    # MIT
```

---

## 🛠️ Development & Testing

```bash
# Install with all extras
pip install -e ".[onnx,api,dev]"

# Tests (plugin autoload disabled for deterministic isolated runs)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q

# Lint and type checks
ruff check .
mypy src/qca --ignore-missing-imports

# CycloneDX 1.5 software bill of materials
python scripts/generate_sbom.py --output sbom.cdx.json
```

CI runs on every push and pull request: **tests** on Python 3.11 and 3.12, **lint** (ruff + mypy), **security** (SBOM generation/upload + `pip-audit` on `requirements.txt`) and **build** (`uv build` artifact upload).

---

## 🎯 Scope & Measurement Caveats

QCA is intentionally honest about what it can and cannot prove:

- **Classification is the primary supported task.** Detection is supported for the declared YOLOv8 raw ONNX contract with confidence-ranked greedy matching, single-threshold AP and QCA COCO-style multi-IoU AP (not full COCOeval parity). Segmentation metrics accept decoded masks or polygons; model-specific segmentation decoding is not implemented.
- **Latency is environment-specific.** Numbers reflect the host, provider, thread settings and model used. Do not compare latency across different hardware or runtime versions; compare only against a baseline captured in the same environment.
- **No fabricated power or accelerator-memory claims.** Runtime profiling reports process/host memory and CPU topology. Accelerator power and device memory are reported only when actually measured through NVML (`qca[accelerator]`) on a CUDA-class provider; otherwise the status is `not_applicable` or `unavailable`.
- **Confidence intervals depend on sample size.** Wilson intervals widen for small slices; always read the interval and the slice sample count together.
- **Default PTQ can hurt accuracy.** A `FAIL` gate on a default MinMax configuration is a valid finding — it means calibration method, per-channel settings or activation scheme should be tuned before shipping.

See [`docs/ENGINEERING_REFERENCE.md`](docs/ENGINEERING_REFERENCE.md), [`docs/end-to-end-workflow.md`](docs/end-to-end-workflow.md) and [`docs/production-roadmap.md`](docs/production-roadmap.md) for deeper detail.

---

## 📚 Documentation

| Document | Topic |
|---|---|
| [`docs/end-to-end-workflow.md`](docs/end-to-end-workflow.md) | Complete workflow from ONNX intake to report |
| [`docs/architecture.md`](docs/architecture.md) | Module boundaries and data flow |
| [`docs/onnx-model-intake.md`](docs/onnx-model-intake.md) | Model validation and preprocessing |
| [`docs/model-validation-contract.md`](docs/model-validation-contract.md) | Classifier I/O and preprocessing contract |
| [`docs/calibration-data-pipeline.md`](docs/calibration-data-pipeline.md) | Deterministic calibration and representativeness |
| [`docs/quantization-intelligence.md`](docs/quantization-intelligence.md) | Graph analysis and optimization search |
| [`docs/quantization-debugging.md`](docs/quantization-debugging.md) | Loss diagnostics and activation diffing |
| [`docs/runtime-profiling.md`](docs/runtime-profiling.md) | Host profiling and ORT traces |
| [`docs/yolov8-onnx-adapter.md`](docs/yolov8-onnx-adapter.md) | YOLOv8 ONNX adapter |
| [`docs/yolov8-onnx-detection-runner.md`](docs/yolov8-onnx-detection-runner.md) | Detection runner and metrics |
| [`docs/detection-metrics.md`](docs/detection-metrics.md) | Detection metric definitions and matching policies |
| [`docs/segmentation-metrics.md`](docs/segmentation-metrics.md) | Segmentation mask/polygon metrics |
| [`docs/coco-detection-dataset.md`](docs/coco-detection-dataset.md) | COCO dataset layout |
| [`docs/production-roadmap.md`](docs/production-roadmap.md) | Remaining work and scope boundaries |

---

## 🤝 Contributing

1. Fork the repository and create a feature branch.
2. Keep changes deterministic and add tests for new behavior.
3. Run `ruff check .`, `mypy src/qca --ignore-missing-imports` and `pytest` before opening a pull request.
4. Update the relevant document under `docs/` when contracts, metrics or CLI behavior change.

---

## 📄 License

Released under the [MIT License](LICENSE). The generated synthetic fixture under
[`fixtures/example`](fixtures/example) is dedicated to the public domain under CC0-1.0.

<div align="center">

<img src="docs/assets/hero-3d.svg" alt="QCA 3D hero" width="70%" />

**Quantization Calibration Audit — measure the trade-off, prove the result, gate the release.**

</div>
