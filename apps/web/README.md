# QCA Experimental ML Laboratory UI

React + TypeScript + Vite workspace for inspecting ONNX models and running the QCA classification audit through the FastAPI service.

## Run locally

Terminal 1 — install and start the API from the repository root:

```bash
python -m pip install -e ".[dev,onnx,api]"
qca-api
```

Terminal 2 — start the frontend:

```bash
cd apps/web
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to `http://127.0.0.1:8000`.

## Run an audit from the UI

1. Choose an ONNX `.onnx` file and select **Inspect model**. The service runs ONNX checker/intake and returns graph-level metadata (hash, opsets, node count, operator counts, inputs and outputs). The Model Explorer then requests the actual ONNX computation graph, including input/initializer nodes, operator nodes, tensor connections and inferred intermediate tensor metadata.
2. Choose a dataset manifest JSON and a ZIP archive containing the image files referenced by each manifest sample's relative `path`.
3. In **Datasets**, run the full archive preflight. It validates manifest schema, unique sample IDs and paths, split leakage by file hash, referenced-file coverage, image decoding, duplicate content and unreferenced archive files. The API repeats this validation before accepting an audit job.
4. Adjust the editable audit settings: calibration sample count, QDQ/QOperator, MinMax/Entropy/Percentile, activation and weight signedness, evaluation split, warmup/benchmark iterations, accuracy-drop gate, per-channel and reduced-range options. Defaults are 256 calibration samples, seed 0, QDQ, MinMax, per-channel, CPUExecutionProvider, validation split, 10 warmups and 100 timed runs.
4. Select **Start audit**. The UI sends the chosen settings to the API; backend `AuditConfig` validates the values before execution.
5. Watch stage events in Session Output. On completion, use the JSON and HTML report links.

Manifest sample paths are relative to the extracted ZIP root. A minimal manifest structure is:

```json
{
  "dataset_name": "my-image-classification-data",
  "samples": [
    {"sample_id": "cal-001", "path": "images/a.jpg", "split": "calibration", "label": "0"},
    {"sample_id": "val-001", "path": "images/b.jpg", "split": "validation", "label": "0"}
  ]
}
```

Use distinct, non-overlapping calibration and validation/test records. Labels must be integer class indices matching the model output. The preprocessing editor exposes input tensor name, image dimensions, NCHW/NHWC layout, RGB/BGR order, scale, per-channel mean/std and resize interpolation. Dimensions and input name are initialized from ONNX metadata when possible. Verify all values against the model training/export contract.

## API endpoints

- `GET /api/health`
- `POST /api/datasets/validate` — multipart manifest JSON + dataset ZIP preflight, including image decoding and archive coverage
- `POST /api/models/inspect` — multipart ONNX upload and inspection
- `GET /api/models/{model_id}/graph` — ONNX operators, tensor edges and inferred tensor metadata (bounded to 500 operators / 3,000 edges)
- `POST /api/jobs` — multipart model ID, manifest JSON, dataset ZIP and config JSON
- `GET /api/jobs` and `GET /api/jobs/{id}` — in-memory job state
- `GET /api/jobs/{id}/events` — Server-Sent Events
- `GET /api/runs/{id}` — audit JSON
- `GET /api/runs/{id}/report.json` and `/report.html` — report downloads

## Current limitations

- The evaluator remains single-input image classification; detection/segmentation are not implemented.
- The current API stores job/model registries in process memory. Restarting the API loses lookup state; this is a local development service, not a multi-user production deployment.
- The API has upload and ZIP extraction bounds, but does not yet implement authentication, persistent job storage, distributed workers, cancellation, quotas or retention policies. Do not expose it directly to the public internet.
- Only standalone ONNX files are accepted by the initial upload flow; external tensor payloads are not bundled.
- The evaluator remains single-input image classification. The preprocessing controls cover the current RGB/BGR image contract; arbitrary multi-input, grayscale, video and detection pipelines need dedicated adapters.

## Open-source components

- `@xyflow/react` (MIT): graph/workflow canvas, from https://github.com/xyflow/xyflow
- `motion` (MIT): UI transitions and layout animations, from https://github.com/motiondivision/motion
- `recharts` (MIT): chart primitives, from https://github.com/recharts/recharts
- Lucide React (ISC): icon set, from https://github.com/lucide-icons/lucide

A browser terminal such as xterm.js should be added only when a secure server-side PTY or controlled command API exists. Never expose arbitrary host shell access from the browser.


## Benchmark workspace

The Benchmarks page reads only completed audit reports. It compares FP32 and INT8 P50/P95/P99 latency, top-1 accuracy, throughput and latency dispersion, and lists run history with model fingerprints, active execution providers and evaluation sample counts. Use **Export CSV** to download the available report measurements.

Throughput is calculated from mean single-invocation model-call latency. Latency excludes preprocessing and is specific to the recorded runtime and host. Compare runs only when model, dataset, provider, host and thread settings are controlled; the report does not certify target-device performance.
