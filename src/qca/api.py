"""Local FastAPI adapter for QCA audits and report discovery."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from qca.calibration import ImagePreprocessing
from qca.config import AuditConfig
from qca.datasets import DatasetManifest, audit_manifest
from qca.onnx_intake import inspect_onnx_model
from qca.pipeline import run_audit

APP_VERSION = "0.2.0"
DATA_ROOT = Path(
    os.environ.get("QCA_DATA_DIR", Path.home() / ".local" / "share" / "qca")
).expanduser()
MAX_MODEL_BYTES = 1024 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024 * 1024
MAX_ARCHIVE_FILES = 100_000
MAX_ARCHIVE_UNPACKED_BYTES = 8 * 1024 * 1024 * 1024
TERMINAL_STATES = {"completed", "failed"}
POOL = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("QCA_MAX_WORKERS", "1"))))
app = FastAPI(title="QCA Audit API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("QCA_CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class JobSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str
    state: Literal[
        "queued",
        "validating",
        "calibrating",
        "quantizing",
        "evaluating",
        "reporting",
        "completed",
        "failed",
    ]
    progress: int
    created_at: str
    updated_at: str
    message: str
    error: str | None = None
    run_id: str | None = None


class JobRecord:
    def __init__(self, job_id: str, directory: Path):
        now = datetime.now(timezone.utc).isoformat()
        self.snapshot = JobSnapshot(
            job_id=job_id,
            state="queued",
            progress=0,
            created_at=now,
            updated_at=now,
            message="Audit queued",
        )
        self.directory = directory
        self.events: list[dict[str, Any]] = []
        self.condition = threading.Condition()

    def emit(self, state: str, progress: int, message: str, **extra: Any) -> None:
        now = datetime.now(timezone.utc).isoformat()
        event = {
            "job_id": self.snapshot.job_id,
            "state": state,
            "progress": progress,
            "message": message,
            "timestamp": now,
            **extra,
        }
        with self.condition:
            self.snapshot.state = state  # type: ignore[assignment]
            self.snapshot.progress = progress
            self.snapshot.updated_at = now
            self.snapshot.message = message
            if "error" in extra:
                self.snapshot.error = str(extra["error"])
            if "run_id" in extra:
                self.snapshot.run_id = str(extra["run_id"])
            self.events.append(event)
            self.condition.notify_all()


JOBS: dict[str, JobRecord] = {}
MODELS: dict[str, dict[str, Any]] = {}
RUNS: dict[str, Path] = {}
LOCK = threading.RLock()


async def _read_upload(upload: UploadFile, limit: int) -> bytes:
    chunks = []
    total = 0
    while chunk := await upload.read(1024 * 1024):
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"Upload exceeds {limit} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_FILES:
            raise ValueError("Dataset archive contains too many entries")
        if sum(x.file_size for x in entries) > MAX_ARCHIVE_UNPACKED_BYTES:
            raise ValueError("Dataset archive expands beyond configured size limit")
        seen_names: set[str] = set()
        for entry in entries:
            if entry.flag_bits & 1:
                raise ValueError("Encrypted ZIP entries are not supported")
            name = entry.filename
            member = PurePosixPath(name)
            if (
                member.is_absolute()
                or not name
                or not member.parts
                or "\\" in name
                or any(p in {"", ".", ".."} for p in member.parts)
            ):
                raise ValueError(f"Unsafe dataset archive path: {name!r}")
            normalized_name = member.as_posix().rstrip("/")
            if normalized_name in seen_names:
                raise ValueError(f"Duplicate ZIP member path: {normalized_name}")
            seen_names.add(normalized_name)
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symbolic links are not allowed")
            file_type = (entry.external_attr >> 16) & 0o170000
            if file_type not in {0, 0o100000, 0o040000}:
                raise ValueError(f"Unsupported ZIP entry type: {normalized_name}")
            target = (destination / Path(*member.parts)).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Archive path escapes extraction root: {name}") from exc
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)



def _validate_extracted_dataset(manifest_bytes: bytes, dataset_root: Path) -> dict[str, Any]:
    """Validate manifest semantics, archive coverage and decodability of every sample."""
    try:
        raw = json.loads(manifest_bytes)
        manifest = DatasetManifest.model_validate(raw)
    except Exception as exc:
        raise ValueError(f"Invalid dataset manifest: {exc}") from exc
    summary = audit_manifest(manifest, dataset_root)
    referenced: set[str] = set()
    corrupt: list[str] = []
    unsupported: list[str] = []
    from PIL import Image

    for sample in manifest.samples:
        relative = PurePosixPath(sample.path)
        if relative.is_absolute() or "\\" in sample.path or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise ValueError(f"Unsafe sample path: {sample.path}")
        normalized = relative.as_posix()
        referenced.add(normalized)
        image_path = dataset_root.joinpath(*relative.parts)
        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
        }:
            unsupported.append(sample.path)
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                image.convert("RGB").load()
        except Exception:
            corrupt.append(sample.path)
    if unsupported:
        raise ValueError(
            "Unsupported image file extension(s): " + ", ".join(unsupported[:10])
        )
    if corrupt:
        raise ValueError(
            f"Corrupt or undecodable image(s) ({len(corrupt)}): " + ", ".join(corrupt[:10])
        )
    archive_files = {
        path.relative_to(dataset_root).as_posix()
        for path in dataset_root.rglob("*")
        if path.is_file()
    }
    orphan_files = sorted(archive_files - referenced)
    return {
        **summary,
        "referenced_files": len(referenced),
        "archive_files": len(archive_files),
        "orphan_file_count": len(orphan_files),
        "orphan_files_preview": orphan_files[:25],
        "image_validation": "passed",
        "validated_images": len(manifest.samples),
        "warnings": (
            [f"{len(orphan_files)} archive file(s) are not referenced by the manifest."]
            if orphan_files
            else []
        ),
    }


def _validate_dataset_archive(manifest_bytes: bytes, archive_bytes: bytes) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qca-dataset-check-") as temporary:
        root = Path(temporary)
        archive_path = root / "dataset.zip"
        dataset_root = root / "dataset"
        archive_path.write_bytes(archive_bytes)
        _safe_extract_zip(archive_path, dataset_root)
        return _validate_extracted_dataset(manifest_bytes, dataset_root)


def _discover_runs() -> dict[str, Path]:
    found = {}
    for pattern in ("jobs/*/runs/*/audit.json", "runs/*/audit.json"):
        for path in DATA_ROOT.glob(pattern):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                found[str(payload["run_id"])] = path.parent
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return found


def _run_directory(run_id: str) -> Path | None:
    with LOCK:
        cached = RUNS.get(run_id)
    if cached and (cached / "audit.json").is_file():
        return cached
    path = _discover_runs().get(run_id)
    if path:
        with LOCK:
            RUNS[run_id] = path
    return path


def _load_report(run_id: str) -> dict[str, Any]:
    folder = _run_directory(run_id)
    if folder is None:
        raise HTTPException(status_code=404, detail="Run not found")
    path = folder / "audit.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report unavailable")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "qca-api", "version": APP_VERSION}


@app.post("/api/datasets/validate")
async def validate_dataset(
    manifest: Annotated[UploadFile, File()],
    dataset_archive: Annotated[UploadFile, File()],
) -> dict[str, Any]:
    """Preflight a manifest and its ZIP bundle without creating an audit job."""
    if not manifest.filename or Path(manifest.filename).suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="Manifest must be JSON")
    if not dataset_archive.filename or Path(dataset_archive.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Dataset must be ZIP")
    manifest_bytes = await _read_upload(manifest, MAX_MANIFEST_BYTES)
    archive_bytes = await _read_upload(dataset_archive, MAX_ARCHIVE_BYTES)
    try:
        return _validate_dataset_archive(manifest_bytes, archive_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Dataset validation failed: {exc}") from exc


@app.post("/api/models/inspect")
async def inspect_model(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    if not file.filename or Path(file.filename).suffix.lower() != ".onnx":
        raise HTTPException(status_code=400, detail="Upload a .onnx model")
    payload = await _read_upload(file, MAX_MODEL_BYTES)
    model_id = uuid.uuid4().hex
    folder = DATA_ROOT / "models" / model_id
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "model.onnx"
    path.write_bytes(payload)
    try:
        manifest = inspect_onnx_model(path)
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = manifest.model_dump(mode="json")
    result.update(
        {
            "model_id": model_id,
            "filename": Path(file.filename).name,
            "sha256": manifest.model_sha256,
        }
    )
    with LOCK:
        MODELS[model_id] = {"path": path, "directory": folder, "manifest": result}
    return result


@app.get("/api/models/{model_id}/graph")
def get_model_graph(model_id: str) -> dict[str, Any]:
    """Return a bounded, tensor-connected graph derived from the uploaded ONNX model."""
    with LOCK:
        record = MODELS.get(model_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Inspect the ONNX model before requesting its graph",
        )
    try:
        import onnx
        from onnx import helper
        model = onnx.load_model(str(record["path"]), load_external_data=False)
        try:
            model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
        except Exception:
            pass
        graph = model.graph
        tensor_info: dict[str, dict[str, Any]] = {}

        def add_value(value: Any) -> None:
            tensor = value.type.tensor_type
            if not tensor.elem_type:
                return
            shape: list[int | str | None] = []
            for dim in tensor.shape.dim:
                if dim.HasField("dim_value"):
                    shape.append(int(dim.dim_value))
                elif dim.dim_param:
                    shape.append(dim.dim_param)
                else:
                    shape.append(None)
            tensor_info[value.name] = {
                "shape": shape,
                "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
            }

        for value in [*graph.input, *graph.output, *graph.value_info]:
            add_value(value)
        for initializer in graph.initializer:
            tensor_info[initializer.name] = {
                "shape": list(initializer.dims),
                "dtype": onnx.TensorProto.DataType.Name(initializer.data_type),
            }

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        producer: dict[str, str] = {}
        consumer_inputs: list[tuple[str, str]] = []
        max_nodes = 500
        max_edges = 3000

        def tensor_label(name: str) -> str:
            info = tensor_info.get(name, {})
            shape = info.get("shape")
            dtype = info.get("dtype", "unknown")
            shape_text = "×".join(str(x) for x in shape) if shape else "shape unknown"
            return f"{name} · {dtype} · {shape_text}"

        for index, value in enumerate(graph.input):
            if value.name in {item.name for item in graph.initializer}:
                continue
            node_id = f"input-{index}"
            nodes.append({"id": node_id, "type": "qca", "position": {"x": 0, "y": index * 105},
                          "data": {"label": f"INPUT · {value.name}", "kind": "input",
                                   "detail": tensor_label(value.name), "tensor": value.name}})
            producer[value.name] = node_id

        for index, value in enumerate(graph.initializer):
            node_id = f"initializer-{index}"
            nodes.append({"id": node_id, "type": "qca",
                          "position": {"x": 0, "y": (len(nodes) + index) * 90},
                          "data": {"label": f"WEIGHT · {value.name}", "kind": "initializer",
                                   "detail": tensor_label(value.name), "tensor": value.name}})
            producer[value.name] = node_id

        for index, op in enumerate(graph.node[:max_nodes]):
            node_id = f"node-{index}"
            attrs = []
            for attribute in op.attribute[:8]:
                try:
                    value = helper.get_attribute_value(attribute)
                    rendered = str(value)
                    if len(rendered) > 72:
                        rendered = rendered[:69] + "..."
                    attrs.append(f"{attribute.name}={rendered}")
                except Exception:
                    attrs.append(attribute.name)
            outputs = [name for name in op.output if name]
            nodes.append({
                "id": node_id,
                "type": "qca",
                "position": {"x": (index + 1) * 245, "y": (index % 4) * 135},
                "data": {"label": op.name or f"{op.op_type} · {index + 1}",
                         "kind": "operator", "op_type": op.op_type,
                         "detail": " · ".join(attrs) if attrs else "ONNX operator",
                         "inputs": [name for name in op.input if name],
                         "outputs": outputs,
                         "attributes": attrs},
            })
            for output in outputs:
                producer[output] = node_id
            for input_name in op.input:
                if input_name:
                    consumer_inputs.append((node_id, input_name))

        for index, (target, tensor_name) in enumerate(consumer_inputs):
            source = producer.get(tensor_name)
            if source and source != target and len(edges) < max_edges:
                edges.append({
                    "id": f"edge-{index}", "source": source, "target": target,
                    "label": tensor_name, "type": "smoothstep", "animated": False,
                    "data": tensor_info.get(tensor_name, {}),
                })

        truncated = len(graph.node) > max_nodes or len(consumer_inputs) > max_edges
        return {
            "model_id": model_id, "graph_name": graph.name,
            "nodes": nodes, "edges": edges, "tensor_count": len(tensor_info),
            "operator_count": len(graph.node), "truncated": truncated,
            "tensor_metadata": tensor_info,
        }
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unable to build ONNX graph: {exc}") from exc


@app.post("/api/jobs", status_code=202)
async def create_job(
    model_id: Annotated[str, Form()],
    manifest: Annotated[UploadFile, File()],
    dataset_archive: Annotated[UploadFile, File()],
    config_json: Annotated[str, Form()],
) -> dict[str, Any]:
    with LOCK:
        model = MODELS.get(model_id)
    if model is None:
        raise HTTPException(
            status_code=404, detail="Inspect the ONNX model before starting an audit"
        )
    if not manifest.filename or Path(manifest.filename).suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="Manifest must be JSON")
    if not dataset_archive.filename or Path(dataset_archive.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Dataset must be ZIP")
    try:
        config = json.loads(config_json)
        if not isinstance(config, dict):
            raise ValueError("Expected JSON object")
        AuditConfig.model_validate(config)
        ImagePreprocessing.model_validate(config.get("preprocessing", {}))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audit config: {exc}") from exc
    manifest_bytes = await _read_upload(manifest, MAX_MANIFEST_BYTES)
    archive_bytes = await _read_upload(dataset_archive, MAX_ARCHIVE_BYTES)
    try:
        json.loads(manifest_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Manifest is not valid JSON") from exc
    job_id = uuid.uuid4().hex
    folder = DATA_ROOT / "jobs" / job_id
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(model["path"], folder / "model.onnx")
    (folder / "manifest.json").write_bytes(manifest_bytes)
    archive = folder / "dataset.zip"
    archive.write_bytes(archive_bytes)
    try:
        _safe_extract_zip(archive, folder / "dataset")
        dataset_summary = _validate_extracted_dataset(
            manifest_bytes, folder / "dataset"
        )
        if not dataset_summary["split_counts"].get("calibration"):
            raise ValueError("Manifest must contain calibration samples")
        if not dataset_summary["split_counts"].get("validation") and not dataset_summary[
            "split_counts"
        ].get("test"):
            raise ValueError("Manifest must contain validation or test samples")
        parsed_manifest = DatasetManifest.model_validate(json.loads(manifest_bytes))
        evaluation_split = str(config.get("evaluation_split", "validation"))
        evaluation_samples = [
            sample for sample in parsed_manifest.samples if sample.split == evaluation_split
        ]
        if not evaluation_samples:
            raise ValueError(f"Manifest has no samples in evaluation split {evaluation_split!r}")
        if any(sample.label is None for sample in evaluation_samples):
            raise ValueError(f"Every {evaluation_split} sample must have a class-index label")
        for sample in evaluation_samples:
            try:
                label_index = int(str(sample.label))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Evaluation label for sample {sample.sample_id!r} must be an "
                    "integer class index"
                ) from exc
            if label_index < 0:
                raise ValueError(
                    f"Evaluation label for sample {sample.sample_id!r} cannot be negative"
                )
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Invalid dataset bundle: {exc}") from exc
    archive.unlink(missing_ok=True)
    job = JobRecord(job_id, folder)
    with LOCK:
        JOBS[job_id] = job
    POOL.submit(_run_job, job, config)
    return job.snapshot.model_dump()


def _run_job(job: JobRecord, data: dict[str, Any]) -> None:
    try:
        job.emit("validating", 2, "Preparing isolated audit workspace")
        config_path = job.directory / "audit.yaml"
        model_path = job.directory / "model.onnx"
        manifest_path = job.directory / "manifest.json"
        dataset = job.directory / "dataset"
        raw = dict(data)
        raw.update(
            {
                "model_path": model_path.name,
                "dataset_manifest": manifest_path.name,
                "dataset_root": dataset.name,
                "output_dir": "runs",
            }
        )
        config = AuditConfig.model_validate(raw)
        # run_audit resolves all inputs relative to this file and requires it to exist.
        # JSON is a valid YAML document, so persist the exact submitted configuration.
        config_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        report_path = run_audit(config, config_path, progress_callback=job.emit)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        run_id = str(report.get("run_id", report_path.parent.name))
        with LOCK:
            RUNS[run_id] = report_path.parent
        job.emit(
            "completed",
            100,
            "Audit completed",
            run_id=run_id,
            report_json=f"/api/runs/{run_id}/report.json",
            report_html=f"/api/runs/{run_id}/report.html",
        )
    except Exception as exc:
        job.emit("failed", 100, "Audit failed", error=f"{type(exc).__name__}: {exc}")


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with LOCK:
        values = sorted(JOBS.values(), key=lambda x: x.snapshot.created_at, reverse=True)
    return [x.snapshot.model_dump() for x in values]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.snapshot.model_dump()


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    with LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    async def stream():
        cursor = 0
        while True:
            with job.condition:
                batch = job.events[cursor:]
                cursor = len(job.events)
                finished = job.snapshot.state in TERMINAL_STATES and cursor >= len(job.events)
            for event in batch:
                yield f"event: qca-job\ndata: {json.dumps(event, separators=(',', ':'))}\n\n"
            if finished:
                break
            if not batch:
                yield ": keep-alive\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    rows = []
    for run_id, folder in _discover_runs().items():
        try:
            p = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "run_id": run_id,
                    "created_at": p.get("created_at"),
                    "status": p.get("status", "incomplete"),
                    "model": p.get("model", {}),
                    "environment": p.get("environment", {}),
                    "datasets": p.get("datasets", {}),
                    "metrics": p.get("metrics", {}),
                    "gates": p.get("gates", []),
                    "warnings": p.get("warnings", []),
                    "diagnostics": p.get("diagnostics", {}),
                }
            )
        except (OSError, ValueError, TypeError):
            continue
    return sorted(rows, key=lambda row: str(row.get("created_at") or ""), reverse=True)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    return _load_report(run_id)


@app.get("/api/runs/{run_id}/report.json")
def download_json_report(run_id: str) -> FileResponse:
    folder = _run_directory(run_id)
    if folder is None or not (folder / "audit.json").is_file():
        raise HTTPException(status_code=404, detail="JSON report not found")
    return FileResponse(
        folder / "audit.json", filename=f"qca-{run_id}-audit.json", media_type="application/json"
    )


@app.get("/api/runs/{run_id}/report.html")
def download_html_report(run_id: str) -> FileResponse:
    folder = _run_directory(run_id)
    if folder is None or not (folder / "audit.html").is_file():
        raise HTTPException(status_code=404, detail="HTML report not found")
    return FileResponse(
        folder / "audit.html", filename=f"qca-{run_id}-audit.html", media_type="text/html"
    )


def serve() -> None:
    import uvicorn

    uvicorn.run(
        "qca.api:app",
        host=os.environ.get("QCA_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("QCA_API_PORT", "8000")),
        reload=False,
    )
