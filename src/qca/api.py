"""FastAPI adapter for running QCA audits from the laboratory UI.

The service accepts bounded file uploads, isolates each run in its own workspace,
executes the existing QCA pipeline in a worker thread, and streams state/log events.
It never exposes a host shell or accepts arbitrary filesystem paths from clients.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from qca.config import AuditConfig
from qca.onnx_intake import inspect_onnx_model
from qca.pipeline import run_audit

APP_VERSION = "0.1.0"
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
        "queued", "validating", "calibrating", "quantizing", "evaluating",
        "reporting", "completed", "failed",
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
            job_id=job_id, state="queued", progress=0, created_at=now,
            updated_at=now, message="Audit queued",
        )
        self.directory = directory
        self.events: list[dict[str, Any]] = []
        self.condition = threading.Condition()

    def emit(self, state: str, progress: int, message: str, **extra: Any) -> None:
        now = datetime.now(timezone.utc).isoformat()
        data = {
            "job_id": self.snapshot.job_id, "state": state, "progress": progress,
            "message": message, "timestamp": now, **extra,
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
            self.events.append(data)
            self.condition.notify_all()


JOBS: dict[str, JobRecord] = {}
MODELS: dict[str, dict[str, Any]] = {}
LOCK = threading.RLock()


async def _read_upload(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(1024 * 1024):
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"Upload exceeds {limit} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Extract only regular files whose normalized paths remain inside destination."""
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_FILES:
            raise ValueError("Dataset archive contains too many entries")
        if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_UNPACKED_BYTES:
            raise ValueError("Dataset archive expands beyond the configured size limit")
        for entry in entries:
            if entry.flag_bits & 0x1:
                raise ValueError("Encrypted dataset archive entries are not supported")
            name = entry.filename
            member = PurePosixPath(name)
            if member.is_absolute() or not name or "\\" in name:
                raise ValueError(f"Unsafe dataset archive path: {name!r}")
            if any(part in {"", ".", ".."} for part in member.parts):
                raise ValueError(f"Unsafe dataset archive path: {name!r}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symbolic links are not allowed in dataset archives")
            target = (destination / Path(*member.parts)).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Dataset archive path escapes extraction root: {name}") from exc
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _run_job(job: JobRecord, config_data: dict[str, Any]) -> None:
    try:
        job.emit("validating", 2, "Preparing isolated audit workspace")
        config_path = job.directory / "audit.yaml"
        model_path = job.directory / "model.onnx"
        manifest_path = job.directory / "manifest.json"
        dataset_root = job.directory / "dataset"
        raw = dict(config_data)
        raw.update({
            "model_path": model_path.name,
            "dataset_manifest": manifest_path.name,
            "dataset_root": dataset_root.name,
            "output_dir": "runs",
        })
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        config = AuditConfig.model_validate(raw)

        # The audit pipeline is synchronous. Its existing public API is run in a
        # bounded worker pool; the API does not duplicate or fork the QCA engine.
        report_path = run_audit(config, config_path, progress_callback=job.emit)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        run_id = str(report.get("run_id", report_path.parent.name))
        job.emit(
            "completed", 100, "Audit completed",
            run_id=run_id,
            report_json=f"/api/runs/{run_id}/report.json",
            report_html=f"/api/runs/{run_id}/report.html",
        )
        with LOCK:
            RUNS[run_id] = report_path.parent
    except Exception as exc:
        job.emit("failed", 100, "Audit failed", error=f"{type(exc).__name__}: {exc}")


RUNS: dict[str, Path] = {}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "qca-api", "version": APP_VERSION}


@app.post("/api/models/inspect")
async def inspect_model(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    if not file.filename or Path(file.filename).suffix.lower() != ".onnx":
        raise HTTPException(status_code=400, detail="Upload a .onnx model")
    payload = await _read_upload(file, MAX_MODEL_BYTES)
    model_id = uuid.uuid4().hex
    model_dir = DATA_ROOT / "models" / model_id
    model_dir.mkdir(parents=True, exist_ok=False)
    model_path = model_dir / "model.onnx"
    model_path.write_bytes(payload)
    try:
        manifest = inspect_onnx_model(model_path)
    except Exception as exc:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response = manifest.model_dump(mode="json")
    response.update({"model_id": model_id, "filename": Path(file.filename).name})
    with LOCK:
        MODELS[model_id] = {"path": model_path, "directory": model_dir, "manifest": response}
    return response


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
            status_code=404,
            detail="Inspect/upload the model before starting an audit",
        )
    if not manifest.filename or Path(manifest.filename).suffix.lower() != ".json":
        raise HTTPException(status_code=400, detail="Manifest must be a JSON file")
    if not dataset_archive.filename or Path(dataset_archive.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Dataset must be a ZIP archive")
    try:
        config = json.loads(config_json)
        if not isinstance(config, dict):
            raise ValueError("config_json must be a JSON object")
        AuditConfig.model_validate(config)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audit configuration: {exc}") from exc

    manifest_bytes = await _read_upload(manifest, MAX_MANIFEST_BYTES)
    archive_bytes = await _read_upload(dataset_archive, MAX_ARCHIVE_BYTES)
    try:
        json.loads(manifest_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Dataset manifest is not valid JSON") from exc

    job_id = uuid.uuid4().hex
    directory = DATA_ROOT / "jobs" / job_id
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(model["path"], directory / "model.onnx")
    (directory / "manifest.json").write_bytes(manifest_bytes)
    archive_path = directory / "dataset.zip"
    archive_path.write_bytes(archive_bytes)
    try:
        _safe_extract_zip(archive_path, directory / "dataset")
    except Exception as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Invalid dataset archive: {exc}") from exc
    archive_path.unlink(missing_ok=True)

    job = JobRecord(job_id, directory)
    with LOCK:
        JOBS[job_id] = job
    POOL.submit(_run_job, job, config)
    return job.snapshot.model_dump()


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with LOCK:
        ordered = sorted(
            JOBS.values(),
            key=lambda item: item.snapshot.created_at,
            reverse=True,
        )
        return [job.snapshot.model_dump() for job in ordered]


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


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    with LOCK:
        directory = RUNS.get(run_id)
    if directory is None:
        raise HTTPException(status_code=404, detail="Run not found in this API process")
    report_path = directory / "audit.json"
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Run report is unavailable")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/api/runs/{run_id}/report.json")
def download_json_report(run_id: str) -> FileResponse:
    with LOCK:
        directory = RUNS.get(run_id)
    if directory is None or not (directory / "audit.json").is_file():
        raise HTTPException(status_code=404, detail="Run report not found")
    return FileResponse(
        directory / "audit.json",
        filename=f"qca-{run_id}-audit.json",
        media_type="application/json",
    )


@app.get("/api/runs/{run_id}/report.html")
def download_html_report(run_id: str) -> FileResponse:
    with LOCK:
        directory = RUNS.get(run_id)
    if directory is None or not (directory / "audit.html").is_file():
        raise HTTPException(status_code=404, detail="HTML report not found")
    return FileResponse(
        directory / "audit.html",
        filename=f"qca-{run_id}-audit.html",
        media_type="text/html",
    )


def serve() -> None:
    """Run the local QCA API with Uvicorn."""
    import uvicorn

    uvicorn.run(
        "qca.api:app",
        host=os.environ.get("QCA_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("QCA_API_PORT", "8000")),
        reload=False,
    )
