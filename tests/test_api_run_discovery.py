from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from qca import api


def _write_report(directory: Path, run_id: str, status: str = "passed") -> Path:
    directory.mkdir(parents=True)
    report = {
        "run_id": run_id,
        "created_at": "2026-12-11T10:00:00+00:00",
        "status": status,
        "model": {"source_sha256": "abc"},
        "environment": {"provider": "CPUExecutionProvider"},
        "datasets": {"evaluation_split": "validation"},
        "metrics": {"int8_p95_latency": {"value": 12.5, "unit": "ms", "samples": 20}},
        "gates": [],
        "warnings": [],
        "diagnostics": {},
    }
    (directory / "audit.json").write_text(json.dumps(report), encoding="utf-8")
    (directory / "audit.html").write_text("<html>report</html>", encoding="utf-8")
    return directory


def test_discover_runs_in_job_workspace_and_root(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)
    first = _write_report(tmp_path / "jobs" / "job-1" / "runs" / "run-a", "run-a")
    second = _write_report(tmp_path / "runs" / "run-b", "run-b", "failed")

    rows = api.list_runs()

    assert {row["run_id"] for row in rows} == {"run-a", "run-b"}
    assert rows[0]["status"] == "failed" or rows[1]["status"] == "failed"
    assert api._run_directory("run-a") == first
    assert api._run_directory("run-b") == second


def test_report_endpoints_resolve_reports_after_registry_reset(monkeypatch, tmp_path):
    folder = _write_report(tmp_path / "jobs" / "job-2" / "runs" / "run-c", "run-c")
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)
    api.RUNS.clear()
    api.MODELS.clear()
    api.JOBS.clear()
    client = TestClient(api.app)

    response = client.get("/api/runs/run-c")
    assert response.status_code == 200
    assert response.json()["run_id"] == "run-c"
    assert client.get("/api/runs/run-c/report.json").status_code == 200
    html = client.get("/api/runs/run-c/report.html")
    assert html.status_code == 200
    assert "report" in html.text
    assert api._run_directory("run-c") == folder
