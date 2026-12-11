"""Tests for the QCA API's on-disk report discovery."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from qca import api


def write_report(folder: Path, run_id: str, status: str) -> Path:
    folder.mkdir(parents=True)
    report = {
        "run_id": run_id,
        "created_at": "2026-12-11T10:00:00+00:00",
        "status": status,
        "model": {},
        "environment": {},
        "datasets": {},
        "metrics": {},
        "gates": [],
        "warnings": [],
        "diagnostics": {},
    }
    (folder / "audit.json").write_text(json.dumps(report), encoding="utf-8")
    (folder / "audit.html").write_text("<html>report</html>", encoding="utf-8")
    return folder


def test_list_runs_discovers_cli_and_api_job_reports(monkeypatch, tmp_path):
    cli = write_report(tmp_path / "runs" / "cli-run", "cli-run", "passed")
    api_job = write_report(tmp_path / "jobs" / "job-123" / "runs" / "api-run", "api-run", "failed")
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)

    rows = api.list_runs()

    assert {row["run_id"] for row in rows} == {"cli-run", "api-run"}
    assert api._run_directory("cli-run") == cli
    assert api._run_directory("api-run") == api_job


def test_report_routes_find_report_after_registry_is_empty(monkeypatch, tmp_path):
    write_report(
        tmp_path / "jobs" / "job-123" / "runs" / "persisted-run", "persisted-run", "passed"
    )
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)
    api.RUNS.clear()
    client = TestClient(api.app)

    response = client.get("/api/runs/persisted-run")
    assert response.status_code == 200
    assert response.json()["run_id"] == "persisted-run"
    assert client.get("/api/runs/persisted-run/report.json").status_code == 200
    html = client.get("/api/runs/persisted-run/report.html")
    assert html.status_code == 200
    assert "report" in html.text
