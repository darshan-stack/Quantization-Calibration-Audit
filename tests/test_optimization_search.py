from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qca.config import AuditConfig
from qca.optimization_search import (
    OptimizationSearchError,
    run_optimization_search,
)


def _write_config(tmp_path: Path, *, evaluation_split: str = "validation") -> Path:
    (tmp_path / "model.onnx").write_bytes(b"fixture-model")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dataset").mkdir()
    config = {
        "model_path": "model.onnx",
        "dataset_manifest": "manifest.json",
        "dataset_root": "dataset",
        "evaluation_split": evaluation_split,
        "warmup_runs": 0,
        "benchmark_runs": 1,
        "output_dir": "unused-runs",
    }
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_search_runs_bounded_candidates_and_writes_pareto_report(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path)
    output = tmp_path / "search"

    def fake_run_audit(config: AuditConfig, config_path: str | Path) -> Path:
        report_path = Path(config.output_dir) / "fake-audit.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        accuracy = 0.92 if config.calibration_method == "Entropy" else 0.90
        latency = 8.0 if config.quant_format == "QOperator" else 10.0
        size = 80 if config.quant_format == "QOperator" else 100
        report = {
            "status": "passed",
            "gates": [{"name": "accuracy", "passed": True}],
            "metrics": {
                "int8_top1_accuracy": {"value": accuracy},
                "int8_p95_latency": {"value": latency},
            },
            "model": {"quantized_size_bytes": size},
        }
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return report_path

    monkeypatch.setattr("qca.optimization_search.run_audit", fake_run_audit)

    result = run_optimization_search(config_path, output, max_candidates=4)

    assert result["status"] == "completed"
    assert result["evaluation_split"] == "validation"
    assert result["candidate_budget"] == 4
    assert len(result["candidates"]) == 4
    assert all(item["status"] == "completed" for item in result["candidates"])
    assert result["selection"]["recommended_candidate_id"] in {
        item["candidate_id"] for item in result["candidates"]
    }
    saved = json.loads((output / "optimization-search.json").read_text(encoding="utf-8"))
    assert saved["selection"] == result["selection"]
    assert all(Path(item["audit_report"]).is_file() for item in result["candidates"])


def test_search_refuses_to_use_test_split(tmp_path):
    config_path = _write_config(tmp_path, evaluation_split="test")
    output = tmp_path / "search"

    with pytest.raises(OptimizationSearchError, match="validation"):
        run_optimization_search(config_path, output)

    assert not output.exists()


@pytest.mark.parametrize("budget", [0, -1, 65])
def test_search_rejects_out_of_range_candidate_budget(tmp_path, budget):
    config_path = _write_config(tmp_path)

    with pytest.raises(OptimizationSearchError, match="max_candidates"):
        run_optimization_search(config_path, tmp_path / "search", max_candidates=budget)


def test_search_refuses_to_overwrite_existing_output(tmp_path):
    config_path = _write_config(tmp_path)
    output = tmp_path / "search"
    output.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        run_optimization_search(config_path, output)


def test_search_rejects_missing_required_asset_paths(tmp_path):
    config_path = tmp_path / "audit.yaml"
    config_path.write_text(
        yaml.safe_dump({"evaluation_split": "validation"}),
        encoding="utf-8",
    )

    with pytest.raises(OptimizationSearchError, match="model_path"):
        run_optimization_search(config_path, tmp_path / "search")

    assert not (tmp_path / "search").exists()


def test_search_rejects_non_finite_metrics(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path)

    def fake_run_audit(config: AuditConfig, config_path: str | Path) -> Path:
        report_path = Path(config.output_dir) / "fake-audit.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({
                "status": "passed",
                "gates": [{"passed": True}],
                "metrics": {
                    "int8_top1_accuracy": {"value": float("nan")},
                    "int8_p95_latency": {"value": 8.0},
                },
                "model": {"quantized_size_bytes": 80},
            }),
            encoding="utf-8",
        )
        return report_path

    monkeypatch.setattr("qca.optimization_search.run_audit", fake_run_audit)
    result = run_optimization_search(config_path, tmp_path / "search", max_candidates=1)

    assert result["status"] == "no_candidate_passed"
    assert result["candidates"][0]["status"] == "failed"
    assert "finite accuracy" in result["candidates"][0]["error"]
