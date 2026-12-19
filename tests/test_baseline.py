"""Tests for baseline registry and regression comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from qca.baseline import BaselineRegistry, compare_reports
from qca.contracts import ExperimentReport, MetricValue


def _make_report(
    run_id: str, accuracy: float = 0.9, p95: float = 10.0, size_reduction: float = 50.0
) -> ExperimentReport:
    return ExperimentReport(
        run_id=run_id,
        status="passed",
        metrics={
            "fp32_top1_accuracy": MetricValue(value=0.95, unit="ratio", samples=100),
            "int8_top1_accuracy": MetricValue(value=accuracy, unit="ratio", samples=100),
            "int8_p95_latency": MetricValue(value=p95, unit="ms", samples=100),
            "model_size_reduction": MetricValue(value=size_reduction, unit="percent", samples=1),
        },
        model={"source_sha256": "abc123"},
        datasets={
            "manifest_sha256": "def456",
            "calibration": {"preprocessing_fingerprint": "ghi789"},
        },
        environment={"execution_provider_requested": "CPUExecutionProvider"},
        diagnostics={
            "provenance": {
                "settings": {
                    "intra_op_num_threads": 0,
                    "inter_op_num_threads": 0,
                    "quantization": {"format": "QDQ", "activation_type": "QUInt8"},
                }
            }
        },
    )


def test_baseline_registry_register_and_retrieve(tmp_path: Path):
    registry = BaselineRegistry(tmp_path)
    report = _make_report("test-run-1")
    key = registry.register_baseline(report, name="test-baseline")

    assert len(key) == 32
    retrieved = registry.get_baseline(key)
    assert retrieved is not None
    assert retrieved.run_id == "test-run-1"

    # List baselines
    baselines = registry.list_baselines()
    assert len(baselines) == 1
    assert baselines[0]["key"] == key
    assert baselines[0]["name"] == "test-baseline"


def test_baseline_registry_find_matching(tmp_path: Path):
    registry = BaselineRegistry(tmp_path)
    report = _make_report("test-run-1")
    registry.register_baseline(report, name="test-baseline")

    # Find matching baseline
    found = registry.find_baseline(report)
    assert found is not None
    assert found.run_id == "test-run-1"

    # Different model should not match
    different_report = _make_report("test-run-2")
    different_report.model["source_sha256"] = "different"
    found = registry.find_baseline(different_report)
    assert found is None


def test_baseline_registry_delete(tmp_path: Path):
    registry = BaselineRegistry(tmp_path)
    report = _make_report("test-run-1")
    key = registry.register_baseline(report, name="test-baseline")

    assert registry.get_baseline(key) is not None
    deleted = registry.delete_baseline(key)
    assert deleted
    assert registry.get_baseline(key) is None

    # Delete non-existent
    deleted = registry.delete_baseline("nonexistent")
    assert not deleted


def test_compare_reports_no_regression(tmp_path: Path):
    baseline = _make_report("baseline-run", accuracy=0.94, p95=10.0)
    candidate = _make_report("candidate-run", accuracy=0.94, p95=10.0)

    # Use threshold slightly above 1.0 to account for floating-point precision
    comparison = compare_reports(baseline, candidate, accuracy_threshold_pp=1.01)
    assert comparison["accuracy"]["accuracy_regression_pp"] == 0.0
    assert comparison["accuracy"]["passes_accuracy_gate"] is True
    assert comparison["latency"]["latency_change_percent"] == 0.0
    assert comparison["overall_passed"] is True
    assert comparison["ci_gate_decision"] == "PASS"


def test_compare_reports_accuracy_regression(tmp_path: Path):
    baseline = _make_report("baseline-run", accuracy=0.94, p95=10.0)
    # Candidate has 2pp worse accuracy drop
    candidate = _make_report("candidate-run", accuracy=0.92, p95=10.0)

    comparison = compare_reports(baseline, candidate, accuracy_threshold_pp=1.0)
    assert comparison["accuracy"]["accuracy_regression_pp"] == pytest.approx(2.0)
    assert comparison["accuracy"]["passes_accuracy_gate"] is False
    assert comparison["overall_passed"] is False
    assert comparison["ci_gate_decision"] == "FAIL"


def test_compare_reports_latency_regression(tmp_path: Path):
    baseline = _make_report("baseline-run", accuracy=0.94, p95=10.0)
    # Candidate has 20% slower latency
    candidate = _make_report("candidate-run", accuracy=0.94, p95=12.0)

    comparison = compare_reports(
        baseline, candidate, accuracy_threshold_pp=1.0, latency_threshold_pct=10.0
    )
    assert comparison["latency"]["latency_change_percent"] == pytest.approx(20.0)
    assert comparison["latency"]["passes_latency_gate"] is False
    assert comparison["overall_passed"] is False
    assert comparison["ci_gate_decision"] == "FAIL"


def test_compare_reports_latency_improvement(tmp_path: Path):
    baseline = _make_report("baseline-run", accuracy=0.94, p95=10.0)
    # Candidate has 20% faster latency
    candidate = _make_report("candidate-run", accuracy=0.94, p95=8.0)

    # Use threshold slightly above 1.0 to account for floating-point precision
    comparison = compare_reports(
        baseline, candidate, accuracy_threshold_pp=1.01, latency_threshold_pct=10.0
    )
    assert comparison["latency"]["latency_change_percent"] == pytest.approx(-20.0)
    assert comparison["latency"]["passes_latency_gate"] is True
    assert comparison["overall_passed"] is True
    assert comparison["ci_gate_decision"] == "PASS"


def test_compare_reports_handles_missing_metrics():
    baseline = _make_report("baseline-run")
    # Remove some metrics
    candidate = ExperimentReport(
        run_id="candidate-run",
        status="passed",
        metrics={},
        model={"source_sha256": "abc123"},
        datasets={
            "manifest_sha256": "def456",
            "calibration": {"preprocessing_fingerprint": "ghi789"},
        },
        environment={"execution_provider_requested": "CPUExecutionProvider"},
        diagnostics={"provenance": {"settings": {}}},
    )

    comparison = compare_reports(baseline, candidate)
    assert comparison["accuracy"] == {}
    assert comparison["latency"] == {}
    assert comparison["model_size"] == {}