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
                },
                "environment": {
                    "onnxruntime": "1.20.0",
                    "python": "3.12.1",
                    "numpy": "2.1.0",
                    "platform": "Linux-test",
                    "system": "Linux",
                    "release": "6.8.0",
                    "machine": "x86_64",
                    "processor": "test-cpu",
                    "logical_cpu_count": 8,
                    "execution_providers_active": ["CPUExecutionProvider"],
                },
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



def test_baseline_identity_includes_runtime_and_target_fingerprint(tmp_path: Path):
    registry = BaselineRegistry(tmp_path)
    original = _make_report("run-original")
    original_key = registry._compute_baseline_key(original)

    runtime_change = _make_report("run-runtime-change")
    runtime_change.diagnostics["provenance"]["environment"]["onnxruntime"] = "1.21.0"
    assert registry._compute_baseline_key(runtime_change) != original_key

    target_change = _make_report("run-target-change")
    target_change.diagnostics["provenance"]["environment"]["machine"] = "aarch64"
    assert registry._compute_baseline_key(target_change) != original_key


@pytest.mark.parametrize("invalid_key", ["../outside", "a" * 31, "A" * 32, "g" * 32, ""])
def test_baseline_registry_rejects_invalid_keys_before_file_access(
    tmp_path: Path, invalid_key: str
):
    registry = BaselineRegistry(tmp_path)
    outside = tmp_path.parent / "outside.json"
    outside.write_text("sentinel", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid baseline key"):
        registry.get_baseline(invalid_key)
    with pytest.raises(ValueError, match="Invalid baseline key"):
        registry.delete_baseline(invalid_key)

    assert outside.read_text(encoding="utf-8") == "sentinel"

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