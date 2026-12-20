"""Baseline registry and regression comparison for QCA audit runs.

Provides a file-based baseline registry keyed by model, dataset, preprocessing,
runtime and target. Supports comparing two audit runs and exporting CI gate results.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qca.contracts import ExperimentReport


class BaselineRegistry:
    """File-based baseline registry for audit run comparisons.

    Baselines are stored as JSON files with a deterministic key derived from:
    - Model SHA-256
    - Dataset manifest SHA-256
    - Preprocessing fingerprint
    - Execution provider
    - Thread configuration and quantization settings
    - ONNX Runtime / Python / NumPy versions
    - Recorded host and active execution-provider fingerprint

    The key schema is versioned so future identity changes cannot silently
    collide with baselines created under an older definition.
    """

    def __init__(self, registry_dir: str | Path):
        self.registry_dir = Path(registry_dir).expanduser().resolve()
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.registry_dir / "index.json"
        self._index: dict[str, Any] = {}
        self._load_index()

    def _load_index(self) -> None:
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                self._index = {}

    def _save_index(self) -> None:
        self.index_path.write_text(
            json.dumps(self._index, indent=2, sort_keys=True), encoding="utf-8"
        )

    @staticmethod
    def _validate_key(key: str) -> str:
        """Reject malformed keys before using them in registry paths."""
        if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{32}", key) is None:
            raise ValueError("Invalid baseline key: expected 32 lowercase hexadecimal characters")
        return key

    def _compute_baseline_key(self, report: ExperimentReport) -> str:
        """Compute a deterministic, versioned identity for a baseline."""
        provenance = report.diagnostics.get("provenance", {})
        settings = provenance.get("settings", {})
        environment = provenance.get("environment", {})
        target = {
            "platform": environment.get("platform"),
            "system": environment.get("system"),
            "release": environment.get("release"),
            "machine": environment.get("machine"),
            "processor": environment.get("processor"),
            "logical_cpu_count": environment.get("logical_cpu_count"),
            "active_execution_providers": environment.get("execution_providers_active", []),
        }
        runtime = {
            "onnxruntime": environment.get("onnxruntime"),
            "python": environment.get("python"),
            "numpy": environment.get("numpy"),
        }
        identity = {
            "key_schema": 2,
            "model_sha256": report.model.get("source_sha256", ""),
            "dataset_manifest_sha256": report.datasets.get("manifest_sha256", ""),
            "preprocessing_fingerprint": report.datasets.get("calibration", {}).get(
                "preprocessing_fingerprint", ""
            ),
            "execution_provider_requested": report.environment.get(
                "execution_provider_requested", settings.get("execution_provider_requested", "")
            ),
            "thread_settings": {
                "intra_op_num_threads": settings.get("intra_op_num_threads", 0),
                "inter_op_num_threads": settings.get("inter_op_num_threads", 0),
            },
            "quantization": settings.get("quantization", {}),
            "runtime": runtime,
            "target": target,
        }
        canonical = json.dumps(
            identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def register_baseline(self, report: ExperimentReport, name: str | None = None) -> str:
        """Register an audit report as a baseline.

        Returns the baseline key.
        """
        key = self._compute_baseline_key(report)
        baseline_path = self.registry_dir / f"{key}.json"

        baseline_data = {
            "key": key,
            "name": name or report.run_id,
            "run_id": report.run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "report": report.model_dump(mode="json"),
        }

        baseline_path.write_text(
            json.dumps(baseline_data, indent=2, sort_keys=True), encoding="utf-8"
        )

        self._index[key] = {
            "name": baseline_data["name"],
            "run_id": report.run_id,
            "created_at": baseline_data["created_at"],
            "model_sha256": report.model.get("source_sha256", ""),
            "status": report.status,
        }
        self._save_index()

        return key

    def get_baseline(self, key: str) -> ExperimentReport | None:
        """Retrieve a baseline report by key."""
        key = self._validate_key(key)
        baseline_path = self.registry_dir / f"{key}.json"
        if not baseline_path.exists():
            return None
        try:
            data = json.loads(baseline_path.read_text(encoding="utf-8"))
            return ExperimentReport.model_validate(data["report"])
        except Exception:
            return None

    def find_baseline(self, report: ExperimentReport) -> ExperimentReport | None:
        """Find a matching baseline for the given report."""
        key = self._compute_baseline_key(report)
        return self.get_baseline(key)

    def list_baselines(self) -> list[dict[str, Any]]:
        """List all registered baselines."""
        return [
            {"key": k, **v}
            for k, v in sorted(
                self._index.items(), key=lambda x: x[1].get("created_at", ""), reverse=True
            )
        ]

    def delete_baseline(self, key: str) -> bool:
        """Delete a baseline by key."""
        key = self._validate_key(key)
        baseline_path = self.registry_dir / f"{key}.json"
        if baseline_path.exists():
            baseline_path.unlink()
            if key in self._index:
                del self._index[key]
                self._save_index()
            return True
        return False

    # Compatibility wrappers for the existing registry API.
    def register(self, report: ExperimentReport, label: str | None = None) -> str:
        return self.register_baseline(report, name=label)

    def get(self, report: ExperimentReport) -> dict[str, Any] | None:
        baseline = self.find_baseline(report)
        if baseline is None:
            return None
        key = self._compute_baseline_key(report)
        entry = self._index.get(key, {})
        return {
            "key": key,
            "label": entry.get("name", key),
            "registered_at": entry.get("created_at"),
            "run_id": baseline.run_id,
            "metrics": {k: v.model_dump() for k, v in baseline.metrics.items()},
            "gates": [g.model_dump() for g in baseline.gates],
            "status": baseline.status,
        }

    def compare(self, report: ExperimentReport) -> dict[str, Any]:
        baseline = self.find_baseline(report)
        if baseline is None:
            return {
                "has_baseline": False,
                "message": "No baseline found for this model/config combination",
            }
        return {"has_baseline": True, **compare_reports(baseline, report)}


def compare_reports(
    baseline: ExperimentReport,
    candidate: ExperimentReport,
    *,
    accuracy_threshold_pp: float = 1.0,
    latency_threshold_pct: float | None = None,
) -> dict[str, Any]:
    """Compare two audit reports and return regression analysis.

    Returns a dict with comparison results suitable for CI gate decisions.
    """
    baseline_metrics = baseline.metrics
    candidate_metrics = candidate.metrics

    def get_metric(report_metrics: dict[str, Any], name: str) -> float | None:
        m = report_metrics.get(name)
        if m is None:
            return None
        # Handle both Pydantic MetricValue and dict
        value = m.get("value") if isinstance(m, dict) else getattr(m, "value", None)
        return float(value) if value is not None else None

    fp32_acc_baseline = get_metric(baseline_metrics, "fp32_top1_accuracy")
    int8_acc_baseline = get_metric(baseline_metrics, "int8_top1_accuracy")
    fp32_acc_cand = get_metric(candidate_metrics, "fp32_top1_accuracy")
    int8_acc_cand = get_metric(candidate_metrics, "int8_top1_accuracy")

    accuracy_results = {}
    if (
        fp32_acc_baseline is not None
        and int8_acc_baseline is not None
        and fp32_acc_cand is not None
        and int8_acc_cand is not None
    ):
        baseline_drop = (fp32_acc_baseline - int8_acc_baseline) * 100.0
        candidate_drop = (fp32_acc_cand - int8_acc_cand) * 100.0
        accuracy_results = {
            "baseline_accuracy_drop_pp": baseline_drop,
            "candidate_accuracy_drop_pp": candidate_drop,
            "accuracy_regression_pp": candidate_drop - baseline_drop,
            "passes_accuracy_gate": candidate_drop <= accuracy_threshold_pp,
            "accuracy_threshold_pp": accuracy_threshold_pp,
        }

    latency_results = {}
    baseline_p95 = get_metric(baseline_metrics, "int8_p95_latency")
    candidate_p95 = get_metric(candidate_metrics, "int8_p95_latency")
    if baseline_p95 is not None and candidate_p95 is not None and baseline_p95 > 0:
        latency_change_pct = (candidate_p95 - baseline_p95) / baseline_p95 * 100.0
        latency_results = {
            "baseline_p95_ms": baseline_p95,
            "candidate_p95_ms": candidate_p95,
            "latency_change_percent": latency_change_pct,
        }
        if latency_threshold_pct is not None:
            latency_results["passes_latency_gate"] = latency_change_pct <= latency_threshold_pct
            latency_results["latency_threshold_percent"] = latency_threshold_pct

    size_results = {}
    baseline_size = get_metric(baseline_metrics, "model_size_reduction")
    candidate_size = get_metric(candidate_metrics, "model_size_reduction")
    if baseline_size is not None and candidate_size is not None:
        size_results = {
            "baseline_size_reduction_percent": baseline_size,
            "candidate_size_reduction_percent": candidate_size,
            "size_regression_percent": candidate_size - baseline_size,
        }

    # Overall pass/fail
    gates_passed = True
    if accuracy_results:
        gates_passed = gates_passed and bool(accuracy_results.get("passes_accuracy_gate", True))
    if latency_results and "passes_latency_gate" in latency_results:
        gates_passed = gates_passed and bool(latency_results.get("passes_latency_gate", True))

    return {
        "comparison_timestamp": datetime.now(UTC).isoformat(),
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "accuracy": accuracy_results,
        "latency": latency_results,
        "model_size": size_results,
        "overall_passed": gates_passed,
        "ci_gate_decision": "PASS" if gates_passed else "FAIL",
    }


def export_ci_gate_results(comparison: dict[str, Any], output_path: str | Path) -> Path:
    """Export comparison results as a CI gate report (JSON)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")
    return path

def load_baseline_registry() -> BaselineRegistry:
    path = Path(
        os.environ.get("QCA_BASELINE_REGISTRY", "~/.local/share/qca/baselines")
    ).expanduser()
    if path.suffix == ".json":
        path = path.parent
    return BaselineRegistry(path)


def register_baseline(
    report: ExperimentReport,
    label: str | None = None,
    registry: BaselineRegistry | None = None,
) -> str:
    if registry is None:
        registry = load_baseline_registry()
    return registry.register_baseline(report, name=label)


def compare_with_baseline(
    report: ExperimentReport, registry: BaselineRegistry | None = None
) -> dict[str, Any]:
    if registry is None:
        registry = load_baseline_registry()
    return registry.compare(report)
