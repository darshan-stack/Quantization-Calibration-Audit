"""Baseline registry and regression comparison for QCA audit runs.

Provides a file-based baseline registry keyed by model, dataset, preprocessing,
runtime and target. Supports comparing two audit runs and exporting CI gate results.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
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
    - Thread configuration
    - Quantization settings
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

    def _compute_baseline_key(self, report: ExperimentReport) -> str:
        """Compute a deterministic key for the baseline."""
        model_sha = report.model.get("source_sha256", "")
        dataset_sha = report.datasets.get("manifest_sha256", "")
        preprocessing_sha = report.datasets.get("calibration", {}).get(
            "preprocessing_fingerprint", ""
        )
        provider = report.environment.get("execution_provider_requested", "")
        intra_threads = report.diagnostics.get("provenance", {}).get("settings", {}).get(
            "intra_op_num_threads", 0
        )
        inter_threads = report.diagnostics.get("provenance", {}).get("settings", {}).get(
            "inter_op_num_threads", 0
        )
        quant_settings = report.diagnostics.get("provenance", {}).get("settings", {}).get(
            "quantization", {}
        )
        quant_key = json.dumps(quant_settings, sort_keys=True)

        key_parts = [
            model_sha,
            dataset_sha,
            preprocessing_sha,
            provider,
            str(intra_threads),
            str(inter_threads),
            quant_key,
        ]
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()[:32]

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
            "created_at": datetime.now(timezone.utc).isoformat(),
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
        if hasattr(m, "value"):
            return float(m.value) if m.value is not None else None
        if isinstance(m, dict):
            return float(m.get("value")) if m.get("value") is not None else None
        return None

    fp32_acc_baseline = get_metric(baseline_metrics, "fp32_top1_accuracy")
    int8_acc_baseline = get_metric(baseline_metrics, "int8_top1_accuracy")
    fp32_acc_cand = get_metric(candidate_metrics, "fp32_top1_accuracy")
    int8_acc_cand = get_metric(candidate_metrics, "int8_top1_accuracy")

    accuracy_results = {}
    accuracy_inputs = [fp32_acc_baseline, int8_acc_baseline, fp32_acc_cand, int8_acc_cand]
    if all(v is not None for v in accuracy_inputs):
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
        gates_passed = gates_passed and accuracy_results.get("passes_accuracy_gate", True)
    if latency_results and "passes_latency_gate" in latency_results:
        gates_passed = gates_passed and latency_results.get("passes_latency_gate", True)

    return {
        "comparison_timestamp": datetime.now(timezone.utc).isoformat(),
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
