"""Baseline registry for audit run comparison and CI regression detection."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qca.contracts import ExperimentReport


class BaselineRegistry:
    """Persistent registry of audit baselines keyed by model+config fingerprint."""

    def __init__(self, registry_path: str | Path):
        self.path = Path(registry_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        if self.path.is_file():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def _key(self, report: ExperimentReport) -> str:
        """Generate a stable registry key from model, preprocessing, and quantization config."""
        model_hash = report.model.get("source_sha256", "")
        preprocessing = report.datasets.get("calibration", {}).get("preprocessing_fingerprint", "")
        quant = report.model.get("quantization", {})
        quant_str = json.dumps(quant, sort_keys=True)
        payload = f"{model_hash}|{preprocessing}|{quant_str}".encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def register(self, report: ExperimentReport, label: str | None = None) -> str:
        """Add or update a baseline entry. Returns the registry key."""
        key = self._key(report)
        entry = {
            "key": key,
            "label": label or key,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "run_id": report.run_id,
            "model_sha256": report.model.get("source_sha256"),
            "quantized_sha256": report.model.get("quantized_sha256"),
            "preprocessing_fingerprint": report.datasets.get("calibration", {}).get("preprocessing_fingerprint"),
            "quantization_config": report.model.get("quantization"),
            "metrics": {k: v.model_dump() for k, v in report.metrics.items()},
            "gates": [g.model_dump() for g in report.gates],
            "status": report.status,
            "environment": report.environment,
        }
        self._data[key] = entry
        self._save()
        return key

    def get(self, report: ExperimentReport) -> dict[str, Any] | None:
        """Retrieve baseline for the same model/config fingerprint."""
        return self._data.get(self._key(report))

    def compare(self, report: ExperimentReport) -> dict[str, Any]:
        """Compare current report against registered baseline."""
        baseline = self.get(report)
        if baseline is None:
            return {
                "has_baseline": False,
                "message": "No baseline found for this model/config combination",
            }

        current_metrics = {k: v.value for k, v in report.metrics.items() if v.value is not None}
        baseline_metrics = {k: v.get("value") for k, v in baseline["metrics"].items() if v.get("value") is not None}

        deltas: dict[str, Any] = {}
        for metric_name in set(current_metrics) | set(baseline_metrics):
            curr = current_metrics.get(metric_name)
            base = baseline_metrics.get(metric_name)
            if curr is not None and base is not None:
                deltas[metric_name] = {
                    "current": curr,
                    "baseline": base,
                    "delta": curr - base,
                    "delta_percent": ((curr - base) / base * 100) if base != 0 else None,
                }

        gate_regressions = []
        for gate in report.gates:
            base_gate = next((g for g in baseline["gates"] if g["name"] == gate.name), None)
            if base_gate and base_gate["passed"] and not gate.passed:
                gate_regressions.append({
                    "gate": gate.name,
                    "baseline_passed": True,
                    "current_passed": False,
                    "observed": gate.observed,
                    "threshold": gate.threshold,
                })

        return {
            "has_baseline": True,
            "baseline_key": baseline["key"],
            "baseline_label": baseline["label"],
            "baseline_run_id": baseline["run_id"],
            "baseline_registered_at": baseline["registered_at"],
            "metric_deltas": deltas,
            "gate_regressions": gate_regressions,
            "overall_regression": len(gate_regressions) > 0
            or any(d.get("delta_percent", 0) < -5 for d in deltas.values() if d.get("delta_percent") is not None),
        }

    def list_baselines(self) -> list[dict[str, Any]]:
        return list(self._data.values())


def load_baseline_registry() -> BaselineRegistry:
    """Load registry from QCA_BASELINE_REGISTRY env var or default location."""
    path = os.environ.get(
        "QCA_BASELINE_REGISTRY",
        Path.home() / ".local" / "share" / "qca" / "baselines.json",
    )
    return BaselineRegistry(path)


def compare_with_baseline(report: ExperimentReport, registry: BaselineRegistry | None = None) -> dict[str, Any]:
    """Convenience function for CI integration."""
    if registry is None:
        registry = load_baseline_registry()
    return registry.compare(report)


def register_baseline(report: ExperimentReport, label: str | None = None, registry: BaselineRegistry | None = None) -> str:
    """Convenience function for CI integration."""
    if registry is None:
        registry = load_baseline_registry()
    return registry.register(report, label)