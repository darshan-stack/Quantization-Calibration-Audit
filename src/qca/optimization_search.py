"""Bounded, validation-only search over supported ONNX Runtime PTQ settings."""

# The package import grouping is intentionally kept together for this module.
# ruff: noqa: I001

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import yaml

from qca.config import AuditConfig, load_config
from qca.pipeline import run_audit
from pydantic import ValidationError


_SEARCH_DIMENSIONS: dict[str, tuple[Any, ...]] = {
    "quant_format": ("QDQ", "QOperator"),
    "calibration_method": ("MinMax", "Entropy", "Percentile"),
    "activation_type": ("QUInt8", "QInt8"),
    "weight_type": ("QInt8", "QUInt8"),
    "per_channel": (True, False),
    "reduce_range": (False, True),
}
_MAX_CANDIDATES = 64


class OptimizationSearchError(ValueError):
    """Raised when a bounded optimization search cannot be configured safely."""


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _candidate_overrides(base: AuditConfig, limit: int) -> list[dict[str, Any]]:
    """Return deterministic candidates, ordered by distance from the baseline."""
    baseline = base.model_dump(mode="json")
    keys = tuple(_SEARCH_DIMENSIONS)
    choices = [
        (baseline[key], *(value for value in values if value != baseline[key]))
        for key, values in _SEARCH_DIMENSIONS.items()
    ]
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    for values in itertools.product(*choices):
        overrides = dict(zip(keys, values, strict=True))
        distance = sum(overrides[key] != baseline[key] for key in keys)
        ranked.append((distance, _canonical_json(overrides), overrides))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked[:limit]]


def _metric(report: dict[str, Any], name: str) -> float | None:
    value = report.get("metrics", {}).get(name, {}).get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _is_dominated(candidate: dict[str, Any], others: list[dict[str, Any]]) -> bool:
    accuracy = candidate["accuracy"]
    latency = candidate["p95_latency_ms"]
    size = candidate["model_size_bytes"]
    for other in others:
        if other["candidate_id"] == candidate["candidate_id"]:
            continue
        no_worse = (
            other["accuracy"] >= accuracy
            and other["p95_latency_ms"] <= latency
            and other["model_size_bytes"] <= size
        )
        strictly_better = (
            other["accuracy"] > accuracy
            or other["p95_latency_ms"] < latency
            or other["model_size_bytes"] < size
        )
        if no_worse and strictly_better:
            return True
    return False


def run_optimization_search(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    max_candidates: int = 8,
) -> dict[str, Any]:
    """Run a bounded PTQ candidate search using validation data only.

    Each candidate is executed through the existing QCA audit pipeline. The
    source model and dataset are never modified. Candidate configs and run
    artifacts are isolated under a newly created search directory.
    """
    if not 1 <= max_candidates <= _MAX_CANDIDATES:
        raise OptimizationSearchError(
            f"max_candidates must be between 1 and {_MAX_CANDIDATES}"
        )

    source_config = Path(config_path).expanduser().resolve(strict=True)
    try:
        base = load_config(source_config)
    except ValidationError as exc:
        if "evaluation_split=test" in str(exc):
            raise OptimizationSearchError(
                "Optimization search requires evaluation_split='validation'. "
                "Keep the test split held out for final confirmation."
            ) from exc
        raise
    if base.evaluation_split != "validation":
        raise OptimizationSearchError(
            "Optimization search requires evaluation_split='validation'. "
            "Keep the test split held out for final confirmation."
        )

    raw_base = base.model_dump(mode="json")
    required_paths = ("model_path", "dataset_manifest", "dataset_root")
    resolved_paths: dict[str, str] = {}
    for field in required_paths:
        value = raw_base.get(field)
        if not value:
            raise OptimizationSearchError(f"Configuration must define {field}")
        try:
            resolved_paths[field] = str(
                (source_config.parent / value).expanduser().resolve(strict=True)
            )
        except OSError as exc:
            raise OptimizationSearchError(
                f"Configured {field} does not exist: {value}"
            ) from exc
    raw_base.update(resolved_paths)

    search_root = Path(output_dir).expanduser().resolve()
    if search_root.exists():
        raise FileExistsError(f"Search output already exists: {search_root}")
    search_root.mkdir(parents=True, exist_ok=False)
    config_dir = search_root / "candidate-configs"
    config_dir.mkdir()

    candidates: list[dict[str, Any]] = []
    for overrides in _candidate_overrides(base, max_candidates):
        candidate_config = dict(raw_base)
        candidate_config.update(overrides)
        candidate_payload = _canonical_json(candidate_config)
        candidate_id = hashlib.sha256(candidate_payload.encode("utf-8")).hexdigest()[:12]
        candidate_dir = search_root / candidate_id
        candidate_config["output_dir"] = str(candidate_dir / "runs")
        config_file = config_dir / f"{candidate_id}.yaml"
        config_file.write_text(
            yaml.safe_dump(candidate_config, sort_keys=True),
            encoding="utf-8",
        )

        record: dict[str, Any] = {
            "candidate_id": candidate_id,
            "config": overrides,
            "config_sha256": hashlib.sha256(
                _canonical_json(candidate_config).encode("utf-8")
            ).hexdigest(),
            "status": "failed",
        }
        try:
            report_path = run_audit(AuditConfig.model_validate(candidate_config), config_file)
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
            gates = report.get("gates", [])
            gate_passed = bool(gates) and all(
                gate.get("passed") is True for gate in gates
            )
            accuracy = _metric(report, "int8_top1_accuracy")
            latency = _metric(report, "int8_p95_latency")
            model_size = report.get("model", {}).get("quantized_size_bytes")
            if (
                accuracy is None
                or latency is None
                or isinstance(model_size, bool)
                or not isinstance(model_size, int)
                or model_size <= 0
            ):
                raise OptimizationSearchError(
                    "Audit report is missing finite accuracy, finite p95 latency "
                    "or a positive quantized model size"
                )
            record.update(
                {
                    "status": "completed",
                    "audit_status": report.get("status"),
                    "quality_gates_passed": gate_passed,
                    "accuracy": accuracy,
                    "p95_latency_ms": latency,
                    "model_size_bytes": model_size,
                    "audit_report": str(report_path),
                }
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        candidates.append(record)

    eligible = [
        item
        for item in candidates
        if item["status"] == "completed" and item["quality_gates_passed"]
    ]
    frontier = [item for item in eligible if not _is_dominated(item, eligible)]
    frontier.sort(
        key=lambda item: (
            item["p95_latency_ms"],
            item["model_size_bytes"],
            -item["accuracy"],
            item["candidate_id"],
        )
    )
    recommended = frontier[0]["candidate_id"] if frontier else None

    result = {
        "schema_version": "1.0",
        "status": "completed" if eligible else "no_candidate_passed",
        "source_config": str(source_config),
        "source_config_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(),
        "evaluation_split": "validation",
        "selection": {
            "method": "pareto_frontier_accuracy_p95_latency_model_size",
            "recommended_candidate_id": recommended,
            "pareto_candidate_ids": [item["candidate_id"] for item in frontier],
        },
        "search_space": {
            key: list(values) for key, values in _SEARCH_DIMENSIONS.items()
        },
        "candidate_budget": max_candidates,
        "candidates": candidates,
        "interpretation": [
            "Search uses the validation split only; keep the test split held out.",
            "Only candidates passing every configured quality gate are eligible.",
            "The Pareto frontier minimizes p95 latency and model size while maximizing accuracy.",
            "The recommendation is a validation-stage candidate, not a deployment guarantee.",
            "Each candidate is benchmarked once per audit; repeat finalist runs before deployment.",
        ],
    }
    report_path = search_root / "optimization-search.json"
    report_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result["report_path"] = str(report_path)
    return result
