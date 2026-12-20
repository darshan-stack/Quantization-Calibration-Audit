"""End-to-end classification audit orchestration."""

# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qca.calibration import (
    DeterministicCalibrationDataReader,
    ImagePreprocessing,
    select_calibration_samples,
)
from qca.config import AuditConfig
from qca.contracts import ExperimentReport, MetricValue, QualityGate, SliceResult
from qca.datasets import DatasetManifest, audit_manifest
from qca.evaluation import compare_evaluations, compare_runtime_profiles, evaluate_classifier
from qca.html_reporting import write_html_report
from qca.model_validation import validate_classifier_contract
from qca.onnx_intake import inspect_onnx_model
from qca.provenance import build_provenance
from qca.quantization import quantize_onnx_model, validate_quantization_opset
from qca.quantization_analysis import analyze_quantization_graph
from qca.quantization_debug import debug_quantization_loss
from qca.reporting import write_json_report
from qca.representativeness import audit_calibration_representativeness


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    """Load and validate a dataset manifest JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return DatasetManifest.model_validate(raw)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric(
    value: float | None,
    unit: str,
    samples: int,
    confidence_interval: tuple[float, float] | None = None,
) -> MetricValue:
    return MetricValue(
        value=value,
        unit=unit,
        samples=samples,
        confidence_interval=list(confidence_interval) if confidence_interval else None,
        confidence_level=0.95 if confidence_interval else None,
    )


def run_audit(
    config: AuditConfig,
    config_path: str | Path,
    progress_callback: Callable[[str, int, str], None] | None = None,
) -> Path:
    """Run intake, dataset audit, static PTQ, paired evaluation and quality gates."""

    def progress(state: str, percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(state, percent, message)

    progress("validating", 5, "Validating model, manifest and evaluation split")
    required = {
        "model_path": config.model_path,
        "dataset_manifest": config.dataset_manifest,
        "dataset_root": config.dataset_root,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")
    if (
        config.model_path is None
        or config.dataset_manifest is None
        or config.dataset_root is None
    ):
        raise ValueError("Missing required config fields")

    config_file = Path(config_path).resolve(strict=True)
    base = config_file.parent
    source = (base / config.model_path).resolve(strict=True)
    manifest_path = (base / config.dataset_manifest).resolve(strict=True)
    root = (base / config.dataset_root).resolve(strict=True)
    manifest = load_dataset_manifest(manifest_path)
    dataset_summary = audit_manifest(manifest, root)
    preprocessing = ImagePreprocessing.model_validate(config.preprocessing)
    model_manifest = inspect_onnx_model(source)
    model_contract = validate_classifier_contract(
        model_manifest,
        manifest,
        preprocessing,
        evaluation_split=config.evaluation_split,
    )
    validate_quantization_opset(source, per_channel=config.per_channel)
    warnings_list: list[str] = []

    # Validate the evaluation split before creating any artifacts.
    evaluation_records = [
        sample for sample in manifest.samples if sample.split == config.evaluation_split
    ]
    if not evaluation_records:
        raise ValueError(f"No samples found for evaluation split {config.evaluation_split!r}")
    if any(sample.label is None for sample in evaluation_records):
        raise ValueError(
            f"Every sample in evaluation split {config.evaluation_split!r} must have a label"
        )
    if config.evaluation_split == "test":
        warnings_list.append(
            "Test split used for evaluation. This split must remain held out for final "
            "deployment confirmation only; results should not be used for iterative "
            "quantization tuning."
        )
    for sample in evaluation_records:
        try:
            label_index = int(str(sample.label))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Evaluation label for sample {sample.sample_id!r} must be an integer "
                "class index matching the model output."
            ) from exc
        if label_index < 0:
            raise ValueError(f"Evaluation label for sample {sample.sample_id!r} cannot be negative")

    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    output = (base / config.output_dir / run_id).resolve()
    output.mkdir(parents=True, exist_ok=False)
    quantized_path = output / "model.int8.onnx"

    progress("calibrating", 20, "Selecting deterministic calibration records")
    selected_calibration_records = select_calibration_samples(
        manifest, limit=config.calibration_samples, seed=config.seed
    )
    representativeness = audit_calibration_representativeness(
        selected_calibration_records, evaluation_records
    )
    reader = DeterministicCalibrationDataReader(
        manifest,
        root,
        preprocessing,
        limit=config.calibration_samples,
        seed=config.seed,
        validate_dataset=False,
    )
    progress("quantizing", 40, "Running ONNX Runtime static post-training quantization")
    quantization = quantize_onnx_model(source, quantized_path, reader, config)

    activation_debug: dict[str, Any] = {"status": "disabled"}
    if config.activation_debug_samples > 0:
        try:
            activation_debug = debug_quantization_loss(
                source,
                quantized_path,
                output / "activation-debug",
                reader=DeterministicCalibrationDataReader(
                    manifest,
                    root,
                    preprocessing,
                    limit=min(config.activation_debug_samples, config.calibration_samples),
                    seed=config.seed,
                    validate_dataset=False,
                ),
                sample_limit=config.activation_debug_samples,
            )
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            activation_debug = {
                "status": "unavailable",
                "error": str(exc),
                "interpretation": (
                    "Activation diagnostics failed; primary FP32/INT8 audit continues."
                ),
            }

    progress("evaluating", 65, "Evaluating FP32 and INT8 models on the same split")
    profile_dir = output / "runtime-profiles"
    fp32_profile_prefix = None
    int8_profile_prefix = None
    if config.enable_runtime_profiling:
        profile_dir.mkdir(parents=True, exist_ok=True)
        fp32_profile_prefix = profile_dir / "fp32"
        int8_profile_prefix = profile_dir / "int8"
    fp32 = evaluate_classifier(
        source,
        manifest,
        root,
        preprocessing,
        split=config.evaluation_split,
        provider=config.execution_provider,
        warmup_runs=config.warmup_runs,
        benchmark_runs=config.benchmark_runs,
        intra_op_num_threads=config.intra_op_num_threads,
        inter_op_num_threads=config.inter_op_num_threads,
        profile_output_prefix=fp32_profile_prefix,
    )
    int8 = evaluate_classifier(
        quantized_path,
        manifest,
        root,
        preprocessing,
        split=config.evaluation_split,
        provider=config.execution_provider,
        warmup_runs=config.warmup_runs,
        benchmark_runs=config.benchmark_runs,
        intra_op_num_threads=config.intra_op_num_threads,
        inter_op_num_threads=config.inter_op_num_threads,
        profile_output_prefix=int8_profile_prefix,
    )
    comparison = compare_evaluations(fp32, int8)
    runtime_intelligence = compare_runtime_profiles(fp32, int8)

    # Slice comparisons are paired on the same manifest records. A mismatch is a
    # pipeline integrity error, not a reason to silently drop a slice.
    slice_results: list[SliceResult] = []
    if fp32["slice_accuracy"].keys() != int8["slice_accuracy"].keys():
        raise ValueError("FP32 and INT8 slice groups differ")
    for slice_name in sorted(fp32["slice_accuracy"]):
        float_slice = fp32["slice_accuracy"][slice_name]
        int8_slice = int8["slice_accuracy"][slice_name]
        if float_slice["count"] != int8_slice["count"]:
            raise ValueError(f"FP32 and INT8 sample counts differ for slice {slice_name!r}")
        slice_count = int8_slice["count"]
        slice_drop_pp = (float_slice["accuracy"] - int8_slice["accuracy"]) * 100.0
        slice_results.append(
            SliceResult(
                name=slice_name,
                count=slice_count,
                metrics={
                    "fp32_top1_accuracy": _metric(
                        float_slice["accuracy"],
                        "ratio",
                        slice_count,
                        float_slice.get("confidence_interval"),
                    ),
                    "int8_top1_accuracy": _metric(
                        int8_slice["accuracy"],
                        "ratio",
                        slice_count,
                        int8_slice.get("confidence_interval"),
                    ),
                    "accuracy_drop": _metric(slice_drop_pp, "percentage_points", slice_count),
                },
            )
        )

    gates = [
        QualityGate(
            name="maximum_accuracy_drop",
            metric="accuracy_drop_pp",
            observed=comparison["accuracy_drop_pp"],
            threshold=config.max_accuracy_drop_pp,
            comparison="<=",
            passed=comparison["accuracy_drop_pp"] <= config.max_accuracy_drop_pp,
            explanation="Absolute top-1 accuracy regression in percentage points.",
        )
    ]
    if config.max_p95_latency_ms is not None:
        observed = int8["latency_ms"]["p95_ms"]
        gates.append(
            QualityGate(
                name="maximum_int8_p95_latency",
                metric="p95_latency_ms",
                observed=observed,
                threshold=config.max_p95_latency_ms,
                comparison="<=",
                passed=observed <= config.max_p95_latency_ms,
                explanation=(f"INT8 p95 latency measured with {config.execution_provider}."),
            )
        )

    flagged_slices = [
        slice_result.name
        for slice_result in slice_results
        if 0 < config.min_slice_samples and slice_result.count < config.min_slice_samples
    ]
    slice_support = {
        "min_slice_samples": config.min_slice_samples,
        "flagged_slices": flagged_slices,
        "gated": False,
        "interpretation": (
            "Slices below the configured minimum sample count are flagged for review; "
            "they do not affect gate pass/fail status."
        ),
    }
    slice_support_warnings = [
        (
            f"Slice {name!r} has {next(s.count for s in slice_results if s.name == name)} "
            f"samples, below min_slice_samples={config.min_slice_samples}; flagged, not gated."
        )
        for name in flagged_slices
    ]
    status = "passed" if all(gate.passed for gate in gates) else "failed"
    provenance = build_provenance(
        config=config,
        config_path=config_file,
        manifest_path=manifest_path,
        source_model_path=source,
        quantized_model_path=quantized_path,
        preprocessing=preprocessing,
        calibration_sample_ids=reader.sample_ids,
        active_providers=fp32["providers_used"],
    )
    quantization_intelligence: dict[str, Any]
    try:
        quantization_intelligence = analyze_quantization_graph(source, quantized_path)
    except (ValueError, RuntimeError, OSError) as exc:
        quantization_intelligence = {
            "available": False,
            "error": str(exc),
            "interpretation": [
                "Quantization graph diagnostics could not be completed; "
                "core audit results remain available."
            ],
        }

    report = ExperimentReport(
        run_id=run_id,
        status=status,
        model={
            "source_path": str(source),
            "source_sha256": model_manifest.model_sha256,
            "source_size_bytes": model_manifest.model_size_bytes,
            "quantized_path": str(quantized_path),
            "quantized_sha256": _sha256(quantized_path),
            "quantized_size_bytes": quantized_path.stat().st_size,
            "intake": model_manifest.model_dump(mode="json"),
            "quantization": quantization,
        },
        environment=provenance["environment"],
        datasets={
            **dataset_summary,
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "evaluation_split": config.evaluation_split,
            "calibration": reader.summary(),
            "representativeness": representativeness,
        },
        metrics={
            "fp32_top1_accuracy": _metric(
                fp32["top1_accuracy"],
                "ratio",
                fp32["sample_count"],
                fp32["accuracy_confidence_interval"],
            ),
            "int8_top1_accuracy": _metric(
                int8["top1_accuracy"],
                "ratio",
                int8["sample_count"],
                int8["accuracy_confidence_interval"],
            ),
            "accuracy_drop": _metric(
                comparison["accuracy_drop_pp"],
                "percentage_points",
                int8["sample_count"],
            ),
            "fp32_p50_latency": _metric(
                fp32["latency_ms"]["p50_ms"], "ms", fp32["latency_observations"]
            ),
            "fp32_p95_latency": _metric(
                fp32["latency_ms"]["p95_ms"], "ms", fp32["latency_observations"]
            ),
            "fp32_p99_latency": _metric(
                fp32["latency_ms"]["p99_ms"], "ms", fp32["latency_observations"]
            ),
            "fp32_latency_stddev": _metric(
                fp32["latency_ms"]["stddev_ms"], "ms", fp32["latency_observations"]
            ),
            "fp32_throughput": _metric(
                fp32["throughput_samples_per_second"],
                "samples_per_second",
                fp32["latency_observations"],
            ),
            "int8_p50_latency": _metric(
                int8["latency_ms"]["p50_ms"], "ms", int8["latency_observations"]
            ),
            "int8_p95_latency": _metric(
                int8["latency_ms"]["p95_ms"], "ms", int8["latency_observations"]
            ),
            "int8_p99_latency": _metric(
                int8["latency_ms"]["p99_ms"], "ms", int8["latency_observations"]
            ),
            "int8_latency_stddev": _metric(
                int8["latency_ms"]["stddev_ms"], "ms", int8["latency_observations"]
            ),
            "int8_throughput": _metric(
                int8["throughput_samples_per_second"],
                "samples_per_second",
                int8["latency_observations"],
            ),
            "speedup": _metric(comparison["speedup"], "ratio", int8["sample_count"]),
            "model_size_reduction": _metric(
                comparison["model_size_reduction_percent"], "percent", 1
            ),
        },
        gates=gates,
        slices=slice_results,
        diagnostics={
            "model_contract": model_contract,
            "provenance": provenance,
            "paired_prediction_analysis": comparison["paired_prediction_analysis"],
            "quantization_intelligence": quantization_intelligence,
            "activation_debug": activation_debug,
            "runtime_profiling": {
                "enabled": config.enable_runtime_profiling,
                "fp32": fp32["runtime_profile"],
                "int8": int8["runtime_profile"],
            },
            "runtime_intelligence": runtime_intelligence,
            "statistical_interpretation": (
                "Wilson score intervals are marginal accuracy intervals; exact McNemar "
                "uses paired correctness discordances. Neither alone establishes "
                "deployment safety."
            ),
            "slice_support": slice_support,
        },
        warnings=[
            "Initial evaluator: single-input image classification with integer class-index labels.",
            *representativeness["warnings"],
            *warnings_list,
            *slice_support_warnings,
            (
                "Accuracy confidence intervals use the 95% Wilson score method; interpret "
                "cautiously for small or non-representative evaluation sets."
            ),
            (
                "Latency is measured on the selected ONNX Runtime provider in this "
                "environment; it is not a target-device guarantee."
            ),
            (
                "Use validation for iterative decisions. Keep the test split held out "
                "for final confirmation."
            ),
        ],
    )
    progress("reporting", 90, "Writing JSON and HTML audit reports")
    report_path = write_json_report(report, output / "audit.json")
    write_html_report(
        report,
        {
            "fp32": fp32,
            "int8": int8,
            "comparison": comparison,
            "quantization_intelligence": quantization_intelligence,
            "activation_debug": activation_debug,
            "runtime_profiling": report.diagnostics["runtime_profiling"],
        },
        output / "audit.html",
    )
    (output / "config.snapshot.yaml").write_text(
        config_file.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return report_path
