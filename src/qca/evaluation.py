"""Paired image-classification evaluation and runtime benchmarking."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from qca.calibration import ImagePreprocessing, preprocess_image
from qca.datasets import DatasetManifest
from qca.metrics import accuracy_drop, exact_mcnemar_pvalue, latency_summary, wilson_interval

try:
    import psutil
except ImportError:  # pragma: no cover - optional dependency
    psutil = None  # type: ignore[assignment]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_runtime_profile(profile_path: str | Path) -> dict[str, Any]:
    """Summarize ONNX Runtime trace node events without claiming device utilization."""
    path = Path(profile_path).resolve(strict=True)
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read ONNX Runtime profile {path}: {exc}") from exc
    if not isinstance(events, list):
        raise ValueError("ONNX Runtime profile must contain a JSON event list")

    provider_nodes: dict[str, int] = {}
    operator_nodes: dict[str, int] = {}
    provider_duration_us: dict[str, float] = {}
    node_event_count = 0
    for event in events:
        if not isinstance(event, dict) or event.get("cat") != "Node":
            continue
        if event.get("ph") != "X":
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        provider = args.get("provider")
        op_name = args.get("op_name")
        if not isinstance(provider, str) or not provider:
            continue
        node_event_count += 1
        provider_nodes[provider] = provider_nodes.get(provider, 0) + 1
        if isinstance(op_name, str) and op_name:
            operator_nodes[op_name] = operator_nodes.get(op_name, 0) + 1
        duration = event.get("dur")
        if isinstance(duration, (int, float)) and duration >= 0:
            provider_duration_us[provider] = (
                provider_duration_us.get(provider, 0.0) + float(duration)
            )

    return {
        "profile_path": str(path),
        "node_event_count": node_event_count,
        "provider_node_counts": dict(sorted(provider_nodes.items())),
        "operator_node_counts": dict(sorted(operator_nodes.items())),
        "provider_compute_time_ms": {
            name: duration / 1000.0
            for name, duration in sorted(provider_duration_us.items())
        },
        "interpretation": (
            "Counts and durations are ONNX Runtime trace node events. They do not "
            "measure GPU utilization, power, memory bandwidth, or end-to-end latency."
        ),
    }


def _collect_runtime_profile() -> dict[str, Any]:
    """Collect runtime profiling data including memory and hardware fingerprints."""
    profile: dict[str, Any] = {
        "collection_timestamp": time.time(),
        "process": {
            "pid": os.getpid(),
            "cpu_percent": psutil.Process().cpu_percent() if psutil else None,
            "memory_rss_mb": None,
            "memory_vms_mb": None,
        },
        "system": {
            "total_memory_mb": None,
            "available_memory_mb": None,
            "cpu_count_logical": os.cpu_count(),
            "cpu_count_physical": None,
            "platform": platform.platform(),
            "processor": platform.processor() or None,
            "machine": platform.machine(),
        },
        "providers": {
            "available": [],
            "active": [],
        },
    }

    if psutil:
        try:
            proc = psutil.Process()
            mem = proc.memory_info()
            profile["process"]["memory_rss_mb"] = round(mem.rss / (1024 * 1024), 2)
            profile["process"]["memory_vms_mb"] = round(mem.vms / (1024 * 1024), 2)
            total_mb = psutil.virtual_memory().total / (1024 * 1024)
            available_mb = psutil.virtual_memory().available / (1024 * 1024)
            profile["system"]["total_memory_mb"] = round(total_mb, 2)
            profile["system"]["available_memory_mb"] = round(available_mb, 2)
            profile["system"]["cpu_count_physical"] = psutil.cpu_count(logical=False)
        except Exception:
            pass

    # Try to collect ONNX Runtime provider info
    try:
        import onnxruntime as ort
        profile["providers"]["available"] = ort.get_available_providers()
    except Exception:
        pass

    return profile


def evaluate_classifier(
    model_path: str | Path,
    manifest: DatasetManifest,
    dataset_root: str | Path,
    preprocessing: ImagePreprocessing,
    *,
    split: str = "test",
    provider: str = "CPUExecutionProvider",
    warmup_runs: int = 5,
    benchmark_runs: int = 30,
    intra_op_num_threads: int = 0,
    inter_op_num_threads: int = 0,
    profile_output_prefix: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate top-1 classification and report per-invocation latency distribution.

    Every timed invocation is retained for percentile calculation. This avoids the
    previous estimator that took one median per image and then calculated p95 over
    those medians, which understated within-image runtime variation.
    """
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("warmup_runs must be >= 0 and benchmark_runs must be >= 1")
    if intra_op_num_threads < 0 or inter_op_num_threads < 0:
        raise ValueError("ONNX Runtime thread counts must be >= 0 (0 means runtime default)")
    model = Path(model_path).resolve(strict=True)
    root = Path(dataset_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root}")
    records = [sample for sample in manifest.samples if sample.split == split]
    if not records:
        raise ValueError(f"No samples found for evaluation split {split!r}")
    if any(sample.label is None for sample in records):
        raise ValueError(f"Every {split} sample must have a label")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = intra_op_num_threads
    session_options.inter_op_num_threads = inter_op_num_threads
    if profile_output_prefix is not None:
        session_options.enable_profiling = True
        session_options.profile_file_prefix = str(profile_output_prefix)
    session = ort.InferenceSession(str(model), sess_options=session_options, providers=[provider])
    providers_used = session.get_providers()
    if not providers_used or providers_used[0] != provider:
        raise RuntimeError(
            f"Requested provider {provider!r} was not selected; active providers: {providers_used}"
        )

    inputs = {item.name: item for item in session.get_inputs()}
    if set(inputs) != {preprocessing.input_name}:
        raise ValueError(
            "Classifier evaluator requires exactly one model input matching "
            f"{preprocessing.input_name!r}; model inputs: {sorted(inputs)}"
        )
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError(f"Classifier evaluator requires one output; model has {len(outputs)}")

    correct = 0
    invocation_latencies_ms: list[float] = []
    per_class: dict[str, dict[str, int]] = {}
    slice_buckets: dict[str, dict[str, int]] = {}
    sample_ids: list[str] = []
    correctness: list[bool] = []
    for record in records:
        image_path = (root / record.path).resolve(strict=True)
        try:
            image_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Evaluation sample escapes dataset root: {record.path}") from exc
        if not image_path.is_file():
            raise ValueError(f"Evaluation sample is not a file: {record.path}")
        tensor = preprocess_image(image_path, preprocessing)
        input_shape = inputs[preprocessing.input_name].shape
        model_shape = tuple(input_shape)
        data_shape = tuple(tensor.shape)
        if len(model_shape) != len(data_shape) or any(
            isinstance(expected, int) and expected > 0 and expected != observed
            for expected, observed in zip(model_shape, data_shape, strict=True)
        ):
            raise ValueError(
                f"Preprocessing tensor shape {data_shape} does not match model input "
                f"shape {model_shape}"
            )

        for _ in range(warmup_runs):
            session.run(None, {preprocessing.input_name: tensor})

        output: np.ndarray | None = None
        for _ in range(benchmark_runs):
            start = time.perf_counter()
            values = session.run(None, {preprocessing.input_name: tensor})
            invocation_latencies_ms.append((time.perf_counter() - start) * 1000.0)
            output = np.asarray(values[0])

        if output is None:
            raise RuntimeError("Inference produced no output")
        scores = output.reshape(-1)
        if scores.size < 2 or not np.isfinite(scores).all():
            raise ValueError(
                f"Invalid classifier output for sample {record.sample_id}: "
                "expected at least two finite class scores"
            )
        prediction_index = int(np.argmax(scores))
        try:
            expected_index = int(str(record.label))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Classification label for sample {record.sample_id!r} must be an "
                "integer class index; map semantic labels to model output indices "
                "in the dataset manifest."
            ) from exc
        if expected_index < 0 or expected_index >= scores.size:
            raise ValueError(
                f"Class index {expected_index} for sample {record.sample_id!r} is "
                f"outside model output range [0, {scores.size - 1}]"
            )
        prediction = str(prediction_index)
        expected = str(expected_index)
        is_correct = prediction == expected
        correct += int(is_correct)
        correctness.append(is_correct)
        bucket = per_class.setdefault(expected, {"correct": 0, "total": 0})
        bucket["correct"] += int(is_correct)
        bucket["total"] += 1
        for slice_name, slice_value in record.slices.items():
            slice_key = f"{slice_name}={slice_value}"
            slice_bucket = slice_buckets.setdefault(slice_key, {"correct": 0, "total": 0})
            slice_bucket["correct"] += int(is_correct)
            slice_bucket["total"] += 1
        sample_ids.append(record.sample_id)

    class_accuracy = {
        label: values["correct"] / values["total"] for label, values in sorted(per_class.items())
    }
    slice_accuracy = {
        name: {
            "accuracy": values["correct"] / values["total"],
            "correct": values["correct"],
            "count": values["total"],
            "confidence_interval": wilson_interval(values["correct"], values["total"])
            if values["total"] > 0
            else None,
        }
        for name, values in sorted(slice_buckets.items())
    }
    summary = latency_summary(invocation_latencies_ms)
    runtime_profile: dict[str, Any] = _collect_runtime_profile()
    runtime_profile["providers"]["active"] = providers_used
    if profile_output_prefix is not None:
        trace = _summarize_runtime_profile(session.end_profiling())
        runtime_profile = {**trace, **runtime_profile, "ort_trace": trace}
    return {
        "model_sha256": _sha256(model),
        "model_size_bytes": model.stat().st_size,
        "split": split,
        "sample_ids": sample_ids,
        "provider_requested": provider,
        "providers_used": providers_used,
        "session_options": {
            "intra_op_num_threads": intra_op_num_threads,
            "inter_op_num_threads": inter_op_num_threads,
            "thread_count_semantics": "0 delegates thread-count selection to ONNX Runtime.",
        },
        "sample_count": len(records),
        "top1_accuracy": correct / len(records),
        "accuracy_confidence_interval": wilson_interval(correct, len(records)),
        "correctness": correctness,
        "class_accuracy": class_accuracy,
        "slice_accuracy": slice_accuracy,
        "latency_ms": summary,
        "throughput_samples_per_second": (
            1000.0 / summary["mean_ms"] if summary["mean_ms"] > 0 else None
        ),
        "benchmark_runs_per_sample": benchmark_runs,
        "warmup_runs_per_sample": warmup_runs,
        "latency_observations": len(invocation_latencies_ms),
        "measurement_method": "All timed synchronous session.run invocations; preprocessing "
        "and warmup are excluded; percentiles are over individual invocation durations.",
        "measurement_scope": "model_only",
        "measurement_scope_description": (
            "Latency measured is ONNX Runtime session.run wall-clock time only. "
            "Image decoding, preprocessing, data transfer, and application overhead are excluded. "
            "This is not an end-to-end pipeline latency measurement."
        ),
        "runtime_profile": runtime_profile,
        "measurement_note": (
            "Per-invocation model-call wall-clock latency on the selected ONNX Runtime "
            "provider; excludes preprocessing and is not a hard real-time, power, or "
            "sensor-to-actuator measurement. This is a model-only latency measurement; "
            "end-to-end latency including preprocessing, I/O, and application logic will be higher."
        ),
    }


def compare_evaluations(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Calculate metrics only when the exact evaluation records are aligned."""
    if reference["split"] != candidate["split"]:
        raise ValueError("Reference and candidate must use the same evaluation split")
    if reference["sample_ids"] != candidate["sample_ids"]:
        raise ValueError("Reference and candidate sample IDs/order differ")
    if reference["sample_count"] != candidate["sample_count"]:
        raise ValueError("Reference and candidate evaluation sample counts differ")
    drop = accuracy_drop(reference["top1_accuracy"], candidate["top1_accuracy"])
    paired = zip(reference["correctness"], candidate["correctness"], strict=True)
    discordances = [(fp32_ok, int8_ok) for fp32_ok, int8_ok in paired]
    fp32_only_correct = sum(fp32_ok and not int8_ok for fp32_ok, int8_ok in discordances)
    int8_only_correct = sum(not fp32_ok and int8_ok for fp32_ok, int8_ok in discordances)
    ref_latency = reference["latency_ms"]["mean_ms"]
    cand_latency = candidate["latency_ms"]["mean_ms"]
    return {
        "accuracy_drop_pp": drop,
        "paired_prediction_analysis": {
            "fp32_correct_int8_incorrect": fp32_only_correct,
            "fp32_incorrect_int8_correct": int8_only_correct,
            "discordant_pairs": fp32_only_correct + int8_only_correct,
            "exact_mcnemar_p_value": exact_mcnemar_pvalue(fp32_only_correct, int8_only_correct),
            "method": (
                "Two-sided exact McNemar test on paired correctness outcomes; descriptive, "
                "not a deployment gate."
            ),
        },
        "mean_latency_change_percent": (
            (cand_latency - ref_latency) / ref_latency * 100.0 if ref_latency else None
        ),
        "speedup": ref_latency / cand_latency if cand_latency else None,
        "model_size_reduction_percent": (
            (1.0 - candidate["model_size_bytes"] / reference["model_size_bytes"]) * 100.0
            if reference["model_size_bytes"]
            else None
        ),
    }
