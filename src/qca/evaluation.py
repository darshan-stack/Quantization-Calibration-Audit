"""Paired image-classification evaluation and runtime benchmarking."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from qca.calibration import ImagePreprocessing, preprocess_image
from qca.datasets import DatasetManifest
from qca.metrics import accuracy_drop, exact_mcnemar_pvalue, latency_summary, wilson_interval
from qca.runtime_adapters import ONNXRuntimeAdapter, RuntimeAdapter, RuntimeSessionConfig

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
    """Summarize ORT node events, including operator timing and provider hotspots."""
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
    operator_duration_us: dict[str, float] = {}
    provider_operator_nodes: dict[tuple[str, str], int] = {}
    provider_operator_duration_us: dict[tuple[str, str], float] = {}
    slowest_events: list[dict[str, Any]] = []
    node_event_count = 0
    duration_event_count = 0

    for event_index, event in enumerate(events):
        if not isinstance(event, dict) or event.get("cat") != "Node":
            continue
        if event.get("ph") != "X":
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        provider = args.get("provider")
        if not isinstance(provider, str) or not provider:
            continue

        raw_op_name = args.get("op_name")
        operator_name = (
            raw_op_name if isinstance(raw_op_name, str) and raw_op_name else None
        )
        node_event_count += 1
        provider_nodes[provider] = provider_nodes.get(provider, 0) + 1
        if operator_name is not None:
            operator_nodes[operator_name] = operator_nodes.get(operator_name, 0) + 1
            key = (provider, operator_name)
            provider_operator_nodes[key] = provider_operator_nodes.get(key, 0) + 1

        duration = event.get("dur")
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isfinite(float(duration))
            or duration < 0
        ):
            continue

        duration_us = float(duration)
        duration_event_count += 1
        provider_duration_us[provider] = provider_duration_us.get(provider, 0.0) + duration_us
        if operator_name is not None:
            operator_duration_us[operator_name] = (
                operator_duration_us.get(operator_name, 0.0) + duration_us
            )
            key = (provider, operator_name)
            provider_operator_duration_us[key] = (
                provider_operator_duration_us.get(key, 0.0) + duration_us
            )

        slowest_events.append(
            {
                "event_index": event_index,
                "provider": provider,
                "op_name": operator_name,
                "node_name": args.get("node_name") or event.get("name"),
                "duration_ms": duration_us / 1000.0,
            }
        )
        slowest_events.sort(key=lambda item: (-item["duration_ms"], item["event_index"]))
        del slowest_events[20:]

    provider_operator_profiles: dict[str, dict[str, Any]] = {}
    for provider, op_name in sorted(provider_operator_nodes):
        provider_operator_profiles.setdefault(provider, {})[op_name] = {
            "node_event_count": provider_operator_nodes[(provider, op_name)],
            "compute_time_ms": provider_operator_duration_us.get((provider, op_name), 0.0)
            / 1000.0,
        }

    return {
        "profile_path": str(path),
        "node_event_count": node_event_count,
        "duration_observed_node_event_count": duration_event_count,
        "duration_missing_node_event_count": node_event_count - duration_event_count,
        "provider_node_counts": dict(sorted(provider_nodes.items())),
        "operator_node_counts": dict(sorted(operator_nodes.items())),
        "provider_compute_time_ms": {
            name: duration / 1000.0 for name, duration in sorted(provider_duration_us.items())
        },
        "operator_compute_time_ms": {
            name: duration / 1000.0 for name, duration in sorted(operator_duration_us.items())
        },
        "provider_operator_profiles": provider_operator_profiles,
        "slowest_node_events": slowest_events,
        "slowest_node_events_limit": 20,
        "interpretation": (
            "Counts and durations are ONNX Runtime trace node events. Operator and provider "
            "durations are accumulated trace-event durations, not isolated kernel timings; "
            "overlapping events may make totals differ from wall-clock latency. They do not "
            "measure GPU utilization, power, memory bandwidth, or end-to-end latency."
        ),
    }


def _provider_execution_evidence(
    requested_provider: str,
    available_providers: list[str],
    registered_providers: list[str],
    trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate provider registration from node-placement evidence in an ORT trace."""
    node_counts = (
        trace.get("provider_node_counts", {})
        if isinstance(trace, dict)
        else {}
    )
    if not isinstance(node_counts, dict):
        node_counts = {}
    normalized_counts = {
        str(name): int(count)
        for name, count in node_counts.items()
        if isinstance(name, str) and isinstance(count, int) and count >= 0
    }
    observed_count = sum(normalized_counts.values())
    requested_count = normalized_counts.get(requested_provider, 0)
    other_counts = {
        name: count for name, count in normalized_counts.items() if name != requested_provider
    }
    trace_enabled = trace is not None
    if not trace_enabled:
        trace_status = "not_enabled"
        assessment = "not_profiled"
    elif observed_count == 0:
        trace_status = "no_node_events"
        assessment = "no_node_events"
    elif requested_count == 0:
        trace_status = "observed"
        assessment = "requested_provider_not_observed"
    elif other_counts:
        trace_status = "observed"
        assessment = "requested_provider_and_other_providers_observed"
    else:
        trace_status = "observed"
        assessment = "requested_provider_only_observed"

    return {
        "requested_provider": requested_provider,
        "requested_provider_available": requested_provider in available_providers,
        "requested_provider_registered": requested_provider in registered_providers,
        "available_providers": list(available_providers),
        "session_registered_providers": list(registered_providers),
        "cpu_fallback_registered": (
            requested_provider != "CPUExecutionProvider"
            and "CPUExecutionProvider" in registered_providers
        ),
        "cpu_fallback_observed": (
            requested_provider != "CPUExecutionProvider"
            and normalized_counts.get("CPUExecutionProvider", 0) > 0
        ) if trace_enabled else None,
        "cpu_fallback_node_events": (
            normalized_counts.get("CPUExecutionProvider", 0)
        ) if trace_enabled and requested_provider != "CPUExecutionProvider" else None,
        "trace_enabled": trace_enabled,
        "trace_status": trace_status,
        "assessment": assessment,
        "observed_node_event_count": observed_count if trace_enabled else None,
        "observed_provider_node_event_counts": (
            dict(sorted(normalized_counts.items())) if trace_enabled else None
        ),
        "requested_provider_node_events": requested_count if trace_enabled else None,
        "other_provider_node_events": (
            sum(other_counts.values()) if trace_enabled else None
        ),
        "other_observed_providers": sorted(other_counts) if trace_enabled else None,
        "requested_provider_node_event_share": (
            requested_count / observed_count if observed_count else None
        ) if trace_enabled else None,
        "interpretation": (
            "Session provider registration and available-provider lists are "
            "capability/configuration "
            "signals, not proof of node execution. When profiling is enabled, node-event provider "
            "labels are observed placement evidence for the profiled run; event counts are not "
            "unique graph-node counts and do not measure accelerator utilization."
        ),
    }


_ACCELERATOR_PROVIDER_HINTS = ("CUDA", "TENSORRT", "ROCM", "MIGRAPHX", "DML", "OPENVINO")


class _AcceleratorMonitor:
    """Sample accelerator memory/power only through a real vendor interface (NVML).

    CPU-only runs are explicitly marked not applicable rather than reporting
    inferred or fabricated accelerator numbers.
    """

    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.device_index = 0
        self.status = "not_applicable"
        self.reason: str | None = "No accelerator execution provider requested."
        self._nvml: Any = None
        self._handle: Any = None
        self._peak_memory_mb: float | None = None
        self._peak_power_w: float | None = None
        self._memory_total_mb: float | None = None
        self._device_name: str | None = None
        if not any(hint in provider.upper() for hint in _ACCELERATOR_PROVIDER_HINTS):
            return
        try:
            self.device_index = int(os.environ.get("QCA_ACCELERATOR_DEVICE_INDEX", "0"))
        except ValueError:
            self.status = "unavailable"
            self.reason = "QCA_ACCELERATOR_DEVICE_INDEX must be an integer."
            return
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError:
            self.status = "unavailable"
            self.reason = (
                "pynvml is not installed; install qca[accelerator] to measure NVIDIA devices."
            )
            return
        try:
            self._nvml = pynvml
            pynvml.nvmlInit()
            count = int(pynvml.nvmlDeviceGetCount())
            if count <= 0:
                self.status = "unavailable"
                self.reason = "NVML reported no devices."
                self._shutdown()
                return
            if not 0 <= self.device_index < count:
                self.status = "unavailable"
                self.reason = (
                    f"QCA_ACCELERATOR_DEVICE_INDEX={self.device_index} is outside "
                    f"device count {count}."
                )
                self._shutdown()
                return
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._device_name = (
                name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
            )
            self.status = "measured"
            self.reason = None
            self.sample()
        except Exception as exc:
            self.status = "unavailable"
            self.reason = f"NVML initialization failed: {exc}"
            self._shutdown()

    def sample(self) -> None:
        if self._nvml is None or self._handle is None:
            return
        try:
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            used_mb = float(memory.used) / (1024.0 * 1024.0)
            self._peak_memory_mb = (
                used_mb if self._peak_memory_mb is None else max(self._peak_memory_mb, used_mb)
            )
            self._memory_total_mb = float(memory.total) / (1024.0 * 1024.0)
        except Exception:
            pass
        try:
            power_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            self._peak_power_w = (
                power_w if self._peak_power_w is None else max(self._peak_power_w, power_w)
            )
        except Exception:
            pass

    def _shutdown(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None

    def finish(self) -> dict[str, Any]:
        if self.status == "measured":
            self.sample()
            self._shutdown()
        measured = self.status == "measured"
        return {
            "status": self.status,
            "provider": self.provider,
            "device_index": self.device_index if measured else None,
            "device_name": self._device_name,
            "peak_memory_used_mb": (
                round(self._peak_memory_mb, 2) if self._peak_memory_mb is not None else None
            ),
            "memory_total_mb": (
                round(self._memory_total_mb, 2) if self._memory_total_mb is not None else None
            ),
            "peak_power_w": (
                round(self._peak_power_w, 3) if self._peak_power_w is not None else None
            ),
            "power_measurement": (
                "NVML nvmlDeviceGetPowerUsage" if self._peak_power_w is not None else None
            ),
            "interpretation": (
                "Device-wide NVML peak observations sampled during evaluation; memory is "
                "shared across processes on the device and this is not a per-process or "
                "cross-hardware guarantee."
                if measured
                else self.reason
            ),
        }


def _collect_runtime_profile(
    available_providers: list[str] | None = None,
) -> dict[str, Any]:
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
            "available": list(available_providers or []),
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
    runtime_adapter: RuntimeAdapter | None = None,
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

    adapter = runtime_adapter or ONNXRuntimeAdapter()
    session = adapter.create_session(
        model,
        RuntimeSessionConfig(
            provider=provider,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
            profile_output_prefix=(
                Path(profile_output_prefix) if profile_output_prefix is not None else None
            ),
        ),
    )
    with closing(session):
        providers_used = list(session.active_providers)
        inputs = {item.name: item for item in session.inputs}
        if set(inputs) != {preprocessing.input_name}:
            raise ValueError(
                "Classifier evaluator requires exactly one model input matching "
                f"{preprocessing.input_name!r}; model inputs: {sorted(inputs)}"
            )
        outputs = session.outputs
        if len(outputs) != 1:
            raise ValueError(f"Classifier evaluator requires one output; model has {len(outputs)}")

        correct = 0
        invocation_latencies_ms: list[float] = []
        per_class: dict[str, dict[str, int]] = {}
        slice_buckets: dict[str, dict[str, int]] = {}
        sample_ids: list[str] = []
        correctness: list[bool] = []
        accelerator_monitor = _AcceleratorMonitor(provider)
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
            accelerator_monitor.sample()

        accelerator_profile = accelerator_monitor.finish()
        class_accuracy = {
            label: values["correct"] / values["total"]
            for label, values in sorted(per_class.items())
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
        available_providers = list(adapter.available_providers)
        runtime_profile: dict[str, Any] = _collect_runtime_profile(available_providers)
        runtime_profile["runtime"] = {
            "name": adapter.runtime_name,
            "version": session.runtime_version,
        }
        runtime_profile["providers"]["active"] = providers_used  # Legacy alias; registration only.
        runtime_profile["providers"]["session_registered"] = providers_used
        runtime_profile["accelerator"] = accelerator_profile
        trace: dict[str, Any] | None = None
        if profile_output_prefix is not None:
            if adapter.runtime_name != "onnxruntime":
                raise RuntimeError(
                    "ORT trace summarization is currently supported only by ONNX Runtime."
                )
            if not session.supports_profiling:
                raise RuntimeError(
                    f"Runtime adapter {adapter.runtime_name!r} does not support profiling"
                )
            profile_path = session.end_profiling()
            if profile_path is None:
                raise RuntimeError(
                    f"Runtime adapter {adapter.runtime_name!r} did not return a profile path"
                )
            trace = _summarize_runtime_profile(profile_path)
            runtime_profile = {**trace, **runtime_profile, "ort_trace": trace}
        provider_execution = _provider_execution_evidence(
            provider, available_providers, providers_used, trace
        )
        runtime_profile["providers"]["execution_evidence"] = provider_execution
        return {
            "model_sha256": _sha256(model),
            "model_size_bytes": model.stat().st_size,
            "split": split,
            "sample_ids": sample_ids,
            "provider_requested": provider,
            # Backward-compatible field: this is the session's registered provider order,
            # not proof that every provider executed graph nodes.
            "providers_used": providers_used,
            "providers_registered": providers_used,
            "provider_execution": provider_execution,
            "session_options": {
                "intra_op_num_threads": intra_op_num_threads,
                "inter_op_num_threads": inter_op_num_threads,
                "thread_count_semantics": (
                    "0 delegates thread-count selection to the selected runtime."
                ),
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
                "Latency measured is synchronous runtime session.run wall-clock time only. "
                "Image decoding, preprocessing, data transfer, and application "
                "overhead are excluded. "
                "This is not an end-to-end pipeline latency measurement."
            ),
            "runtime_profile": runtime_profile,
            "measurement_note": (
                "Per-invocation model-call wall-clock latency on the selected runtime "
                "provider; excludes preprocessing and is not a hard real-time, power, or "
                "sensor-to-actuator measurement. This is a model-only latency measurement; "
                "end-to-end latency including preprocessing, I/O, and application "
                "logic will be higher."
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


def compare_runtime_profiles(
    reference: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    """Compare FP32/INT8 ORT trace placement and operator timings without conflating latency."""
    reference_profile = reference.get("runtime_profile")
    candidate_profile = candidate.get("runtime_profile")
    reference_trace = (
        reference_profile.get("ort_trace") if isinstance(reference_profile, dict) else None
    )
    candidate_trace = (
        candidate_profile.get("ort_trace") if isinstance(candidate_profile, dict) else None
    )

    def counts(trace: Any) -> dict[str, int]:
        raw = trace.get("provider_node_counts", {}) if isinstance(trace, dict) else {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(provider): int(count)
            for provider, count in raw.items()
            if isinstance(provider, str)
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count >= 0
        }

    fp32_counts = counts(reference_trace)
    int8_counts = counts(candidate_trace)
    provider_names = sorted(set(fp32_counts) | set(int8_counts))
    provider_deltas = {
        provider: {
            "fp32_node_events": fp32_counts.get(provider, 0),
            "int8_node_events": int8_counts.get(provider, 0),
            "delta_node_events": int8_counts.get(provider, 0) - fp32_counts.get(provider, 0),
        }
        for provider in provider_names
    }
    requested_provider = candidate.get("provider_requested")
    cpu_fallback_delta = (
        int8_counts.get("CPUExecutionProvider", 0)
        - fp32_counts.get("CPUExecutionProvider", 0)
    )
    if reference_trace is None and candidate_trace is None:
        trace_status = "not_profiled"
    elif reference_trace is None or candidate_trace is None:
        trace_status = "incomplete"
    else:
        trace_status = "compared"

    def operator_profiles(trace: Any) -> dict[tuple[str, str], dict[str, Any]]:
        raw = trace.get("provider_operator_profiles", {}) if isinstance(trace, dict) else {}
        result: dict[tuple[str, str], dict[str, Any]] = {}
        if not isinstance(raw, dict):
            return result
        for provider, operators in raw.items():
            if not isinstance(provider, str) or not isinstance(operators, dict):
                continue
            for operator, values in operators.items():
                if isinstance(operator, str) and isinstance(values, dict):
                    result[(provider, operator)] = values
        return result

    fp32_operators = operator_profiles(reference_trace)
    int8_operators = operator_profiles(candidate_trace)
    operator_deltas: list[dict[str, Any]] = []
    if trace_status == "compared":
        for provider, operator in sorted(set(fp32_operators) | set(int8_operators)):
            before = fp32_operators.get((provider, operator), {})
            after = int8_operators.get((provider, operator), {})
            before_ms = before.get("compute_time_ms", 0.0)
            after_ms = after.get("compute_time_ms", 0.0)
            if not isinstance(before_ms, (int, float)) or isinstance(before_ms, bool):
                before_ms = 0.0
            if not isinstance(after_ms, (int, float)) or isinstance(after_ms, bool):
                after_ms = 0.0
            delta_ms = float(after_ms) - float(before_ms)
            operator_deltas.append(
                {
                    "provider": provider,
                    "op_name": operator,
                    "fp32_node_events": before.get("node_event_count", 0),
                    "int8_node_events": after.get("node_event_count", 0),
                    "fp32_trace_duration_ms": float(before_ms),
                    "int8_trace_duration_ms": float(after_ms),
                    "trace_duration_delta_ms": delta_ms,
                    "trace_duration_change_percent": (
                        delta_ms / float(before_ms) * 100.0 if float(before_ms) > 0 else None
                    ),
                }
            )
        operator_deltas.sort(
            key=lambda item: (
                -abs(item["trace_duration_delta_ms"]),
                item["provider"],
                item["op_name"],
            )
        )

    fp32_latency = reference.get("latency_ms", {})
    int8_latency = candidate.get("latency_ms", {})

    def latency_value(values: Any, key: str) -> float | None:
        value = values.get(key) if isinstance(values, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    latency_comparison: dict[str, Any] = {}
    percentiles = (("mean", "mean_ms"), ("p50", "p50_ms"), ("p95", "p95_ms"), ("p99", "p99_ms"))
    for percentile, key in percentiles:
        fp32_value = latency_value(fp32_latency, key)
        int8_value = latency_value(int8_latency, key)
        latency_comparison[percentile] = {
            "fp32_ms": fp32_value,
            "int8_ms": int8_value,
            "change_percent": (
                (int8_value - fp32_value) / fp32_value * 100.0
                if fp32_value is not None and int8_value is not None and fp32_value > 0
                else None
            ),
        }

    return {
        "trace_status": trace_status,
        "requested_provider": requested_provider,
        "observed_providers_fp32": sorted(fp32_counts) if reference_trace is not None else None,
        "observed_providers_int8": sorted(int8_counts) if candidate_trace is not None else None,
        "providers_added_after_quantization": (
            sorted(set(int8_counts) - set(fp32_counts)) if trace_status == "compared" else None
        ),
        "providers_removed_after_quantization": (
            sorted(set(fp32_counts) - set(int8_counts)) if trace_status == "compared" else None
        ),
        "provider_node_event_comparison": provider_deltas if trace_status == "compared" else None,
        "cpu_fallback": {
            "fp32_node_events": (
                fp32_counts.get("CPUExecutionProvider", 0) if reference_trace is not None else None
            ),
            "int8_node_events": (
                int8_counts.get("CPUExecutionProvider", 0) if candidate_trace is not None else None
            ),
            "delta_node_events": cpu_fallback_delta if trace_status == "compared" else None,
            "increased_after_quantization": (
                cpu_fallback_delta > 0 if trace_status == "compared" else None
            ),
            "assessment": (
                "not_applicable"
                if requested_provider == "CPUExecutionProvider"
                else "not_profiled"
                if trace_status == "not_profiled"
                else "incomplete"
                if trace_status == "incomplete"
                else "increased"
                if cpu_fallback_delta > 0
                else "not_increased"
            ),
        },
        "operator_trace_duration_comparison": (
            operator_deltas[:20] if trace_status == "compared" else None
        ),
        "operator_trace_duration_comparison_limit": 20,
        "model_only_latency_comparison": latency_comparison,
        "interpretation": (
            "Provider and operator comparisons are based on ONNX Runtime trace node events. "
            "Event counts are not unique graph-node counts; accumulated event durations can "
            "overlap and are not isolated kernel timings. CPU placement is evidence to inspect, "
            "not proof of a performance regression. Model-only session.run latency is measured "
            "separately and excludes preprocessing and application overhead. Correlation does "
            "not establish that a placement change caused a latency change."
        ),
    }
