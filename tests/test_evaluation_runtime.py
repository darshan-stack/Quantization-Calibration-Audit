from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from qca import evaluation
from qca.calibration import ImagePreprocessing
from qca.datasets import DatasetManifest


class _Session:
    def __init__(self, _path, providers, sess_options=None):
        self.providers = providers
        self.sess_options = sess_options

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 2, 2])]

    def get_outputs(self):
        return [SimpleNamespace(name="scores", shape=[1, 2])]

    def run(self, _outputs, _inputs):
        return [np.asarray([[0.9, 0.1]], dtype=np.float32)]


def test_latency_percentiles_use_every_timed_invocation(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    (tmp_path / "a.png").write_bytes(b"image-a")
    (tmp_path / "b.png").write_bytes(b"image-b")
    manifest = DatasetManifest(
        dataset_name="latency-fixture",
        samples=[
            {"sample_id": "a", "path": "a.png", "split": "validation", "label": "0"},
            {"sample_id": "b", "path": "b.png", "split": "validation", "label": "0"},
        ],
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            __version__="test-ort-version",
            InferenceSession=_Session,
            get_available_providers=lambda: ["CPUExecutionProvider"],
            SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=0, inter_op_num_threads=0),
        ),
    )
    monkeypatch.setattr(
        evaluation,
        "preprocess_image",
        lambda _path, _spec: np.zeros((1, 3, 2, 2), dtype=np.float32),
    )

    # Six measured invocations: 1, 2, 3, 4, 5 and 100 ms.
    timestamps = iter(
        [
            0.000,
            0.001,
            0.001,
            0.003,
            0.003,
            0.006,
            0.006,
            0.010,
            0.010,
            0.015,
            0.015,
            0.115,
        ]
    )
    monkeypatch.setattr(evaluation.time, "perf_counter", lambda: next(timestamps))

    result = evaluation.evaluate_classifier(
        model,
        manifest,
        tmp_path,
        ImagePreprocessing(input_name="images", height=2, width=2),
        split="validation",
        warmup_runs=0,
        benchmark_runs=3,
        intra_op_num_threads=2,
        inter_op_num_threads=1,
    )

    assert result["latency_observations"] == 6
    assert result["session_options"]["intra_op_num_threads"] == 2
    assert result["session_options"]["inter_op_num_threads"] == 1
    assert result["latency_ms"]["count"] == 6
    assert result["latency_ms"]["p50_ms"] == 3.0
    assert result["latency_ms"]["p95_ms"] == 100.0
    assert result["latency_ms"]["p99_ms"] == 100.0
    assert result["top1_accuracy"] == 1.0
    assert result["providers_registered"] == ["CPUExecutionProvider"]
    assert result["runtime_profile"]["runtime"]["name"] == "onnxruntime"
    assert result["runtime_profile"]["providers"]["available"] == ["CPUExecutionProvider"]
    assert result["provider_execution"]["assessment"] == "not_profiled"
    assert result["provider_execution"]["observed_node_event_count"] is None


def test_accelerator_monitor_is_not_applicable_for_cpu_provider():
    profile = evaluation._AcceleratorMonitor("CPUExecutionProvider").finish()
    assert profile["status"] == "not_applicable"
    assert profile["peak_memory_used_mb"] is None
    assert profile["peak_power_w"] is None


def test_accelerator_monitor_uses_nvml_when_available(monkeypatch):
    memory_values = [100, 250, 180]
    power_values = [20_000, 35_000, 30_000]

    class _Memory:
        def __init__(self, used: int) -> None:
            self.used = used * 1024 * 1024
            self.total = 8192 * 1024 * 1024

    def memory_info(_handle):
        return _Memory(memory_values.pop(0))

    def power_usage(_handle):
        return power_values.pop(0)

    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda _index: object(),
        nvmlDeviceGetName=lambda _handle: b"Test GPU",
        nvmlDeviceGetMemoryInfo=memory_info,
        nvmlDeviceGetPowerUsage=power_usage,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    monitor = evaluation._AcceleratorMonitor("CUDAExecutionProvider")
    monitor.sample()
    monitor.sample()
    profile = monitor.finish()

    assert profile["status"] == "measured"
    assert profile["device_name"] == "Test GPU"
    assert profile["peak_memory_used_mb"] == 250.0
    assert profile["memory_total_mb"] == 8192.0
    assert profile["peak_power_w"] == 35.0
    assert profile["power_measurement"] == "NVML nvmlDeviceGetPowerUsage"


def test_thread_counts_must_be_non_negative(tmp_path):
    import pytest

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    manifest = DatasetManifest(
        dataset_name="thread-fixture",
        samples=[{"sample_id": "a", "path": "a.png", "split": "validation", "label": "0"}],
    )
    with pytest.raises(ValueError, match="thread counts"):
        evaluation.evaluate_classifier(
            model,
            manifest,
            tmp_path,
            ImagePreprocessing(input_name="images", height=2, width=2),
            split="validation",
            intra_op_num_threads=-1,
        )


def test_provider_registration_is_not_reported_as_execution_evidence():
    evidence = evaluation._provider_execution_evidence(
        "CUDAExecutionProvider",
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert evidence["requested_provider_available"] is True
    assert evidence["requested_provider_registered"] is True
    assert evidence["cpu_fallback_registered"] is True
    assert evidence["cpu_fallback_observed"] is None
    assert evidence["trace_enabled"] is False
    assert evidence["assessment"] == "not_profiled"
    assert evidence["observed_provider_node_event_counts"] is None
    assert evidence["requested_provider_node_events"] is None


def test_provider_execution_evidence_reports_observed_fallback_nodes():
    evidence = evaluation._provider_execution_evidence(
        "CUDAExecutionProvider",
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        {
            "node_event_count": 5,
            "provider_node_counts": {
                "CUDAExecutionProvider": 3,
                "CPUExecutionProvider": 2,
            },
        },
    )

    assert evidence["trace_enabled"] is True
    assert evidence["trace_status"] == "observed"
    assert evidence["assessment"] == "requested_provider_and_other_providers_observed"
    assert evidence["observed_node_event_count"] == 5
    assert evidence["requested_provider_node_events"] == 3
    assert evidence["other_provider_node_events"] == 2
    assert evidence["cpu_fallback_observed"] is True
    assert evidence["cpu_fallback_node_events"] == 2
    assert evidence["other_observed_providers"] == ["CPUExecutionProvider"]
    assert evidence["requested_provider_node_event_share"] == 0.6


def test_provider_execution_evidence_distinguishes_missing_provider_from_no_trace():
    evidence = evaluation._provider_execution_evidence(
        "CUDAExecutionProvider",
        ["CPUExecutionProvider"],
        ["CPUExecutionProvider"],
        {"node_event_count": 2, "provider_node_counts": {"CPUExecutionProvider": 2}},
    )

    assert evidence["requested_provider_available"] is False
    assert evidence["requested_provider_registered"] is False
    assert evidence["assessment"] == "requested_provider_not_observed"
    assert evidence["other_observed_providers"] == ["CPUExecutionProvider"]


def test_runtime_profile_summary_counts_node_events_by_provider(tmp_path):
    import json

    profile = tmp_path / "ort-profile.json"
    profile.write_text(
        json.dumps(
            [
                {
                    "cat": "Node",
                    "ph": "X",
                    "dur": 120.0,
                    "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"},
                },
                {
                    "cat": "Node",
                    "ph": "X",
                    "dur": 80.0,
                    "args": {"provider": "CPUExecutionProvider", "op_name": "Shape"},
                },
                {"cat": "Session", "ph": "X", "args": {}},
            ]
        ),
        encoding="utf-8",
    )

    summary = evaluation._summarize_runtime_profile(profile)

    assert summary["node_event_count"] == 2
    assert summary["provider_node_counts"] == {
        "CPUExecutionProvider": 1,
        "CUDAExecutionProvider": 1,
    }
    assert summary["operator_node_counts"] == {"Conv": 1, "Shape": 1}
    assert summary["provider_compute_time_ms"] == {
        "CPUExecutionProvider": 0.08,
        "CUDAExecutionProvider": 0.12,
    }


def test_runtime_profile_reports_provider_operator_hotspots_and_slowest_events(tmp_path):
    import json

    profile = tmp_path / "ort-hotspots.json"
    profile.write_text(
        json.dumps(
            [
                {
                    "cat": "Node",
                    "ph": "X",
                    "dur": 250.0,
                    "name": "Conv_0_kernel_time",
                    "args": {
                        "provider": "CUDAExecutionProvider",
                        "op_name": "Conv",
                        "node_name": "backbone/conv0",
                    },
                },
                {
                    "cat": "Node",
                    "ph": "X",
                    "dur": 900.0,
                    "name": "Shape_0_kernel_time",
                    "args": {
                        "provider": "CPUExecutionProvider",
                        "op_name": "Shape",
                        "node_name": "head/shape",
                    },
                },
                {
                    "cat": "Node",
                    "ph": "X",
                    "dur": 150.0,
                    "args": {
                        "provider": "CPUExecutionProvider",
                        "op_name": "Conv",
                        "node_name": "fallback/conv",
                    },
                },
                {
                    "cat": "Node",
                    "ph": "X",
                    "args": {"provider": "CPUExecutionProvider", "op_name": "Reshape"},
                },
                {"cat": "Session", "ph": "X", "dur": 5000.0, "args": {}},
            ]
        ),
        encoding="utf-8",
    )

    summary = evaluation._summarize_runtime_profile(profile)

    assert summary["node_event_count"] == 4
    assert summary["duration_observed_node_event_count"] == 3
    assert summary["duration_missing_node_event_count"] == 1
    assert summary["operator_compute_time_ms"] == {"Conv": 0.4, "Shape": 0.9}
    assert summary["provider_operator_profiles"] == {
        "CPUExecutionProvider": {
            "Conv": {"node_event_count": 1, "compute_time_ms": 0.15},
            "Reshape": {"node_event_count": 1, "compute_time_ms": 0.0},
            "Shape": {"node_event_count": 1, "compute_time_ms": 0.9},
        },
        "CUDAExecutionProvider": {
            "Conv": {"node_event_count": 1, "compute_time_ms": 0.25},
        },
    }
    assert [item["node_name"] for item in summary["slowest_node_events"]] == [
        "head/shape", "backbone/conv0", "fallback/conv"
    ]
    assert summary["slowest_node_events"][0]["provider"] == "CPUExecutionProvider"
    assert summary["slowest_node_events"][0]["duration_ms"] == 0.9
    assert summary["slowest_node_events_limit"] == 20


def test_runtime_profile_ignores_non_finite_and_negative_durations(tmp_path):
    import json

    profile = tmp_path / "ort-invalid-durations.json"
    profile.write_text(
        json.dumps(
            [
                {
                    "cat": "Node", "ph": "X", "dur": -1.0,
                    "args": {"provider": "CPUExecutionProvider", "op_name": "Neg"},
                },
                {
                    "cat": "Node", "ph": "X", "dur": float("nan"),
                    "args": {"provider": "CPUExecutionProvider", "op_name": "NaN"},
                },
                {
                    "cat": "Node", "ph": "X", "dur": float("inf"),
                    "args": {"provider": "CPUExecutionProvider", "op_name": "Inf"},
                },
            ]
        ),
        encoding="utf-8",
    )

    summary = evaluation._summarize_runtime_profile(profile)

    assert summary["node_event_count"] == 3
    assert summary["duration_observed_node_event_count"] == 0
    assert summary["duration_missing_node_event_count"] == 3
    assert summary["provider_compute_time_ms"] == {}
    assert summary["operator_compute_time_ms"] == {}
    assert summary["slowest_node_events"] == []



def test_runtime_comparison_identifies_provider_and_operator_changes():
    fp32 = {
        "provider_requested": "CUDAExecutionProvider",
        "latency_ms": {"mean_ms": 10.0, "p50_ms": 9.0, "p95_ms": 15.0, "p99_ms": 18.0},
        "runtime_profile": {
            "ort_trace": {
                "provider_node_counts": {"CUDAExecutionProvider": 8, "CPUExecutionProvider": 1},
                "provider_operator_profiles": {
                    "CUDAExecutionProvider": {
                        "Conv": {"node_event_count": 6, "compute_time_ms": 4.0},
                        "Relu": {"node_event_count": 2, "compute_time_ms": 1.0},
                    },
                    "CPUExecutionProvider": {
                        "Shape": {"node_event_count": 1, "compute_time_ms": 0.2}
                    },
                },
            }
        },
    }
    int8 = {
        "provider_requested": "CUDAExecutionProvider",
        "latency_ms": {"mean_ms": 12.0, "p50_ms": 11.0, "p95_ms": 18.0, "p99_ms": 21.0},
        "runtime_profile": {
            "ort_trace": {
                "provider_node_counts": {"CUDAExecutionProvider": 6, "CPUExecutionProvider": 3},
                "provider_operator_profiles": {
                    "CUDAExecutionProvider": {
                        "Conv": {"node_event_count": 4, "compute_time_ms": 3.0},
                        "Relu": {"node_event_count": 2, "compute_time_ms": 0.8},
                    },
                    "CPUExecutionProvider": {
                        "Shape": {"node_event_count": 2, "compute_time_ms": 0.5},
                        "QuantizeLinear": {"node_event_count": 1, "compute_time_ms": 0.4},
                    },
                },
            }
        },
    }

    result = evaluation.compare_runtime_profiles(fp32, int8)

    assert result["trace_status"] == "compared"
    assert result["providers_added_after_quantization"] == []
    assert result["cpu_fallback"]["fp32_node_events"] == 1
    assert result["cpu_fallback"]["int8_node_events"] == 3
    assert result["cpu_fallback"]["delta_node_events"] == 2
    assert result["cpu_fallback"]["assessment"] == "increased"
    assert (
        result["provider_node_event_comparison"]["CUDAExecutionProvider"]["delta_node_events"]
        == -2
    )
    assert result["operator_trace_duration_comparison"][0]["op_name"] in {
        "Shape", "QuantizeLinear", "Conv", "Relu"
    }
    assert result["model_only_latency_comparison"]["mean"]["change_percent"] == 20.0
    assert result["model_only_latency_comparison"]["p95"]["change_percent"] == 20.0
    assert "not isolated kernel timings" in result["interpretation"]


def test_runtime_comparison_handles_missing_or_unprofiled_traces():
    unprofiled = {
        "provider_requested": "CPUExecutionProvider",
        "latency_ms": {"mean_ms": 2.0, "p50_ms": 1.8, "p95_ms": 3.0, "p99_ms": 3.5},
        "runtime_profile": {},
    }
    result = evaluation.compare_runtime_profiles(unprofiled, unprofiled)
    assert result["trace_status"] == "not_profiled"
    assert result["provider_node_event_comparison"] is None
    assert result["providers_added_after_quantization"] is None
    assert result["cpu_fallback"]["delta_node_events"] is None
    assert result["cpu_fallback"]["increased_after_quantization"] is None
    assert result["operator_trace_duration_comparison"] is None
    assert result["cpu_fallback"]["assessment"] == "not_applicable"
    assert result["model_only_latency_comparison"]["mean"]["change_percent"] == 0.0

    partial = dict(unprofiled)
    partial["runtime_profile"] = {
        "ort_trace": {"provider_node_counts": {"CPUExecutionProvider": 2}}
    }
    incomplete = evaluation.compare_runtime_profiles(unprofiled, partial)
    assert incomplete["trace_status"] == "incomplete"
    assert incomplete["provider_node_event_comparison"] is None
    assert incomplete["providers_added_after_quantization"] is None
    assert incomplete["cpu_fallback"]["delta_node_events"] is None
    assert incomplete["cpu_fallback"]["increased_after_quantization"] is None
    assert incomplete["cpu_fallback"]["assessment"] == "not_applicable"


def test_runtime_comparison_does_not_divide_by_zero_latency():
    result = evaluation.compare_runtime_profiles(
        {"latency_ms": {"mean_ms": 0.0}, "runtime_profile": {}},
        {"latency_ms": {"mean_ms": 4.0}, "runtime_profile": {}},
    )
    assert result["model_only_latency_comparison"]["mean"]["change_percent"] is None
