from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from qca import evaluation
from qca.calibration import ImagePreprocessing
from qca.datasets import DatasetManifest


class _Session:
    def __init__(self, _path, providers):
        self.providers = providers

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 2, 2])]

    def get_outputs(self):
        return [SimpleNamespace(name="scores")]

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
        SimpleNamespace(InferenceSession=_Session),
    )
    monkeypatch.setattr(
        evaluation,
        "preprocess_image",
        lambda _path, _spec: np.zeros((1, 3, 2, 2), dtype=np.float32),
    )

    # Six measured invocations: 1, 2, 3, 4, 5 and 100 ms.
    timestamps = iter(
        [
            0.000, 0.001,
            0.001, 0.003,
            0.003, 0.006,
            0.006, 0.010,
            0.010, 0.015,
            0.015, 0.115,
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
    )

    assert result["latency_observations"] == 6
    assert result["latency_ms"]["count"] == 6
    assert result["latency_ms"]["p50_ms"] == 3.0
    assert result["latency_ms"]["p95_ms"] == 100.0
    assert result["latency_ms"]["p99_ms"] == 100.0
    assert result["top1_accuracy"] == 1.0
