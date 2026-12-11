from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile

import numpy as np
import onnx
import onnxruntime  # noqa: F401 - ensures the real runtime is installed for this integration test
import pytest
import yaml
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from qca import api
from qca.config import AuditConfig
from qca.pipeline import run_audit


def _write_classifier(path):
    """Tiny real Conv classifier suitable for CPU static QDQ quantization."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])
    weights = np.asarray(
        [
            [[[1.0]], [[0.0]], [[0.0]]],
            [[[0.0]], [[1.0]], [[0.0]]],
        ],
        dtype=np.float32,
    )
    bias = np.zeros((2,), dtype=np.float32)
    nodes = [
        helper.make_node("Conv", ["images", "weights", "bias"], ["features"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["features"], ["positive"]),
        helper.make_node("GlobalAveragePool", ["positive"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["scores"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "qca-integration-classifier",
        [x],
        [y],
        initializer=[
            numpy_helper.from_array(weights, name="weights"),
            numpy_helper.from_array(bias, name="bias"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="qca-integration-test",
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _save_image(path, rgb):
    Image.new("RGB", (8, 8), rgb).save(path, format="PNG")


def _make_dataset(root):
    records = []
    samples = [
        ("cal-red", "calibration", 0, (255, 0, 0)),
        ("cal-green", "calibration", 1, (0, 255, 0)),
        ("val-red-a", "validation", 0, (240, 5, 0)),
        ("val-green-a", "validation", 1, (5, 240, 0)),
        ("val-red-b", "validation", 0, (230, 10, 0)),
        ("val-green-b", "validation", 1, (10, 230, 0)),
    ]
    for sample_id, split, label, rgb in samples:
        filename = f"{sample_id}.png"
        _save_image(root / filename, rgb)
        records.append(
            {
                "sample_id": sample_id,
                "path": filename,
                "split": split,
                "label": str(label) if split != "calibration" else None,
                "slices": {"lighting": "studio"},
            }
        )
    manifest = {"dataset_name": "qca-integration", "version": "1.0", "samples": records}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_real_onnx_ptq_pipeline_writes_reproducible_artifacts(tmp_path):
    model_dir = tmp_path / "models"
    data_dir = tmp_path / "dataset"
    model_dir.mkdir()
    data_dir.mkdir()
    source = model_dir / "classifier.onnx"
    _write_classifier(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    _make_dataset(data_dir)

    config_path = tmp_path / "audit.yaml"
    raw_config = {
        "project_name": "QCA integration test",
        "model_path": "models/classifier.onnx",
        "dataset_manifest": "dataset/manifest.json",
        "dataset_root": "dataset",
        "output_dir": "runs",
        "max_accuracy_drop_pp": 100.0,
        "warmup_runs": 1,
        "benchmark_runs": 2,
        "calibration_samples": 2,
        "seed": 17,
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "calibration_method": "MinMax",
        "per_channel": True,
        "reduce_range": False,
        "execution_provider": "CPUExecutionProvider",
        "enable_runtime_profiling": True,
        "evaluation_split": "validation",
        "preprocessing": {
            "input_name": "images",
            "height": 8,
            "width": 8,
            "layout": "NCHW",
            "color_order": "RGB",
            "scale": 0.00392156862745098,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "interpolation": "bilinear",
        },
    }
    config_path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")

    report_path = run_audit(AuditConfig.model_validate(raw_config), config_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    output_dir = report_path.parent

    assert report["status"] in {"passed", "failed"}
    assert report["datasets"]["calibration"]["sample_count"] == 2
    assert report["datasets"]["representativeness"]["calibration_sample_count"] == 2
    assert report["datasets"]["representativeness"]["evaluation_sample_count"] == 4
    assert report["datasets"]["representativeness"]["slice_distributions"]["lighting"]["available"]
    assert report["datasets"]["evaluation_split"] == "validation"
    assert report["metrics"]["fp32_top1_accuracy"]["samples"] == 4
    assert report["metrics"]["int8_top1_accuracy"]["samples"] == 4
    assert report["metrics"]["fp32_top1_accuracy"]["confidence_level"] == 0.95
    assert len(report["metrics"]["fp32_top1_accuracy"]["confidence_interval"]) == 2
    assert report["diagnostics"]["paired_prediction_analysis"]["discordant_pairs"] >= 0
    assert report["metrics"]["fp32_p95_latency"]["samples"] == 8
    assert report["metrics"]["int8_p95_latency"]["samples"] == 8
    assert report["metrics"]["fp32_throughput"]["value"] > 0
    assert report["metrics"]["int8_throughput"]["value"] > 0
    assert report["metrics"]["fp32_latency_stddev"]["value"] >= 0
    assert report["metrics"]["int8_latency_stddev"]["value"] >= 0
    assert len(report["slices"]) == 1
    assert report["slices"][0]["name"] == "lighting=studio"
    assert report["slices"][0]["count"] == 4
    assert report["slices"][0]["metrics"]["fp32_top1_accuracy"]["samples"] == 4
    assert report["model"]["source_sha256"] == source_hash
    assert source.read_bytes()
    assert (output_dir / "model.int8.onnx").is_file()
    html_report = (output_dir / "audit.html").read_text(encoding="utf-8")
    assert "lighting=studio" in html_report
    assert "Slice-level accuracy" in html_report
    assert (output_dir / "config.snapshot.yaml").is_file()
    assert report["model"]["quantized_sha256"]
    assert report["model"]["quantization"]["source_opset"] == 13
    assert report["diagnostics"]["quantization_intelligence"]["schema_version"] == "1.0"
    assert report["diagnostics"]["quantization_intelligence"]["source_weight_tensor_count"] >= 1
    assert report["diagnostics"]["activation_debug"]["status"] == "disabled"
    runtime_profile = report["diagnostics"]["runtime_profiling"]
    assert runtime_profile["enabled"] is True
    assert runtime_profile["fp32"]["node_event_count"] > 0
    assert runtime_profile["int8"]["node_event_count"] > 0
    assert runtime_profile["fp32"]["provider_node_counts"]["CPUExecutionProvider"] > 0
    provenance = report["diagnostics"]["provenance"]
    fingerprints = provenance["fingerprints"]
    assert len(fingerprints["config_snapshot_sha256"]) == 64
    assert len(fingerprints["normalized_config_sha256"]) == 64
    assert fingerprints["source_model_sha256"] == source_hash
    assert fingerprints["dataset_manifest_sha256"] == report["datasets"]["manifest_sha256"]
    assert (
        fingerprints["preprocessing_sha256"]
        == report["datasets"]["calibration"]["preprocessing_fingerprint"]
    )
    assert len(fingerprints["calibration_sample_ids_sha256"]) == 64
    assert provenance["settings"]["seed"] == 17
    assert provenance["settings"]["benchmark_runs_per_sample"] == 2
    assert provenance["settings"]["intra_op_num_threads"] == 0
    assert provenance["settings"]["inter_op_num_threads"] == 0
    assert report["environment"]["execution_provider_requested"] == "CPUExecutionProvider"
    assert provenance["environment"]["execution_providers_active"] == ["CPUExecutionProvider"]
    assert "bitwise reproduction is not guaranteed" in provenance["reproducibility_note"]


def test_invalid_evaluation_label_fails_before_run_directory_creation(tmp_path):
    model_dir = tmp_path / "models"
    data_dir = tmp_path / "dataset"
    model_dir.mkdir()
    data_dir.mkdir()
    source = model_dir / "classifier.onnx"
    _write_classifier(source)
    manifest_path = _make_dataset(data_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["samples"][2]["label"] = "cat"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    raw_config = {
        "model_path": "models/classifier.onnx",
        "dataset_manifest": "dataset/manifest.json",
        "dataset_root": "dataset",
        "output_dir": "runs",
        "calibration_samples": 2,
        "preprocessing": {
            "input_name": "images",
            "height": 8,
            "width": 8,
        },
    }
    config_path = tmp_path / "audit.yaml"
    config_path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")

    with pytest.raises(ValueError, match="integer class index"):
        run_audit(AuditConfig.model_validate(raw_config), config_path)
    assert not (tmp_path / "runs").exists()



def test_api_upload_to_real_int8_report_end_to_end(monkeypatch, tmp_path):
    """Exercise model upload, dataset ZIP extraction, real PTQ and report downloads."""
    model_dir = tmp_path / "source"
    dataset_dir = tmp_path / "dataset"
    model_dir.mkdir()
    dataset_dir.mkdir()
    model_path = model_dir / "classifier.onnx"
    _write_classifier(model_path)
    manifest_path = _make_dataset(dataset_dir)

    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for image_path in dataset_dir.glob("*.png"):
            bundle.write(image_path, arcname=image_path.name)

    data_root = tmp_path / "api-data"
    monkeypatch.setattr(api, "DATA_ROOT", data_root)
    api.JOBS.clear()
    api.MODELS.clear()
    api.RUNS.clear()
    client = TestClient(api.app)

    inspected = client.post(
        "/api/models/inspect",
        files={"file": ("classifier.onnx", model_path.read_bytes(), "application/octet-stream")},
    )
    assert inspected.status_code == 200, inspected.text
    model_id = inspected.json()["model_id"]

    config = {
        "project_name": "QCA API end-to-end",
        "calibration_samples": 2,
        "seed": 17,
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "calibration_method": "MinMax",
        "per_channel": True,
        "reduce_range": False,
        "execution_provider": "CPUExecutionProvider",
        "evaluation_split": "validation",
        "warmup_runs": 1,
        "benchmark_runs": 2,
        "max_accuracy_drop_pp": 100.0,
        "preprocessing": {
            "input_name": "images",
            "height": 8,
            "width": 8,
            "layout": "NCHW",
            "color_order": "RGB",
            "scale": 0.00392156862745098,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "interpolation": "bilinear",
        },
    }
    submitted = client.post(
        "/api/jobs",
        data={"model_id": model_id, "config_json": json.dumps(config)},
        files={
            "manifest": (
                "manifest.json",
                manifest_path.read_bytes(),
                "application/json",
            ),
            "dataset_archive": (
                "dataset.zip",
                archive_buffer.getvalue(),
                "application/zip",
            ),
        },
    )
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["job_id"]

    deadline = time.monotonic() + 45
    snapshot = submitted.json()
    while time.monotonic() < deadline:
        snapshot = client.get(f"/api/jobs/{job_id}").json()
        if snapshot["state"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert snapshot["state"] == "completed", snapshot
    run_id = snapshot["run_id"]
    report_response = client.get(f"/api/runs/{run_id}")
    assert report_response.status_code == 200, report_response.text
    report = report_response.json()
    assert report["metrics"]["fp32_top1_accuracy"]["samples"] == 4
    assert report["metrics"]["int8_top1_accuracy"]["samples"] == 4
    assert report["environment"]["execution_provider_requested"] == "CPUExecutionProvider"

    run_dir = data_root / "jobs" / job_id / "runs" / run_id
    assert (run_dir / "model.int8.onnx").is_file()
    assert (run_dir / "audit.json").is_file()
    assert (run_dir / "audit.html").is_file()
    assert client.get(f"/api/runs/{run_id}/report.json").status_code == 200
    assert client.get(f"/api/runs/{run_id}/report.html").status_code == 200


def test_api_returns_real_onnx_graph_and_intermediate_tensor_metadata(monkeypatch, tmp_path):
    model_path = tmp_path / "classifier.onnx"
    _write_classifier(model_path)
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    api.MODELS.clear()
    client = TestClient(api.app)
    inspected = client.post(
        "/api/models/inspect",
        files={"file": ("classifier.onnx", model_path.read_bytes(), "application/octet-stream")},
    )
    assert inspected.status_code == 200, inspected.text
    graph_response = client.get(f"/api/models/{inspected.json()['model_id']}/graph")
    assert graph_response.status_code == 200, graph_response.text
    graph = graph_response.json()
    assert graph["operator_count"] == 4
    assert graph["tensor_count"] >= 6
    operator_types = {
        node["data"].get("op_type")
        for node in graph["nodes"]
        if node["data"]["kind"] == "operator"
    }
    assert operator_types == {
        "Conv", "Relu", "GlobalAveragePool", "Flatten"
    }
    assert any(edge["label"] == "features" for edge in graph["edges"])
    assert graph["tensor_metadata"]["features"]["dtype"] == "FLOAT"
    assert graph["tensor_metadata"]["features"]["shape"] == [1, 2, 8, 8]
