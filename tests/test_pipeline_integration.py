from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile

import onnxruntime  # noqa: F401 - ensures the real runtime is installed for this integration test
import pytest
import yaml
from fastapi.testclient import TestClient

from qca import api
from qca.config import AuditConfig
from qca.fixtures import create_minimal_dataset, ensure_classifier_fixture
from qca.pipeline import run_audit


def test_real_onnx_ptq_pipeline_writes_reproducible_artifacts(tmp_path):
    model_dir = tmp_path / "models"
    data_dir = tmp_path / "dataset"
    model_dir.mkdir()
    data_dir.mkdir()
    source = model_dir / "classifier.onnx"
    fixture_path = ensure_classifier_fixture(cache_dir=model_dir)
    source.write_bytes(fixture_path.read_bytes())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    create_minimal_dataset(data_dir)

    config_path = tmp_path / "audit.yaml"
    raw_config = {
        "project_name": "QCA integration test",
        "model_path": "models/classifier.onnx",
        "dataset_manifest": "dataset/manifest.json",
        "dataset_root": "dataset",
        "output_dir": "runs",
        "max_accuracy_drop_pp": 100.0,
        "min_slice_samples": 3,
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
    assert report["datasets"]["representativeness"]["slice_distributions"]["class"]["available"]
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
    assert len(report["slices"]) == 2
    slice_names = {s["name"] for s in report["slices"]}
    assert slice_names == {"class=0", "class=1"}
    for s in report["slices"]:
        assert s["count"] == 2
        assert s["metrics"]["fp32_top1_accuracy"]["samples"] == 2
    slice_support = report["diagnostics"]["slice_support"]
    assert slice_support["min_slice_samples"] == 3
    assert slice_support["gated"] is False
    assert set(slice_support["flagged_slices"]) == {"class=0", "class=1"}
    assert any("flagged, not gated" in warning for warning in report["warnings"])
    assert report["model"]["source_sha256"] == source_hash
    assert source.read_bytes()
    assert (output_dir / "model.int8.onnx").is_file()
    html_report = (output_dir / "audit.html").read_text(encoding="utf-8")
    assert "class=0" in html_report or "class=1" in html_report
    assert "Slice-level accuracy" in html_report
    assert (output_dir / "config.snapshot.yaml").is_file()
    assert report["model"]["quantized_sha256"]
    assert report["model"]["quantization"]["source_opset"] == 13
    assert report["model"]["quantization"]["graph_preprocessing"]["status"] == "applied"
    assert report["diagnostics"]["quantization_intelligence"]["schema_version"] == "1.0"
    assert report["diagnostics"]["quantization_intelligence"]["source_weight_tensor_count"] >= 1
    assert report["diagnostics"]["activation_debug"]["status"] == "disabled"
    runtime_profile = report["diagnostics"]["runtime_profiling"]
    assert runtime_profile["enabled"] is True
    assert runtime_profile["fp32"]["node_event_count"] > 0
    assert runtime_profile["int8"]["node_event_count"] > 0
    assert runtime_profile["fp32"]["accelerator"]["status"] == "not_applicable"
    assert runtime_profile["int8"]["accelerator"]["status"] == "not_applicable"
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
    fixture_path = ensure_classifier_fixture(cache_dir=model_dir)
    source.write_bytes(fixture_path.read_bytes())
    manifest_path = create_minimal_dataset(data_dir)
    import json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Find a validation sample to corrupt
    for i, sample in enumerate(manifest["samples"]):
        if sample["split"] == "validation":
            manifest["samples"][i]["label"] = "cat"
            break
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
    fixture_path = ensure_classifier_fixture(cache_dir=model_dir)
    model_path.write_bytes(fixture_path.read_bytes())
    manifest_path = create_minimal_dataset(dataset_dir)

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
    fixture_path = ensure_classifier_fixture(cache_dir=tmp_path)
    model_path.write_bytes(fixture_path.read_bytes())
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
