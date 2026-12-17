from __future__ import annotations

import json
import sys

import pytest

from qca.cli import main


def _write_dataset(tmp_path, *, validation_label="1"):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "calibration.png").write_bytes(b"calibration-sample")
    (root / "validation.png").write_bytes(b"validation-sample")
    manifest = {
        "version": "1.0",
        "dataset_name": "cli-fixture",
        "samples": [
            {
                "sample_id": "cal-001",
                "path": "calibration.png",
                "split": "calibration",
                "label": "1",
            },
            {
                "sample_id": "val-001",
                "path": "validation.png",
                "split": "validation",
                "label": validation_label,
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, root


def test_validate_dataset_cli_reports_success(tmp_path, monkeypatch, capsys):
    manifest, root = _write_dataset(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["qca", "validate-dataset", str(manifest), str(root)],
    )

    main()

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "passed"
    assert result["evaluation_split"] == "validation"
    assert result["summary"]["total_samples"] == 2
    assert result["checks"]["calibration_samples_present"] == 1
    assert result["checks"]["evaluation_samples_labelled"] == 1
    assert result["checks"]["cross_split_content_leakage"] == 0


def test_validate_dataset_cli_supports_test_split(tmp_path, monkeypatch, capsys):
    manifest, root = _write_dataset(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["samples"].append(
        {
            "sample_id": "test-001",
            "path": "validation.png",
            "split": "test",
            "label": "1",
        }
    )
    # Keep content disjoint across splits for the manifest integrity check.
    (root / "test.png").write_bytes(b"test-sample")
    data["samples"][-1]["path"] = "test.png"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qca",
            "validate-dataset",
            str(manifest),
            str(root),
            "--evaluation-split",
            "test",
        ],
    )

    main()

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "passed"
    assert result["evaluation_split"] == "test"
    assert result["checks"]["evaluation_samples_labelled"] == 1


def test_validate_dataset_cli_rejects_non_integer_evaluation_label(tmp_path, monkeypatch):
    manifest, root = _write_dataset(tmp_path, validation_label="cat")
    monkeypatch.setattr(
        sys,
        "argv",
        ["qca", "validate-dataset", str(manifest), str(root)],
    )

    with pytest.raises(ValueError, match="must be an integer class index"):
        main()


def test_validate_dataset_cli_rejects_missing_evaluation_label(tmp_path, monkeypatch):
    manifest, root = _write_dataset(tmp_path, validation_label=None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["qca", "validate-dataset", str(manifest), str(root)],
    )

    with pytest.raises(ValueError, match="must have a label"):
        main()
