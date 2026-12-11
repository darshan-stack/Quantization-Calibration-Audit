from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from qca import api
from qca.api import _safe_extract_zip


def test_safe_extract_zip_extracts_relative_files(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("images/class-a/sample.jpg", b"image-bytes")

    destination = tmp_path / "extracted"
    _safe_extract_zip(archive, destination)

    assert (destination / "images/class-a/sample.jpg").read_bytes() == b"image-bytes"


@pytest.mark.parametrize("member", ["../outside.txt", "/absolute.txt", "images/../../escape.txt"])
def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path, member: str) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(member, b"nope")

    with pytest.raises(ValueError, match="Unsafe dataset archive path"):
        _safe_extract_zip(archive, tmp_path / "extracted")

    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_zip_rejects_symlinks(tmp_path: Path) -> None:
    archive = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("dataset-link")
    info.create_system = 3
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(info, "../outside")

    with pytest.raises(ValueError, match="Symbolic links"):
        _safe_extract_zip(archive, tmp_path / "extracted")


def _dataset_bundle(tmp_path: Path, *, corrupt: bool = False, omit_validation: bool = False):
    manifest = {
        "dataset_name": "preflight-fixture",
        "samples": [
            {"sample_id": "cal-1", "path": "images/cal.png", "split": "calibration"},
            {"sample_id": "val-1", "path": "images/val.png", "split": "validation", "label": "0"},
        ],
    }
    buffer = __import__("io").BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("images/cal.png", b"not-an-image" if corrupt else _png_bytes((255, 0, 0)))
        if not omit_validation:
            bundle.writestr("images/val.png", _png_bytes((0, 255, 0)))
        bundle.writestr("README.txt", "dataset note")
    return json.dumps(manifest).encode(), buffer.getvalue()


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    import io

    output = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(output, format="PNG")
    return output.getvalue()


def test_dataset_preflight_validates_archive_and_reports_orphans(tmp_path: Path):
    manifest, archive = _dataset_bundle(tmp_path)
    client = TestClient(api.app)
    response = client.post(
        "/api/datasets/validate",
        files={
            "manifest": ("manifest.json", manifest, "application/json"),
            "dataset_archive": ("dataset.zip", archive, "application/zip"),
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["total_samples"] == 2
    assert result["split_counts"] == {"calibration": 1, "validation": 1}
    assert result["image_validation"] == "passed"
    assert result["validated_images"] == 2
    assert result["orphan_file_count"] == 1
    assert result["orphan_files_preview"] == ["README.txt"]


def test_dataset_preflight_rejects_missing_archive_files(tmp_path: Path):
    manifest, archive = _dataset_bundle(tmp_path, omit_validation=True)
    response = TestClient(api.app).post(
        "/api/datasets/validate",
        files={
            "manifest": ("manifest.json", manifest, "application/json"),
            "dataset_archive": ("dataset.zip", archive, "application/zip"),
        },
    )
    assert response.status_code == 422
    assert "val.png" in response.text


def test_dataset_preflight_rejects_corrupt_images(tmp_path: Path):
    manifest, archive = _dataset_bundle(tmp_path, corrupt=True)
    response = TestClient(api.app).post(
        "/api/datasets/validate",
        files={
            "manifest": ("manifest.json", manifest, "application/json"),
            "dataset_archive": ("dataset.zip", archive, "application/zip"),
        },
    )
    assert response.status_code == 422
    assert "Corrupt or undecodable image" in response.text


def test_safe_extract_zip_rejects_duplicate_members(tmp_path: Path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("images/a.png", b"first")
        bundle.writestr("images/a.png", b"second")
    with pytest.raises(ValueError, match="Duplicate ZIP member path"):
        _safe_extract_zip(archive, tmp_path / "extracted")
