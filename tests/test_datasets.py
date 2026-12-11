import pytest

from qca.datasets import DatasetManifest, audit_manifest


def test_manifest_audit_reports_splits_and_slices(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"calibration-a")
    (tmp_path / "b.bin").write_bytes(b"validation-b")
    manifest = DatasetManifest(
        dataset_name="tiny-fixture",
        samples=[
            {
                "sample_id": "a",
                "path": "a.bin",
                "split": "calibration",
                "label": "cat",
                "slices": {"lighting": "low"},
            },
            {
                "sample_id": "b",
                "path": "b.bin",
                "split": "validation",
                "label": "dog",
                "slices": {"lighting": "bright"},
            },
        ],
    )
    result = audit_manifest(manifest, tmp_path)
    assert result["split_counts"] == {"calibration": 1, "validation": 1}
    assert result["class_distribution"]["calibration"] == {"cat": 1}
    assert result["slice_distribution"]["calibration:lighting"] == {"low": 1}


def test_manifest_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a").write_bytes(b"a")
    manifest = DatasetManifest(
        dataset_name="duplicates",
        samples=[
            {"sample_id": "same", "path": "a", "split": "calibration"},
            {"sample_id": "same", "path": "a", "split": "validation"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        audit_manifest(manifest, tmp_path)


def test_manifest_rejects_identical_content_across_splits(tmp_path):
    (tmp_path / "cal.bin").write_bytes(b"identical")
    (tmp_path / "val.bin").write_bytes(b"identical")
    manifest = DatasetManifest(
        dataset_name="leak",
        samples=[
            {"sample_id": "cal", "path": "cal.bin", "split": "calibration"},
            {"sample_id": "val", "path": "val.bin", "split": "validation"},
        ],
    )
    with pytest.raises(ValueError, match="Dataset leakage"):
        audit_manifest(manifest, tmp_path)


def test_manifest_rejects_path_escape(tmp_path):
    outside = tmp_path.parent / "outside-qca-fixture"
    outside.write_text("unsafe", encoding="utf-8")
    manifest = DatasetManifest(
        dataset_name="escape",
        samples=[
            {"sample_id": "x", "path": "../outside-qca-fixture", "split": "test"},
        ],
    )
    with pytest.raises(ValueError):
        audit_manifest(manifest, tmp_path)
    outside.unlink()


def test_manifest_reports_identical_content_within_same_split(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"same")
    (tmp_path / "b.bin").write_bytes(b"same")
    manifest = DatasetManifest(
        dataset_name="same-split-duplicates",
        samples=[
            {"sample_id": "a", "path": "a.bin", "split": "calibration"},
            {"sample_id": "b", "path": "b.bin", "split": "calibration"},
        ],
    )
    result = audit_manifest(manifest, tmp_path)
    assert result["duplicate_content_sample_count"] == 2
    assert len(result["duplicate_content_groups"]) == 1


def test_manifest_rejects_reused_path(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"same")
    manifest = DatasetManifest(
        dataset_name="reused-path",
        samples=[
            {"sample_id": "a", "path": "a.bin", "split": "calibration"},
            {"sample_id": "b", "path": "a.bin", "split": "validation"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate sample path"):
        audit_manifest(manifest, tmp_path)
