"""Tests for the reproducible ImageFolder-to-QCA manifest builder."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_imagefolder_manifest.py"
SPEC = importlib.util.spec_from_file_location("prepare_imagefolder_manifest", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _make_split(root: Path, split: str, classes: dict[str, int]) -> Path:
    directory = root / split
    for class_name, count in classes.items():
        class_dir = directory / class_name
        class_dir.mkdir(parents=True)
        for index in range(count):
            (class_dir / f"{index}.jpg").write_bytes(
                f"{split}-{class_name}-{index}".encode()
            )
    return directory


def test_manifest_is_deterministic_stratified_and_maps_classes(tmp_path):
    train = _make_split(tmp_path, "train", {"zebra": 5, "ant": 4})
    validation = _make_split(tmp_path, "validation", {"ant": 2, "zebra": 3})
    test = _make_split(tmp_path, "test", {"ant": 1, "zebra": 1})

    first, classes = MODULE.build_manifest(
        train, validation, test, calibration_fraction=0.25, seed=7
    )
    second, _ = MODULE.build_manifest(
        train, validation, test, calibration_fraction=0.25, seed=7
    )

    assert first == second
    assert classes["class_to_index"] == {"ant": 0, "zebra": 1}
    assert sum(x["split"] == "calibration" for x in first["samples"]) == 2
    assert sum(x["split"] == "validation" for x in first["samples"]) == 5
    assert sum(x["split"] == "test" for x in first["samples"]) == 2
    assert {x["label"] for x in first["samples"] if x["split"] == "validation"} == {"0", "1"}
    assert len({x["path"] for x in first["samples"]}) == len(first["samples"])


def test_manifest_rejects_class_mismatch(tmp_path):
    train = _make_split(tmp_path, "train", {"cat": 3, "dog": 3})
    validation = _make_split(tmp_path, "validation", {"cat": 2})
    with pytest.raises(ValueError, match="classes differ"):
        MODULE.build_manifest(train, validation, None)


def test_manifest_rejects_single_image_class(tmp_path):
    train = _make_split(tmp_path, "train", {"cat": 1})
    validation = _make_split(tmp_path, "validation", {"cat": 1})
    with pytest.raises(ValueError, match="at least 2 training images"):
        MODULE.build_manifest(train, validation, None)


def test_manifest_rejects_invalid_calibration_fraction(tmp_path):
    train = _make_split(tmp_path, "train", {"cat": 3})
    validation = _make_split(tmp_path, "validation", {"cat": 1})
    with pytest.raises(ValueError, match="strictly between"):
        MODULE.build_manifest(train, validation, None, calibration_fraction=1.0)
