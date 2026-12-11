from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from qca.calibration import (
    DeterministicCalibrationDataReader,
    ImagePreprocessing,
    preprocess_image,
    select_calibration_samples,
)
from qca.datasets import DatasetManifest


def _fixture_manifest(tmp_path):
    records = []
    for index in range(4):
        name = f"image-{index}.png"
        Image.new("RGB", (8, 6), (index * 40, 20, 10)).save(tmp_path / name)
        records.append(
            {
                "sample_id": f"cal-{index}",
                "path": name,
                "split": "calibration",
                "label": "object",
            }
        )
    Image.new("RGB", (8, 6), (255, 255, 255)).save(tmp_path / "test.png")
    records.append({"sample_id": "held-out", "path": "test.png", "split": "test"})
    return DatasetManifest(dataset_name="calibration-fixture", samples=records)


def test_selection_is_stable_and_calibration_only(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    first = select_calibration_samples(manifest, limit=3, seed=42)
    second = select_calibration_samples(manifest, limit=3, seed=42)
    assert [item.sample_id for item in first] == [item.sample_id for item in second]
    assert len(first) == 3
    assert all(item.split == "calibration" for item in first)


def test_preprocessing_produces_expected_nchw_tensor(tmp_path):
    image_path = tmp_path / "pixel.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(image_path)
    spec = ImagePreprocessing(input_name="images", height=4, width=3)
    tensor = preprocess_image(image_path, spec)
    assert tensor.shape == (1, 3, 4, 3)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    np.testing.assert_allclose(tensor[0, 0], 1.0)


def test_preprocessing_supports_nhwc_and_bgr(tmp_path):
    image_path = tmp_path / "pixel.png"
    Image.new("RGB", (1, 1), (255, 0, 0)).save(image_path)
    spec = ImagePreprocessing(
        input_name="input", height=1, width=1, layout="NHWC", color_order="BGR"
    )
    tensor = preprocess_image(image_path, spec)
    assert tensor.shape == (1, 1, 1, 3)
    np.testing.assert_allclose(tensor[0, 0, 0], [0.0, 0.0, 1.0])


def test_reader_is_rewindable_and_reports_fingerprint(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    spec = ImagePreprocessing(input_name="input", height=4, width=4)
    reader = DeterministicCalibrationDataReader(manifest, tmp_path, spec, limit=2, seed=7)
    first_pass = [reader.get_next(), reader.get_next()]
    assert reader.get_next() is None
    reader.rewind()
    second_pass = [reader.get_next(), reader.get_next()]
    assert reader.get_next() is None
    assert len(reader.sample_ids) == 2
    assert set(reader.sample_ids).issubset({f"cal-{index}" for index in range(4)})
    for left, right in zip(first_pass, second_pass, strict=True):
        np.testing.assert_array_equal(left["input"], right["input"])
    assert reader.summary()["preprocessing_fingerprint"] == spec.fingerprint()


def test_invalid_preprocessing_contract_is_rejected():
    with pytest.raises(ValueError, match="layout"):
        ImagePreprocessing(input_name="x", height=2, width=2, layout="NHWCX").validate_contract()


def test_reader_rejects_empty_calibration_split(tmp_path):
    (tmp_path / "sample.png").write_bytes(b"not-an-image")
    manifest = DatasetManifest(
        dataset_name="empty", samples=[{"sample_id": "test", "path": "sample.png", "split": "test"}]
    )
    with pytest.raises(ValueError, match="no calibration samples"):
        select_calibration_samples(manifest, limit=1)
