"""Tests for deterministic detector preprocessing contracts."""
import numpy as np
import pytest
from PIL import Image

from qca.detector_adapters.preprocessing import (
    DetectionPreprocessingContract,
    DetectionPreprocessingError,
)


def test_contract_fingerprint_is_stable_and_changes_with_policy():
    first = DetectionPreprocessingContract(width=32, height=32)
    same = DetectionPreprocessingContract(width=32, height=32)
    changed = DetectionPreprocessingContract(width=32, height=32, resize_mode="letterbox")
    assert first.fingerprint == same.fingerprint
    assert first.fingerprint != changed.fingerprint
    assert first.to_dict()["deterministic"] is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"width": 0, "height": 32}, "positive"),
        ({"width": 32, "height": 32, "layout": "guess"}, "layout"),
        ({"width": 32, "height": 32, "color_order": "GRAY"}, "color_order"),
        ({"width": 32, "height": 32, "scale": float("nan")}, "scale"),
        ({"width": 32, "height": 32, "std": (1.0, 0.0, 1.0)}, "std"),
        ({"width": 32, "height": 32, "augmentation_policy": "horizontal_flip"}, "augmentation"),
    ],
)
def test_rejects_invalid_contract(kwargs, message):
    with pytest.raises(DetectionPreprocessingError, match=message):
        DetectionPreprocessingContract(**kwargs)


def test_letterbox_tensor_and_transform_are_consistent(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGB", (32, 16), (255, 0, 0)).save(path)
    contract = DetectionPreprocessingContract(
        width=32, height=32, resize_mode="letterbox", scale=1.0
    )
    tensor, scale_x, scale_y, pad_x, pad_y = contract.preprocess(path)
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == np.float32
    assert scale_x == pytest.approx(1.0)
    assert scale_y == pytest.approx(1.0)
    assert pad_x == 0.0
    assert pad_y == 8.0
    assert tensor[0, :, 0, 0].tolist() == pytest.approx([114.0] * 3)
    assert tensor[0, :, 8, 0].tolist() == pytest.approx([255.0, 0.0, 0.0])


def test_nhwc_bgr_normalization_contract(tmp_path):
    path = tmp_path / "pixel.png"
    Image.new("RGB", (1, 1), (10, 20, 30)).save(path)
    contract = DetectionPreprocessingContract(
        width=1, height=1, layout="NHWC", color_order="BGR",
        scale=0.1, mean=(1.0, 1.0, 1.0), std=(2.0, 2.0, 2.0),
    )
    tensor, *_ = contract.preprocess(path)
    assert tensor.shape == (1, 1, 1, 3)
    assert tensor[0, 0, 0].tolist() == pytest.approx([0.5, 0.0, -0.5])
