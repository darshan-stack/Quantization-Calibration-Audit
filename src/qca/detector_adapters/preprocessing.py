"""Deterministic image preprocessing contracts for detection evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class DetectionPreprocessingError(ValueError):
    """Raised when a detection preprocessing contract is invalid or cannot run."""


@dataclass(frozen=True, slots=True)
class DetectionPreprocessingContract:
    """Immutable, fingerprinted preprocessing policy for detector evaluation.

    Evaluation deliberately supports no stochastic augmentation. Training-time
    augmentation and test-time augmentation require separate explicit adapters.
    """

    width: int
    height: int
    layout: str = "NCHW"
    color_order: str = "RGB"
    scale: float = 1.0 / 255.0
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    interpolation: str = "bilinear"
    resize_mode: str = "stretch"
    pad_value: int = 114
    augmentation_policy: str = "none"

    def __post_init__(self) -> None:
        if type(self.width) is not int or type(self.height) is not int:
            raise DetectionPreprocessingError("width and height must be integers")
        if self.width < 1 or self.height < 1:
            raise DetectionPreprocessingError("width and height must be positive")
        if self.layout not in {"NCHW", "NHWC"}:
            raise DetectionPreprocessingError("layout must be NCHW or NHWC")
        if self.color_order not in {"RGB", "BGR"}:
            raise DetectionPreprocessingError("color_order must be RGB or BGR")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise DetectionPreprocessingError("scale must be finite and positive")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise DetectionPreprocessingError("mean and std must contain three values")
        if not all(math.isfinite(value) for value in self.mean + self.std):
            raise DetectionPreprocessingError("mean and std values must be finite")
        if any(value <= 0 for value in self.std):
            raise DetectionPreprocessingError("std values must be positive")
        if self.interpolation not in {"nearest", "bilinear", "bicubic"}:
            raise DetectionPreprocessingError("Unsupported interpolation")
        if self.resize_mode not in {"stretch", "letterbox"}:
            raise DetectionPreprocessingError("resize_mode must be stretch or letterbox")
        if type(self.pad_value) is not int or not 0 <= self.pad_value <= 255:
            raise DetectionPreprocessingError("pad_value must be an integer in [0, 255]")
        if self.augmentation_policy != "none":
            raise DetectionPreprocessingError(
                "Only augmentation_policy='none' is supported for deterministic evaluation"
            )

    def _identity(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "layout": self.layout,
            "color_order": self.color_order,
            "scale": self.scale,
            "mean": list(self.mean),
            "std": list(self.std),
            "interpolation": self.interpolation,
            "resize_mode": self.resize_mode,
            "letterbox_pad_value": self.pad_value if self.resize_mode == "letterbox" else None,
            "letterbox_alignment": "center" if self.resize_mode == "letterbox" else None,
            "augmentation_policy": self.augmentation_policy,
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self._identity(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.resize_mode,
            **self._identity(),
            "fingerprint": self.fingerprint,
            "deterministic": True,
        }

    def preprocess(self, path: str | Path) -> tuple[np.ndarray, float, float, float, float]:
        """Decode and preprocess one image, returning tensor and inverse-box transform."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise DetectionPreprocessingError(
                "Install the ONNX extra: pip install -e '.[onnx]'"
            ) from exc
        resampling = {
            "nearest": Image.Resampling.NEAREST,
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
        }[self.interpolation]
        image_path = Path(path)
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                original_width, original_height = image.size
                if self.resize_mode == "stretch":
                    resized_width, resized_height = self.width, self.height
                    pad_x = pad_y = 0.0
                else:
                    ratio = min(self.width / original_width, self.height / original_height)
                    resized_width = min(self.width, max(1, round(original_width * ratio)))
                    resized_height = min(self.height, max(1, round(original_height * ratio)))
                    pad_x = float((self.width - resized_width) // 2)
                    pad_y = float((self.height - resized_height) // 2)
                image = image.resize((resized_width, resized_height), resampling)
                if self.resize_mode == "letterbox":
                    canvas = Image.new(
                        "RGB", (self.width, self.height),
                        (self.pad_value, self.pad_value, self.pad_value),
                    )
                    canvas.paste(image, (int(pad_x), int(pad_y)))
                    image = canvas
                array = np.asarray(image, dtype=np.float32)
        except Exception as exc:
            raise DetectionPreprocessingError(
                f"Cannot decode image {image_path.name}: {exc}"
            ) from exc
        scale_x = resized_width / original_width
        scale_y = resized_height / original_height
        if self.color_order == "BGR":
            array = array[:, :, ::-1]
        array = array * np.float32(self.scale)
        array = np.asarray(
            (array - np.asarray(self.mean, dtype=np.float32))
            / np.asarray(self.std, dtype=np.float32),
            dtype=np.float32,
        )
        if self.layout == "NCHW":
            array = array.transpose(2, 0, 1)
        tensor = np.ascontiguousarray(array[None, ...], dtype=np.float32)
        return tensor, scale_x, scale_y, pad_x, pad_y
