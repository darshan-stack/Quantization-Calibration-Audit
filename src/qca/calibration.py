"""Deterministic ONNX Runtime calibration data reader for image datasets."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from qca.datasets import DatasetManifest, SampleRecord, audit_manifest

if TYPE_CHECKING:
    from PIL import Image

try:
    from onnxruntime.quantization import CalibrationDataReader as _CalibrationDataReader
except ImportError:  # Keep the core package importable without the ONNX extra.

    class _CalibrationDataReader:  # type: ignore[no-redef]
        pass


ResizeMode = Literal["direct", "shortest_edge_center_crop"]


class ImagePreprocessing(BaseModel):
    """Explicit deterministic image-to-tensor contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_name: str = Field(min_length=1)
    height: int = Field(gt=0)
    width: int = Field(gt=0)
    layout: str = "NCHW"
    color_order: str = "RGB"
    scale: float = Field(default=1.0 / 255.0, gt=0, allow_inf_nan=False)
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    interpolation: str = "bilinear"
    resize_mode: ResizeMode = "direct"
    shortest_edge: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_contract(self) -> ImagePreprocessing:
        if self.layout not in {"NCHW", "NHWC"}:
            raise ValueError("layout must be NCHW or NHWC")
        if self.color_order not in {"RGB", "BGR"}:
            raise ValueError("color_order must be RGB or BGR")
        if self.interpolation not in {"nearest", "bilinear", "bicubic"}:
            raise ValueError("Unsupported interpolation")
        if self.resize_mode not in {"direct", "shortest_edge_center_crop"}:
            raise ValueError("resize_mode must be 'direct' or 'shortest_edge_center_crop'")
        if self.resize_mode == "shortest_edge_center_crop":
            if self.shortest_edge is None:
                raise ValueError(
                    "shortest_edge is required when resize_mode is shortest_edge_center_crop"
                )
            if self.shortest_edge < min(self.height, self.width):
                raise ValueError(
                    f"shortest_edge ({self.shortest_edge}) must be >= min(height, width) "
                    f"({min(self.height, self.width)}) to allow center crop"
                )
        if not all(math.isfinite(value) for value in self.mean + self.std):
            raise ValueError("mean and std values must be finite")
        if any(value <= 0 for value in self.std):
            raise ValueError("std values must be greater than zero")
        return self

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(payload).hexdigest()


def _resize_shortest_edge_then_center_crop(
    image: Image.Image,
    target_height: int,
    target_width: int,
    shortest_edge: int,
    resampling: Image.Resampling,
) -> Image.Image:
    """Resize shortest edge to target, then center crop to (height, width)."""
    width, height = image.size
    if width <= height:
        new_width = shortest_edge
        new_height = int(round(height * (shortest_edge / width)))
    else:
        new_height = shortest_edge
        new_width = int(round(width * (shortest_edge / height)))
    image = image.resize((new_width, new_height), resampling)
    left = (new_width - target_width) // 2
    top = (new_height - target_height) // 2
    right = left + target_width
    bottom = top + target_height
    return image.crop((left, top, right, bottom))


def preprocess_image(path: str | Path, spec: ImagePreprocessing) -> np.ndarray:
    """Decode one image and return a contiguous float32 tensor."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Image calibration requires Pillow; install the onnx extra") from exc

    resampling = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }[spec.interpolation]
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
            if spec.resize_mode == "shortest_edge_center_crop":
                if spec.shortest_edge is None:
                    raise ValueError("shortest_edge is required for shortest_edge_center_crop")
                image = _resize_shortest_edge_then_center_crop(
                    image, spec.height, spec.width, spec.shortest_edge, resampling
                )
            else:
                image = image.resize((spec.width, spec.height), resampling)
            array = np.asarray(image, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Unable to decode calibration image {path}: {exc}") from exc

    if spec.color_order == "BGR":
        array = array[:, :, ::-1]
    array = array * np.float32(spec.scale)
    mean = np.asarray(spec.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(spec.std, dtype=np.float32).reshape(1, 1, 3)
    array = (array - mean) / std
    if spec.layout == "NCHW":
        array = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(array[np.newaxis, ...], dtype=np.float32)


def select_calibration_samples(
    manifest: DatasetManifest, *, limit: int, seed: int = 0
) -> list[SampleRecord]:
    """Select calibration-only records by stable hash ordering."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    candidates = [sample for sample in manifest.samples if sample.split == "calibration"]
    if not candidates:
        raise ValueError("Manifest contains no calibration samples")
    ordered = sorted(
        candidates,
        key=lambda sample: hashlib.sha256(f"{seed}\0{sample.sample_id}".encode()).hexdigest(),
    )
    return ordered[:limit]


class DeterministicCalibrationDataReader(_CalibrationDataReader):
    """Rewindable ORT CalibrationDataReader with stable sample order."""

    def __init__(
        self,
        manifest: DatasetManifest,
        dataset_root: str | Path,
        preprocessing: ImagePreprocessing,
        *,
        limit: int,
        seed: int = 0,
        validate_dataset: bool = True,
    ) -> None:
        self.root = Path(dataset_root).resolve(strict=True)
        if validate_dataset:
            audit_manifest(manifest, self.root)
        self.preprocessing = preprocessing
        self.samples = select_calibration_samples(manifest, limit=limit, seed=seed)
        self._index = 0
        self.seed = seed
        self.sample_ids = [sample.sample_id for sample in self.samples]
        self.preprocessing_fingerprint = preprocessing.fingerprint()

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self.samples):
            return None
        sample = self.samples[self._index]
        self._index += 1
        image_path = (self.root / sample.path).resolve(strict=True)
        try:
            image_path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Calibration sample escapes dataset root: {sample.path}") from exc
        return {self.preprocessing.input_name: preprocess_image(image_path, self.preprocessing)}

    def rewind(self) -> None:
        self._index = 0

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        self.rewind()
        while (item := self.get_next()) is not None:
            yield item

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self.samples),
            "sample_ids": list(self.sample_ids),
            "seed": self.seed,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "split": "calibration",
        }
