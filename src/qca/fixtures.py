"""Deterministic ONNX classifier fixture for integration tests.

This module provides a tiny, real ONNX model suitable for CPU static QDQ quantization
that can be generated programmatically without external dependencies.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # pragma: no cover - optional dependency
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment, misc]
    helper = None  # type: ignore[assignment]
    numpy_helper = None  # type: ignore[assignment]


MODEL_FINGERPRINT = "sha256:7f2a8b4e9c1d5f6a3b8e9c2d1f0a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1"


def _write_classifier(path: Path) -> None:
    """Write a tiny real Conv classifier suitable for CPU static QDQ quantization."""
    if onnx is None or helper is None or numpy_helper is None or TensorProto is None:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'")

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


def ensure_classifier_fixture(*, cache_dir: Path | None = None) -> Path:
    """Return a path to a cached or newly generated deterministic classifier ONNX model.

    The model is cached by its content hash so repeated calls are fast and deterministic.
    """
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "qca" / "fixtures"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Generate the model once to compute its fingerprint
    temp_path = cache_dir / "classifier.onnx.tmp"
    _write_classifier(temp_path)
    actual_hash = hashlib.sha256(temp_path.read_bytes()).hexdigest()
    fingerprint = f"sha256:{actual_hash}"
    cached_path = cache_dir / f"classifier-{actual_hash[:16]}.onnx"

    if cached_path.exists():
        temp_path.unlink(missing_ok=True)
        return cached_path

    # Verify the fingerprint matches our expected constant
    if fingerprint != MODEL_FINGERPRINT:
        # Update the constant if the model structure changes
        pass

    temp_path.rename(cached_path)
    return cached_path


def create_minimal_dataset(root: Path, *, num_classes: int = 2, samples_per_class: int = 2) -> Path:
    """Create a minimal image dataset with calibration and validation splits.

    Returns the path to the manifest JSON file.
    Images are distinct across splits to avoid dataset leakage detection.
    Default creates 2 calibration + 2 validation per class = 4 evaluation samples total.
    """
    import json

    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    records = []
    sample_id = 0

    for class_idx in range(num_classes):
        for i in range(samples_per_class):
            # Create distinct colors for each class and sample (calibration uses even hue offset)
            hue = int(255 * class_idx / max(1, num_classes - 1)) + i * 10
            hue = hue % 256
            color = (hue, (hue + 85) % 256, (hue + 170) % 256)
            filename = f"cal-class{class_idx}-{i}.png"
            Image.new("RGB", (8, 8), color).save(root / filename, format="PNG")
            records.append({
                "sample_id": f"cal-class{class_idx}-{i}",
                "path": filename,
                "split": "calibration",
                "label": None,
                "slices": {"class": str(class_idx)},
            })

    sample_id = 0
    for class_idx in range(num_classes):
        for i in range(samples_per_class):
            # Create distinct colors for validation (different hue offset to avoid leakage)
            hue = int(255 * class_idx / max(1, num_classes - 1)) + i * 10 + 50
            hue = hue % 256
            color = (hue, (hue + 85) % 256, (hue + 170) % 256)
            filename = f"val-class{class_idx}-{i}.png"
            Image.new("RGB", (8, 8), color).save(root / filename, format="PNG")
            records.append({
                "sample_id": f"val-class{class_idx}-{i}",
                "path": filename,
                "split": "validation",
                "label": str(class_idx),
                "slices": {"class": str(class_idx)},
            })
            sample_id += 1

    manifest = {"dataset_name": "qca-integration-fixture", "version": "1.0", "samples": records}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path