"""Regenerate the small tracked example fixture used for release smoke tests."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from qca.fixtures import create_minimal_dataset, ensure_classifier_fixture


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "fixtures" / "example"
    model_dir = root / "model"
    dataset_dir = root / "dataset"
    model_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        model = ensure_classifier_fixture(cache_dir=Path(cache))
        shutil.copyfile(model, model_dir / "classifier.onnx")
    create_minimal_dataset(dataset_dir)
    print(f"fixture written to {root}")


if __name__ == "__main__":
    main()
