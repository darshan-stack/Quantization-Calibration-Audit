#!/usr/bin/env python3
"""Build a deterministic QCA manifest from ImageFolder-style directories.

Expected layout:
  train/<class>/*       (calibration candidates)
  validation/<class>/*  (held-out validation)
  test/<class>/*        (optional final holdout)

Class indices are alphabetical and written to classes.json. A stable hash
selects calibration images independently within each class; unused training
images are intentionally omitted from the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _images_by_class(directory: Path) -> dict[str, list[Path]]:
    if not directory.is_dir():
        raise ValueError(f"Split directory does not exist: {directory}")
    classes = sorted(path.name for path in directory.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class subdirectories found in {directory}")
    result: dict[str, list[Path]] = {}
    for class_name in classes:
        images = sorted(
            path for path in (directory / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"No supported images found for class {class_name!r} in {directory}")
        result[class_name] = images
    return result


def build_manifest(
    train_dir: Path,
    validation_dir: Path,
    test_dir: Path | None,
    *,
    calibration_fraction: float = 0.1,
    seed: int = 42,
    dataset_name: str = "imagefolder-cv",
) -> tuple[dict, dict]:
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be strictly between 0 and 1")
    train = _images_by_class(train_dir)
    validation = _images_by_class(validation_dir)
    test = _images_by_class(test_dir) if test_dir else None
    class_names = sorted(train)
    expected = set(class_names)
    for split_name, split in (("validation", validation), ("test", test)):
        if split is not None and set(split) != expected:
            raise ValueError(
                f"{split_name} classes differ from train classes; "
                f"missing={sorted(expected - set(split))}, "
                f"extra={sorted(set(split) - expected)}"
            )

    roots = [train_dir.resolve(), validation_dir.resolve()]
    if test_dir:
        roots.append(test_dir.resolve())
    root = Path(__import__("os").path.commonpath([str(path) for path in roots])).resolve()
    if not root.is_dir():
        raise ValueError("Could not determine a common dataset root")

    class_to_index = {name: index for index, name in enumerate(class_names)}
    records: list[dict] = []
    seen_paths: set[str] = set()

    def add(path: Path, split_name: str, class_name: str) -> None:
        resolved = path.resolve(strict=True)
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f"Image is outside the common dataset root: {path}") from exc
        if relative in seen_paths:
            raise ValueError(f"Image path appears in more than one split: {relative}")
        seen_paths.add(relative)
        digest = hashlib.sha256(f"{seed}\0{split_name}\0{relative}".encode()).hexdigest()[:16]
        records.append({
            "sample_id": f"{split_name}-{digest}",
            "path": relative,
            "split": split_name,
            "label": str(class_to_index[class_name]),
        })

    for class_name in class_names:
        candidates = train[class_name]
        ranked = sorted(
            candidates,
            key=lambda path: hashlib.sha256(
                f"{seed}\0{class_name}\0{path.relative_to(train_dir).as_posix()}".encode()
            ).hexdigest(),
        )
        calibration_count = max(1, round(len(ranked) * calibration_fraction))
        if calibration_count >= len(ranked):
            raise ValueError(
                f"Class {class_name!r} needs at least 2 training images "
                "to retain calibration and training holdback"
            )
        for path in ranked[:calibration_count]:
            add(path, "calibration", class_name)

    for class_name in class_names:
        for path in validation[class_name]:
            add(path, "validation", class_name)
    if test is not None:
        for class_name in class_names:
            for path in test[class_name]:
                add(path, "test", class_name)

    records.sort(key=lambda item: (item["split"], item["sample_id"]))
    manifest = {
        "version": "1.0",
        "dataset_name": dataset_name,
        "samples": records,
    }
    classes = {
        "class_to_index": class_to_index,
        "index_to_class": {str(index): name for name, index in class_to_index.items()},
        "label_mapping": "QCA labels are integer output indices; alphabetical class order.",
        "seed": seed,
        "calibration_fraction_per_class": calibration_fraction,
        "unused_training_images": sum(
            len(items) for items in train.values()
        ) - sum(item["split"] == "calibration" for item in records),
    }
    return manifest, classes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--calibration-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-name", default="imagefolder-cv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest, classes = build_manifest(
        args.train_dir,
        args.validation_dir,
        args.test_dir,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
        dataset_name=args.dataset_name,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "classes.json").write_text(
        json.dumps(classes, indent=2) + "\n", encoding="utf-8"
    )
    counts = {
        split: sum(item["split"] == split for item in manifest["samples"])
        for split in ("calibration", "validation", "test")
    }
    print(json.dumps({
        "dataset_root": str(Path(__import__("os").path.commonpath([
            str(args.train_dir.resolve()), str(args.validation_dir.resolve()),
            *([str(args.test_dir.resolve())] if args.test_dir else []),
        ])).resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "split_counts": counts,
        "class_count": len(classes["class_to_index"]),
        "manifest": str((args.output_dir / "manifest.json").resolve()),
        "class_mapping": str((args.output_dir / "classes.json").resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
