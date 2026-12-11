#!/usr/bin/env python3
"""Prepare a deterministic, ImageNet-indexed Tiny ImageNet audit subset.

Downloads Tiny ImageNet-200 (Stanford CS231n), maps its WordNet synsets to
the ONNX Model Zoo's 1,000-class synset ordering, and copies disjoint samples
into QCA's calibration/validation/test manifest layout.

This is a workflow-validation subset, not a production accuracy benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DATASET_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
DATASET_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"
SYNSET_URL = "https://s3.amazonaws.com/onnx-model-zoo/synset.txt"
SYNSET_SHA256 = "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355"


def digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "qca-dataset-prep/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            target = (destination / Path(*name.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction directory: {member.filename}")
        bundle.extractall(destination)


def load_imagenet_indices(path: Path) -> dict[str, int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1000:
        raise ValueError(f"Expected 1,000 ImageNet synset rows, got {len(lines)}")
    mapping: dict[str, int] = {}
    for index, line in enumerate(lines):
        fields = line.strip().split(maxsplit=1)
        if not fields or not fields[0].startswith("n"):
            raise ValueError(f"Malformed ImageNet synset row {index}: {line!r}")
        if fields[0] in mapping:
            raise ValueError(f"Duplicate ImageNet synset: {fields[0]}")
        mapping[fields[0]] = index
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("examples/dataset"))
    parser.add_argument("--classes", type=int, default=5)
    parser.add_argument("--calibration-per-class", type=int, default=25)
    parser.add_argument("--validation-per-class", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    per_class_counts = (
        args.calibration_per_class,
        args.validation_per_class,
        args.test_per_class,
    )
    if args.classes < 1 or min(per_class_counts) < 1:
        parser.error("classes and per-class sample counts must be positive")

    archive = args.download_dir / "tiny-imagenet-200.zip"
    extracted = args.download_dir / "tiny-imagenet-200"
    synset_file = args.download_dir / "synset.txt"
    download(DATASET_URL, archive)
    actual_md5 = digest(archive, "md5")
    if actual_md5 != DATASET_MD5:
        raise RuntimeError(f"Tiny ImageNet archive MD5 mismatch: {actual_md5}")
    if not (extracted / "wnids.txt").is_file():
        safe_extract(archive, args.download_dir)

    download(SYNSET_URL, synset_file)
    actual_sha = digest(synset_file, "sha256")
    if actual_sha != SYNSET_SHA256:
        raise RuntimeError(f"ImageNet synset file SHA-256 mismatch: {actual_sha}")
    imagenet_indices = load_imagenet_indices(synset_file)

    tiny_wnids = (extracted / "wnids.txt").read_text(encoding="utf-8").splitlines()
    eligible = sorted(
        (wnid for wnid in tiny_wnids if wnid in imagenet_indices),
        key=lambda wnid: imagenet_indices[wnid],
    )
    if len(eligible) < args.classes:
        raise RuntimeError("Not enough Tiny ImageNet synsets map to the model's ImageNet labels")
    # Spread selected classes across the ImageNet index range instead of
    # accidentally choosing only adjacent early classes.
    if args.classes == 1:
        selected = [eligible[len(eligible) // 2]]
    else:
        selected = [
            eligible[round(i * (len(eligible) - 1) / (args.classes - 1))]
            for i in range(args.classes)
        ]

    annotations: dict[str, str] = {}
    annotation_file = extracted / "val" / "val_annotations.txt"
    for row in annotation_file.read_text(encoding="utf-8").splitlines():
        fields = row.split("\t")
        if len(fields) >= 2:
            annotations[fields[0]] = fields[1]

    rng = random.Random(args.seed)
    samples: list[dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Build a clean deterministic output rather than silently mixing old runs.
    for split_dir in ("calibration", "validation", "test"):
        target = args.output_dir / split_dir
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

    for wnid in selected:
        train_dir = extracted / "train" / wnid / "images"
        train_images = sorted(train_dir.glob("*.JPEG"))
        val_images = sorted(
            extracted / "val" / "images" / filename
            for filename, label in annotations.items()
            if label == wnid
        )
        if len(train_images) < args.calibration_per_class:
            raise RuntimeError(f"Not enough training images for {wnid}")
        if len(val_images) < args.validation_per_class + args.test_per_class:
            raise RuntimeError(f"Not enough validation images for {wnid}")

        rng.shuffle(train_images)
        rng.shuffle(val_images)
        selections = (
            ("calibration", train_images[: args.calibration_per_class], False),
            ("validation", val_images[: args.validation_per_class], True),
            (
                "test",
                val_images[
                    args.validation_per_class : args.validation_per_class + args.test_per_class
                ],
                True,
            ),
        )
        for split, images, labelled in selections:
            for position, source in enumerate(images):
                filename = f"{wnid}_{position:04d}.jpg"
                relative_path = Path(split) / filename
                destination = args.output_dir / relative_path
                # Re-encode as JPEG RGB so image decoding is consistent.
                try:
                    from PIL import Image
                except ImportError as exc:
                    raise RuntimeError("Install Pillow: pip install -e '.[onnx]'") from exc
                with Image.open(source) as image:
                    image.convert("RGB").save(destination, format="JPEG", quality=95)
                record: dict[str, object] = {
                    "sample_id": f"{split}-{wnid}-{position:04d}",
                    "path": relative_path.as_posix(),
                    "split": split,
                    "slices": {"synset": wnid},
                }
                if labelled:
                    record["label"] = str(imagenet_indices[wnid])
                samples.append(record)

    manifest = {
        "version": "1.0",
        "dataset_name": f"tiny-imagenet-{args.classes}class-qca",
        "samples": samples,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(samples)} samples across {len(selected)} classes.")
    print(f"Manifest: {manifest_path}")
    print("Class mapping (Tiny ImageNet synset -> MobileNetV2 ImageNet index):")
    for wnid in selected:
        print(f"  {wnid} -> {imagenet_indices[wnid]}")


if __name__ == "__main__":
    main()
