"""Dataset manifest validation and calibration/evaluation leakage checks."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from qca.contracts import StrictModel


class SampleRecord(StrictModel):
    sample_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    split: Literal["calibration", "validation", "test"]
    label: str | None = None
    slices: dict[str, str] = Field(default_factory=dict)


class DatasetManifest(StrictModel):
    model_config = ConfigDict(extra="forbid")
    version: str = "1.0"
    dataset_name: str = Field(min_length=1)
    samples: list[SampleRecord] = Field(min_length=1)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(manifest: DatasetManifest, root: str | Path) -> dict:
    """Validate sample files and ensure no sample/content is shared across splits.

    Paths in manifests are always relative to root. Symlinks escaping root are rejected.
    """
    root_path = Path(root).resolve(strict=True)
    if not root_path.is_dir():
        raise ValueError(f"Dataset root is not a directory: {root_path}")

    ids: set[str] = set()
    digest_splits: dict[str, set[str]] = defaultdict(set)
    digest_samples: dict[str, list[dict[str, str]]] = defaultdict(list)
    sample_paths: set[str] = set()
    split_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    slice_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for sample in manifest.samples:
        if sample.sample_id in ids:
            raise ValueError(f"Duplicate sample_id: {sample.sample_id}")
        ids.add(sample.sample_id)

        if "\\" in sample.path or "\\x00" in sample.path:
            raise ValueError(
                f"Sample path contains an invalid separator or null byte: {sample.path}"
            )
        relative = Path(sample.path)
        if relative.is_absolute():
            raise ValueError(f"Sample path must be relative: {sample.path}")
        normalized_path = relative.as_posix()
        if normalized_path in sample_paths:
            raise ValueError(f"Duplicate sample path referenced by manifest: {sample.path}")
        sample_paths.add(normalized_path)
        candidate = (root_path / relative).resolve(strict=True)
        if not candidate.is_relative_to(root_path):
            raise ValueError(f"Sample path escapes dataset root: {sample.path}")
        if not candidate.is_file():
            raise ValueError(f"Sample path is not a file: {sample.path}")

        digest = sha256_file(candidate)
        digest_splits[digest].add(sample.split)
        digest_samples[digest].append({"sample_id": sample.sample_id, "split": sample.split})
        split_counts[sample.split] += 1
        if sample.label is not None:
            class_counts[sample.split][sample.label] += 1
        for slice_name, slice_value in sample.slices.items():
            slice_counts[f"{sample.split}:{slice_name}"][slice_value] += 1

    leaked = [digest for digest, splits in digest_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(
            f"Dataset leakage: {len(leaked)} identical file content(s) occur across splits"
        )

    duplicate_content_groups = [
        {"sha256": digest, "samples": samples}
        for digest, samples in digest_samples.items()
        if len(samples) > 1
    ]
    return {
        "dataset_name": manifest.dataset_name,
        "total_samples": len(manifest.samples),
        "split_counts": dict(sorted(split_counts.items())),
        "class_distribution": {
            split: dict(sorted(counts.items())) for split, counts in sorted(class_counts.items())
        },
        "slice_distribution": {
            key: dict(sorted(counts.items())) for key, counts in sorted(slice_counts.items())
        },
        "unique_sample_ids": len(ids),
        "cross_split_content_duplicates": 0,
        "duplicate_content_groups": duplicate_content_groups,
        "duplicate_content_sample_count": sum(
            len(group["samples"]) for group in duplicate_content_groups
        ),
    }
