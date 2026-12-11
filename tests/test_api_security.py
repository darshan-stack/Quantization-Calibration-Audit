from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from qca.api import _safe_extract_zip


def test_safe_extract_zip_extracts_relative_files(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("images/class-a/sample.jpg", b"image-bytes")

    destination = tmp_path / "extracted"
    _safe_extract_zip(archive, destination)

    assert (destination / "images/class-a/sample.jpg").read_bytes() == b"image-bytes"


@pytest.mark.parametrize("member", ["../outside.txt", "/absolute.txt", "images/../../escape.txt"])
def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path, member: str) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(member, b"nope")

    with pytest.raises(ValueError, match="Unsafe dataset archive path"):
        _safe_extract_zip(archive, tmp_path / "extracted")

    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_zip_rejects_symlinks(tmp_path: Path) -> None:
    archive = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("dataset-link")
    info.create_system = 3
    info.external_attr = (0o120777 << 16)
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(info, "../outside")

    with pytest.raises(ValueError, match="Symbolic links"):
        _safe_extract_zip(archive, tmp_path / "extracted")
