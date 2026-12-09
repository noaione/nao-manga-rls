# Tests for local folder volumes: scanning and path validation.

from __future__ import annotations

from pathlib import Path

import gambaran
import pytest

from nmanga.encoder import save_image
from nmanga.web.volumes import has_pages, scan_volumes, validate_local_folder


def _page(folder: Path, name: str = "p01.png") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    save_image(gambaran.new("RGB", (8, 8), (10, 20, 30)), folder / name, "png")


def test_scan_without_recursive_reads_the_folder_itself(tmp_path: Path):
    _page(tmp_path / "book")
    _page(tmp_path / "book" / "sub")

    assert scan_volumes(tmp_path / "book", recursive=False) == [("", tmp_path / "book")]


def test_scan_recursive_lists_each_folder_with_pages(tmp_path: Path):
    _page(tmp_path / "Series" / "Vol 01")
    _page(tmp_path / "Series" / "Vol 02")
    (tmp_path / "Series" / "empty").mkdir(parents=True)

    names = [name for name, _ in scan_volumes(tmp_path, recursive=True)]

    assert names == ["Series/Vol 01", "Series/Vol 02"]


def test_scan_recursive_includes_the_root_when_it_has_pages(tmp_path: Path):
    _page(tmp_path)
    _page(tmp_path / "extra")

    names = [name for name, _ in scan_volumes(tmp_path, recursive=True)]

    assert names == ["", "extra"]


def test_scan_ignores_folders_without_pages(tmp_path: Path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "readme.txt").write_text("hi", encoding="utf-8")

    assert scan_volumes(tmp_path, recursive=True) == []
    assert has_pages(tmp_path) is False


def test_validate_rejects_relative_missing_and_files(tmp_path: Path):
    with pytest.raises(ValueError, match="absolute"):
        validate_local_folder("relative/path")
    with pytest.raises(ValueError, match="not a folder"):
        validate_local_folder(str(tmp_path / "missing"))
    page = tmp_path / "p01.png"
    _page(tmp_path)
    with pytest.raises(ValueError, match="not a folder"):
        validate_local_folder(str(page))


def test_validate_accepts_a_directory(tmp_path: Path):
    _page(tmp_path)

    assert validate_local_folder(str(tmp_path)) == tmp_path.resolve()
