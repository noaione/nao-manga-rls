# Tests for the prasasti-gambar backed tagging helpers.

from __future__ import annotations

from pathlib import Path

import gambaran
import numpy as np
import prasasti_gambar as pg

from nmanga.encoder import save_image
from nmanga.metadata import strip_image_metadata, tag_image


def _write_page(path: Path) -> None:
    save_image(gambaran.from_array(np.full((8, 8, 3), 128, dtype=np.uint8)), path, path.suffix)


def test_tag_image_writes_the_title_and_address(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _write_page(page)

    assert tag_image(page, title="Series v01", email="me@example.com") is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title").display_value == "Series v01"  # type: ignore[union-attr]
    assert metadata.get("IFD0:Artist").display_value == "me@example.com"  # type: ignore[union-attr]


def test_strip_image_metadata_removes_the_tags(tmp_path: Path):
    page = tmp_path / "page.png"
    _write_page(page)
    tag_image(page, title="Series v01", email="me@example.com")

    assert strip_image_metadata(page) is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title") is None
    assert metadata.get("IFD0:Artist") is None
