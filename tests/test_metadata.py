# Tests for the prasasti-gambar backed tagging helpers.

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import gambaran
import numpy as np
import prasasti_gambar as pg
import pytest

from nmanga.encoder import save_image
from nmanga.metadata import COLOR_SPACE_TAGS, strip_image_metadata, tag_image


def _write_page(path: Path) -> None:
    save_image(gambaran.from_array(np.full((8, 8, 3), 128, dtype=np.uint8)), path, path.suffix)


def test_tag_image_writes_the_title_and_address(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _write_page(page)

    assert tag_image(page, title="Series v01", email="me@example.com") is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title").display_value == "Series v01"  # type: ignore[union-attr]
    assert metadata.get("IFD0:Artist").display_value == "me@example.com"  # type: ignore[union-attr]


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp"])
def test_tag_image_writes_the_windows_explorer_tags(tmp_path: Path, suffix: str):
    page = tmp_path / f"page{suffix}"
    _write_page(page)

    assert tag_image(page, title="Series v01", email="me@example.com") is True

    metadata = pg.read_path(page)
    assert metadata.get("IFD0:XPTitle").display_value == "Series v01"  # type: ignore[union-attr]
    assert metadata.get("IFD0:XPAuthor").display_value == "me@example.com"  # type: ignore[union-attr]
    assert metadata.get("IFD0:XPComment").display_value == "me@example.com"  # type: ignore[union-attr]


def test_tag_image_round_trips_unicode_through_the_xp_tags(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _write_page(page)

    tag_image(page, title="漫画 v01 — Café", email="me@example.com")

    # The XP tags are UCS-2, which used to be where non-ASCII text got mangled.
    assert pg.read_path(page).get("IFD0:XPTitle").display_value == "漫画 v01 — Café"  # type: ignore[union-attr]


def test_strip_image_metadata_removes_the_tags(tmp_path: Path):
    page = tmp_path / "page.png"
    _write_page(page)
    tag_image(page, title="Series v01", email="me@example.com")

    assert strip_image_metadata(page) is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title") is None
    assert metadata.get("IFD0:Artist") is None


def test_tag_image_wraps_a_bare_jxl_codestream(tmp_path: Path):
    import lukisan

    page = tmp_path / "page.jxl"
    page.write_bytes(
        lukisan.encode(gambaran.from_array(np.full((16, 16, 3), 128, dtype=np.uint8)), "jxl", speed="fast")
    )
    assert page.read_bytes()[:2] == b"\xff\x0a"

    assert tag_image(page, title="Series v01", email="me@example.com") is True

    # Metadata needs a container, so the bare codestream is wrapped in one.
    assert page.read_bytes()[:12] == bytes.fromhex("0000000c4a584c200d0a870a")
    assert pg.read_path(page).get("XMP:Title").display_value == "Series v01"  # type: ignore[union-attr]


def _colour_page(path: Path) -> None:
    """A page with a non-sRGB profile and the Exif tags that describe its colour space."""
    image = gambaran.from_array(np.full((16, 16, 3), 128, dtype=np.uint8)).with_profile("display-p3")
    save_image(image, path, "jpeg")
    pg.rewrite_path(
        path,
        path,
        {
            "ExifIFD:ColorSpace": 1,
            "ExifIFD:Gamma": pg.Rational(22, 10),
            "InteropIFD:InteropIndex": "R98",
            "XMP:Title": "Series v01",
        },
    )


def test_tag_image_stamps_the_png_dates_from_the_file(tmp_path: Path):
    import os

    page = tmp_path / "page.png"
    _write_page(page)
    stamp = datetime(2026, 12, 1, 12, 0, tzinfo=UTC).timestamp()
    os.utime(page, (stamp, stamp))

    tag_image(page, title="Series v01", email="me@example.com")

    metadata = pg.read_path(page)
    assert metadata.get("PNG:CreationTime").display_value == "2026-12-01T12:00:00Z"  # type: ignore[union-attr]
    for selector in ("PNG:CreateDate", "PNG:ModDate"):
        assert metadata.get(selector).display_value == "2026:12:01 12:00:00Z"  # type: ignore[union-attr]


def test_tag_image_leaves_the_jpeg_dates_alone(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _write_page(page)

    tag_image(page, title="Series v01", email="me@example.com")

    # PNG date chunks have nowhere to go in a JPEG, and writing them would fail the whole tag.
    assert pg.read_path(page).get("XMP:Title") is not None


def test_strip_image_metadata_keeps_the_colour_space_tags(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _colour_page(page)

    assert strip_image_metadata(page, keep_color_space=True) is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title") is None
    for selector in COLOR_SPACE_TAGS:
        assert metadata.get(selector) is not None
    assert pg.has_foreign_icc_path(page) is True


def test_strip_image_metadata_drops_the_colour_space_tags_by_default(tmp_path: Path):
    page = tmp_path / "page.jpg"
    _colour_page(page)

    assert strip_image_metadata(page) is True

    metadata = pg.read_path(page)
    assert metadata.get("XMP:Title") is None
    for selector in COLOR_SPACE_TAGS:
        assert metadata.get(selector) is None
    assert pg.has_foreign_icc_path(page) is False
