"""
MIT License

Copyright (c) 2022-present noaione

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# Tests for the gambaran and lukisan image helpers.

from __future__ import annotations

from pathlib import Path

import gambaran
import numpy as np
import pytest

from nmanga.encoder import (
    JXL_EFFORT_SPEEDS,
    encode_jpeg_bytes,
    encode_jxl_bytes,
    jxl_effort_to_speed,
    jxl_threads_per_page,
    load_image,
)


def test_jxl_effort_covers_the_whole_cjxl_scale():
    assert set(JXL_EFFORT_SPEEDS) == set(range(1, 11))


@pytest.mark.parametrize(
    ("effort", "speed"),
    [
        (1, "ultra_fast"),
        (2, "fastest"),
        (3, "fast"),
        (5, "medium"),
        (6, "medium_slow"),
        (7, "slow"),
        (10, "extra_slow"),
    ],
)
def test_jxl_effort_maps_onto_the_closest_speed_tier(effort: int, speed: str):
    assert jxl_effort_to_speed(effort) == speed


@pytest.mark.parametrize(("effort", "speed"), [(0, "ultra_fast"), (11, "extra_slow")])
def test_jxl_effort_clamps_out_of_range_values(effort: int, speed: str):
    assert jxl_effort_to_speed(effort) == speed


def test_encode_jpeg_encodes_grayscale_pages_without_a_jfif_marker():
    data = encode_jpeg_bytes(gambaran.new("L", (16, 16), 128), quality=90)

    assert data.startswith(b"\xff\xd8")
    assert b"JFIF" not in data[:32]


def test_encode_jpeg_is_progressive_by_default():
    # cjpegli wrote progressive JPEGs, and they are a few percent smaller than baseline ones.
    data = encode_jpeg_bytes(gambaran.new("RGB", (64, 64), (10, 20, 30)), quality=90)

    assert b"\xff\xc2" in data


def test_encode_jpeg_with_progressive_search_writes_a_progressive_jpeg():
    data = encode_jpeg_bytes(gambaran.new("RGB", (64, 64), (10, 20, 30)), quality=90, progressive_search=True)

    # The SOF2 marker is what makes a JPEG progressive.
    assert b"\xff\xc2" in data


@pytest.mark.parametrize(
    "options",
    [
        {"distance": 1.0},
        {"distance": 0.0},
        {"quality": 90},
    ],
)
def test_encode_jxl_writes_a_container(options: dict[str, float]):
    data = encode_jxl_bytes(gambaran.new("RGB", (16, 16), (10, 20, 30)), **options)

    # The provenance tags need somewhere to live, so the codestream is wrapped in a container.
    assert data.startswith(bytes.fromhex("0000000c4a584c200d0a870a"))


@pytest.mark.parametrize(
    ("workers", "page_count", "threads"),
    [
        (1, 1, 10),
        (1, 200, 10),
        (2, 200, 5),
        (4, 200, 2),
        (6, 200, 1),
        (10, 200, 1),
        (16, 200, 1),
        (6, 3, 3),
        (6, 0, 10),
    ],
)
def test_jxl_threads_split_the_machine_across_pages(
    monkeypatch: pytest.MonkeyPatch, workers: int, page_count: int, threads: int
):
    monkeypatch.setattr("nmanga.encoder.os.process_cpu_count", lambda: 10)

    assert jxl_threads_per_page(workers, page_count) == threads


@pytest.mark.parametrize(
    ("options", "distance"),
    [
        ({"distance": 1.5, "effort": 7}, 1.5),
        ({"distance": 0.0, "effort": 4}, 0.0),
        ({"quality": 90, "effort": 9}, 1.0),
    ],
    ids=["distance", "lossless", "quality"],
)
def test_encode_jxl_records_what_it_used(tmp_path: Path, options: dict, distance: float):
    import prasasti_gambar as pg

    path = tmp_path / "p01.jxl"
    path.write_bytes(encode_jxl_bytes(gambaran.new("RGB", (16, 16), (10, 20, 30)), **options))

    metadata = pg.read_path(path)
    assert float(metadata.get("IFD0:JXLDistance").display_value) == pytest.approx(distance)  # type: ignore[union-attr]
    assert int(metadata.get("IFD0:JXLEffort").display_value) == options["effort"]  # type: ignore[union-attr]


def test_encode_jxl_keeps_the_pixels(tmp_path: Path):
    page = gambaran.new("RGB", (32, 24), (10, 20, 30))

    path = tmp_path / "p01.jxl"
    path.write_bytes(encode_jxl_bytes(page, quality=100, effort=1))

    assert gambaran.open(path).size == (32, 24)


def test_load_image_decodes_the_page(tmp_path: Path):
    from nmanga.encoder import save_image

    path = tmp_path / "p01.png"
    save_image(gambaran.new("RGB", (8, 8), (1, 2, 3)), path, "png")

    image = load_image(path)

    assert image.size == (8, 8)
    assert tuple(np.asarray(image)[0, 0]) == (1, 2, 3)


def test_load_image_raises_on_a_truncated_page(tmp_path: Path):
    path = tmp_path / "p01.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n not really a png")

    with pytest.raises(gambaran.DecodeError):
        load_image(path)


def test_palette_image_is_written_as_an_indexed_png():
    from nmanga.encoder import encode_image_bytes

    palette = np.array([[0, 0, 0], [85, 85, 85], [170, 170, 170], [255, 255, 255]], dtype=np.uint8)
    indices = np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), (64, 64))
    page = gambaran.from_array(indices, "P", palette=palette)

    data = encode_image_bytes(page, "png")

    written = gambaran.open(data).load()
    assert written.mode == "P"
    np.testing.assert_array_equal(np.asarray(written.convert("L")), np.asarray(page.convert("L")))
    # Indexed is much smaller than the same page as 8-bit gray.
    assert len(data) < len(encode_image_bytes(page.convert("L"), "png"))


def test_palette_transparency_becomes_trns():
    from nmanga.encoder import encode_image_bytes

    palette = np.array([[255, 0, 0, 255], [0, 255, 0, 0], [0, 0, 255, 128]], dtype=np.uint8)
    indices = np.tile(np.array([0, 1, 2], dtype=np.uint8), (4, 4))
    page = gambaran.from_array(indices, "P", palette=palette)

    written = gambaran.open(encode_image_bytes(page, "png")).load()

    assert written.hasalpha() is True
    assert np.asarray(written.convert("RGBA"))[0, :3, 3].tolist() == [255, 0, 128]
