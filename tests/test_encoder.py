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

# Tests for the jixelli JPEG and JPEG XL encoders.

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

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
    data = encode_jpeg_bytes(Image.new("L", (16, 16), 128), quality=90)

    assert data.startswith(b"\xff\xd8")
    assert b"JFIF" not in data[:32]


def test_encode_jpeg_with_progressive_search_writes_a_progressive_jpeg(tmp_path: Path):
    path = tmp_path / "p01.jpg"
    path.write_bytes(encode_jpeg_bytes(Image.new("RGB", (64, 64), (10, 20, 30)), quality=90, progressive_search=True))

    with Image.open(path) as written:
        assert written.info.get("progressive")


@pytest.mark.parametrize(
    "options",
    [
        {"distance": 1.0},
        {"distance": 0.0},
        {"quality": 90},
    ],
)
def test_encode_jxl_writes_a_codestream(options: dict[str, float]):
    data = encode_jxl_bytes(Image.new("RGB", (16, 16), (10, 20, 30)), **options)

    assert data.startswith(b"\xff\x0a")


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


def test_encode_jxl_output_does_not_depend_on_the_encoder_threads():
    image = Image.new("RGB", (64, 64), (10, 20, 30))

    assert encode_jxl_bytes(image, distance=1.0, threads=1) == encode_jxl_bytes(image, distance=1.0, threads=4)


def test_load_image_decodes_the_page(tmp_path: Path):
    path = tmp_path / "p01.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(path)

    image = load_image(path)
    try:
        assert image.size == (8, 8)
        assert image.getpixel((0, 0)) == (1, 2, 3)
    finally:
        image.close()


def test_load_image_closes_the_handle_when_decoding_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "p01.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(path)
    closed: list[bool] = []

    def broken_load(self: Image.Image) -> None:
        raise OSError("truncated page")

    monkeypatch.setattr(Image.Image, "load", broken_load)
    monkeypatch.setattr(Image.Image, "close", lambda self: closed.append(True))

    with pytest.raises(OSError, match="truncated page"):
        load_image(path)

    assert closed == [True]
