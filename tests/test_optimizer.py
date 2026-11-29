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

# Tests for the lossless PNG and JPEG optimizer.

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from nmanga.optimizer import optimize_bytes, optimize_file, optimize_files


def _line_art(size: tuple[int, int] = (320, 480), mode: str = "L") -> Image.Image:
    """Manga-ish line art, which has plenty of redundancy for the optimizer to remove."""

    image = Image.new(mode, size, 255 if mode == "L" else (255, 255, 255))
    draw = ImageDraw.Draw(image)
    fill = 0 if mode == "L" else (0, 0, 0)
    for step in range(0, size[0], 8):
        draw.line((step, 0, 0, step), fill=fill, width=1)
        draw.line((size[0] - step, 0, size[0], step), fill=fill, width=1)
    for y in range(20, size[1], 40):
        draw.line((10, y, size[0] - 10, y), fill=fill, width=2)
    for x in range(30, size[0], 60):
        draw.rectangle((x, size[1] // 4, x + 34, size[1] // 2), outline=fill, width=2)
    return image


def _encode(image: Image.Image, fmt: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_optimize_png_shrinks_a_pillow_png_and_keeps_the_pixels():
    source = _encode(_line_art(), "PNG")
    optimized = optimize_bytes(source, ".png")

    assert len(optimized) < len(source)
    with Image.open(io.BytesIO(optimized)) as decoded:
        assert decoded.convert("L").tobytes() == _line_art().tobytes()


def test_optimize_jpeg_keeps_the_decoded_pixels():
    source = _encode(_line_art(mode="RGB"), "JPEG", quality=90)
    optimized = optimize_bytes(source, ".jpg")

    assert len(optimized) < len(source)
    with Image.open(io.BytesIO(source)) as before, Image.open(io.BytesIO(optimized)) as after:
        assert after.convert("RGB").tobytes() == before.convert("RGB").tobytes()


@pytest.mark.parametrize("suffix", [".jpg", ".jpeg", ".JPG"])
def test_optimize_jpeg_accepts_every_extension_spelling(suffix: str):
    source = _encode(_line_art(mode="RGB"), "JPEG", quality=92)

    assert optimize_bytes(source, suffix).startswith(b"\xff\xd8")


def test_aggressive_png_reductions_stay_lossless():
    # An RGB page whose samples are all equal can drop its colour channels and palette for free.
    source = _encode(_line_art().convert("RGB"), "PNG")
    optimized = optimize_bytes(source, ".png", aggressive=True)

    with Image.open(io.BytesIO(source)) as before, Image.open(io.BytesIO(optimized)) as after:
        assert after.mode != "RGB"
        assert after.convert("RGB").tobytes() == before.convert("RGB").tobytes()


def test_aggressive_jpeg_never_grows_the_file():
    source = _encode(_line_art(mode="RGB"), "JPEG", quality=98)

    assert len(optimize_bytes(source, ".jpg", aggressive=True)) <= len(optimize_bytes(source, ".jpg"))


def test_optimize_bytes_rejects_a_format_without_an_optimizer():
    with pytest.raises(ValueError, match="no jixelli optimizer"):
        optimize_bytes(b"RIFF0000WEBP", ".webp")


def test_optimize_file_only_writes_when_the_file_shrinks(tmp_path: Path):
    source = _encode(_line_art(), "PNG")
    path = _write(tmp_path, "p01.png", source)

    result = optimize_file(path)

    assert result.changed
    assert result.before == len(source)
    assert result.after == path.stat().st_size == len(optimize_bytes(source, ".png"))
    assert result.saved == result.before - result.after


def test_optimize_file_leaves_an_already_optimal_file_alone(tmp_path: Path):
    data = optimize_bytes(_encode(_line_art(), "PNG"), ".png")
    path = _write(tmp_path, "p01.png", data)
    modified = path.stat().st_mtime_ns

    result = optimize_file(path)

    assert not result.changed
    assert result.before == result.after == len(data)
    assert path.stat().st_mtime_ns == modified


def test_optimize_file_reports_a_corrupt_page_without_raising(tmp_path: Path):
    path = _write(tmp_path, "p01.png", b"not a png")

    result = optimize_file(path)

    assert result.error is not None
    assert not result.changed
    assert path.read_bytes() == b"not a png"


def test_optimize_files_counts_optimized_unchanged_and_skipped(tmp_path: Path):
    png = _encode(_line_art(), "PNG")
    _write(tmp_path, "p01.png", png)
    _write(tmp_path, "p02.png", optimize_bytes(png, ".png"))
    _write(tmp_path, "p03.webp", b"RIFF0000WEBP")
    paths = sorted(tmp_path.iterdir())

    seen: list[Path] = []
    summary = optimize_files(paths, threads=2, on_optimized=lambda result: seen.append(result.path))

    assert summary.optimized == 1
    assert summary.unchanged == 1
    assert summary.skipped == 1
    assert summary.failures == []
    assert sorted(path.name for path in seen) == ["p01.png", "p02.png"]
    assert summary.before > summary.after
    assert 0 < summary.saved_percent < 100


def test_optimize_files_keeps_going_when_one_page_fails(tmp_path: Path):
    good = _encode(_line_art(), "PNG")
    _write(tmp_path, "p01.png", b"not a png")
    _write(tmp_path, "p02.png", good)

    summary = optimize_files(sorted(tmp_path.iterdir()), threads=2)

    assert summary.optimized == 1
    assert [failure.path.name for failure in summary.failures] == ["p01.png"]


def test_recursive_collection_walks_the_nested_folders_only(tmp_path: Path):
    from nmanga.cli.image_optimizer import _collect_candidates

    (tmp_path / "v01").mkdir()
    (tmp_path / "v02").mkdir()
    (tmp_path / "loose.png").write_bytes(b"")

    assert _collect_candidates(tmp_path, recursive=False) == [tmp_path]
    assert sorted(path.name for path in _collect_candidates(tmp_path, recursive=True)) == ["v01", "v02"]
