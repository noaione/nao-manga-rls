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

# Read-only page reports: sizes, non-grayscale pages, and pages that fail to decode.

from __future__ import annotations

from pathlib import Path
from typing import Any

from natsort import natsorted

from ...encoder import load_image, open_image
from ..paths import is_image_name

__all__ = ("broken_pages", "color_pages", "non_gray_pages", "page_sizes")


def _pages(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    pages = [page for page in folder.iterdir() if page.is_file() and is_image_name(page.name)]
    return natsorted(pages, key=lambda page: page.name)


def page_sizes(folder: Path) -> list[dict[str, Any]]:
    """Width, height, mode and file size of every page."""

    rows: list[dict[str, Any]] = []
    for page in _pages(folder):
        try:
            image = open_image(page)
            rows.append({
                "name": page.name,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "bits": getattr(image, "bit_depth", None),
                "bytes": page.stat().st_size,
            })
        except Exception as exc:
            rows.append({"name": page.name, "error": str(exc)})
    return rows


def _mode(page: Path) -> str | None:
    try:
        return open_image(page).mode
    except Exception:
        return None


def non_gray_pages(folder: Path) -> list[str]:
    """Pages whose stored mode is not `L` or `LA`."""

    names: list[str] = []
    for page in _pages(folder):
        mode = _mode(page)
        if mode is not None and mode not in ("L", "LA"):
            names.append(page.name)
    return names


def broken_pages(folder: Path) -> list[str]:
    """Pages the decoder cannot read fully."""

    names: list[str] = []
    for page in _pages(folder):
        try:
            load_image(page)
        except Exception:
            names.append(page.name)
    return names


def color_pages(folder: Path, model: Path, *, fast: bool = True, threads: int = 4) -> list[str]:
    """Pages a goresan `.mclrpack` classifies as color, in page order."""

    pages = _pages(folder)
    if not pages:
        return []
    from ...ogsov import detect_image_color_ml_bulk, register_color_model

    kernel = register_color_model(model)
    found: set[str] = set()
    for path, detected in detect_image_color_ml_bulk(
        pages,
        kernel=kernel,
        fast_method=fast,
        threads=threads,
    ):
        if detected.is_color:
            found.add(path.name)
    return [page.name for page in pages if page.name in found]
