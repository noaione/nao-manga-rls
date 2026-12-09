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

# Exports: an EPUB built from a folder of pages, and the wide-page PDF fix.

from __future__ import annotations

from pathlib import Path

from .ops.base import page_entries

__all__ = ("build_epub", "expand_pdf")

_EPUB_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def build_epub(folder: Path, target: Path, title: str) -> Path:
    """
    Build an EPUB from a folder of pages, named as the pages are called.

    :param folder: The folder holding the pages
    :param target: Where the .epub goes
    :param title: The book title
    :return: The file written
    """

    from ..exporter import exporter_factory

    pages = page_entries(folder)
    if not pages:
        raise ValueError("that folder has no pages")
    target.parent.mkdir(parents=True, exist_ok=True)
    exporter = exporter_factory(target.stem, target.parent, "epub", manga_title=title or target.stem)
    try:
        for page in pages:
            if page.path.suffix.lower() not in _EPUB_EXTENSIONS:
                continue
            exporter.add_image(page.name, page.path)
    finally:
        exporter.close()
    return exporter.target_path


def expand_pdf(source: Path, target: Path, *, factor: float = 2.0) -> int:
    """
    Widen the crop box of every spread that was cropped narrower than its media box.

    :param source: The PDF to read
    :param target: Where the fixed PDF goes
    :param factor: How much narrower than the media box counts as cropped
    :return: How many pages were widened
    """

    import pikepdf

    from ..pdfs import expand_wide_page, is_wide_spread_page

    target.parent.mkdir(parents=True, exist_ok=True)
    widened = 0
    with pikepdf.open(source) as pdf:
        for page in pdf.pages:
            if not is_wide_spread_page(page, factor=factor):
                continue
            expand_wide_page(page)
            widened += 1
        pdf.save(target)
    return widened
