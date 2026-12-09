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

# The wide-page PDF fix: spreads cropped narrower than their media box get their box back.

from __future__ import annotations

from pathlib import Path

__all__ = ("expand_pdf",)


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
