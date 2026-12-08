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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import gambaran
from goresan import spreads as goresan_spreads

if TYPE_CHECKING:
    from goresan.spreads import DetectionParams, EdgeFeatures, SpreadResult

__all__ = (
    "SpreadDirection",
    "detect_spreads",
    "join_spreads",
    "select_exts",
    "split_spreads",
)


class SpreadDirection(str, Enum):
    """
    The direction of the spread to join images.
    """

    LTR = "ltr"
    """Spread direction from left to right."""
    RTL = "rtl"
    """Spread direction from right to left, or reversed."""


def select_exts(files: Sequence[Path]) -> str:
    extensions = [x.suffix for x in files]
    select_ext = ".jpg"
    if ".png" in extensions:
        select_ext = ".png"
    # Check if only webp
    if all(".webp" in x for x in extensions):
        select_ext = ".webp"
    # Check if has webp and mix with other formats
    if ".webp" in extensions and select_ext != ".webp":
        select_ext = ".png"
    return select_ext


def join_spreads(
    images: Sequence[gambaran.Image], direction: SpreadDirection = SpreadDirection.LTR, gap: int = 0
) -> gambaran.Image:
    """Join images into spreads.

    Parameters
    ----------
    images: sequence of :class:`gambaran.Image`
        The images to join.
    direction: :class:`SpreadDirection`
        The direction of the spread. Defaults to `SpreadDirection.LTR`.
    gap: :class:`int`
        The gap (in pixels) to add on each side of an image that touches another image.
        Between any two adjacent images the visible gap will be ``gap * 2``. Defaults to ``0``.

    Returns
    -------
    :class:`gambaran.Image`
        The joined image.
    """

    ordered = list(images) if direction == SpreadDirection.LTR else list(reversed(images))
    if gap > 0 and len(ordered) > 1:
        spacer = gambaran.new("L", (gap * 2, max(image.height for image in ordered)), 255)
        pieces: list[gambaran.Image] = []
        for index, image in enumerate(ordered):
            if index:
                pieces.append(spacer)
            pieces.append(image)
        ordered = pieces
    return gambaran.join(ordered, "horizontal", background=255)


def split_spreads(
    image: gambaran.Image, direction: SpreadDirection = SpreadDirection.LTR, gap: int = 0
) -> tuple[gambaran.Image, gambaran.Image]:
    """Split a spread image into two pages.

    Parameters
    ----------
    image: :class:`gambaran.Image`
        The spread image to split.
    direction: :class:`SpreadDirection`
        The order of the returned pages. Defaults to `SpreadDirection.LTR`.
    gap: :class:`int`
        The gap (in pixels) that was added on each side of the two joined images, i.e. the
        reverse of the ``gap`` used in :func:`join_spreads`. The ``gap * 2`` pixels in the
        middle of the image will be discarded. Defaults to ``0``.

    Returns
    -------
    tuple[:class:`gambaran.Image`, :class:`gambaran.Image`]
        The left and right pages, ordered according to ``direction``.
    """

    content_width = image.width - (gap * 2)
    split_at = content_width // 2
    left = image.crop((0, 0, split_at, image.height))
    right = image.crop((split_at + (gap * 2), 0, image.width, image.height))
    if direction == SpreadDirection.RTL:
        return right, left
    return left, right


def detect_spreads(
    pages: Mapping[int, gambaran.Image],
    *,
    rtl: bool = False,
    pairs: Sequence[tuple[int, int]] = (),
    detect: bool = True,
    threads: int | None = None,
    params: DetectionParams | None = None,
) -> list[SpreadResult]:
    """Detect two-page spreads in a volume.

    Only the compact edge bands of every page are kept, so a whole volume can be scanned
    without holding every decoded page in memory.

    Parameters
    ----------
    pages: mapping of page number to :class:`gambaran.Image`
    rtl: whether pages read right to left
    pairs: spreads to take as-is, without scoring them
    detect: whether to also detect the remaining spreads
    threads: how many pages to analyse at once, `None` uses every core
    params: the detection thresholds, `None` uses the goresan defaults

    Returns
    -------
    list[:class:`goresan.spreads.SpreadResult`]
        The spreads found, each naming the page on its left and right side.
    """

    features: dict[int, EdgeFeatures | None] = goresan_spreads.compute_features(dict(pages), threads=threads)
    return goresan_spreads.detect_from_features(features, rtl=rtl, pairs=list(pairs), detect=detect, params=params)
