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

# Two-page spreads: split one page into two, or join the pairs the detector finds.

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import gambaran
from pydantic import Field

from ...encoder import save_image
from ...spreads import SpreadDirection, detect_spreads, split_spreads
from .base import (
    MANIFEST,
    FolderOp,
    ImageResult,
    OpContext,
    OpParams,
    PixelFormatParams,
    PixelOp,
    list_pages,
    load_page,
    read_names,
    write_names,
    written_format,
)

if TYPE_CHECKING:
    from ...spreads import SpreadResult

__all__ = ("SpreadJoinOp", "SpreadSplitOp")


class SpreadSplitParams(PixelFormatParams):
    direction: Literal["rtl", "ltr"] = Field("rtl", title="Reading direction")
    """Which of the two halves comes first."""

    gap: int = Field(0, ge=0, title="Discarded gap (px)")
    """Pixels to drop from the middle of the spread."""


class SpreadSplitOp(PixelOp):
    kind: ClassVar[str] = "spread_split"
    title: ClassVar[str] = "Split spreads"
    description: ClassVar[str] = "Cut every spread into its two pages."
    params: ClassVar[type[SpreadSplitParams]] = SpreadSplitParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: SpreadSplitParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult | list[ImageResult]:
        left, right = split_spreads(image, SpreadDirection(params.direction), params.gap)
        image_format = written_format(params)
        return [
            ImageResult(image=left, name=f"{source.stem}-1", image_format=image_format),
            ImageResult(image=right, name=f"{source.stem}-2", image_format=image_format),
        ]


class SpreadJoinParams(OpParams):
    rtl: bool = Field(True, title="Right to left")
    """Whether the volume reads right to left."""

    detect: bool = Field(True, title="Detect spreads")
    """Score the pages to find the spreads; off only joins the forced pairs."""

    pairs: str = Field("", title="Forced pairs")
    """Pairs to take as-is, like `1-2, 7-8`."""


def _parse_pairs(raw: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for chunk in raw.replace(" ", "").split(","):
        if not chunk:
            continue
        left, _, right = chunk.partition("-")
        if not left.isdigit() or not right.isdigit():
            raise ValueError(f"bad pair {chunk!r}; use page numbers like 1-2")
        pairs.append((int(left), int(right)))
    return pairs


class SpreadJoinOp(FolderOp):
    kind: ClassVar[str] = "spread_join"
    title: ClassVar[str] = "Join spreads"
    description: ClassVar[str] = "Join the two-page spreads back into single wide pages."
    params: ClassVar[type[SpreadJoinParams]] = SpreadJoinParams

    def validate(self, params: SpreadJoinParams) -> None:
        _parse_pairs(params.pairs)

    def run(self, folder: Path, params: SpreadJoinParams, ctx: OpContext) -> None:
        pages = list_pages(folder)
        if not pages:
            return
        forced = _parse_pairs(params.pairs)
        images = {index: load_page(page) for index, page in enumerate(pages, start=1)}
        found: list[SpreadResult] = detect_spreads(
            images,
            rtl=params.rtl,
            pairs=forced,
            detect=params.detect,
        )
        by_page: dict[int, SpreadResult] = {}
        for spread in found:
            by_page[spread.first] = spread
            by_page[spread.second] = spread

        staging = folder.with_name(f"{folder.name}.joined")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        names = read_names(folder)
        joined = 0
        for index, page in enumerate(pages, start=1):
            spread = by_page.get(index)
            if spread is not None and spread.first != index:
                continue
            if spread is not None:
                left = images[spread.left]
                right = images[spread.right]
                combined = gambaran.join([left, right], "horizontal", background=255)
                save_image(combined, staging / f"{page.stem}.png", "png")
                joined += 1
            else:
                shutil.copy2(page, staging / page.name)
        kept = {path.stem for path in staging.iterdir() if path.is_file() and path.name != MANIFEST}
        write_names(staging, {key: value for key, value in names.items() if key in kept})
        shutil.rmtree(folder)
        staging.rename(folder)
        ctx.log(f"Joined {joined} spread(s) from {len(pages)} page(s).")
