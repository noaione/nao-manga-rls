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

# Leveling: auto level, with the book-wide peak as its prepass, and a fixed manual level.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from ...autolevel import (
    LevellingPolicy,
    ResolvedPageLevels,
    analyze_book_peak_page,
    apply_levels,
    find_local_peak,
    gamma_correction,
    resolve_book_peaks,
)
from .base import ImageResult, OpContext, PixelFormatParams, PixelOp, written_format

if TYPE_CHECKING:
    import gambaran

__all__ = ("AutolevelOp", "AutolevelParams", "ManualLevelOp", "ManualLevelParams")


class AutolevelParams(PixelFormatParams):
    """How the peaks are found and applied."""

    upper_limit: int = Field(64, ge=1, le=255, title="Peak search limit")
    """Highest grey the black peak may sit at."""

    peak_offset: int = Field(0, ge=-20, le=20, title="Peak offset")
    """Shifts the black point after the peak is found."""

    min_peak_pct: float = Field(0.25, ge=0.0, le=100.0, title="Minimum peak share (%)")
    """Smallest share of pixels a peak needs to count."""

    min_prominence_pct: float | None = Field(None, ge=0.0, le=100.0, title="Minimum prominence (%)")
    """Smallest prominence a peak needs to count; unset disables the check."""

    skip_white: bool = Field(True, title="Ignore white level")
    """Keep the white point at 255 instead of levelling it."""

    book_peak: bool = Field(True, title="Use the book peak")
    """Give pages without a usable peak the peak most pages share."""

    force_gray: bool = Field(False, title="Convert to grayscale")
    """Convert every page to grayscale, not only the ones that need it."""


class AutolevelOp(PixelOp):
    kind: ClassVar[str] = "autolevel"
    title: ClassVar[str] = "Auto level"
    description: ClassVar[str] = "Find each page's black peak (optionally the book's) and stretch its levels."
    params: ClassVar[type[AutolevelParams]] = AutolevelParams

    def prepare(self, paths: list[Path], params: AutolevelParams, ctx: OpContext) -> Any:
        if not params.book_peak or not paths:
            return None

        progress = ctx.progress("Reading peaks", len(paths))

        def read(path: Path) -> tuple[Path, Any]:
            result = analyze_book_peak_page(
                path,
                upper_limit=params.upper_limit,
                peak_min_pct=params.min_peak_pct,
                peak_prom_pct=params.min_prominence_pct,
                no_white=params.skip_white,
            )
            progress.advance()
            return result

        with ThreadPoolExecutor(max_workers=min(params.threads, len(paths))) as pool:
            pages = dict(pool.map(read, paths))
        policy = LevellingPolicy(peak_offset=params.peak_offset, book_peak_fallback=params.book_peak)
        shared, resolved = resolve_book_peaks(pages, policy)
        if shared is not None:
            ctx.log(f"Book peak at {shared}, used by pages without one of their own.")
        return resolved

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: AutolevelParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        return ImageResult(image=_level(source, image, params, prepared), image_format=written_format(params))


class ManualLevelParams(PixelFormatParams):
    """Fixed endpoints, the same on every page."""

    black: float = Field(0.0, ge=0.0, le=255.0, title="Black point")
    """Input level that becomes black."""

    white: float = Field(255.0, gt=0.0, le=255.0, title="White point")
    """Input level that becomes white."""

    gamma: float = Field(1.0, ge=0.05, le=10.0, title="Gamma")
    """Midtone curve; below 1 brightens, above 1 darkens."""


class ManualLevelOp(PixelOp):
    kind: ClassVar[str] = "manual_level"
    title: ClassVar[str] = "Manual level"
    description: ClassVar[str] = "Stretch every page to fixed black and white points, with a gamma curve."
    params: ClassVar[type[ManualLevelParams]] = ManualLevelParams

    def validate(self, params: ManualLevelParams) -> None:
        if params.white <= params.black:
            raise ValueError("the white point must be above the black point")

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: ManualLevelParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        return ImageResult(
            image=apply_levels(image, params.black, params.white, params.gamma),
            image_format=written_format(params),
        )


def _level(source: Path, image: gambaran.Image, params: AutolevelParams, prepared: Any) -> gambaran.Image:
    resolved: ResolvedPageLevels | None = prepared.get(source) if isinstance(prepared, dict) else None
    if resolved is not None:
        black = resolved.black_level
        white = resolved.white_level
        if black is None:
            return _finish(image, params)
        return _apply(image, params, black, white)

    black, white, _ = find_local_peak(
        image,
        upper_limit=params.upper_limit,
        peak_percentage=params.min_peak_pct,
        peak_prominence=params.min_prominence_pct,
        skip_white_check=params.skip_white,
    )
    black_bad = black <= 0
    white_bad = white >= 255 and not params.skip_white
    if (black_bad and white_bad) or (black_bad and params.skip_white) or black > params.upper_limit:
        return _finish(image, params)
    return _apply(image, params, black, white)


def _apply(image: gambaran.Image, params: AutolevelParams, black: int, white: int) -> gambaran.Image:
    page = image.convert("L") if params.force_gray else image
    black_point = black + params.peak_offset
    gamma = gamma_correction(max(1, black_point))
    white_point = 255 if params.skip_white else white
    return apply_levels(page, black_point=black_point, white_point=white_point, gamma=gamma)


def _finish(image: gambaran.Image, params: AutolevelParams) -> gambaran.Image:
    return image.convert("L") if params.force_gray else image
