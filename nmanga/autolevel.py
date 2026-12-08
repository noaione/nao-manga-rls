"""
MIT License

Copyright (c) 2022-present noaione
Copyright (c) 2025-present anon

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

# Automatic level detection, the levelling policy and grayscale posterization.

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, NamedTuple, TypedDict

import gambaran
from goresan import gray_shades, levels, peaks, posterize

from .encoder import open_image

if TYPE_CHECKING:
    from goresan.gray_shades import GrayShades
    from goresan.peaks import PeakStats

__all__ = (
    "LevellingPolicy",
    "PagePeakAnalysis",
    "PosterizePointMethod",
    "ResolvedPageLevels",
    "analyze_book_peak_page",
    "analyze_book_peak_page_star",
    "analyze_gray_shades",
    "analyze_gray_shades_raw",
    "apply_levels",
    "book_peak",
    "book_peak_consensus",
    "detect_nearest_bpc",
    "find_local_peak",
    "find_local_peak_legacy",
    "gamma_correction",
    "npow2",
    "posterize_image_by_bits",
    "posterize_image_by_shades",
    "resolve_book_peaks",
)

LLOYD_ITERATIONS = 40


class ShadeAnalysis(TypedDict):
    shade: int
    """The gray shade value in integer (0-255)"""
    percentage: float
    """The percentage of pixels in the image that have this shade."""


class PosterizePointMethod(str, Enum):
    EVEN = "even"
    """Even distribution of shades."""
    LLOYD = "lloyd"
    """Lloyd-Max quantization algorithm."""

    @classmethod
    def from_str(cls, type_str: str) -> PosterizePointMethod:
        type_str = type_str.lower()
        if type_str == "even":
            return cls.EVEN
        elif type_str == "lloyd":
            return cls.LLOYD
        else:
            raise ValueError(f"Unknown PosterizePointMethod string: {type_str}")

    def to_int(self) -> posterize.Method:
        """The method number goresan and the VapourSynth plugin both use."""
        if self == PosterizePointMethod.EVEN:
            return posterize.Method.EVENLY_SPACED
        elif self == PosterizePointMethod.LLOYD:
            return posterize.Method.LLOYD_MAX
        else:
            raise ValueError(f"Unknown PosterizePointMethod: {self}")


def book_peak(peaks: list[int]) -> int | None:
    """Return the peak shared by a strict majority of pages, or ``None`` when they disagree."""
    if not peaks:
        return None

    peak, count = Counter(peaks).most_common(1)[0]
    if count * 2 <= len(peaks):
        return None
    return peak


@dataclass(frozen=True)
class LevellingPolicy:
    """
    What a page's own gray peak has to be for that peak to level the page.

    A page whose qualified peak sits at or above `upper_limit`, or far enough above the book's
    usual peak, was found at a dark tone rather than at its black, so it is levelled by the
    book's peak instead while `book_peak_fallback` is on. Peaks are raw 8-bit code values, and
    `peak_offset` corrects a page's own peak before the limits are compared.
    """

    lower_limit: int = 8
    upper_limit: int = 55
    peak_offset: int = 0
    book_peak_tolerance: int = 6
    book_peak_fallback: bool = True

    def own_peak_too_high(self, peak: int, book: int | None = None) -> bool:
        """Whether `peak` is too high to level the page by, given the book's raw peak `book`."""
        if peak + self.peak_offset >= self.upper_limit:
            return True
        # The offset shifts the page's peak and the book's peak alike, so it cancels here.
        return self.book_peak_fallback and book is not None and peak > book + self.book_peak_tolerance

    def levels_peak(self, peak: int | None, qualified: bool, book: int | None = None) -> int | None:
        """The raw peak a page levels by on its own, or None when it has no usable one."""
        if peak is None or not qualified:
            return None
        if peak + self.peak_offset <= self.lower_limit:
            return None
        return None if self.own_peak_too_high(peak, book) else peak

    def resolve(self, peak: int | None, qualified: bool, book: int | None = None) -> tuple[int | None, bool]:
        """
        The raw peak a page is levelled by, and whether that is the book's usual peak.

        A page whose ink is black already (a qualified peak at or below `lower_limit`) is left
        alone; every other page without a usable peak of its own takes the book's while there
        is one to take.
        """
        own = self.levels_peak(peak, qualified, book)
        if own is not None:
            return own, False
        if book is None or not self.book_peak_fallback:
            return None, False
        if peak is not None and qualified and not self.own_peak_too_high(peak, book):
            return None, False
        return book, True


class ResolvedPageLevels(NamedTuple):
    """What one analysed page is levelled with; a None black level means its levels are skipped."""

    black_level: int | None
    white_level: int
    force_gray: bool
    used_book_peak: bool


class PagePeakAnalysis(NamedTuple):
    black_level: int
    white_level: int
    force_gray: bool
    black_peak_found: bool
    white_peak_found: bool
    darkest_gray: int
    # The darkest shade the page holds, from the same histogram its peaks come from.


def _peak_options(
    *,
    upper_limit: int,
    peak_percentage: float | None,
    peak_prominence: float | None,
    skip_white_check: bool,
    median_filter: bool,
) -> peaks.PeakOptions:
    return peaks.PeakOptions(
        upper_limit=upper_limit,
        median_filter=median_filter,
        peak_percentage=peak_percentage,
        peak_prominence=peak_prominence,
        skip_white=skip_white_check,
    )


def _peak_analysis(
    image: gambaran.Image,
    *,
    upper_limit: int = 64,
    peak_percentage: float | None = 0.25,
    peak_prominence: float | None = None,
    skip_white_check: bool = False,
    median_filter: bool = True,
) -> PagePeakAnalysis:
    if upper_limit < 0:
        return PagePeakAnalysis(0, 255, image.mode != "L", False, False, 255)

    stats = peaks.analyze(
        image,
        options=_peak_options(
            upper_limit=upper_limit,
            peak_percentage=peak_percentage,
            peak_prominence=peak_prominence,
            skip_white_check=skip_white_check,
            median_filter=median_filter,
        ),
    )
    return _analysis_from_stats(stats, force_gray=image.mode != "L")


def _analysis_from_stats(stats: PeakStats, *, force_gray: bool) -> PagePeakAnalysis:
    return PagePeakAnalysis(
        stats.black,
        stats.white,
        force_gray,
        stats.black_found,
        stats.white_found,
        stats.darkest_gray,
    )


def find_local_peak(
    img_path: Path | bytes | gambaran.Image,
    *,
    upper_limit: int = 64,
    peak_percentage: float | None = 0.25,
    peak_prominence: float | None = None,
    skip_white_check: bool = False,
    median_filter: bool = True,
) -> tuple[int, int, bool]:
    """
    Determine black and white levels from the tallest local peaks in the grayscale histogram.

    The final flag indicates whether the input needed grayscale conversion, not whether the
    thresholds passed.

    :return: Black level, white level, and whether the input needed grayscale conversion.
    """

    if not isinstance(img_path, gambaran.Image):
        img_path = open_image(img_path).load()
    analysis = _peak_analysis(
        img_path,
        upper_limit=upper_limit,
        peak_percentage=peak_percentage,
        peak_prominence=peak_prominence,
        skip_white_check=skip_white_check,
        median_filter=median_filter,
    )
    return analysis.black_level, analysis.white_level, analysis.force_gray


def find_local_peak_legacy(
    img_path: Path | bytes | gambaran.Image, *, upper_limit: int = 60, skip_white_peaks: bool = False
) -> tuple[int, int, bool]:
    """
    The old `v1` peaks detection, now served by the same analysis as `v2`.

    goresan has a single peak finder, so the legacy mode only differs in its default limits.
    """

    return find_local_peak(
        img_path,
        upper_limit=upper_limit,
        peak_percentage=0.25,
        skip_white_check=skip_white_peaks,
    )


def analyze_book_peak_page(
    img_path: Path,
    *,
    upper_limit: int,
    peak_min_pct: float | None,
    peak_prom_pct: float | None,
    no_white: bool,
) -> tuple[Path, PagePeakAnalysis]:
    """The peak analysis of one page of a book, voted on by `book_peak_consensus`."""
    image = open_image(img_path).load()
    analysis = _peak_analysis(
        image,
        upper_limit=upper_limit,
        peak_percentage=peak_min_pct,
        peak_prominence=peak_prom_pct,
        skip_white_check=no_white,
    )
    return img_path, analysis


def analyze_book_peak_page_star(
    args: tuple[Path, int, float | None, float | None, bool],
) -> tuple[Path, PagePeakAnalysis]:
    """`analyze_book_peak_page` for a worker pool, which passes each page as one argument."""
    img_path, upper_limit, peak_min_pct, peak_prom_pct, no_white = args
    return analyze_book_peak_page(
        img_path,
        upper_limit=upper_limit,
        peak_min_pct=peak_min_pct,
        peak_prom_pct=peak_prom_pct,
        no_white=no_white,
    )


def book_peak_consensus(pages: Iterable[PagePeakAnalysis], policy: LevellingPolicy) -> int | None:
    """The peak a strict majority of `pages` can be levelled by, or None when they disagree."""
    own_peaks = [
        page.black_level
        for page in pages
        if page.black_peak_found and policy.lower_limit < page.black_level + policy.peak_offset < policy.upper_limit
    ]
    return book_peak(own_peaks)


def _resolve_book_peak_page(
    page: PagePeakAnalysis, shared_peak: int | None, policy: LevellingPolicy
) -> ResolvedPageLevels:
    peak, by_book = policy.resolve(
        page.black_level if page.black_peak_found else None, page.black_peak_found, shared_peak
    )
    if by_book and page.darkest_gray > policy.upper_limit:
        # Nothing in the page is darker than the levelling limit (a publisher's flat gray logo,
        # say), so there is no black for the book's peak to set: the page is left as it is.
        return ResolvedPageLevels(None, page.white_level, page.force_gray, False)
    return ResolvedPageLevels(peak, page.white_level, page.force_gray, by_book)


def resolve_book_peaks(
    pages: dict[Path, PagePeakAnalysis], policy: LevellingPolicy
) -> tuple[int | None, dict[Path, ResolvedPageLevels]]:
    """The book's usual peak, and what every analysed page is levelled by."""
    shared_peak = book_peak_consensus(pages.values(), policy)
    resolved = {path: _resolve_book_peak_page(page, shared_peak, policy) for path, page in pages.items()}
    return shared_peak, resolved


def gamma_correction(black_level: int) -> int | float:
    black_point = black_level / 255
    white_point = 1
    midpoint = 0.5
    gamma = math.log(midpoint) / math.log((midpoint - black_point) / (white_point - black_point))
    return round(1 / gamma, 2)


def apply_levels(image: gambaran.Image, black_point: float, white_point: float, gamma: float) -> gambaran.Image:
    """
    Apply level adjustments similar to ImageMagick's -level command.
    """
    return levels.apply(image, black=black_point, white=white_point, gamma=gamma)


def analyze_gray_shades_raw(image: gambaran.Image, threshold: float = 0.01) -> GrayShades:
    """
    Measure the shades that take up at least `threshold` percent of the page.
    """
    return gray_shades.analyze(image, threshold=threshold)


def analyze_gray_shades(image: gambaran.Image, threshold: float = 0.01) -> list[ShadeAnalysis]:
    """
    Analyze the amount of gray shades in a "grayscale" image.
    """
    shades = analyze_gray_shades_raw(image, threshold)
    return [{"shade": shade.shade, "percentage": shade.percentage} for shade in shades.shades]


def posterize_image_by_bits(
    image: gambaran.Image, num_bits: int, *, method: PosterizePointMethod = PosterizePointMethod.EVEN
) -> gambaran.Image:
    """
    Posterize an image to the specified gray shades.

    This would return 2^num_bits shades.
    """

    if image.mode != "L":
        image = image.convert("L")

    return posterize.apply(image, bits=num_bits, method=method.to_int())


def npow2(num: int) -> int:
    return 1 if num == 0 else 2 ** (num - 1).bit_length()


def detect_nearest_bpc(shades: list[ShadeAnalysis]) -> int:
    num_shades = len(shades)
    if num_shades <= 1:
        return 1  # 1 bpc
    bpc = math.ceil(math.log2(num_shades))
    bitdepth = npow2(bpc)
    return bitdepth


def posterize_image_by_shades(image: gambaran.Image, shades: GrayShades) -> gambaran.Image:
    """
    Posterize an image onto the exact shades `analyze_gray_shades_raw` measured, dithered.

    This is not the same as a uniform posterize: a page measured at 20/31/200 keeps those three
    tones, and the error diffusion keeps the gradients between them readable. The result stays a
    palette image, so the PNG encoder writes it back as an indexed file.
    """

    if image.mode != "L":
        image = image.convert("L")

    levels = [shade.shade for shade in shades.shades]
    if not levels:
        return image
    return image.quantize(palette=levels, dither="floyd-steinberg")
