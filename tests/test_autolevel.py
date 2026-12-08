# Regression tests for the levelling policy and the goresan-backed helpers.

from __future__ import annotations

from pathlib import Path

import gambaran
import numpy as np
import pytest

from nmanga.autolevel import (
    LevellingPolicy,
    PagePeakAnalysis,
    PosterizePointMethod,
    ResolvedPageLevels,
    analyze_book_peak_page,
    analyze_gray_shades,
    analyze_gray_shades_raw,
    apply_levels,
    book_peak_consensus,
    find_local_peak,
    gamma_correction,
    posterize_image_by_bits,
    posterize_image_by_shades,
    resolve_book_peaks,
)


def _strip(counts: dict[int, int]) -> gambaran.Image:
    """A one-row page with `count` pixels of each shade."""
    row = np.array([shade for shade, count in counts.items() for _ in range(count)], dtype=np.uint8)
    return gambaran.from_array(row.reshape(1, -1))


@pytest.mark.parametrize(
    ("counts", "upper_limit", "expected"),
    [
        ({15: 10, 240: 20}, 64, (15, 240)),
        ({0: 10, 255: 20}, 64, (0, 255)),
        ({8: 5, 200: 50}, 64, (8, 200)),
    ],
    ids=["two-plateaus", "bilevel", "dark-peak"],
)
def test_find_local_peak_reports_the_tallest_peaks(
    counts: dict[int, int], upper_limit: int, expected: tuple[int, int]
) -> None:
    assert find_local_peak(_strip(counts), upper_limit=upper_limit) == (*expected, False)


def test_find_local_peak_skips_white() -> None:
    assert find_local_peak(_strip({15: 10, 240: 20}), skip_white_check=True) == (15, 255, False)


def test_find_local_peak_reports_gray_conversion() -> None:
    colors = _strip({15: 10, 240: 20}).convert("RGB")

    assert find_local_peak(colors) == (15, 240, True)


def test_find_local_peak_reads_files(tmp_path: Path) -> None:
    from nmanga.encoder import save_image

    path = tmp_path / "page.png"
    save_image(_strip({15: 10, 240: 20}), path, "png")

    assert find_local_peak(path) == (15, 240, False)


def test_analyze_book_peak_page_reports_the_darkest_shade(tmp_path: Path) -> None:
    from nmanga.encoder import save_image

    page = tmp_path / "001.png"
    save_image(_strip({30: 20, 255: 40}), page, "png")

    analysed_path, analysis = analyze_book_peak_page(
        page, upper_limit=64, peak_min_pct=0.25, peak_prom_pct=None, no_white=False
    )

    assert analysed_path == page
    assert analysis.black_level == 30
    assert analysis.darkest_gray == 30


def test_apply_levels_stretches_the_black_and_white_points() -> None:
    leveled = apply_levels(_strip({15: 10, 240: 20}), 15, 240, gamma_correction(15))

    assert leveled.extrema() == (0, 255)


def test_posterize_image_by_bits_reduces_the_levels() -> None:
    page = _strip({0: 8, 60: 8, 130: 8, 255: 8})
    posterized = posterize_image_by_bits(page, 1, method=PosterizePointMethod.EVEN)

    assert posterized.mode == "L"
    assert len({shade for shade in np.asarray(posterized).ravel().tolist()}) <= 2


def test_posterize_by_shades_keeps_the_measured_levels_and_dithers() -> None:
    shades = analyze_gray_shades_raw(_strip({0: 2, 85: 2, 170: 2, 255: 2}), 1.0)
    flat = gambaran.from_array(np.full((32, 32), 102, dtype=np.uint8))

    posterized = posterize_image_by_shades(flat, shades)

    assert posterized.mode == "P"
    values = set(np.asarray(posterized.convert("L")).ravel().tolist())
    assert values <= {0, 85, 170, 255}
    # Dithering spreads the mid tone over both neighbours instead of snapping it to one.
    assert values == {85, 170}


def test_analyze_gray_shades_sorts_by_share() -> None:
    shades = analyze_gray_shades(_strip({15: 10, 240: 20}), 1.0)

    assert [shade["shade"] for shade in shades] == [240, 15]
    assert shades[0]["percentage"] == pytest.approx(200 / 3)


def _page(black: int, *, found: bool = True, darkest: int | None = None) -> PagePeakAnalysis:
    """One page's analysis, with the parts the levelling policy does not read filled in."""
    return PagePeakAnalysis(
        black_level=black,
        white_level=255,
        force_gray=False,
        black_peak_found=found,
        white_peak_found=True,
        darkest_gray=black if darkest is None else darkest,
    )


def test_own_peak_too_high_at_the_absolute_limit() -> None:
    policy = LevellingPolicy()

    assert policy.own_peak_too_high(54) is False
    assert policy.own_peak_too_high(55) is True


def test_own_peak_too_high_compares_against_the_book() -> None:
    policy = LevellingPolicy(book_peak_tolerance=6)

    assert policy.own_peak_too_high(26, book=20) is False
    assert policy.own_peak_too_high(27, book=20) is True
    # The offset shifts a page's peak and the book's alike, so it cancels out of the comparison.
    assert LevellingPolicy(book_peak_tolerance=6, peak_offset=4).own_peak_too_high(24, book=20) is False


def test_own_peak_too_high_ignores_the_book_without_the_fallback() -> None:
    policy = LevellingPolicy(book_peak_fallback=False)

    assert policy.own_peak_too_high(40, book=20) is False
    assert policy.own_peak_too_high(60) is True


def test_own_peak_too_high_applies_the_offset_to_the_limit() -> None:
    policy = LevellingPolicy(peak_offset=3)

    assert policy.own_peak_too_high(51) is False
    assert policy.own_peak_too_high(52) is True


def test_levels_peak_keeps_only_a_qualified_peak_inside_the_bounds() -> None:
    policy = LevellingPolicy()

    assert policy.levels_peak(30, qualified=True) == 30
    assert policy.levels_peak(9, qualified=True) == 9
    assert policy.levels_peak(8, qualified=True) is None
    assert policy.levels_peak(30, qualified=False) is None
    assert policy.levels_peak(None, qualified=False) is None
    assert policy.levels_peak(30, qualified=True, book=20) is None
    assert LevellingPolicy(book_peak_tolerance=20).levels_peak(30, qualified=True, book=20) == 30


def test_resolve_takes_the_book_peak_only_for_a_dark_tone() -> None:
    policy = LevellingPolicy()

    # Black ink already: the page keeps its own dark tone and is left alone.
    assert policy.resolve(5, qualified=True, book=20) == (None, False)
    # More than the tolerance above the book's peak, so the book's peak levels the page.
    assert policy.resolve(40, qualified=True, book=20) == (20, True)
    # At or above the absolute limit with no book peak to fall back to.
    assert policy.resolve(60, qualified=True) == (None, False)
    # Nothing found at all.
    assert policy.resolve(None, qualified=False, book=20) == (20, True)


def test_resolve_skips_levels_without_the_fallback_or_a_book_peak() -> None:
    # Without the fallback a page is judged against the absolute limit alone, so its own peak
    # stands unless that limit rejects it.
    assert LevellingPolicy(book_peak_fallback=False).resolve(40, qualified=True, book=20) == (40, False)
    assert LevellingPolicy(book_peak_fallback=False).resolve(60, qualified=True, book=20) == (None, False)
    assert LevellingPolicy().resolve(40, qualified=True, book=None) == (40, False)


def test_book_peak_consensus_counts_only_pages_inside_the_bounds() -> None:
    policy = LevellingPolicy()
    pages = [_page(30), _page(30), _page(30), _page(5), _page(60), _page(0, found=False)]

    assert book_peak_consensus(pages, policy) == 30


def test_book_peak_consensus_applies_the_peak_offset_to_the_bounds() -> None:
    policy = LevellingPolicy(peak_offset=-6)

    assert book_peak_consensus([_page(60), _page(60)], policy) == 60


def test_book_peak_consensus_needs_a_strict_majority() -> None:
    assert book_peak_consensus([_page(30), _page(40)], LevellingPolicy()) is None


def test_resolve_book_peaks_levels_a_dark_tone_by_the_book_peak() -> None:
    pages = {
        Path("001.png"): _page(30),
        Path("002.png"): _page(30),
        Path("003.png"): _page(30),
        Path("004.png"): _page(30),
        Path("005.png"): _page(30),
        Path("006.png"): _page(44),
        Path("007.png"): _page(44),  # a dark tone, more than the tolerance above the book's
        Path("008.png"): _page(44, darkest=60),  # and nothing in it darker than the limit
        Path("009.png"): _page(9),  # its own peak is black ink already
    }

    shared_peak, resolved = resolve_book_peaks(pages, LevellingPolicy())

    assert shared_peak == 30
    assert resolved[Path("006.png")] == ResolvedPageLevels(30, 255, False, True)
    assert resolved[Path("008.png")] == ResolvedPageLevels(None, 255, False, False)
    assert resolved[Path("009.png")] == ResolvedPageLevels(9, 255, False, False)
    assert resolved[Path("001.png")] == ResolvedPageLevels(30, 255, False, False)
