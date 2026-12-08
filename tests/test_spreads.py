# Tests for spread joining, splitting and detection.

from __future__ import annotations

import gambaran
import numpy as np

from nmanga.spreads import SpreadDirection, detect_spreads, join_spreads, select_exts, split_spreads


def _page(width: int, height: int, value: int) -> gambaran.Image:
    return gambaran.from_array(np.full((height, width, 3), value, dtype=np.uint8))


def test_join_spreads_concatenates_left_to_right():
    joined = join_spreads([_page(6, 10, 10), _page(4, 8, 200)], SpreadDirection.LTR)

    assert joined.size == (10, 10)
    assert joined.mode == "RGB"
    row = np.asarray(joined)[0]
    assert row[:6].tolist() == [[10, 10, 10]] * 6
    assert row[6:].tolist() == [[200, 200, 200]] * 4


def test_join_spreads_pads_the_shorter_page_with_white():
    joined = join_spreads([_page(6, 10, 10), _page(4, 8, 200)], SpreadDirection.LTR)

    assert np.asarray(joined)[9, 6:].tolist() == [[255, 255, 255]] * 4


def test_join_spreads_reverses_for_rtl():
    joined = join_spreads([_page(6, 10, 10), _page(4, 10, 200)], SpreadDirection.RTL)

    row = np.asarray(joined)[0]
    assert row[:4].tolist() == [[200, 200, 200]] * 4
    assert row[4:].tolist() == [[10, 10, 10]] * 6


def test_join_spreads_inserts_the_gap():
    joined = join_spreads([_page(4, 10, 10), _page(4, 10, 200)], SpreadDirection.LTR, gap=2)

    assert joined.size == (12, 10)
    assert np.asarray(joined)[0, 4:8].tolist() == [[255, 255, 255]] * 4


def test_join_spreads_keeps_gray_pages_gray():
    joined = join_spreads([_page(4, 10, 10).convert("L"), _page(4, 10, 200).convert("L")])

    assert joined.mode == "L"


def test_split_spreads_round_trips_a_join():
    left_page = _page(6, 10, 10)
    right_page = _page(6, 10, 200)
    joined = join_spreads([left_page, right_page], SpreadDirection.LTR)

    left, right = split_spreads(joined, SpreadDirection.LTR)

    assert left.size == (6, 10)
    assert right.size == (6, 10)
    np.testing.assert_array_equal(np.asarray(left), np.asarray(left_page))
    np.testing.assert_array_equal(np.asarray(right), np.asarray(right_page))


def test_split_spreads_orders_pages_for_rtl():
    joined = join_spreads([_page(6, 10, 10), _page(6, 10, 200)], SpreadDirection.LTR)

    left, right = split_spreads(joined, SpreadDirection.RTL)

    assert np.asarray(left)[0, 0].tolist() == [200, 200, 200]
    assert np.asarray(right)[0, 0].tolist() == [10, 10, 10]


def test_split_spreads_discards_the_gap():
    joined = join_spreads([_page(4, 10, 10), _page(4, 10, 200)], SpreadDirection.LTR, gap=3)

    left, right = split_spreads(joined, SpreadDirection.LTR, gap=3)

    assert left.size == (4, 10)
    assert right.size == (4, 10)


def test_select_exts_prefers_png_and_handles_webp(tmp_path):
    from pathlib import Path

    assert select_exts([Path("a.jpg"), Path("b.jpg")]) == ".jpg"
    assert select_exts([Path("a.jpg"), Path("b.png")]) == ".png"
    assert select_exts([Path("a.webp"), Path("b.webp")]) == ".webp"
    assert select_exts([Path("a.webp"), Path("b.jpg")]) == ".png"


def test_detect_spreads_scores_a_forced_pair():
    page = _page(20, 30, 100)

    results = detect_spreads({1: page, 2: page}, rtl=True, pairs=[(1, 2)], detect=False)

    assert [(result.first, result.second) for result in results] == [(1, 2)]
    assert results[0].forced is True
    assert results[0].left == 2
    assert results[0].right == 1
