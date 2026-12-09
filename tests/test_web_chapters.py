# Tests for the chapter marks and the split they produce.

from __future__ import annotations

from pathlib import Path

import gambaran

from nmanga.encoder import save_image
from nmanga.web.chapters import chapters_of, split, toggle
from nmanga.web.ops.base import page_entries


def _pages(folder: Path, count: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        save_image(gambaran.new("RGB", (16, 24), (30, 30, 30)), folder / f"p{index + 1:02d}.png", "png")


def test_the_first_page_is_always_a_boundary():
    assert toggle([], 1, 10) == [1]
    assert toggle([1], 1, 10) == [1]


def test_marks_toggle_and_sort():
    assert toggle([1], 5, 10) == [1, 5]
    assert toggle([1, 5], 5, 10) == [1]
    assert toggle([1], 99, 10) == [1]


def test_ranges_cover_every_page_once():
    chapters = chapters_of(10, [1, 4, 9])

    assert [(chapter.first, chapter.last) for chapter in chapters] == [(1, 3), (4, 8), (9, 10)]


def test_an_empty_folder_has_no_chapters():
    assert chapters_of(0, [1]) == []


def test_split_writes_one_folder_per_chapter(tmp_path: Path):
    folder = tmp_path / "out"
    _pages(folder, 5)
    before = [entry.id for entry in page_entries(folder)]

    written = split(folder, [1, 4])

    assert [path.name for path in written] == ["01", "02"]
    first = page_entries(tmp_path / "out" / "chapters" / "01")
    second = page_entries(tmp_path / "out" / "chapters" / "02")
    assert [entry.id for entry in first] == before[:3]
    assert [entry.id for entry in second] == before[3:]
    # The originals are left alone.
    assert len(page_entries(folder)) == 5
