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

# Chapter boundaries: the page index each chapter starts on, and the split itself.

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .ops.base import page_entries, read_names, write_names

__all__ = ("Chapter", "chapters_of", "split", "suggest_marks", "toggle")


@dataclass(frozen=True, slots=True)
class Chapter:
    """One chapter: a one-based range of pages and the name it will be given."""

    number: int
    first: int
    last: int

    @property
    def label(self) -> str:
        return f"Chapter {self.number:02d} (pages {self.first}\\u2013{self.last})"


def _starts(starts: list[int], total: int) -> list[int]:
    """Normalise the marks: always start at one, sorted, unique, inside the folder."""

    marks = {1}
    marks.update(index for index in starts if 1 <= index <= total)
    return sorted(marks)


def chapters_of(total: int, starts: list[int]) -> list[Chapter]:
    """
    Turn the marked page indexes into chapter ranges.

    :param total: How many pages the folder has
    :param starts: The one-based indexes a chapter starts on
    :return: The chapters, in page order
    """

    if total <= 0:
        return []
    marks = _starts(starts, total)
    chapters: list[Chapter] = []
    for number, first in enumerate(marks, start=1):
        last = marks[number] - 1 if number < len(marks) else total
        chapters.append(Chapter(number, first, last))
    return chapters


def toggle(starts: list[int], index: int, total: int) -> list[int]:
    """
    Turn one boundary on or off; the first page always stays a boundary.

    :param starts: The current marks
    :param index: The one-based page index to flip
    :param total: How many pages the folder has
    :return: The new marks
    """

    marks = set(_starts(starts, total))
    if index == 1:
        return sorted(marks)
    if index in marks:
        marks.discard(index)
    elif 1 <= index <= total:
        marks.add(index)
    return sorted(marks)


def suggest_marks(folder: Path) -> list[int]:
    """
    Guess boundaries from the page numbers in the file names.

    A chapter restarts its numbering, so a page whose number drops to at most the one before it
    starts a new chapter — the same cue a reader uses when the folio resets.

    :param folder: The folder to look at
    :return: The suggested one-based start indexes, always beginning at one
    """

    from ..chapter_split import ChapterSplitError, extract_page_num

    marks: list[int] = [1]
    previous: int | None = None
    for index, page in enumerate(page_entries(folder), start=1):
        try:
            numbers = extract_page_num(page.path.stem)
        except ChapterSplitError:
            # A cover or an odd name carries no folio; it cannot signal a restart either.
            continue
        if not numbers:
            continue
        first = numbers[0]
        if index > 1 and previous is not None and first <= previous:
            marks.append(index)
        previous = first
    return marks


def split(folder: Path, starts: list[int], target: Path | None = None) -> list[Path]:
    """
    Copy each chapter's pages into its own folder, keeping the names they carry.

    :param folder: The folder holding the pages
    :param starts: The one-based indexes a chapter starts on
    :param target: Where the chapter folders go; defaults to `folder/chapters`
    :return: The folders written
    """

    pages = page_entries(folder)
    chapters = chapters_of(len(pages), starts)
    root = target if target is not None else folder / "chapters"
    shutil.rmtree(root, ignore_errors=True)
    written: list[Path] = []
    for chapter in chapters:
        destination = root / f"{chapter.number:02d}"
        destination.mkdir(parents=True, exist_ok=True)
        names = read_names(destination)
        for page in pages[chapter.first - 1 : chapter.last]:
            shutil.copy2(page.path, destination / f"{page.id}{page.path.suffix}")
            names[page.id] = page.name
        write_names(destination, names)
        written.append(destination)
    return written
