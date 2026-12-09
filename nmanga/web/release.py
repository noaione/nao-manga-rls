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

# Release metadata: the naming fields, the rename plan and the tagging pass.

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ops.base import Page, page_entries, read_names, write_names

__all__ = (
    "DEFAULT_TEMPLATE",
    "ReleaseContext",
    "RenamePlan",
    "apply_names",
    "plan_rename",
    "publish_named",
    "strip_folder",
    "tag_folder",
)

DEFAULT_TEMPLATE = "{series} v{volume:02d} - p{page:03d}"
"""How a page is named by default; `{chapter}` and `{name}` are there for other layouts."""

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass(frozen=True, slots=True)
class ReleaseContext:
    """What the release is called, and where it is in the series."""

    series: str = ""
    title: str = ""
    volume: int | None = None
    chapter: int | None = None
    tags: tuple[str, ...] = ()
    email: str = ""
    template: str = DEFAULT_TEMPLATE

    @property
    def heading(self) -> str:
        """The line the tagging pass writes, and the label the UI shows."""

        parts = [self.series or self.title or "Untitled"]
        if self.volume is not None:
            parts.append(f"v{self.volume:02d}")
        if self.chapter is not None:
            parts.append(f"c{self.chapter:03d}")
        if self.tags:
            parts.append("(" + ", ".join(self.tags) + ")")
        return " ".join(parts)

    @classmethod
    def from_form(cls, form: dict[str, Any]) -> ReleaseContext:
        """Read the form fields, tolerating whatever the browser left empty."""

        def number(key: str) -> int | None:
            raw = str(form.get(key, "")).strip()
            return int(raw) if raw.lstrip("-").isdigit() else None

        raw_tags = str(form.get("tags", "")).strip()
        tags = tuple(part.strip() for part in re.split(r"[,\n]", raw_tags) if part.strip())
        return cls(
            series=str(form.get("series", "")).strip(),
            title=str(form.get("title", "")).strip(),
            volume=number("volume"),
            chapter=number("chapter"),
            tags=tags,
            email=str(form.get("email", "")).strip(),
            template=str(form.get("template", "")).strip() or DEFAULT_TEMPLATE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "title": self.title,
            "volume": self.volume,
            "chapter": self.chapter,
            "tags": list(self.tags),
            "email": self.email,
            "template": self.template,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReleaseContext:
        volume = raw.get("volume")
        chapter = raw.get("chapter")
        tags = raw.get("tags") or []
        return cls(
            series=str(raw.get("series", "")),
            title=str(raw.get("title", "")),
            volume=int(volume) if isinstance(volume, (int, float)) else None,
            chapter=int(chapter) if isinstance(chapter, (int, float)) else None,
            tags=tuple(str(tag) for tag in tags),
            email=str(raw.get("email", "")),
            template=str(raw.get("template") or DEFAULT_TEMPLATE),
        )


@dataclass(frozen=True, slots=True)
class RenameEntry:
    """One page's old and new name, with the reason it cannot be used."""

    page: Page
    new_name: str
    problem: str = ""


@dataclass(frozen=True, slots=True)
class RenamePlan:
    """What a rename would do, before anything is written."""

    entries: tuple[RenameEntry, ...] = field(default_factory=tuple)

    @property
    def ready(self) -> bool:
        return bool(self.entries) and not any(entry.problem for entry in self.entries)

    @property
    def problems(self) -> tuple[str, ...]:
        return tuple(entry.problem for entry in self.entries if entry.problem)


def _fields(context: ReleaseContext, page: Page, index: int) -> dict[str, Any]:
    stem, _, ext = page.name.rpartition(".")
    return {
        "series": context.series,
        "title": context.title,
        "volume": context.volume or 0,
        "chapter": context.chapter or 0,
        "page": index,
        "name": stem or page.name,
        "ext": ext or page.path.suffix.lstrip("."),
        "tags": ", ".join(context.tags),
    }


def render_name(context: ReleaseContext, page: Page, index: int) -> str:
    """
    The name one page would get.

    :param context: The release fields
    :param page: The page
    :param index: Its one-based position
    :return: A file name with the page's own extension
    :raises ValueError: If the template names a field that does not exist
    """

    suffix = page.path.suffix
    try:
        rendered = context.template.format_map(_fields(context, page, index))
    except KeyError as exc:
        raise ValueError(f"the template uses {{{exc.args[0]}}} which is not a field") from exc
    except (IndexError, ValueError) as exc:
        raise ValueError(f"the template is not valid: {exc}") from exc
    cleaned = _UNSAFE.sub("", rendered).strip().strip(".")
    if not cleaned:
        raise ValueError("the template produced an empty name")
    return f"{cleaned}{suffix}"


def plan_rename(folder: Path, context: ReleaseContext) -> RenamePlan:
    """
    Work out what every page would be called, without touching anything.

    :param folder: The folder to rename
    :param context: The release fields
    :return: The plan, with a problem noted per entry that cannot be used
    """

    entries: list[RenameEntry] = []
    seen: dict[str, int] = {}
    for index, page in enumerate(page_entries(folder), start=1):
        try:
            name = render_name(context, page, index)
        except ValueError as exc:
            entries.append(RenameEntry(page, "", str(exc)))
            continue
        if not context.series and not context.title and "{series}" in context.template:
            entries.append(RenameEntry(page, name, "the series is empty"))
            continue
        if name in seen:
            entries.append(RenameEntry(page, name, f"the same name as page {seen[name]}"))
            continue
        seen[name] = index
        entries.append(RenameEntry(page, name))
    return RenamePlan(tuple(entries))


def apply_names(folder: Path, plan: RenamePlan) -> int:
    """
    Record the planned names, leaving the files keyed by their page id.

    :param folder: The folder to rename
    :param plan: A plan with no problems
    :return: How many names changed
    """

    if not plan.ready:
        raise ValueError("the rename has problems to fix first")
    names = read_names(folder)
    changed = 0
    for entry in plan.entries:
        if names.get(entry.page.id) != entry.new_name:
            names[entry.page.id] = entry.new_name
            changed += 1
    write_names(folder, names)
    return changed


def publish_named(folder: Path, target: Path) -> int:
    """
    Copy the pages out under the names they carry, so the files are usable as-is.

    :param folder: The folder holding the pages
    :param target: Where to write them
    :return: How many pages were written
    """

    target.mkdir(parents=True, exist_ok=True)
    written = 0
    for page in page_entries(folder):
        shutil.copy2(page.path, target / page.name)
        written += 1
    return written


def tag_folder(folder: Path, context: ReleaseContext) -> int:
    """
    Write the release title into every page.

    :param folder: The folder holding the pages
    :param context: The release fields
    :return: How many pages were rewritten
    """

    from ..metadata import tag_image

    heading = context.heading
    address = context.email or "unknown@example.com"
    return sum(1 for page in page_entries(folder) if tag_image(page.path, title=heading, email=address))


def strip_folder(folder: Path) -> int:
    """
    Remove every metadata block from the pages.

    :param folder: The folder holding the pages
    :return: How many pages were rewritten
    """

    from ..metadata import strip_image_metadata

    return sum(1 for page in page_entries(folder) if strip_image_metadata(page.path))
