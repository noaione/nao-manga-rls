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

# One-and-done tools over a folder on this machine: naming, chapters and EPUB work.
#
# Unlike a workspace these hold no state between visits; you point one at a folder, do the thing
# and leave. They are admin-only because they read and write paths outside the server's storage.

from __future__ import annotations

import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

__all__ = (
    "EpubDiffReport",
    "ToolError",
    "epub_diff",
    "epub_extract",
    "epub_render",
    "resolve_folder",
)


class ToolError(Exception):
    """The tool cannot run with what it was given."""


@dataclass(frozen=True, slots=True)
class EpubDiffReport:
    """What changed between two EPUBs, in the shape a table wants."""

    pages_changed: int
    pages_total: int
    files_changed: int
    files_total: int
    identical: bool
    details: tuple[tuple[str, str, str], ...] = ()


def resolve_folder(raw: str, *, must_exist: bool = True) -> Path:
    """
    Resolve an admin-supplied folder path.

    :param raw: The path as typed
    :param must_exist: Whether the folder has to be there already
    :return: The absolute path
    :raises ToolError: If it is not an absolute path, or missing when it must exist
    """

    text = raw.strip()
    if not text:
        raise ToolError("give the folder to work on")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ToolError("use an absolute path")
    if must_exist and not path.is_dir():
        raise ToolError(f"{path} is not a folder")
    return path.resolve()


def _extract(epub: Path, target: Path) -> Path:
    if not zipfile.is_zipfile(epub):
        raise ToolError(f"{epub.name} is not a readable EPUB")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(epub) as bundle:
        bundle.extractall(target)
    return target


def epub_diff(old: Path, new: Path, *, strict_metadata: bool = False) -> EpubDiffReport:
    """
    Compare two EPUB files.

    :param old: The original
    :param new: The candidate
    :param strict_metadata: Whether OPF metadata counts as a difference
    :return: A summary plus the changed entries
    """

    from ..epub_diff import diff_epub_files

    try:
        result = diff_epub_files(old, new, strict_metadata=strict_metadata)
    except Exception as exc:  # the library raises its own errors for bad archives
        raise ToolError(str(exc)) from exc
    details: list[tuple[str, str, str]] = []
    for page in getattr(result, "pages", ()) or ():
        if getattr(page, "status", "identical") == "identical":
            continue
        details.append(("page", str(getattr(page, "xhtml", "")), str(getattr(page, "status", ""))))
    for entry in getattr(result, "files", ()) or ():
        if getattr(entry, "status", "identical") == "identical":
            continue
        details.append(("file", str(getattr(entry, "name", "")), str(getattr(entry, "status", ""))))
    pages = getattr(result, "pages", ()) or ()
    files = getattr(result, "files", ()) or ()
    return EpubDiffReport(
        pages_changed=sum(1 for page in pages if getattr(page, "status", "identical") != "identical"),
        pages_total=len(pages),
        files_changed=sum(1 for entry in files if getattr(entry, "status", "identical") != "identical"),
        files_total=len(files),
        identical=bool(getattr(result, "identical", False)),
        details=tuple(details),
    )


def epub_extract(epub: Path, target: Path) -> int:
    """
    Unpack an EPUB into a folder, ready to edit or to feed back into a merge.

    :param epub: The book to unpack
    :param target: Where its contents go
    :return: How many entries were written
    """

    target.mkdir(parents=True, exist_ok=True)
    root = _extract(epub, target)
    return sum(1 for path in root.rglob("*") if path.is_file())


def epub_render(epub: Path, target: Path, *, width: int = 1600, height: int = 2400) -> int:
    """
    Render every spine page of an EPUB into `target` as PNGs.

    Image-only pages are copied as they are; anything else is screenshotted, which needs the
    `epub-render` extra (Playwright's Chromium).

    :param epub: The EPUB to render
    :param target: Where the pages go
    :param width: Viewport width for the pages that have to be rendered
    :param height: Viewport height for the same
    :return: How many pages were written
    """

    from ..epub_render import (
        copy_image_only_page,
        find_root_file_path,
        get_image_only_page_path,
        map_spine_to_xhtml_path,
        resolve_epub_href,
    )

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ToolError("installing the `epub-render` extra is needed to render an EPUB") from exc

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        root = _extract(epub, Path(temporary) / "epub")
        container = root / "META-INF" / "container.xml"
        if not container.is_file():
            raise ToolError("that EPUB has no container.xml")
        package_path = root / find_root_file_path(container.read_text("utf-8"))
        spine = map_spine_to_xhtml_path(package_path.read_text("utf-8"), str(package_path.relative_to(root)))
        written = 0
        with sync_playwright() as playwright:
            from ..epub_render import launch_chromium, load_xhtml

            browser = launch_chromium(playwright, args=["--allow-file-access-from-files"])
            try:
                page = browser.new_page(viewport={"width": width, "height": height})
                for index, entry in enumerate(spine):
                    xhtml = resolve_epub_href(package_path, entry, epub_root=root)
                    image_only = get_image_only_page_path(xhtml, root)
                    if image_only is not None:
                        copy_image_only_page(image_only, target, index)
                        written += 1
                        continue
                    load_xhtml(page, xhtml)
                    page.screenshot(path=str(target / f"i_{index:04d}.png"), full_page=True)
                    written += 1
            finally:
                browser.close()
        return written


def clean_output(folder: Path) -> Path:
    """An output folder for a tool, emptied first so a rerun cannot mix old pages in."""

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    return folder
