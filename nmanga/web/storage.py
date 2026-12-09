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

# Workspace storage: page listing, uploads, thumbnails, archives and bulk zips.

from __future__ import annotations

import asyncio
import shutil
import zipfile
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request, UploadFile

from ..encoder import open_image, save_image
from .ops.base import page_entries, page_id, read_names, write_names
from .paths import check_name, is_image_name

__all__ = (
    "MEDIA_TYPES",
    "delete_page",
    "extract_archive",
    "list_pages",
    "make_thumb",
    "move_page",
    "read_new",
    "receive_stream",
    "receive_upload",
    "rename_page",
    "validate_folder",
    "zip_folder",
)

MAX_UPLOAD = 1 << 30
MAX_ZIP_ENTRIES = 5000
MAX_ZIP_BYTES = 1 << 30
MAX_MEGAPIXELS = 200

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".jxl": "image/jxl",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def list_pages(folder: Path) -> list[dict[str, Any]]:
    """The images of `folder`, each with its page id, the name it carries and its size."""

    return [
        {"id": page.id, "name": page.name, "size": page.path.stat().st_size, "path": page.path}
        for page in page_entries(folder)
    ]


def make_thumb(source: Path, cache: Path, size: int) -> None:
    image = open_image(source)
    thumb = image.thumbnail((size, size))
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_image(thumb, cache, "webp")


def store_page(folder: Path, name: str) -> Path:
    """Where a freshly uploaded page is written: keyed by its page id."""

    folder.mkdir(parents=True, exist_ok=True)
    suffix = Path(name).suffix
    destination = folder / f"{page_id(name)}{suffix}"
    names = read_names(folder)
    names[destination.stem] = name
    write_names(folder, names)
    return destination


def delete_page(folder: Path, page_id: str) -> bool:
    """
    Remove one page from a folder.

    :param folder: The folder holding it
    :param page_id: The page to remove
    :return: Whether anything was removed
    """

    from .ops.base import resolve_page

    source = resolve_page(folder, page_id)
    if source is None:
        return False
    source.unlink(missing_ok=True)
    names = read_names(folder)
    names.pop(page_id, None)
    write_names(folder, names)
    return True


def rename_page(folder: Path, page_id: str, name: str) -> str:
    """
    Give one page a different name, keeping the file keyed by its id.

    :param folder: The folder holding it
    :param page_id: The page to rename
    :param name: The new name; the page's own extension is kept when none is given
    :return: The name the page carries now
    :raises ValueError: If the name is empty or tries to escape the folder
    """

    from .ops.base import page_entries

    entry = next((item for item in page_entries(folder) if item.id == page_id), None)
    if entry is None:
        raise ValueError("that page is not in this folder")
    cleaned = check_name(name.strip())
    if not Path(cleaned).suffix:
        cleaned = f"{cleaned}{entry.path.suffix}"
    if cleaned == entry.name:
        return cleaned
    names = read_names(folder)
    names[page_id] = cleaned
    write_names(folder, names)
    return cleaned


def move_page(folder: Path, page_id: str, direction: str) -> bool:
    """
    Swap one page's name with its neighbour's, which is how the order changes.

    :param folder: The folder holding it
    :param page_id: The page to move
    :param direction: `up` or `down`
    :return: Whether the order changed
    """

    from .ops.base import page_entries

    entries = page_entries(folder)
    order = [entry.id for entry in entries]
    if page_id not in order:
        return False
    index = order.index(page_id)
    target = index - 1 if direction == "up" else index + 1
    if target < 0 or target >= len(entries):
        return False
    names = read_names(folder)
    here, there = page_id, order[target]
    names[here], names[there] = entries[target].name, entries[index].name
    write_names(folder, names)
    return True


def validate_folder(folder: Path) -> int:
    valid = 0
    for page in folder.iterdir():
        if not page.is_file() or not is_image_name(page.name):
            continue
        try:
            image = open_image(page)
            if image.width * image.height > MAX_MEGAPIXELS * 1_000_000:
                page.unlink(missing_ok=True)
                continue
        except Exception:
            page.unlink(missing_ok=True)
            continue
        valid += 1
    if valid == 0:
        raise ValueError("no usable pages")
    return valid


def extract_archive(archive: Path, target: Path) -> list[str]:
    if not zipfile.is_zipfile(archive):
        raise ValueError("upload is not a readable cbz/zip")
    total = 0
    entries = 0
    written: list[str] = []
    seen: set[str] = set()
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                entries += 1
                total += info.file_size
                if entries > MAX_ZIP_ENTRIES or total > MAX_ZIP_BYTES:
                    raise ValueError("archive is too large")
                name = check_name(Path(info.filename).name)
                if name in seen or not is_image_name(name):
                    continue
                seen.add(name)
                destination = store_page(target, name)
                with bundle.open(info) as source, destination.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                written.append(destination.name)
    except Exception:
        for name in written:
            (target / name).unlink(missing_ok=True)
        raise
    if not written:
        raise ValueError("archive has no images")
    return written


async def receive_stream(request: Request, destination: Path, *, limit: int | None = None) -> int:
    handle = await asyncio.to_thread(destination.open, "wb")
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_UPLOAD:
                raise HTTPException(413, "upload too large")
            if limit is not None and total > limit:
                raise HTTPException(413, "storage limit reached")
            await asyncio.to_thread(handle.write, chunk)
    finally:
        await asyncio.to_thread(handle.close)
    return total


async def receive_upload(upload: UploadFile, destination: Path, *, limit: int | None = None) -> int:
    handle = await asyncio.to_thread(destination.open, "wb")
    total = 0
    try:
        while chunk := await upload.read(1 << 20):
            total += len(chunk)
            if total > MAX_UPLOAD:
                raise HTTPException(413, "upload too large")
            if limit is not None and total > limit:
                raise HTTPException(413, "storage limit reached")
            await asyncio.to_thread(handle.write, chunk)
    finally:
        await asyncio.to_thread(handle.close)
    return total


def zip_folder(folder: Path, destination: Path) -> None:
    destination.unlink(missing_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as bundle:
        for page in sorted(folder.rglob("*")):
            if page.is_file():
                bundle.write(page, page.relative_to(folder).as_posix())


def read_new(path: Path, offset: int) -> tuple[list[str], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read()
    if not data:
        return [], offset
    text = data.decode("utf-8", "replace")
    parts = text.split("\n")
    remainder = parts.pop()
    lines = [line for line in parts if line]
    return lines, offset + len(text) - len(remainder)
