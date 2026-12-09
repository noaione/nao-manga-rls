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
from natsort import natsorted

from ..encoder import open_image, save_image
from .ops.base import page_id, read_names, write_names
from .paths import check_name, is_image_name

__all__ = (
    "MEDIA_TYPES",
    "extract_archive",
    "list_pages",
    "make_thumb",
    "read_new",
    "receive_stream",
    "receive_upload",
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

    if not folder.is_dir():
        return []
    names = read_names(folder)
    pages = [page for page in folder.iterdir() if page.is_file() and is_image_name(page.name)]
    return [
        {"id": page.stem, "name": names.get(page.stem, page.name), "size": page.stat().st_size, "path": page}
        for page in natsorted(pages, key=lambda entry: names.get(entry.stem, entry.name))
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
