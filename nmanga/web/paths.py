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

# The one name check for every path a client names (uploads, file browsing, downloads).

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

__all__ = ("IMAGE_SUFFIXES", "BadPathError", "check_name", "is_image_name", "resolve_within")

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".avif", ".jxl", ".gif", ".bmp", ".tif", ".tiff"})
_BAD_CHARS = re.compile(r'[\x00-\x1f\x7f\\/:*?"<>|]')
_RESERVED = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", re.IGNORECASE)


class BadPathError(ValueError):
    """A client-supplied name that is not safe to use."""


def check_name(name: str) -> str:
    """
    Validate one path component and return it NFC-normalised.

    :param name: The client-supplied name
    :return: The normalised name
    :raises BadPathError: If the name is empty, relative, reserved or has unsafe characters
    """

    name = unicodedata.normalize("NFC", name)
    if not name or name in (".", ".."):
        raise BadPathError("empty or relative path component")
    if _BAD_CHARS.search(name):
        raise BadPathError(f"{name!r} has a character that is not allowed in file names")
    if name[0] in ". " or name[-1] in ". ":
        raise BadPathError(f"{name!r} starts or ends with a dot or space")
    if _RESERVED.fullmatch(name):
        raise BadPathError(f"{name!r} is a reserved name on Windows")
    if len(name.encode()) > 255:
        raise BadPathError(f"{name[:40]!r}... is longer than 255 bytes")
    return name


def resolve_within(root: Path, name: str) -> Path:
    """
    Resolve `name` under `root`, refusing anything that escapes it.

    :param root: The folder the client may read from
    :param name: The client-supplied file name
    :return: The resolved path
    :raises BadPathError: If the name escapes the folder
    """

    target = (root / check_name(name)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise BadPathError(f"{name!r} escapes its folder")
    return target


def is_image_name(name: str) -> bool:
    """
    Whether `name` looks like a page.

    :param name: The file name or path
    :return: True when the suffix is a supported image format
    """

    return Path(name).suffix.lower() in IMAGE_SUFFIXES
