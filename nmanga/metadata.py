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

# Image metadata tagging and stripping through prasasti-gambar.

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import prasasti_gambar as pg

__all__ = (
    "ALLOWED_TAG_EXTENSIONS",
    "COLOR_SPACE_TAGS",
    "PNG_DATE_TAGS",
    "TAG_EDITS",
    "strip_image_metadata",
    "tag_image",
)

ALLOWED_TAG_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp", "tiff", "avif", "jxl"})
"""The formats prasasti-gambar can rewrite metadata in."""

TAG_EDITS = (
    "IFD0:Artist",
    "IFD0:ImageDescription",
    "IFD0:XPTitle",
    "IFD0:XPAuthor",
    "IFD0:XPComment",
    "XMP:Creator",
    "XMP:Title",
    "XMP:Description",
)
"""The tags a tagged page carries.

The ``XP*`` trio is what Windows Explorer shows as title/author/comment, and it is what exiftool
wrote before; the XMP and IFD0 tags are the ones non-Windows readers look at.
"""

PNG_DATE_TAGS = ("PNG:CreationTime", "PNG:CreateDate", "PNG:ModDate")
"""The PNG textual chunks that carry a date, all stamped from the file's own timestamp."""

COLOR_SPACE_TAGS = ("ExifIFD:ColorSpace", "ExifIFD:Gamma", "InteropIFD:InteropIndex")
"""The Exif tags that describe the colour space.

Together with the ICC profile this is what exiftool's ``-ColorSpaceTags`` kept on a strip.
"""

# A bare JPEG XL codestream has nowhere to put metadata, so writing one means wrapping it in an
# ISO BMFF container. exiftool does the same, and `jxlify` writes bare codestreams.
_WRAP_JXL = {"wrap_jxl_codestream": True}


def _edits(title: str, email: str) -> dict[pg.TagSelector | str, Any]:
    return {
        "IFD0:Artist": email,
        "IFD0:XPAuthor": email,
        "IFD0:XPComment": email,
        "XMP:Creator": email,
        "IFD0:ImageDescription": title,
        "IFD0:XPTitle": title,
        "XMP:Title": title,
        "XMP:Description": title,
    }


def _png_date_edits(path: Path) -> dict[str, str]:
    """
    The PNG date chunks for `path`, taken from the file's own timestamp.

    Using the file's mtime instead of the clock keeps a rerun byte-identical, and it is the date
    the page was actually written. UTC keeps the value the same on any machine.
    """

    stamp = datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {name: stamp for name in PNG_DATE_TAGS}


def tag_image(path: Path, *, title: str, email: str) -> bool:
    """
    Write the release title and address into an image in place.

    :param path: The image to tag
    :param title: The title to write
    :param email: The address to write
    :return: Whether the file was rewritten
    """

    edits = _edits(title, email)
    if path.suffix.lower() == ".png":
        edits.update(_png_date_edits(path))
    report = pg.rewrite_path(path, path, edits, preserve_timestamps=True, **_WRAP_JXL)
    return report.changed


def strip_image_metadata(path: Path, *, keep_color_space: bool = False) -> bool:
    """
    Strip every metadata block from an image in place.

    :param path: The image to strip
    :param keep_color_space: Keep the ICC profile and the Exif tags that describe the colour space
    :return: Whether the file was rewritten
    """

    report = pg.strip_path(
        path,
        keep_icc=keep_color_space,
        keep=COLOR_SPACE_TAGS if keep_color_space else None,
        preserve_timestamps=True,
        **_WRAP_JXL,
    )
    return report.changed
