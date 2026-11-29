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

# JPEG and JPEG XL encoding through jixelli.

from __future__ import annotations

import os
from pathlib import Path

import jixelli.pillow
from PIL import Image

__all__ = (
    "JXL_EFFORT_SPEEDS",
    "encode_jpeg_bytes",
    "encode_jxl_bytes",
    "jxl_effort_to_speed",
    "jxl_threads_per_page",
    "load_image",
)

JXL_EFFORT_SPEEDS: dict[int, str] = {
    1: "ultra_fast",
    2: "fastest",
    3: "fast",
    4: "fast",
    5: "medium",
    6: "medium_slow",
    7: "slow",
    8: "slow",
    9: "extra_slow",
    10: "extra_slow",
}
"""cjxl's `-e` effort scale mapped onto jixel's seven speed tiers."""


def jxl_effort_to_speed(effort: int) -> str:
    """
    Map a cjxl effort level onto the closest jixel speed tier.

    :param effort: The effort level, 1 to 10
    :return: The jixel speed tier name
    """

    return JXL_EFFORT_SPEEDS[max(1, min(10, effort))]


def jxl_threads_per_page(workers: int, page_count: int) -> int:
    """
    Split the machine across the pages encoded at once.

    A full volume keeps every page worker on one core each, while a short folder hands the
    spare cores to the encoder so it still fills the machine.

    :param workers: How many pages are encoded at once
    :param page_count: How many pages there are in total
    :return: The `num_threads` to give each encode
    """

    concurrent = max(1, min(workers, page_count))
    return max(1, (os.process_cpu_count() or 1) // concurrent)


def load_image(path: Path) -> Image.Image:
    """
    Read a page fully into memory so an encoder thread never touches the file handle.

    :param path: The image to read
    :return: The loaded image, the caller owns it
    """

    image = Image.open(path)
    try:
        image.load()
    except Exception:
        image.close()
        raise
    return image


def encode_jpeg_bytes(image: Image.Image, *, quality: int, progressive_search: bool = False) -> bytes:
    """
    Encode a PIL image into JPEG bytes.

    :param image: The image to encode
    :param quality: The libjpeg-style quality, 1 to 100
    :param progressive_search: Search the progressive scan scripts and keep the smallest output
    :return: The encoded JPEG
    """

    # cjpegli wrote no JFIF marker, so skipping it keeps the output close to the old pipeline.
    return jixelli.pillow.encode_jpeg(image, quality=quality, jfif=False, progressive_search=progressive_search)


def encode_jxl_bytes(
    image: Image.Image,
    *,
    quality: int | None = None,
    distance: float = 1.0,
    effort: int = 9,
    threads: int = 1,
) -> bytes:
    """
    Encode a PIL image into a JPEG XL codestream.

    :param image: The image to encode
    :param quality: The libjpeg-style quality, 1 to 100; takes priority over `distance`
    :param distance: The butteraugli distance, a distance of 0 encodes losslessly
    :param effort: The cjxl-style effort level, 1 to 10
    :param threads: How many encoder threads one page may use
    :return: The encoded JPEG XL
    """

    speed = jxl_effort_to_speed(effort)
    num_threads = max(1, threads)
    if quality is not None:
        return jixelli.pillow.encode_jxl(image, quality=quality, speed=speed, num_threads=num_threads)
    if distance <= 0:
        return jixelli.pillow.encode_jxl(image, lossless=True, speed=speed, num_threads=num_threads)
    return jixelli.pillow.encode_jxl(image, distance=distance, speed=speed, num_threads=num_threads)
