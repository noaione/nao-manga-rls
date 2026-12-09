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

# Image decoding and encoding through gambaran and lukisan.

from __future__ import annotations

import os
from collections.abc import Buffer
from pathlib import Path
from typing import Any, Literal, cast

import gambaran
import lukisan
import prasasti_gambar as pg

__all__ = (
    "JXL_EFFORT_SPEEDS",
    "MAX_IMAGE_PIXELS",
    "convert_to_mode",
    "encode_image_bytes",
    "encode_jpeg_bytes",
    "encode_jxl_bytes",
    "image_format_name",
    "jxl_effort_to_speed",
    "jxl_threads_per_page",
    "load_image",
    "open_image",
    "save_image",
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

MAX_IMAGE_PIXELS = 8 * ((1024**3) // 3)
"""Refuse images larger than ~8/3 GPx.

This is twice the 4/3 GPx that Pillow was given, which is where it raised instead of warning, so
the same pages are still accepted as before.
"""

_ConvertibleMode = Literal["L", "LA", "F", "RGB", "RGBA", "CMYK", "CMYKA", "LAB", "LABA", "XYZ", "XYZA", "YUV", "YUVA"]
"""Pixel modes `gambaran.Image.convert` can produce; `P` is built by `quantize` instead."""

_ENCODERS: dict[str, str] = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "jpe": "jpeg",
    "png": "png",
    "jxl": "jxl",
    "webp": "webp",
    "tif": "tiff",
    "tiff": "tiff",
    "avif": "avif",
}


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


def image_format_name(image_format: str) -> str:
    """
    Resolve a file extension or Pillow-style format name to a lukisan encoder name.

    :param image_format: The extension, with or without the leading dot, or a format name
    :return: The encoder name
    :raises ValueError: The format has no encoder
    """

    suffix = image_format.lower().lstrip(".")
    name = _ENCODERS.get(suffix)
    if name is None:
        raise ValueError(f"{image_format} has no encoder")
    return name


def open_image(source: str | os.PathLike[str] | Buffer) -> gambaran.Image:
    """
    Open an image header without decoding its pixels yet.

    :param source: The path or the encoded bytes to open
    :return: The lazily decoded image
    """

    return gambaran.open(source, max_pixels=MAX_IMAGE_PIXELS)


def load_image(source: str | os.PathLike[str] | Buffer) -> gambaran.Image:
    """
    Read a page fully into memory so an encoder thread never touches the file handle.

    :param source: The path or the encoded bytes to read
    :return: The decoded image
    """

    return open_image(source).load()


def convert_to_mode(image: gambaran.Image, mode: str) -> gambaran.Image:
    """
    Convert `image` to `mode`, returning it unchanged when it is already there.

    A palette target is read as `RGB`, because a palette is built with `quantize`, not `convert`.
    """
    target = cast(_ConvertibleMode, "RGB" if mode == "P" else mode)
    if image.mode == target:
        return image
    return image.convert(target)


_INDEX_BIT_DEPTHS = (1, 2, 4, 8)
"""The index depths a PNG palette may use; anything wider is an 8-bit table."""

_FLOAT_INCAPABLE = frozenset({"png", "webp", "avif"})
"""Formats whose encoder cannot take 32-bit float samples."""

_JPEG_ALPHA_MODES: dict[str, _ConvertibleMode] = {"LA": "L", "CMYKA": "CMYK"}
"""Packed JPEG modes that carry alpha, and the mode to drop it into."""


def _encodable(image: gambaran.Image, name: str) -> gambaran.Image:
    """
    Convert a mode the named encoder cannot take into the nearest one it can.

    Palette pages are expanded, alpha is dropped for JPEG, and float samples are narrowed for
    the formats without a float layout.
    """
    if image.mode == "P":
        image = image.convert("RGBA" if image.hasalpha() else "RGB")
    if name == "jpeg" and image.mode in _JPEG_ALPHA_MODES:
        image = image.convert(_JPEG_ALPHA_MODES[image.mode])
    elif name == "jpeg" and image.mode not in {"L", "RGB", "CMYK"}:
        image = image.convert("RGB")
    if name in _FLOAT_INCAPABLE and image.is_float:
        image = image.convert("L" if image.mode == "F" else "RGB", bit_depth=8)
    return image


def _indexed_png(image: gambaran.Image, **options: Any) -> bytes:
    """
    Encode a palette page as an indexed PNG, keeping its indices and colour table.

    A palette page cannot go through `lukisan.encode`, which expands it to RGB first; the
    indices and the table are handed to the PNG encoder directly instead.
    """

    palette = image.palette
    if palette is None:
        raise ValueError("a palette image without a palette cannot be encoded as png")
    colours = memoryview(palette)
    if colours.format != "B":
        raise ValueError("png palettes are 8-bit; call convert() first")
    entries = len(colours)
    bit_depth = next((depth for depth in _INDEX_BIT_DEPTHS if entries <= 1 << depth), None)
    if bit_depth is None:
        raise ValueError(f"png cannot index {entries} colours; call convert() first")

    options.setdefault("icc_profile", image.icc_profile)
    if image.exif is not None:
        options.setdefault("exif", image.exif.removeprefix(b"Exif\0\0"))

    table = bytearray(colours.tobytes())
    if colours.nbytes // entries == 4:
        # PNG keeps alpha in tRNS, which may stop at the last entry that is not opaque.
        options.setdefault("transparency", bytes(table[3::4]).rstrip(b"\xff") or None)
        del table[3::4]

    return lukisan.png.encode(
        image.tobytes(),
        image.width,
        image.height,
        format="indexed",
        bit_depth=bit_depth,
        palette=bytes(table),
        **options,
    )


def encode_image_bytes(image: gambaran.Image, image_format: str, **options: Any) -> bytes:
    """
    Encode an image into the named format, carrying its ICC profile and Exif along.

    :param image: The image to encode
    :param image_format: The extension or format name to encode into
    :param options: Encoder options, passed straight to lukisan
    :return: The encoded image
    """

    name = image_format_name(image_format)
    if name == "png" and image.mode == "P":
        return _indexed_png(image, **options)
    return lukisan.encode(_encodable(image, name), name, **options)


def encode_jpeg_bytes(image: gambaran.Image, *, quality: int, progressive_search: bool = False) -> bytes:
    """
    Encode an image into JPEG bytes.

    :param image: The image to encode
    :param quality: The libjpeg-style quality, 1 to 100
    :param progressive_search: Search the progressive scan scripts and keep the smallest output
    :return: The encoded JPEG
    """

    # cjpegli wrote no JFIF marker but did write progressive JPEGs, so both defaults stay.
    options: dict[str, Any] = {"quality": quality, "jfif": False, "yuv": True}
    if progressive_search:
        options["progressive_search"] = True
    return encode_image_bytes(image, image_format="jpeg", **options)


def _stamp_jxl_provenance(data: bytes, *, distance: float, effort: int) -> bytes:
    """
    Record the encoder settings in the page, next to the codestream.

    The tags live in Exif, and a bare codestream has nowhere to put them, so the output becomes
    an ISO BMFF container. That costs about a hundred bytes a page.
    """

    edits: dict[pg.TagSelector | str, Any] = {"IFD0:JXLDistance": round(distance, 4), "IFD0:JXLEffort": effort}
    return bytes(pg.rewrite(data, edits, wrap_jxl_codestream=True))


def encode_jxl_bytes(
    image: gambaran.Image,
    *,
    quality: int | None = None,
    distance: float = 1.0,
    effort: int = 9,
    threads: int = 1,
) -> bytes:
    """
    Encode an image into a JPEG XL codestream.

    :param image: The image to encode
    :param quality: The libjpeg-style quality, 1 to 100; takes priority over `distance`
    :param distance: The butteraugli distance, a distance of 0 encodes losslessly
    :param effort: The cjxl-style effort level, 1 to 10, recorded in the page's Exif
    :param threads: How many encoder threads one page may use
    :return: The encoded JPEG XL, in a container carrying the distance and effort it used
    """

    speed = jxl_effort_to_speed(effort)
    num_threads = max(1, threads)
    if quality is not None:
        # jpegli-style quality is mapped onto a distance, and that distance is what gets recorded.
        resolved = lukisan.quality_to_distance(quality)
        data = encode_image_bytes(image, "jxl", quality=quality, speed=speed, num_threads=num_threads)
    elif distance <= 0:
        resolved = 0.0
        data = encode_image_bytes(image, "jxl", lossless=True, speed=speed, num_threads=num_threads)
    else:
        resolved = distance
        data = encode_image_bytes(image, "jxl", distance=distance, speed=speed, num_threads=num_threads)
    return _stamp_jxl_provenance(data, distance=resolved, effort=effort)


def encode_avif_bytes(
    image: gambaran.Image,
    *,
    encoder: str = "libaom",
    quality: int = 60,
    speed: int = 6,
    maroontree_speed: str = "medium",
    chroma: str = "420",
    threads: int = 1,
) -> bytes:
    """
    Encode an image into AVIF with one of the two AV1 encoders.

    :param image: The image to encode
    :param encoder: `libaom` or `maroontree`
    :param quality: Quality, 1 to 100
    :param speed: libaom speed, 0 (slowest) to 10 (fastest)
    :param maroontree_speed: maroontree's own speed name
    :param chroma: Chroma subsampling, `420`, `422` or `444`
    :param threads: How many encoder threads one page may use
    :return: The encoded AVIF
    """

    name = "maroontree" if encoder == "maroontree" else "libaom"
    options: dict[str, Any] = {"quality": quality, "chroma": chroma, "threads": max(0, threads)}
    if name == "maroontree":
        options["speed"] = maroontree_speed
    else:
        options["speed"] = speed
    return lukisan.encode(_encodable(image, name), name, **options)


def encode_webp_bytes(
    image: gambaran.Image,
    *,
    quality: int = 80,
    lossless: bool = False,
    method: int = 4,
    preset: str = "default",
    alpha_quality: int = 100,
) -> bytes:
    """
    Encode an image into WebP with libwebp.

    :param image: The image to encode
    :param quality: Quality, 0 to 100
    :param lossless: Encode losslessly instead
    :param method: Compression method, 0 (fastest) to 6 (slowest, smallest)
    :param preset: libwebp preset name
    :param alpha_quality: Quality kept in the alpha plane, 0 to 100
    :return: The encoded WebP
    """

    options: dict[str, Any] = {"method": method}
    if lossless:
        # libwebp refuses the lossy-only knobs (quality, preset, alpha quality) on a lossless page.
        options["lossless"] = True
    else:
        options.update(quality=quality, preset=preset, alpha_quality=alpha_quality)
    return lukisan.encode(_encodable(image, "webp"), "webp", **options)


def encode_png_bytes(
    image: gambaran.Image,
    *,
    compression: int = 9,
    filter: str = "adaptive",
    ultra_fast: bool = False,
) -> bytes:
    """
    Encode an image into PNG.

    :param image: The image to encode
    :param compression: Deflate level, 0 to 9
    :param filter: The row filter strategy
    :param ultra_fast: Trade size for speed
    :return: The encoded PNG
    """

    if image.mode == "P":
        return _indexed_png(image, compression=compression)
    return lukisan.encode(
        _encodable(image, "png"),
        "png",
        compression=compression,
        filter=filter,
        ultra_fast=ultra_fast,
    )


def save_image(
    image: gambaran.Image,
    destination: Path,
    image_format: str | None = None,
    **options: Any,
) -> None:
    """
    Encode an image to `destination`.

    :param image: The image to encode
    :param destination: The file to write
    :param image_format: The format to encode into, defaults to the destination extension
    :param options: Encoder options, passed straight to lukisan
    """

    chosen = image_format if image_format is not None else destination.suffix
    destination.write_bytes(encode_image_bytes(image, chosen, **options))
