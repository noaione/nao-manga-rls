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

# Pixel ops that only re-encode: JPEG, JPEG XL, AVIF, WebP and PNG.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field

from ...encoder import (
    encode_avif_bytes,
    encode_jpeg_bytes,
    encode_jxl_bytes,
    encode_png_bytes,
    encode_webp_bytes,
)
from .base import ImageResult, OpContext, OpParams, PixelOp

if TYPE_CHECKING:
    import gambaran

__all__ = ("AvififyOp", "JpegifyOp", "JxlifyOp", "PngifyOp", "WebpifyOp")


class JpegifyParams(OpParams):
    quality: int = Field(90, ge=1, le=100, title="Quality")
    """libjpeg quality."""

    progressive_search: bool = Field(False, title="Search progressive scripts")
    """Try every progressive scan script and keep the smallest output."""


class JpegifyOp(PixelOp):
    kind: ClassVar[str] = "jpegify"
    title: ClassVar[str] = "JPEGify"
    description: ClassVar[str] = "Re-encode each page as a JPEG."
    params: ClassVar[type[JpegifyParams]] = JpegifyParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: JpegifyParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        data = encode_jpeg_bytes(image, quality=params.quality, progressive_search=params.progressive_search)
        return ImageResult(data=data, image_format="jpg")


class JxlifyParams(OpParams):
    distance: float = Field(1.0, ge=0.0, title="Distance")
    """Butteraugli distance; 0 is lossless."""

    effort: int = Field(9, ge=1, le=10, title="Effort")
    """Encoder effort, recorded in the page."""


class JxlifyOp(PixelOp):
    kind: ClassVar[str] = "jxlify"
    title: ClassVar[str] = "JXLify"
    description: ClassVar[str] = "Re-encode each page as JPEG XL, keeping its encoder settings."
    params: ClassVar[type[JxlifyParams]] = JxlifyParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: JxlifyParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        data = encode_jxl_bytes(image, distance=params.distance, effort=params.effort)
        return ImageResult(data=data, image_format="jxl")


class AvififyParams(OpParams):
    encoder: Literal["libaom", "maroontree"] = Field("libaom", title="Encoder")
    """libaom is the reference encoder; maroontree is the alternative."""

    quality: int = Field(60, ge=1, le=100, title="Quality")
    """Encoder quality."""

    speed: int = Field(6, ge=0, le=10, title="libaom speed")
    """libaom speed, 0 is slowest and 10 fastest; ignored by maroontree."""

    maroontree_speed: Literal["extra_slow", "slow", "medium", "fast"] = Field("medium", title="maroontree speed")
    """maroontree's own speed name; ignored by libaom."""

    chroma: Literal["420", "422", "444"] = Field("420", title="Chroma subsampling")
    """How much colour resolution to keep."""


class AvififyOp(PixelOp):
    kind: ClassVar[str] = "avifify"
    title: ClassVar[str] = "AVIFify"
    description: ClassVar[str] = "Re-encode each page as AVIF, with libaom or maroontree."
    params: ClassVar[type[AvififyParams]] = AvififyParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: AvififyParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        data = encode_avif_bytes(
            image,
            encoder=params.encoder,
            quality=params.quality,
            speed=params.speed,
            maroontree_speed=params.maroontree_speed,
            chroma=params.chroma,
            threads=params.threads,
        )
        return ImageResult(data=data, image_format="avif")


class WebpifyParams(OpParams):
    quality: int = Field(80, ge=0, le=100, title="Quality")
    """libwebp quality."""

    lossless: bool = Field(False, title="Lossless")
    """Encode losslessly instead of using the quality."""

    method: int = Field(4, ge=0, le=6, title="Method")
    """Compression method, 0 is fastest and 6 the smallest."""

    preset: Literal["default", "picture", "photo", "drawing", "icon", "text"] = Field("default", title="Preset")
    """libwebp's tuning preset."""

    alpha_quality: int = Field(100, ge=0, le=100, title="Alpha quality")
    """Quality kept in the alpha plane."""


class WebpifyOp(PixelOp):
    kind: ClassVar[str] = "webpify"
    title: ClassVar[str] = "WEBPify"
    description: ClassVar[str] = "Re-encode each page as WebP with libwebp."
    params: ClassVar[type[WebpifyParams]] = WebpifyParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: WebpifyParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        data = encode_webp_bytes(
            image,
            quality=params.quality,
            lossless=params.lossless,
            method=params.method,
            preset=params.preset,
            alpha_quality=params.alpha_quality,
        )
        return ImageResult(data=data, image_format="webp")


class PngifyParams(OpParams):
    compression: int = Field(9, ge=0, le=9, title="Compression")
    """Deflate level, 0 stores and 9 is the smallest."""

    filter: Literal["none", "sub", "up", "avg", "paeth", "adaptive", "min_entropy"] = Field(
        "adaptive", title="Row filter"
    )
    """The per-row filter strategy."""

    ultra_fast: bool = Field(False, title="Faster, larger")
    """Trade a little size for speed."""


class PngifyOp(PixelOp):
    kind: ClassVar[str] = "pngify"
    title: ClassVar[str] = "PNGify"
    description: ClassVar[str] = "Re-encode each page as PNG."
    params: ClassVar[type[PngifyParams]] = PngifyParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: PngifyParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        data = encode_png_bytes(
            image,
            compression=params.compression,
            filter=params.filter,
            ultra_fast=params.ultra_fast,
        )
        return ImageResult(data=data, image_format="png")
