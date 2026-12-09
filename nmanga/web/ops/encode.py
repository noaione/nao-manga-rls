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

# Pixel ops that only re-encode: JPEG and JPEG XL.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from ...encoder import encode_jpeg_bytes, encode_jxl_bytes
from .base import ImageResult, OpContext, OpParams, PixelOp

if TYPE_CHECKING:
    import gambaran

__all__ = ("JpegifyOp", "JxlifyOp")


class JpegifyParams(OpParams):
    quality: int = Field(90, ge=1, le=100, title="Quality")
    """libjpeg quality."""

    progressive_search: bool = Field(False, title="Search progressive scripts")
    """Try every progressive scan script and keep the smallest output."""


class JpegifyOp(PixelOp):
    kind: ClassVar[str] = "jpegify"
    title: ClassVar[str] = "Encode JPEG"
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
    title: ClassVar[str] = "Encode JPEG XL"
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
