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

# Pixel ops that change the page itself: posterize, deblur, rescale, grayscale.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from goresan import deblur
from pydantic import Field

from ...autolevel import PosterizePointMethod, analyze_gray_shades, detect_nearest_bpc, posterize_image_by_bits
from ...resizer import ResizeKernel, ResizeMode, ResizeTarget, rescale_image
from .base import ImageResult, OpContext, PixelFormatParams, PixelOp, written_format

if TYPE_CHECKING:
    import gambaran

__all__ = ("DeblurOp", "ForceGrayOp", "PosterizeOp", "RescaleOp")


class PosterizeParams(PixelFormatParams):
    bpc: int = Field(0, ge=0, le=8, title="Bits per channel")
    """Shades per channel; 0 detects them from the page."""

    threshold: float = Field(0.01, ge=0.0, le=1.0, title="Detection threshold")
    """Share of pixels a shade needs to count, for the automatic bit depth."""

    method: PosterizePointMethod = Field(PosterizePointMethod.LLOYD, title="Quantizer")
    """How the replacement shades are placed."""


class PosterizeOp(PixelOp):
    kind: ClassVar[str] = "posterize"
    title: ClassVar[str] = "Posterize"
    description: ClassVar[str] = "Reduce each page to a few shades, written as PNG."
    params: ClassVar[type[PosterizeParams]] = PosterizeParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: PosterizeParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        bits = params.bpc
        if bits == 0:
            shades = analyze_gray_shades(image.convert("L"), threshold=params.threshold)
            bits = detect_nearest_bpc(shades)
        if bits >= 8:
            return ImageResult(image=image)
        quantized = posterize_image_by_bits(image, num_bits=bits, method=params.method)
        image_format = written_format(params)
        if image_format != "png":
            # The shades are indexed; only PNG carries the palette, so give an encoder real pixels.
            quantized = quantized.convert("RGB")
        return ImageResult(image=quantized, image_format=image_format)


class DeblurParams(PixelFormatParams):
    method: Literal["deconv", "edge"] = Field("deconv", title="Method")
    """`deconv` recovers lost detail, `edge` sharpens edges with a mask over the flat areas."""

    radius: float = Field(0.8, ge=0.1, le=10.0, title="Radius")
    """Softness the correction is measured at; lower targets fine lines, higher targets coarse blur."""

    strength: float | None = Field(None, ge=0.0, le=5.0, title="Strength")
    """How much of the correction lands; empty keeps the method's own default (0.65 deconv, 0.85 edge)."""

    iterations: int = Field(6, ge=1, le=64, title="Iterations")
    """Refinement passes for `deconv`; `edge` ignores it."""

    threshold: float = Field(2.0, ge=0.0, le=255.0, title="Edge threshold")
    """Only edges stronger than this many 8-bit levels are touched."""

    overshoot: float = Field(0.0, ge=0.0, le=255.0, title="Overshoot")
    """How far an edge may pass its target; higher looks crisper and rings more."""


class DeblurOp(PixelOp):
    kind: ClassVar[str] = "deblur"
    title: ClassVar[str] = "Deblur"
    description: ClassVar[str] = "Sharpen each page with a deconvolution pass or an edge-masked unsharp mask."
    params: ClassVar[type[DeblurParams]] = DeblurParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: DeblurParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        method = deblur.Method.EDGE_SHARPEN if params.method == "edge" else deblur.Method.DECONVOLUTION
        # goresan moves the luma and carries the change onto the colour planes, so the mode is left alone.
        sharpened = deblur.apply(
            image,
            method=method,
            radius=params.radius,
            strength=params.strength,
            iterations=params.iterations,
            threshold=params.threshold,
            overshoot=params.overshoot,
        )
        return ImageResult(image=sharpened, image_format=written_format(params))


class RescaleParams(PixelFormatParams):
    mode: ResizeMode = Field(ResizeMode.Width, title="Mode")
    """Which dimension is fixed, or how the page is scaled."""

    width: int = Field(0, ge=0, title="Width")
    """Target width, when the mode uses one."""

    height: int = Field(0, ge=0, title="Height")
    """Target height, when the mode uses one."""

    factor: float = Field(0.0, ge=0.0, title="Factor")
    """Multiplier for the multiply mode."""

    kernel: ResizeKernel = Field(ResizeKernel.LANCZOS3, title="Kernel")
    """Resampling filter."""


class RescaleOp(PixelOp):
    kind: ClassVar[str] = "rescale"
    title: ClassVar[str] = "Rescale"
    description: ClassVar[str] = "Resize each page to a target size or factor."
    params: ClassVar[type[RescaleParams]] = RescaleParams

    def validate(self, params: RescaleParams) -> None:
        # Build the target once, so a bad configuration fails the step instead of every page.
        _target(params)

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: RescaleParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        target = _target(params)
        return ImageResult(image=rescale_image(image, target, params.kernel), image_format=written_format(params))


def _target(params: RescaleParams) -> ResizeTarget:
    match params.mode:
        case ResizeMode.Width:
            if params.width <= 0:
                raise ValueError("the width mode needs a width")
            return ResizeTarget(ResizeMode.Width, width=params.width)
        case ResizeMode.Height:
            if params.height <= 0:
                raise ValueError("the height mode needs a height")
            return ResizeTarget(ResizeMode.Height, height=params.height)
        case ResizeMode.Exact:
            if params.width <= 0 or params.height <= 0:
                raise ValueError("the exact mode needs a width and a height")
            return ResizeTarget(ResizeMode.Exact, width=params.width, height=params.height)
        case ResizeMode.Fit:
            if params.width <= 0 or params.height <= 0:
                raise ValueError("the fit mode needs a width and a height")
            return ResizeTarget(ResizeMode.Fit, width=params.width, height=params.height)
        case ResizeMode.Multiply:
            if params.factor <= 0:
                raise ValueError("the multiply mode needs a factor above zero")
            return ResizeTarget(ResizeMode.Multiply, factor=params.factor)
    raise ValueError(f"unknown resize mode {params.mode}")


class ForceGrayParams(PixelFormatParams):
    mode: Literal["always", "if_color"] = Field("if_color", title="When")
    """Convert every page, or only pages that are not already grayscale."""


class ForceGrayOp(PixelOp):
    kind: ClassVar[str] = "force_gray"
    title: ClassVar[str] = "Grayscale"
    description: ClassVar[str] = "Convert pages to a single grayscale channel."
    params: ClassVar[type[ForceGrayParams]] = ForceGrayParams

    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: ForceGrayParams,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult:
        if params.mode == "if_color" and image.mode in ("L", "LA"):
            return ImageResult(image=image, image_format=written_format(params))
        return ImageResult(image=image.convert("L"), image_format=written_format(params))
