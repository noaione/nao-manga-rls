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

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Literal, cast, overload

if TYPE_CHECKING:
    import gambaran

__all__ = (
    "ResizeKernel",
    "ResizeMode",
    "ResizeTarget",
    "rescale_image",
)


class ResizeKernel(str, Enum):
    """
    Resampling kernels for image rescaling.
    """

    Nearest = "nearest"
    """Nearest neighbor resampling"""
    Box = "box"
    """Box resampling"""
    Bicubic = "bicubic"
    """Bicubic resampling"""
    Bilinear = "bilinear"
    """Bilinear resampling"""
    CatmullRom = "catmull_rom"
    """Catmull-Rom resampling"""
    Mitchell = "mitchell"
    """Mitchell resampling"""
    Gaussian = "gaussian"
    """Gaussian resampling"""
    Lanczos = "lanczos"
    """Lanczos resampling"""
    LanczosSharp = "lanczossharp"
    """Lanczos resampling with sharper results, typically by adjusting the blurring factor"""
    Hamming = "hamming"
    """Hamming resampling"""
    Hanning = "hanning"
    """Hanning resampling"""
    Hermite = "hermite"
    """Hermite resampling"""
    Blackman = "blackman"
    """Blackman resampling"""
    Quadratic = "quadratic"
    """Quadratic resampling"""
    Kaiser = "kaiser"
    """Kaiser resampling"""
    Welsh = "welsh"
    """Welsh resampling"""
    Bohman = "bohman"
    """Bohman resampling"""
    Bartlett = "bartlett"
    """Bartlett resampling"""
    Lagrange = "lagrange"
    """Lagrange resampling"""
    Robidoux = "robidoux"
    """Robidoux resampling, similar to Lanczos"""
    RobidouxSharp = "robidouxsharp"
    """Robidoux resampling with sharper results, typically by adjusting the blurring factor"""
    Spline = "spline"
    """Cubic spline resampling"""

    def to_gambaran(self) -> str:
        """The gambaran kernel name for this resampler."""
        return _GAMBARAN_KERNELS[self]


_GAMBARAN_KERNELS: dict[ResizeKernel, str] = {
    ResizeKernel.Nearest: "nearest",
    ResizeKernel.Box: "box",
    ResizeKernel.Bicubic: "bicubic",
    ResizeKernel.Bilinear: "bilinear",
    ResizeKernel.CatmullRom: "catmull-rom",
    ResizeKernel.Mitchell: "mitchell-netravalli",
    ResizeKernel.Gaussian: "gaussian",
    ResizeKernel.Lanczos: "lanczos3",
    ResizeKernel.LanczosSharp: "ewa-lanczos-sharp",
    ResizeKernel.Hamming: "hamming",
    ResizeKernel.Hanning: "hanning",
    ResizeKernel.Hermite: "hermite",
    ResizeKernel.Blackman: "blackman",
    ResizeKernel.Quadratic: "quadric",
    ResizeKernel.Kaiser: "kaiser",
    ResizeKernel.Welsh: "welch",
    ResizeKernel.Bohman: "bohman",
    ResizeKernel.Bartlett: "bartlett",
    ResizeKernel.Lagrange: "lagrange3",
    ResizeKernel.Robidoux: "robidoux",
    ResizeKernel.RobidouxSharp: "robidoux-sharp",
    ResizeKernel.Spline: "spline36",
}


class ResizeMode(str, Enum):
    """
    Resize modes for image rescaling.
    """

    Exact = "exact"
    """Resize to exact dimensions, possibly changing aspect ratio."""
    Height = "height"
    """Resize to target height, adjusting width to maintain aspect ratio."""
    Width = "width"
    """Resize to target width, adjusting height to maintain aspect ratio."""
    Fit = "fit"
    """Resize to fit to largest within target dimensions, maintaining aspect ratio."""
    Multiply = "multiply"
    """Resize by multiplying both dimensions by a factor."""


class ResizeTarget:
    mode: ResizeMode
    """The resize mode."""
    target_width: int | float | None
    """The target width and height, or None if not applicable."""
    target_height: int | float | None
    """The target width and height, or None if not applicable."""

    @overload
    def __init__(self, mode: Literal[ResizeMode.Exact], *, width: int, height: int) -> None: ...
    @overload
    def __init__(self, mode: Literal[ResizeMode.Height], *, height: int) -> None: ...
    @overload
    def __init__(self, mode: Literal[ResizeMode.Width], *, width: int) -> None: ...
    @overload
    def __init__(self, mode: Literal[ResizeMode.Fit], *, width: int, height: int) -> None: ...
    @overload
    def __init__(self, mode: Literal[ResizeMode.Multiply], *, factor: int | float) -> None: ...
    @overload
    def __init__(
        self, mode: ResizeMode, *, factor: int | float | None, width: int | None, height: int | None
    ) -> None: ...

    def __init__(self, mode: ResizeMode, **kwargs: int | float | None) -> None:
        # Unpack args based on mode, also calculate the width/height if needed
        self.mode = mode

        match mode:
            case ResizeMode.Exact:
                try:
                    self.target_width = kwargs["width"]
                    self.target_height = kwargs["height"]
                except KeyError as e:
                    raise ValueError("Exact mode requires both `width` and `height`") from e
            case ResizeMode.Height:
                try:
                    self.target_height = kwargs["height"]
                except KeyError as e:
                    raise ValueError("Height mode requires `height`") from e
            case ResizeMode.Width:
                try:
                    self.target_width = kwargs["width"]
                    self.target_height = None
                except KeyError as e:
                    raise ValueError("Width mode requires `width`") from e
            case ResizeMode.Fit:
                try:
                    self.target_width = kwargs["width"]
                    self.target_height = kwargs["height"]
                except KeyError as e:
                    raise ValueError("Fit mode requires both `width` and `height`") from e
            case ResizeMode.Multiply:
                try:
                    factor = kwargs["factor"]
                    self.target_width = factor
                    self.target_height = factor
                except KeyError as e:
                    raise ValueError("Multiply mode requires `factor`") from e

        is_factor = mode in {ResizeMode.Multiply}

        # Check if target_width and target_height are positive integers or None
        target_width = getattr(self, "target_width", None)
        target_height = getattr(self, "target_height", None)
        if target_width and (not isinstance(target_width, int) or target_width <= 0):
            raise ValueError("Target width must be a positive integer or None")
        if target_height is not None and (not isinstance(target_height, int) or target_height <= 0):
            raise ValueError("Target height must be a positive integer or None")
        if is_factor and (not isinstance(target_width, (int, float)) or not isinstance(target_height, (int, float))):
            raise ValueError("Multiply mode requires numeric factor for width and height")
        if is_factor and (
            (isinstance(target_width, (int, float)) and target_width <= 0)
            or (isinstance(target_height, (int, float)) and target_height <= 0)
        ):
            raise ValueError("Multiply mode factor must be positive")

        if hasattr(self, "target_width") is True:
            self.target_width = cast(int | float, self.target_width)
        if hasattr(self, "target_height") is True:
            self.target_height = cast(int | float, self.target_height)

    def __str__(self) -> str:
        match self.mode:
            case ResizeMode.Exact:
                return f"Exact({self.target_width}x{self.target_height})"
            case ResizeMode.Height:
                return f"Height({self.target_height})"
            case ResizeMode.Width:
                return f"Width({self.target_width})"
            case ResizeMode.Fit:
                return f"Fit({self.target_width}x{self.target_height})"
            case ResizeMode.Multiply:
                return f"Multiply(factor={self.target_width})"

    def get_scale(self, size: tuple[int, int]) -> tuple[int, int]:
        original_width, original_height = size

        match self.mode:
            case ResizeMode.Exact:
                if self.target_width is None or self.target_height is None:
                    raise ValueError("Exact mode requires both width and height")
                return (int(self.target_width), int(self.target_height))
            case ResizeMode.Height:
                if self.target_height is None:
                    raise ValueError("Height mode requires height")
                new_height = int(self.target_height)
                new_width = int((new_height / original_height) * original_width)
                return (new_width, new_height)
            case ResizeMode.Width:
                if self.target_width is None:
                    raise ValueError("Width mode requires width")
                new_width = int(self.target_width)
                new_height = int((new_width / original_width) * original_height)
                return (new_width, new_height)
            case ResizeMode.Fit:
                if self.target_width is None or self.target_height is None:
                    raise ValueError("Fit mode requires both width and height")
                ratio = min(
                    self.target_width / original_width,
                    self.target_height / original_height,
                )
                new_width = int(original_width * ratio)
                new_height = int(original_height * ratio)
                return (new_width, new_height)
            case ResizeMode.Multiply:
                factor = self.target_width  # Both width and height use the same factor
                if factor is None:
                    raise ValueError("Multiply mode requires factor")
                new_width = int(original_width * factor)
                new_height = int(original_height * factor)
                return (new_width, new_height)


def rescale_image(
    img: gambaran.Image,
    target: ResizeTarget,
    kernel: ResizeKernel,
) -> gambaran.Image:
    """
    Rescale an image using the specified target and kernel.

    Grayscale ``L`` images resized without enlarging either dimension are processed in linear
    light whenever at least one dimension is reduced.

    :param img: The input image to rescale.
    :param target: The resize target specifying mode and dimensions.
    :param kernel: The resampling kernel to use.
    :return: The rescaled image.
    """

    new_width, new_height = target.get_scale(img.size)
    linear_gray_downscale = (
        img.mode == "L"
        and new_width <= img.width
        and new_height <= img.height
        and (new_width < img.width or new_height < img.height)
    )
    return img.resize(
        (new_width, new_height),
        kernel=kernel.to_gambaran(),  # type: ignore[arg-type]
        linear=linear_gray_downscale,
    )
