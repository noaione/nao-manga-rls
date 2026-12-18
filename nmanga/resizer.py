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
    from gambaran._gambaran import Kernel

__all__ = (
    "KERNEL_CHOICES",
    "ResizeKernel",
    "ResizeMode",
    "ResizeTarget",
    "rescale_image",
)


class ResizeKernel(str, Enum):
    """
    Resampling kernels, named exactly as gambaran accepts them.

    Every name here is a kernel gambaran really implements, so a name is either supported or
    rejected; nothing is approximated onto a nearby filter.
    """

    BILINEAR = "bilinear"
    NEAREST = "nearest"
    CUBIC = "cubic"
    MITCHELL_NETRAVALLI = "mitchell-netravalli"
    CATMULL_ROM = "catmull-rom"
    HERMITE = "hermite"
    BSPLINE = "bspline"
    HANN = "hann"
    BICUBIC = "bicubic"
    HAMMING = "hamming"
    HANNING = "hanning"
    EWA_HANNING = "ewa-hanning"
    BLACKMAN = "blackman"
    EWA_BLACKMAN = "ewa-blackman"
    WELCH = "welch"
    QUADRIC = "quadric"
    EWA_QUADRIC = "ewa-quadric"
    GAUSSIAN = "gaussian"
    SPHINX = "sphinx"
    BARTLETT = "bartlett"
    ROBIDOUX = "robidoux"
    EWA_ROBIDOUX = "ewa-robidoux"
    ROBIDOUX_SHARP = "robidoux-sharp"
    EWA_ROBIDOUX_SHARP = "ewa-robidoux-sharp"
    SPLINE16 = "spline16"
    SPLINE36 = "spline36"
    SPLINE64 = "spline64"
    KAISER = "kaiser"
    BARTLETT_HANN = "bartlett-hann"
    BOX = "box"
    BOHMAN = "bohman"
    LANCZOS2 = "lanczos2"
    LANCZOS3 = "lanczos3"
    LANCZOS4 = "lanczos4"
    LANCZOS5 = "lanczos5"
    LANCZOS6 = "lanczos6"
    LANCZOS2_JINC = "lanczos2-jinc"
    LANCZOS3_JINC = "lanczos3-jinc"
    LANCZOS4_JINC = "lanczos4-jinc"
    LANCZOS5_JINC = "lanczos5-jinc"
    LANCZOS6_JINC = "lanczos6-jinc"
    EWA_LANCZOS3 = "ewa-lanczos3"
    GINSENG = "ginseng"
    EWA_GINSENG = "ewa-ginseng"
    EWA_LANCZOS_SHARP = "ewa-lanczos-sharp"
    EWA_LANCZOS4_SHARPEST = "ewa-lanczos4-sharpest"
    EWA_LANCZOS_SOFT = "ewa-lanczos-soft"
    HAASN_SOFT = "haasn-soft"
    LAGRANGE2 = "lagrange2"
    LAGRANGE3 = "lagrange3"
    EWA_MITCHELL_NETRAVALLI = "ewa-mitchell-netravalli"
    EWA_CATMULL_ROM = "ewa-catmull-rom"
    AREA = "area"
    SINC = "sinc"
    SINCFAST = "sincfast"
    JINC = "jinc"
    PARZEN = "parzen"
    COSINE = "cosine"
    LANCZOSSHARP = "lanczossharp"
    MKS2021 = "mks2021"


KERNEL_CHOICES: tuple[str, ...] = tuple(kernel.value for kernel in ResizeKernel)
"""The kernel names, in the order the CLI offers them."""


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

        target_width = getattr(self, "target_width", None)
        target_height = getattr(self, "target_height", None)

        if mode == ResizeMode.Multiply:
            if not isinstance(target_width, (int, float)) or target_width <= 0:
                raise ValueError("Multiply mode factor must be a positive number")
            self.target_width = float(target_width)
            self.target_height = float(target_width)
            return

        if target_width is not None and (not isinstance(target_width, int) or target_width <= 0):
            raise ValueError("Target width must be a positive integer or None")
        if target_height is not None and (not isinstance(target_height, int) or target_height <= 0):
            raise ValueError("Target height must be a positive integer or None")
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
        kernel=cast("Kernel", kernel.value),
        linear=linear_gray_downscale,
    )
