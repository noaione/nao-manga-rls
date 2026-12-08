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

# gambaran <-> tensor conversion for the PyTorch backend.

from __future__ import annotations

from typing import TYPE_CHECKING

import gambaran
import numpy as np

from ..lazy import get_torch

if TYPE_CHECKING:
    import torch

__all__ = (
    "image_to_tensor",
    "tensor_to_image",
)

_CHANNELS = 3
"""The channel count of the inference contract."""

_LUMINANCE_MODES = frozenset({"L", "F"})
"""Source modes that are folded back into one luminance band after inference."""


def image_to_tensor(image: gambaran.Image) -> "torch.Tensor":
    """
    Convert a decoded image into the model input contract.

    The image is decoded to RGB, scaled to ``[0, 1]`` and rearranged into NCHW. Grayscale and
    palette sources therefore reach the model as RGB; their original mode is needed again only
    when the prediction is written back, which is what :func:`tensor_to_image` uses its template
    for. Alpha is not fed to the model.

    Parameters
    ----------
    image:
        The source page. It is not modified.

    Returns
    -------
    torch.Tensor
        A contiguous FP32 CPU tensor of ``1 x 3 x H x W`` with values in ``[0, 1]``.
    """
    torch = get_torch()

    data = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(data).permute(2, 0, 1).unsqueeze(0).contiguous()


def tensor_to_image(tensor: "torch.Tensor", template: gambaran.Image) -> gambaran.Image:
    """
    Convert one prediction back into an image that follows `template`.

    The values are clipped to ``[0, 1]``, multiplied by 255, rounded and cast to ``uint8``; the
    template decides the output mode and supplies the preserved alpha channel, which is resized
    to the prediction with bicubic sampling:

    - ``L``/``F`` templates come back as ``L``.
    - A template with an alpha band comes back as ``LA`` (for ``LA``) or ``RGBA``, with the
      template alpha resized: alpha is never upscaled by the model.
    - A palette template is decoded to ``RGB``; the palette is not reused.
    - Any other template mode is converted back to that mode.

    Parameters
    ----------
    tensor:
        One RGB prediction in NCHW format, ``1 x 3 x H x W``. Raw and unclipped values are
        accepted; nothing is stretched.
    template:
        The source page the prediction belongs to. It is not modified.

    Returns
    -------
    gambaran.Image
        A new image of the prediction size.
    """

    torch = get_torch()

    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != _CHANNELS:
        raise ValueError("Expected one RGB image in NCHW format")

    data = tensor[0].clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    image = gambaran.from_array(data, "RGB")

    if template.mode in _LUMINANCE_MODES:
        return image.convert("L")

    alpha = _alpha_band(template)
    if alpha is not None:
        resized = np.asarray(alpha.resize(image.size, kernel="bicubic"))
        if template.mode == "LA":
            return gambaran.from_array(np.dstack([np.asarray(image.convert("L")), resized]), "LA")
        return gambaran.from_array(np.dstack([data, resized]), "RGBA")

    if template.mode in {"P", "RGB"}:
        # A palette page keeps its colours instead of its palette.
        return image

    return image.convert(template.mode)


def _alpha_band(template: gambaran.Image) -> gambaran.Image | None:
    """Return the template alpha as a single band, or `None` when it has none."""
    if not template.hasalpha():
        return None
    return template.channel("A")
