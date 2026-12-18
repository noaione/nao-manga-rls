# Tests for the gambaran-backed rescaler.

from __future__ import annotations

import gambaran
import numpy as np
import pytest

from nmanga.resizer import KERNEL_CHOICES, ResizeKernel, ResizeMode, ResizeTarget, rescale_image


def _page(width: int = 16, height: int = 12) -> gambaran.Image:
    rng = np.random.default_rng(width)
    return gambaran.from_array(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


@pytest.mark.parametrize("kernel", list(ResizeKernel))
def test_every_kernel_is_one_gambaran_can_resize_with(kernel: ResizeKernel) -> None:
    # This is the whole point of the enum: a name is offered only because gambaran runs it.
    resized = _page().resize((8, 6), kernel=kernel.value)  # type: ignore[arg-type]

    assert resized.size == (8, 6)


def test_kernel_choices_are_the_enum_values() -> None:
    assert KERNEL_CHOICES == tuple(kernel.value for kernel in ResizeKernel)
    assert "lanczos3" in KERNEL_CHOICES
    assert "mks2021" in KERNEL_CHOICES
    assert "lanczossharp" in KERNEL_CHOICES
    assert "linear" not in KERNEL_CHOICES  # an alias of bilinear, so not offered twice
    assert "mitchell" not in KERNEL_CHOICES


def test_unknown_kernel_is_rejected() -> None:
    with pytest.raises(ValueError):
        ResizeKernel("cubic-b-spline")


@pytest.mark.parametrize(
    ("mode", "kwargs", "expected"),
    [
        (ResizeMode.Exact, {"width": 8, "height": 6}, (8, 6)),
        (ResizeMode.Width, {"width": 8}, (8, 6)),
        (ResizeMode.Height, {"height": 6}, (8, 6)),
        (ResizeMode.Fit, {"width": 8, "height": 20}, (8, 6)),
        (ResizeMode.Multiply, {"factor": 0.5}, (8, 6)),
    ],
)
def test_rescale_image_applies_the_target(mode: ResizeMode, kwargs: dict, expected: tuple[int, int]) -> None:
    rescaled = rescale_image(_page(), ResizeTarget(mode, **kwargs), ResizeKernel.LANCZOS3)

    assert rescaled.size == expected


def test_gray_downscale_stays_gray_and_keeps_the_size() -> None:
    page = _page().convert("L")

    rescaled = rescale_image(page, ResizeTarget(ResizeMode.Exact, width=8, height=6), ResizeKernel.BSPLINE)

    assert rescaled.mode == "L"
    assert rescaled.size == (8, 6)
