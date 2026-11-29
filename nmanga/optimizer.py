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

# Lossless PNG and JPEG optimization through jixelli.

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import jixelli.pillow
from PIL import Image

from .common import BoundedWritePool

__all__ = (
    "OPTIMIZABLE_SUFFIXES",
    "OptimizeResult",
    "OptimizeSummary",
    "is_optimizable",
    "optimize_bytes",
    "optimize_file",
    "optimize_files",
)

OPTIMIZABLE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
"""The formats jixelli can rewrite without changing the decoded pixels."""

_AGGRESSIVE_JPEG_QUALITY = 97
"""The quality the aggressive JPEG re-encode uses."""


def is_optimizable(path: Path) -> bool:
    """
    Whether jixelli can rewrite this file without changing its pixels.

    :param path: The file to check
    :return: Whether the format has an optimizer
    """

    return path.suffix.lower() in OPTIMIZABLE_SUFFIXES


@dataclass(frozen=True)
class OptimizeResult:
    """What happened to one file."""

    path: Path
    before: int
    after: int
    error: str | None = None

    @property
    def saved(self) -> int:
        """How many bytes the rewrite removed."""

        return max(0, self.before - self.after)

    @property
    def changed(self) -> bool:
        """Whether the file on disk is smaller than it was."""

        return self.error is None and self.after < self.before


@dataclass
class OptimizeSummary:
    """The outcome of a batch."""

    optimized: int = 0
    """Files that were rewritten smaller"""
    unchanged: int = 0
    """Files the optimizer could not shrink"""
    skipped: int = 0
    """Files whose format has no optimizer"""
    before: int = 0
    """Total size of the optimized files before the rewrite"""
    after: int = 0
    """Total size of the optimized files after the rewrite"""
    failures: list[OptimizeResult] = field(default_factory=list)
    """Files that raised, with the reason"""

    def add(self, result: OptimizeResult) -> None:
        """Fold one file's result into the totals."""

        if result.error is not None:
            self.failures.append(result)
            return
        self.before += result.before
        self.after += result.after
        if result.changed:
            self.optimized += 1
        else:
            self.unchanged += 1

    @property
    def saved(self) -> int:
        """How many bytes the batch removed."""

        return max(0, self.before - self.after)

    @property
    def saved_percent(self) -> float:
        """The share of the original size the batch removed."""

        if self.before <= 0:
            return 0.0
        return self.saved / self.before * 100


def _png_options(level: int | None, aggressive: bool) -> jixelli.PngOptimizeOptions:
    preset = level if level is not None else (6 if aggressive else 2)
    if not aggressive:
        return jixelli.PngOptimizeOptions(level=preset, strip="safe", optimize_alpha=True)
    # Every reduction here only fires when the pixels already fit, so the file stays lossless.
    return jixelli.PngOptimizeOptions(
        level=preset,
        strip="safe",
        optimize_alpha=True,
        bit_depth_reduction=True,
        color_type_reduction=True,
        palette_reduction=True,
        grayscale_reduction=True,
    )


def _reencode_jpeg(data: bytes) -> bytes | None:
    """
    Re-encode a JPEG at the aggressive quality, or `None` when it cannot be decoded.

    :param data: The source JPEG
    :return: The new JPEG, or `None` for a mode jixelli cannot encode
    """

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except OSError:
        return None

    try:
        if image.mode not in {"L", "RGB"}:
            return None
        return jixelli.pillow.encode_jpeg(
            image,
            quality=_AGGRESSIVE_JPEG_QUALITY,
            progressive_search=True,
            jfif=False,
        )
    finally:
        image.close()


def optimize_bytes(
    data: bytes,
    suffix: str,
    *,
    aggressive: bool = False,
    level: int | None = None,
) -> bytes:
    """
    Rewrite one encoded image into the smallest equivalent jixelli can produce.

    :param data: The encoded image
    :param suffix: Its extension, including the leading dot
    :param aggressive: Whether to spend more effort, and allow a lossy JPEG re-encode
    :param level: oxipng preset for PNG, `None` picks one from `aggressive`
    :return: The optimized image, the original bytes when nothing was smaller
    """

    match suffix.lower():
        case ".png":
            return jixelli.optimize_png(data, _png_options(level, aggressive))
        case ".jpg" | ".jpeg":
            best = jixelli.optimize_jpeg(data)
            if aggressive:
                candidate = _reencode_jpeg(data)
                if candidate is not None and len(candidate) < len(best):
                    best = candidate
            return best
    raise ValueError(f"{suffix} has no jixelli optimizer")


def optimize_file(path: Path, *, aggressive: bool = False, level: int | None = None) -> OptimizeResult:
    """
    Optimize one file in place, leaving it untouched when that would not help.

    :param path: The image to optimize
    :param aggressive: Whether to spend more effort, and allow a lossy JPEG re-encode
    :param level: oxipng preset for PNG, `None` picks one from `aggressive`
    :return: What happened to the file
    """

    before = path.stat().st_size
    try:
        data = path.read_bytes()
        optimized = optimize_bytes(data, path.suffix, aggressive=aggressive, level=level)
    except (OSError, ValueError, jixelli.EncodeError) as exc:
        return OptimizeResult(path, before, before, error=str(exc))

    if len(optimized) >= before:
        return OptimizeResult(path, before, before)
    path.write_bytes(optimized)
    return OptimizeResult(path, before, len(optimized))


def optimize_files(
    paths: Sequence[Path],
    *,
    threads: int = 1,
    aggressive: bool = False,
    level: int | None = None,
    on_optimized: Callable[[OptimizeResult], None] | None = None,
) -> OptimizeSummary:
    """
    Optimize a batch of images in place, `threads` files at a time.

    :param paths: The images to optimize, files of another format are counted as skipped
    :param threads: How many files to optimize at once
    :param aggressive: Whether to spend more effort, and allow a lossy JPEG re-encode
    :param level: oxipng preset for PNG, `None` picks one from `aggressive`
    :param on_optimized: Called once per finished file
    :return: The totals of the batch
    """

    targets = [path for path in paths if is_optimizable(path)]
    summary = OptimizeSummary(skipped=len(paths) - len(targets))

    def drain(futures: Sequence) -> None:
        for future in futures:
            result = future.result()
            summary.add(result)
            if on_optimized is not None:
                on_optimized(result)

    task = partial(optimize_file, aggressive=aggressive, level=level)
    with BoundedWritePool(threads) as pool:
        for path in targets:
            drain(pool.submit(task, path))
        drain(pool.pending())

    return summary
