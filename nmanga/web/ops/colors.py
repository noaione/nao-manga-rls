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

# Color detection as a split: gray pages to one output, color pages to the other.

from __future__ import annotations

import shutil
from pathlib import Path
from typing import ClassVar

from .base import OpContext, OpParams, SplitOp, list_pages

__all__ = ("ColorDetectOp",)


class ColorDetectOp(SplitOp):
    kind: ClassVar[str] = "color_detect"
    title: ClassVar[str] = "Detect color"
    description: ClassVar[str] = "Split pages into grayscale and color with the server's goresan pack."
    params: ClassVar[type[OpParams]] = OpParams
    ports: ClassVar[tuple[str, str]] = ("Gray", "Color")

    def run_split(
        self,
        source: Path,
        outputs: tuple[Path, Path],
        params: OpParams,
        ctx: OpContext,
    ) -> None:
        if ctx.color_model is None:
            raise ValueError("color detection needs a color model; set it in Settings")
        from ...ogsov import detect_image_color_ml_bulk, register_color_model

        pages = list_pages(source)
        if not pages:
            return
        kernel = register_color_model(ctx.color_model)
        gray_out, color_out = outputs
        gray_out.mkdir(parents=True, exist_ok=True)
        color_out.mkdir(parents=True, exist_ok=True)
        progress = ctx.progress("Detecting color", len(pages))
        counts = [0, 0]
        for path, detected in detect_image_color_ml_bulk(
            pages,
            kernel=kernel,
            fast_method=ctx.color_fast,
            threads=params.threads,
        ):
            target = color_out if detected.is_color else gray_out
            shutil.move(path, target / path.name)
            counts[1 if detected.is_color else 0] += 1
            progress.advance()
        ctx.log(f"{counts[0]} gray page(s), {counts[1]} color page(s).")
