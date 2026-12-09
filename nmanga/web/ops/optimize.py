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

# Lossless optimization: the one op that rewrites files instead of pixels.

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pydantic import Field

from ...optimizer import optimize_files
from .base import FolderOp, OpContext, OpParams, list_pages

__all__ = ("OptimizeOp",)


class OptimizeParams(OpParams):
    aggressive: bool = Field(False, title="Aggressive")
    """Spend more effort, and allow a lossy JPEG re-encode when it wins."""

    level: int | None = Field(None, ge=0, le=6, title="oxipng preset")
    """PNG preset; unset picks one from the aggressive flag."""


class OptimizeOp(FolderOp):
    kind: ClassVar[str] = "optimize"
    title: ClassVar[str] = "Optimize"
    description: ClassVar[str] = "Rewrite each file smaller without changing its pixels."
    params: ClassVar[type[OptimizeParams]] = OptimizeParams

    def run(self, folder: Path, params: OptimizeParams, ctx: OpContext) -> None:
        pages = list_pages(folder)
        progress = ctx.progress("Optimizing", len(pages))
        summary = optimize_files(
            pages,
            threads=params.threads,
            aggressive=params.aggressive,
            level=params.level,
            on_optimized=lambda _: progress.advance(),
        )
        message = f"Optimized {summary.optimized} of {summary.optimized + summary.unchanged} files"
        if summary.saved > 0:
            message += f", saved {summary.saved / 1024:.2f} KB ({summary.saved_percent:.2f}%)"
        if summary.skipped:
            message += f", skipped {summary.skipped}"
        ctx.log(message)
        for failure in summary.failures:
            ctx.log(f"Could not optimize {failure.path.name}: {failure.error}", "warning")
