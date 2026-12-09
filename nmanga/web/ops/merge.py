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

# Merging two branches back into one folder.

from __future__ import annotations

import shutil
from pathlib import Path
from typing import ClassVar

from .base import MergeOp, OpContext, OpParams, list_pages

__all__ = ("MergeOpImpl",)


class MergeOpImpl(MergeOp):
    kind: ClassVar[str] = "merge"
    title: ClassVar[str] = "Merge"
    description: ClassVar[str] = "Combine two branches into one folder again."
    params: ClassVar[type[OpParams]] = OpParams

    def run_merge(self, sources: tuple[Path, Path], output: Path, params: OpParams, ctx: OpContext) -> None:
        output.mkdir(parents=True, exist_ok=True)
        merged: set[str] = set()
        total = sum(len(list_pages(source)) for source in sources)
        progress = ctx.progress("Merging", total)
        for source in sources:
            for page in list_pages(source):
                if page.name in merged:
                    ctx.log(f"{page.name} appears in both branches, keeping the first.", "warning")
                    progress.advance()
                    continue
                shutil.copy2(page, output / page.name)
                merged.add(page.name)
                progress.advance()
        ctx.log(f"Merged {len(merged)} page(s).")
