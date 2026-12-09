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

# Runs the steps over one folder of pages: prepass, then page by page.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..events import EventSink
from .base import FolderOp, OpContext, PixelOp, list_pages, load_page, write_page
from .registry import Step, parse_actions

__all__ = ("PipelineCancelledError", "run_pipeline")


class PipelineCancelledError(Exception):
    """The run was cancelled between pages or steps."""


def run_pipeline(
    work: Path,
    raw: Any,
    sink: EventSink,
    *,
    cancel_file: Path | None = None,
) -> None:
    """
    Run the steps over `work/output`, each step reading what the previous one wrote.

    :param work: The run folder; `work/output` holds the pages
    :param raw: The client's step list
    :param sink: Where progress and log events go
    :param cancel_file: A file whose existence cancels the run
    :raises PipelineCancelledError: If the cancel file appeared
    """

    steps = parse_actions(raw)
    folder = work / "output"
    folder.mkdir(parents=True, exist_ok=True)
    ctx = OpContext(sink=sink, cancel_file=cancel_file)

    for index, step in enumerate(steps):
        if ctx.cancelled():
            raise PipelineCancelledError
        sink.emit("step", index=index, total=len(steps), kind=step.kind, state="started")
        if isinstance(step.op, FolderOp):
            step.op.run(folder, step.params, ctx)
        elif isinstance(step.op, PixelOp):
            _run_pixel_op(step, folder, ctx)
        sink.emit("step", index=index, total=len(steps), kind=step.kind, state="finished")


def _run_pixel_op(step: Step, folder: Path, ctx: OpContext) -> None:
    pages = list_pages(folder)
    if not pages:
        ctx.log("No pages left to process.", "warning")
        return
    op = step.op
    if not isinstance(op, PixelOp):
        return
    op.validate(step.params)
    prepared = op.prepare(pages, step.params, ctx)
    progress = ctx.progress(type(op).title, len(pages))
    threads = min(step.params.threads, len(pages))

    def process(page: Path) -> str | None:
        if ctx.cancelled():
            return "cancelled"
        try:
            image = load_page(page)
            result = op.apply(page, image, step.params, prepared, ctx)
            write_page(page, result, folder)
        except Exception as exc:  # one bad page must not lose the rest
            ctx.log(f"{page.name}: {exc}", "warning")
            return page.name
        finally:
            progress.advance()
        return None

    failures: list[str] = []
    if threads <= 1:
        failures = [name for name in (process(page) for page in pages) if name and name != "cancelled"]
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            failures = [name for name in pool.map(process, pages) if name and name != "cancelled"]

    if ctx.cancelled():
        raise PipelineCancelledError
    if failures:
        ctx.log(f"{len(failures)} page(s) failed in this step.", "warning")
