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

# One Web UI run: `python -m nmanga.web.worker <job.json>`; writes JSON lines to stdout.

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

from .events import EventSink
from .ops import PipelineCancelledError, run_pipeline
from .paths import is_image_name

__all__ = ("main",)


def _copy_pages(source: Path, target: Path) -> int:
    """Copy the uploaded pages into the run's working folder."""

    copied = 0
    if not source.is_dir():
        return copied
    for page in sorted(source.iterdir()):
        if page.is_file() and is_image_name(page.name):
            shutil.copy2(page, target / page.name)
            copied += 1
    return copied


def _publish(source: Path, target: Path) -> int:
    """Replace the workspace's output with the run's result."""

    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    published = 0
    for page in sorted(source.rglob("*")):
        if page.is_file() and is_image_name(page.name):
            relative = page.relative_to(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(page, destination)
            published += 1
    return published


def main(argv: list[str] | None = None) -> int:
    """Run one job file and report the result on stdout."""

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m nmanga.web.worker <job.json>\n")
        return 2

    job: dict[str, Any] = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    sink = EventSink(sys.stdout)
    work = Path(job["work"])
    output = work / "output"
    output.mkdir(parents=True, exist_ok=True)
    copied = _copy_pages(Path(job["upload"]), output)
    sink.emit("log", level="info", message=f"Loaded {copied} page(s)")

    try:
        run_pipeline(work, job["actions"], sink, cancel_file=Path(job["cancel_file"]))
    except PipelineCancelledError:
        sink.emit("state", state="cancelled")
        return 3
    except Exception as exc:
        sink.emit("error", message=f"{type(exc).__name__}: {exc}")
        return 1

    published = _publish(output, Path(job["out"]))
    sink.emit("done", files=published)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
