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
from .ops.base import MANIFEST
from .ops.graph import run_graph
from .ops.pipeline import PipelineCancelledError
from .ops.registry import OPS_TABLE
from .paths import is_image_name

__all__ = ("main",)


def _copy_pages(source: Path, target: Path) -> int:
    """Copy the uploaded pages into the run's working folder."""

    copied = 0
    if not source.is_dir():
        return copied
    for page in sorted(source.iterdir()):
        if page.is_file() and page.name == MANIFEST:
            shutil.copy2(page, target / page.name)
            continue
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
        if page.name == MANIFEST:
            relative = page.relative_to(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(page, destination)
            continue
        if page.is_file() and is_image_name(page.name):
            relative = page.relative_to(source)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(page, destination)
            published += 1
    return published


def _publish_steps(source: Path, target: Path) -> None:
    """Copy the per-step snapshots out of the run folder so the UI can preview them."""

    if not source.is_dir():
        return
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    for step in sorted(source.iterdir()):
        if not step.is_dir():
            continue
        destination = target / step.name
        destination.mkdir(parents=True, exist_ok=True)
        for page in sorted(step.iterdir()):
            if page.is_file() and (is_image_name(page.name) or page.name == MANIFEST):
                shutil.copy2(page, destination / page.name)


def main(argv: list[str] | None = None) -> int:
    """Run one job file and report the result on stdout."""

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m nmanga.web.worker <job.json>\n")
        return 2

    job: dict[str, Any] = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    sink = EventSink(sys.stdout)
    work = Path(job["work"])
    out = Path(job["out"])
    volumes: list[dict[str, str]] = job.get("volumes") or [{"name": "", "path": job["upload"]}]
    color_model = job.get("color_model")
    steps = Path(job["steps"]) if job.get("steps") else None
    until = job.get("until") or None

    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for index, volume in enumerate(volumes):
        name = volume.get("name", "")
        label = name or "pages"
        if len(volumes) > 1:
            sink.emit("log", level="info", message=f"Volume {index + 1}/{len(volumes)}: {label}")
        base = work / f"vol{index}"
        staged = base / "input"
        staged.mkdir(parents=True, exist_ok=True)
        copied = _copy_pages(Path(volume["path"]), staged)
        sink.emit("log", level="info", message=f"Loaded {copied} page(s) from {label}")
        try:
            result = run_graph(
                base,
                job["graph"],
                OPS_TABLE,
                sink,
                cancel_file=Path(job["cancel_file"]),
                color_model=Path(color_model) if color_model else None,
                color_fast=bool(job.get("color_fast", True)),
                color_threads=int(job.get("color_threads", 4)),
                until=until,
            )
        except PipelineCancelledError:
            sink.emit("state", state="cancelled")
            return 3
        except Exception as exc:
            sink.emit("error", message=f"{type(exc).__name__}: {exc}")
            return 1
        total += _publish(result, out / name if name else out)
        if steps is not None:
            _publish_steps(base / "steps", steps / name if name else steps)

    sink.emit("done", files=total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
