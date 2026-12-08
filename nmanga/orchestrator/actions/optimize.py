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

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field

from ... import file_handler
from ...common import default_cpu_threads
from ...optimizer import OptimizeSummary, is_optimizable, optimize_files
from ._base import ActionKind, BaseAction, ToolsKind, WorkerContext

if TYPE_CHECKING:
    from ..models import OrchestratorConfig, VolumeConfig

__all__ = ("ActionOptimize",)


class ActionOptimize(BaseAction):
    """
    Optimize all PNG and JPEG images in a volume without touching their pixels
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Optimize Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.OPTIMIZE] = Field(ActionKind.OPTIMIZE, title="Optimize Images Action")
    """The kind of action"""
    aggresive: bool = Field(False, title="Aggressive Mode")
    """
    Whether to spend more effort: PNG gets the lossless grayscale/bit-depth reductions at the
    highest oxipng preset, and a JPEG is re-encoded at quality 97 when that comes out smaller
    """
    limiter: str | None = Field(None, title="Limiter", examples=[".png", ".jpg"])
    """Limit the optimization to certain image types, e.g. .png"""
    level: int | None = Field(None, ge=0, le=6, title="oxipng Preset")
    """oxipng preset for PNG files, `None` picks one from the aggressive mode"""
    threads: int = Field(default_factory=default_cpu_threads, ge=1, title="Processing Threads")
    """The number of threads to use for processing"""

    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        if context.dry_run:
            context.terminal.info(f"- Aggressive Mode: {'Yes' if self.aggresive else 'No'}")
            context.terminal.info(f"- Limiter: {self.limiter if self.limiter else 'None'}")
            context.terminal.info(f"- Threads: {self.threads}")
            return

        if not context.current_dir.exists():
            context.terminal.warning(f"Current directory {context.current_dir} does not exist, skipping optimize.")
            return

        all_images = [img for img, _, _, _ in file_handler.collect_image_from_folder(context.current_dir)]
        if self.limiter:
            limiter = self.limiter.lower()
            all_images = [img for img in all_images if img.suffix.lower() == limiter]
        targets = [img for img in all_images if is_optimizable(img)]
        if not targets:
            context.terminal.warning(f"No PNG or JPEG images to optimize in {context.current_dir}, skipping.")
            return
        if len(targets) < len(all_images):
            context.terminal.info(f"Skipping {len(all_images) - len(targets)} images lukisan cannot optimize.")

        progress = context.terminal.make_progress()
        task = progress.add_task("Optimizing images...", finished_text="Optimized images", total=len(targets))

        context.terminal.info(f"Using {self.threads} CPU threads for processing.")
        summary = optimize_files(
            targets,
            threads=self.threads,
            aggressive=self.aggresive,
            level=self.level,
            on_optimized=lambda _: progress.advance(task),
        )

        context.terminal.stop_progress(progress, self._report(summary), skip_total=True)
        for failure in summary.failures:
            context.terminal.warning(f"Could not optimize {failure.path.name}: {failure.error}")

    def _report(self, summary: OptimizeSummary) -> str:
        """
        Describe what the batch achieved.

        :param summary: The batch totals
        :return: The message to log
        """

        message = f"Optimized {summary.optimized} of {summary.optimized + summary.unchanged} images"
        if summary.before > 0:
            message += f", saved {summary.saved / 1024:.2f} KB ({summary.saved_percent:.2f}%)"
        if summary.skipped > 0:
            message += f", skipped {summary.skipped} unsupported"
        return message

    def get_tools(self, orchestrator: "OrchestratorConfig"):
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        return {
            "lukisan": ToolsKind.PACKAGE,
        }
