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

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import gambaran
import lukisan
from pydantic import ConfigDict, Field, field_validator

from ... import file_handler, term
from ...autolevel import (
    PosterizePointMethod,
    analyze_gray_shades,
    npow2,
    posterize_image_by_bits,
)
from ...common import default_cpu_threads, lowest_or, threaded_worker
from ...encoder import open_image, save_image
from ...lazy import get_numpy
from ..common import SkipActionKind, SSIMULACRA2CheckConfig, perform_skip_action
from ._base import ActionColorMixin, ActionKind, BaseAction, ThreadedResult, ToolsKind, WorkerContext

if TYPE_CHECKING:
    from ..models import OrchestratorConfig, VolumeConfig

__all__ = ("ActionPosterize",)


def _detect_auto_bpc(img: gambaran.Image, threshold: float) -> int:
    """
    Detect the best bits per channel for posterization automatically.

    :param img: The image to analyze
    :return: The detected bits per channel
    """

    image = img.convert("L")  # Convert to grayscale for analysis
    results = analyze_gray_shades(image, threshold=threshold)

    num_shades = len(results)
    if len(results) <= 1:
        return 1  # If only 1 shade, return 1 bpc

    raw_bpc = math.ceil(math.log2(num_shades))
    bpc = npow2(raw_bpc)

    return bpc


def _runner_posterize_threaded(
    log_q: term.MessageOrInterface,
    img_path: Path,
    output_dir: Path,
    action: "ActionPosterize",
    is_color: bool = False,
    skip_action: SkipActionKind | None = None,
    ssimulacra2: SSIMULACRA2CheckConfig | None = None,
) -> ThreadedResult:
    cnsl = term.with_thread_queue(log_q)
    if skip_action is not None:
        perform_skip_action(img_path, output_dir, skip_action, cnsl)
        return ThreadedResult.COPIED if skip_action != SkipActionKind.IGNORE else ThreadedResult.IGNORED
    if is_color:
        perform_skip_action(img_path, output_dir, SkipActionKind.COPY, cnsl)
        return ThreadedResult.COPIED

    dest_path = output_dir / f"{img_path.stem}.png"
    if dest_path.exists():
        cnsl.warning(f"Skipping existing file: {dest_path}")
        return ThreadedResult.COPIED

    img = open_image(img_path).load()
    real_bpc = action.bpc
    if action.bpc == "auto":
        real_bpc = _detect_auto_bpc(img, threshold=action.threshold)

    if real_bpc == 8:  # If 8 bpc, no need to posterize, kinda useless
        perform_skip_action(img_path, output_dir, SkipActionKind.COPY, cnsl)
        return ThreadedResult.COPIED

    quant = posterize_image_by_bits(img, num_bits=cast(int, real_bpc), method=action.method)

    if ssimulacra2 is not None and ssimulacra2.enabled:
        np = get_numpy()
        ref_rgb = np.ascontiguousarray(img.convert("RGB", bit_depth=8), dtype=np.uint8)
        dist_rgb = np.ascontiguousarray(quant.convert("RGB", bit_depth=8), dtype=np.uint8)
        score = lukisan.ssimulacra2(ref_rgb, dist_rgb, img.width, img.height, format="rgb8")
        cnsl.log(f"SSIM score for {img_path.name}: {score}")

        # if score is lower than minimum, copy file
        if score < ssimulacra2.minimum:
            perform_skip_action(img_path, output_dir, SkipActionKind.COPY, cnsl)
            return ThreadedResult.COPIED

    save_image(quant, dest_path, "png")
    return ThreadedResult.PROCESSED


def _runner_posterize_threaded_star(
    args: tuple[
        term.MessageQueue,
        Path,
        Path,
        "ActionPosterize",
        bool,
        SkipActionKind | None,
        SSIMULACRA2CheckConfig | None,
    ],
) -> ThreadedResult:
    return _runner_posterize_threaded(*args)


class ActionPosterize(BaseAction, ActionColorMixin):
    """
    Action to posterize all images in a volume with goresan
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Posterize Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.POSTERIZE] = Field(ActionKind.POSTERIZE, title="Posterize Images Action")
    """The kind of action"""
    base_path: str = Field("posterized", title="Output Base Path")
    """The base path to save the posterized images to"""
    bpc: int | Literal["auto"] = Field(
        4,
        title="Bits Per Channel",
        examples=[1, 2, 4, 8, "auto"],
        description="The number of bitdepth to reduce the image to, or `auto` to detect it per image",
    )
    """The number of bitdepth to reduce the image to, or `auto` to detect it per image"""
    threshold: float = Field(0.01, ge=0.0, le=1.0, title="Threshold for Auto bitdepth")
    """The threshold to use when detecting bitdepth automatically"""
    ssimulacra2: SSIMULACRA2CheckConfig | None = Field(None, title="SSIMULACRA2 Check")
    """Do a SSIMULACRA2 check for the posterized images, ensuring they are not lossy"""
    mode: Literal["goresan"] = Field("goresan", title="The processor to use for posterizing")
    """
    The processor to use for posterizing:
    - goresan: Posterize in Rust (fast), the old `pillow` value is accepted as an alias
    """
    method: PosterizePointMethod = Field(PosterizePointMethod.LLOYD, title="Posterizing method to be used")
    """
    The method to use for posterizing
    - even: Evenly distribute the shades
    - lloyd: Use Lloyd-Max quantization to distribute the shades
    """
    threads: int = Field(default_factory=default_cpu_threads, ge=1, title="Processing Threads")
    """The number of threads to use for processing"""

    @field_validator("mode", mode="before")
    @classmethod
    def _check_mode(cls, value: str) -> str:
        """Accept the old `pillow` name, and refuse removed backends."""
        if value == "pillow":
            return "goresan"
        if value in ("magick", "vapoursynth"):
            raise ValueError(f"the {value} posterizer was removed; use `goresan`")
        return value

    @field_validator("bpc", mode="after")
    @classmethod
    def _check_bpc(cls, value: int | Literal["auto"]) -> int | Literal["auto"]:
        """
        Range check the numeric bit depth, and leave ``auto`` alone.

        The range cannot be expressed as `ge`/`le` on the field: those constraints would be
        applied to the ``"auto"`` literal as well, which raises a `TypeError` from inside
        pydantic and makes ``bpc: auto`` impossible to construct.
        """

        if value == "auto":
            return value
        if not 1 <= value <= 8:
            raise ValueError("bpc must be between 1 and 8, or 'auto'")
        return value

    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        # Prepare
        output_dir = context.root_dir / Path(self.base_path) / Path(volume.path)

        if context.dry_run:
            context.terminal.info(f"- Output Base Path: {self.base_path}")
            context.terminal.info(f"- Bits Per Channel: {self.bpc}")
            context.terminal.info(f"- Mode: {self.mode}")
            context.terminal.info(f"- Method: {self.method}")
            context.terminal.info(f"- Processing Threads: {self.threads}")
            context.update_cwd(output_dir)
            return

        output_dir.mkdir(parents=True, exist_ok=True)

        if not context.current_dir.exists():
            context.terminal.warning(f"Current directory {context.current_dir} does not exist, skipping posterize.")
            context.update_cwd(output_dir)  # We still need to update CWD
            return

        context.terminal.info(f"Processing {context.current_dir} with posterizer...")
        all_images = [img for img, _, _, _ in file_handler.collect_image_from_folder(context.current_dir)]
        total_images = len(all_images)
        all_images.sort(key=lambda x: x.stem)

        # Do pre-processing
        images_complete: list[tuple[Path, bool, SkipActionKind | None]] = []
        for image in all_images:
            is_skip_action = None

            pg_num, is_color = self.is_color_page(image, context=context, volume=volume, orchestrator=orchestrator)
            if pg_num is not None and context.skip_action is not None and pg_num in context.skip_action.pages:
                is_skip_action = context.skip_action.action

            images_complete.append((image, is_color, is_skip_action))

        results: list[ThreadedResult] = []
        progress = context.terminal.make_progress()
        task = progress.add_task("Posterizing images...", finished_text="Posterized images", total=total_images)
        context.terminal.info(f"Using {self.threads} CPU threads for processing.")
        with threaded_worker(context.terminal, lowest_or(self.threads, images_complete)) as (pool, log_q):
            for result in pool.imap_unordered(
                _runner_posterize_threaded_star,
                [
                    (log_q, image, output_dir, self, is_color, is_skip_action, self.ssimulacra2)
                    for image, is_color, is_skip_action in images_complete
                ],
            ):
                results.append(result)
                progress.update(task, advance=1)

        context.terminal.stop_progress(progress, f"Posterized {total_images} images in {context.current_dir}")
        posterized_count = sum(1 for result in results if result == ThreadedResult.PROCESSED)
        copied_count = sum(1 for result in results if result == ThreadedResult.COPIED)
        ignored_count = sum(1 for result in results if result == ThreadedResult.IGNORED)
        if copied_count > 0:
            context.terminal.info(f" Copied {copied_count} images without posterizing.")
        if posterized_count > 0:
            context.terminal.info(f" Posterized {posterized_count} images.")
        if ignored_count > 0:
            context.terminal.info(f" Ignored {ignored_count} images.")

        # Update CWD
        context.update_cwd(output_dir)

    def get_tools(self, orchestrator: "OrchestratorConfig"):
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        if self.ssimulacra2 is not None and self.ssimulacra2.enabled:
            return {"lukisan": ToolsKind.PACKAGE, "numpy": ToolsKind.PACKAGE}

        return {}
