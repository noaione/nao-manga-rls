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

import abc
import re
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field

from ... import file_handler
from ...common import AsyncImageWriter, default_cpu_threads
from ...encoder import encode_jpeg_bytes, encode_jxl_bytes, jxl_threads_per_page, load_image
from ...ogsov import DetectedColor, detect_image_color_ml_bulk
from ..common import ColorDetectionKind, SkipActionKind, perform_skip_action
from ._base import ActionColorMixin, ActionKind, BaseAction, ToolsKind, WorkerContext

if TYPE_CHECKING:
    import gambaran

    from ...ogsov import MangaColorInference
    from ..models import OrchestratorConfig, VolumeConfig

__all__ = (
    "ActionColorDetect",
    "ActionColorJpegify",
    "ActionJpegify",
    "ActionJxlify",
    "ActionMoveColor",
)


def _page_images(directory: Path, page_re: re.Pattern[str]) -> list[tuple[Path, int]]:
    """
    Collect the images whose stem carries a page number, with that number.

    :param directory: The directory to read
    :param page_re: The page number regex
    :return: A list of image paths and their page numbers
    """

    pages: list[tuple[Path, int]] = []
    for img_path, _, _, _ in file_handler.collect_image_from_folder(directory):
        title_match = page_re.match(img_path.stem)
        if title_match is not None:
            pages.append((img_path, int(title_match.group("a"))))
    return pages


def _iter_ml_color_pages(
    pages: Sequence[tuple[Path, int]],
    *,
    kernel: "MangaColorInference",
    fast_method: bool,
    threads: int,
) -> Iterator[tuple[int, DetectedColor]]:
    """
    Classify `pages` with the Python ML kernel, `threads` pages at a time.

    Pages come back in completion order and carry their own source path, so the page
    number is looked up by name instead of by position.

    :param pages: The images to classify and their page numbers
    :param kernel: The color detection kernel to share between the workers
    :param fast_method: Whether to use the kernel's fast algorithm
    :param threads: How many pages to classify at once
    :return: An iterator of the page number and detection result
    """

    page_by_name = {path.name: page for path, page in pages}
    for img_path, detected in detect_image_color_ml_bulk(
        [path for path, _ in pages], kernel=kernel, fast_method=fast_method, threads=threads
    ):
        yield page_by_name[img_path.name], detected


def _known_color_pages(volume: "VolumeConfig", context: WorkerContext) -> set[int] | None:
    """
    The color pages already decided for a volume, or `None` when they need detecting.

    :param volume: The volume configuration
    :param context: The worker context
    :return: The page numbers, or `None` when no earlier step decided them
    """

    if isinstance(volume.colors, list):
        return set(volume.colors)
    if isinstance(context.detected_colors, list):
        return set(context.detected_colors)
    return None


def _move_color_page(img_file: Path, output_dir: Path, context: WorkerContext) -> bool:
    """
    Move one page into `output_dir`, refusing to overwrite it.

    :param img_file: The page to move
    :param output_dir: The directory to move it into
    :param context: The worker context
    :return: Whether the page was moved
    """

    dest_path = output_dir / img_file.name
    if dest_path.exists():
        context.terminal.warning(f"Skipping existing file: {dest_path}")
        return False
    shutil.move(img_file, dest_path)
    return True


def _color_kernel_tools(orchestrator: "OrchestratorConfig") -> dict[str, ToolsKind]:
    """
    The packages the configured color detection kernel imports.

    Only the python kernels need anything beyond numpy: OGSOV runs torch, OGSOX runs ONNX
    Runtime. A pack is run by goresan, which is always installed, and a volume that lists its
    color pages needs neither.

    :param orchestrator: The orchestrator configuration
    :return: A dictionary of package names and their kinds
    """

    color_model = orchestrator.metafields.color_model
    if color_model is None or color_model.model is not None:
        return {}
    if color_model.kind == ColorDetectionKind.OGSOX:
        return {
            "onnxruntime": ToolsKind.PACKAGE,
            "numpy": ToolsKind.PACKAGE,
        }
    return {
        "numpy": ToolsKind.PACKAGE,
        "torch": ToolsKind.PACKAGE,
    }


class ActionMoveColor(BaseAction, ActionColorMixin):
    """
    Action to move the tagged color images to a separate folder

    Everything would be derived from the main config so they are not included here.
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Move Color Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.MOVE_COLOR] = Field(ActionKind.MOVE_COLOR, title="Move Color Images Action")
    """The kind of action"""
    base_path: str = Field("colors", title="Output Base Path")
    """The base path to save the color images to"""

    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        if context.dry_run:
            context.terminal.info(f"- Base path: {self.base_path}")
            if isinstance(volume.colors, list):
                context.terminal.info(f"- Total {len(volume.colors)} would be moved.")
            else:
                context.terminal.info("- Color pages would be detected on the fly")
            return

        output_dir = context.root_dir / Path(self.base_path) / Path(volume.path)
        output_dir.mkdir(parents=True, exist_ok=True)

        moved_count = 0
        progress = context.terminal.make_progress()
        task = progress.add_task("Moving color images...", finished_text="Moved color images", total=None)
        for img_file, _, total_img, _ in file_handler.collect_image_from_folder(context.current_dir):
            pg_num, is_color = self.is_color_page(img_file, context=context, volume=volume, orchestrator=orchestrator)
            if is_color and pg_num is not None and _move_color_page(img_file, output_dir, context):
                moved_count += 1
            progress.update(task, advance=1, total=total_img)

        context.terminal.stop_progress(progress, f"Moved {moved_count} color images to {output_dir}", skip_total=True)

    def get_tools(self, orchestrator: "OrchestratorConfig"):
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        return _color_kernel_tools(orchestrator)


@dataclass(frozen=True)
class ColorEncoding:
    """The output format of a color conversion action."""

    extension: str
    """The output extension, including the leading dot"""
    name: str
    """The format name used in progress messages"""
    encode: Callable[[gambaran.Image], bytes]
    """Encode one loaded page into the output bytes"""


class ActionColorConvert(BaseAction, ActionColorMixin, abc.ABC):
    """
    Shared implementation for the actions that re-encode images into another format.
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Color Conversion Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    base_path: str | None = Field(None, title="Output Base Path")
    """The base path to save the converted images to, this would use the last used base path if not provided"""
    color_only: bool = Field(False, title="Color Pages Only")
    """Only convert the pages detected as color, otherwise every image in the source path is converted"""
    source_path: str = Field("colors", title="Source Path")
    """The source path to look for images to convert"""
    threads: int = Field(default_factory=default_cpu_threads, ge=1, title="Processing Threads")
    """The number of threads to use for processing"""

    @abc.abstractmethod
    def build_encoding(self, page_count: int = 0) -> ColorEncoding:
        """
        The output format and encoder of the action.

        :param page_count: How many pages are going to be encoded, `0` when they are not counted yet
        :return: The encoding every page is written with
        """

    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        if context.dry_run:
            encoding = self.build_encoding()
            context.terminal.info(f"- Source path: {self.source_path}")
            if self.base_path is not None:
                context.terminal.info(f"- Output base path: {self.base_path}")
            context.terminal.info(f"- Color pages only: {'Yes' if self.color_only else 'No'}")
            if not self.color_only:
                context.terminal.info(f"- Every image would be converted to {encoding.name}.")
            elif isinstance(volume.colors, list):
                context.terminal.info(f"- Total {len(volume.colors)} would be converted to {encoding.name}.")
            else:
                context.terminal.info("- Color pages would be detected on the fly")
            return

        output_dir = context.current_dir
        if self.base_path is not None:
            output_dir = context.root_dir / Path(self.base_path) / Path(volume.path)
            output_dir.mkdir(parents=True, exist_ok=True)
        source_dir = context.root_dir / Path(self.source_path) / Path(volume.path)
        if not source_dir.exists():
            context.terminal.warning(f"Source path {source_dir} does not exist or is not a directory, skipping...")
            return
        if not source_dir.is_dir():
            raise RuntimeError("Source path does not exist or is not a directory.")

        image_candidates: list[tuple[Path, SkipActionKind | None]] = []
        for img_path, _, _, _ in file_handler.collect_image_from_folder(source_dir):
            if self.color_only:
                pg_num, is_color = self.is_color_page(
                    img_path, context=context, volume=volume, orchestrator=orchestrator
                )
                if not is_color or pg_num is None:
                    continue
            else:
                pg_num = self.page_number(img_path)

            skip_action = None
            if pg_num is not None and context.skip_action is not None and pg_num in context.skip_action.pages:
                skip_action = context.skip_action.action
            image_candidates.append((img_path, skip_action))

        if not image_candidates:
            kind = "color images" if self.color_only else "images"
            context.terminal.warning(f"No {kind} found in {source_dir}, skipping...")
            return

        total_images = len(image_candidates)
        encoding = self.build_encoding(total_images)

        converted_count = 0
        copied_count = 0
        ignored_count = 0

        progress = context.terminal.make_progress()
        task = progress.add_task(
            f"Converting images to {encoding.name}...",
            finished_text=f"Converted images to {encoding.name}",
            total=total_images,
        )
        context.terminal.info(f"Using {self.threads} CPU threads for processing.")
        with AsyncImageWriter(
            workers=self.threads, encode=encoding.encode, on_written=partial(progress.advance, task)
        ) as writer:
            for img_path, skip_action in image_candidates:
                if skip_action is not None:
                    perform_skip_action(img_path, output_dir, skip_action, context.terminal)
                    if skip_action == SkipActionKind.IGNORE:
                        ignored_count += 1
                    else:
                        copied_count += 1
                    progress.update(task, advance=1)
                    continue

                dest_path = output_dir / f"{img_path.stem}{encoding.extension}"
                if dest_path.exists():
                    context.terminal.warning(f"Skipping existing file: {dest_path}")
                    copied_count += 1
                    progress.update(task, advance=1)
                    continue

                writer.submit(load_image(img_path), dest_path)
                converted_count += 1

        context.terminal.stop_progress(progress, f"Converted {total_images} images to {encoding.name}.")
        if copied_count > 0:
            context.terminal.info(f" Copied {copied_count} images without converting.")
        if converted_count > 0:
            context.terminal.info(f" Converted {converted_count} images to {encoding.name}.")
        if ignored_count > 0:
            context.terminal.info(f" Ignored {ignored_count} images.")

    def get_tools(self, orchestrator: "OrchestratorConfig"):
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        return {
            "lukisan": ToolsKind.PACKAGE,
            **_color_kernel_tools(orchestrator),
        }


class ActionJpegBase(ActionColorConvert):
    """
    Shared JPEG encoding for the jpegify actions.
    """

    quality: int = Field(95, ge=1, le=100, title="JPEG Quality")
    """The quality of the output JPEG images"""
    progressive_search: bool = Field(False, title="Progressive Scan Search")
    """Search the progressive scan scripts and keep the smallest output, slower to encode"""

    def build_encoding(self, page_count: int = 0) -> ColorEncoding:
        """
        Encode the pages with jpegli.

        :param page_count: How many pages are going to be encoded, unused here
        :return: The JPEG encoding
        """

        return ColorEncoding(
            extension=".jpg",
            name="JPEG",
            encode=partial(encode_jpeg_bytes, quality=self.quality, progressive_search=self.progressive_search),
        )


class ActionJpegify(ActionJpegBase):
    """
    Action to convert images to JPEG format with jpegli
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Jpegify Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.JPEGIFY] = Field(ActionKind.JPEGIFY, title="Jpegify Images Action")
    """The kind of action"""


class ActionColorJpegify(ActionJpegBase):
    """
    Action to convert the color images to JPEG format with jpegli
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Jpegify Color Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.COLOR_JPEGIFY] = Field(ActionKind.COLOR_JPEGIFY, title="Jpegify Color Images Action")
    """The kind of action"""
    color_only: bool = Field(True, title="Color Pages Only")
    """Only convert the pages detected as color"""


class ActionJxlify(ActionColorConvert):
    """
    Action to convert color images to JPEG XL format with jixel
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Jxlify Color Images Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.JXLIFY] = Field(ActionKind.JXLIFY, title="Jxlify Color Images Action")
    """The kind of action"""
    quality: int | None = Field(None, ge=1, le=100, title="JPEG XL Quality")
    """The libjpeg-style quality of the output images, takes priority over `distance`"""
    distance: float = Field(1.0, ge=0.0, le=25.0, title="JPEG XL Distance")
    """The butteraugli distance, a distance of 0 encodes losslessly"""
    effort: int = Field(9, ge=1, le=10, title="Encoder Effort")
    """How much work the encoder may spend, higher values give smaller output at the same quality"""

    def build_encoding(self, page_count: int = 0) -> ColorEncoding:
        """
        Encode the pages with jixel.

        :param page_count: How many pages are going to be encoded
        :return: The JPEG XL encoding
        """

        return ColorEncoding(
            extension=".jxl",
            name="JPEG XL",
            encode=partial(
                encode_jxl_bytes,
                quality=self.quality,
                distance=self.distance,
                effort=self.effort,
                threads=jxl_threads_per_page(self.threads, page_count),
            ),
        )


class ActionColorDetect(BaseAction, ActionColorMixin):
    """
    Action to detect color pages in the volume and store the result in the context for later actions to use
    """

    model_config = ConfigDict(
        title="nmanga Orchestrator - Detect Color Pages Action",
        strict=True,
        extra="forbid",
        validate_default=True,
    )

    kind: Literal[ActionKind.COLOR_DETECT] = Field(ActionKind.COLOR_DETECT, title="Detect Color Pages Action")
    """The kind of action"""
    threads: int = Field(default_factory=default_cpu_threads, ge=1, title="Processing Threads")
    """How many pages are worked on at once"""

    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        if context.dry_run:
            context.terminal.info(f"- Processing Threads: {self.threads}")
            if volume.colors == "auto":
                context.terminal.info("- Detect color pages automatically")
                context.terminal.info(f"- Color model path: {orchestrator.metafields.color_model}")
            elif isinstance(volume.colors, list) and volume.colors:
                context.terminal.info(f"- Has color page information from config: {sorted(volume.colors)}")
            else:
                context.terminal.info("- No color page information from config, would detect automatically")
            return

        if isinstance(volume.colors, list):
            for page in volume.colors:
                context.push_detected_colors(page)
            context.terminal.info(f"Volume has color page information from config: {sorted(volume.colors)}")
            return

        context.terminal.info(f"Detecting color pages in {context.current_dir}...")
        progress = context.terminal.make_progress()
        task = progress.add_task("Detecting color...", finished_text="Detected pages", total=None)

        color_model = orchestrator.metafields.color_model
        if color_model is not None and not isinstance(context.detected_colors, list):
            pages = _page_images(context.current_dir, self._page_re)
            context.terminal.info(f"Using {self.threads} CPU threads for processing.")
            for page, detected in _iter_ml_color_pages(
                pages,
                kernel=color_model.get_kernel(),
                fast_method=color_model.fast,
                threads=self.threads,
            ):
                if detected.is_color:
                    context.push_detected_colors(page)
                progress.update(task, advance=1, total=len(pages))
        else:
            for img_path, _, total_file, _ in file_handler.collect_image_from_folder(context.current_dir):
                pg_num, is_color = self.is_color_page(
                    img_path, context=context, volume=volume, orchestrator=orchestrator
                )
                if pg_num is not None and is_color:
                    context.push_detected_colors(pg_num)
                progress.update(task, advance=1, total=total_file)

        # An empty verdict is still a verdict: a later action must not classify the volume again.
        if context.detected_colors is None:
            context.detected_colors = []

        context.terminal.stop_progress(
            progress, f"Detected {len(context.detected_colors) if context.detected_colors else 0} color pages."
        )

        if context.detected_colors:
            context.terminal.info(f"Detected color pages: {sorted(context.detected_colors)}")

    def get_tools(self, orchestrator: "OrchestratorConfig"):
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        return _color_kernel_tools(orchestrator)
