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
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from PIL import Image
from pydantic import BaseModel, Field

from ...common import RegexCollection
from ...ogsov import detect_image_color, detect_image_color_ml
from ..dsl import Context
from ..rules import RuleModel

if TYPE_CHECKING:
    from ...ml.onnx_session import InferenceSessionWithScale
    from ...ml.torch_session import TorchRuntime
    from ...ml.umzi import UmziSession, UmziSessionPool
    from ...term import Console
    from ..models import OrchestratorConfig, SkipActionConfig, VolumeConfig


__all__ = (
    "ActionColorMixin",
    "ActionKind",
    "BaseAction",
    "OrchestratorInterruptError",
    "ThreadedResult",
    "ToolsKind",
    "WorkerContext",
)


class ThreadedResult(int, Enum):
    """
    Result of a threaded worker action.
    """

    IGNORED = 0
    """The image was ignored and not processed."""
    COPIED = 1
    """The image was copied without processing."""
    GRAYSCALED = 2
    """The image was converted to grayscale only."""
    PROCESSED = 3
    """The image was processed."""


class WorkerContext(Context):
    """The correct worker context for actions."""

    root_dir: Path
    """The root directory for the orchestrator."""
    current_dir: Path
    """The current working directory for the action."""
    terminal: "Console"
    """The terminal console for logging."""
    toolsets: dict[str, str]
    """The toolsets available for the action."""
    skip_action: SkipActionConfig | None = None
    """The skip action configuration, if any."""
    dry_run: bool = False
    """Run the action in dry run mode."""
    ml_model_session: ClassVar[
        dict[str, "InferenceSessionWithScale | TorchRuntime | UmziSession | UmziSessionPool"]
    ] = {}
    """The current running ML model sessions, stored as a class variable"""
    detected_colors: list[int] | None = None
    """The detected color pages in the volume, used for passing from color detection to other actions

    Only affected if the color detection action is in the action chain, otherwise it will be None
    """

    def __init__(
        self,
        *,
        root_dir: Path,
        current_dir: Path,
        terminal: "Console",
        toolsets: dict[str, str],
        skip_action: SkipActionConfig | None = None,
        dry_run: bool = False,
        **kwargs,
    ):
        kwargs.pop("ml_model_session", None)  # prevent passing ml_model_session in init
        super().__init__(**kwargs)
        self.root_dir = root_dir
        self.current_dir = current_dir
        self.terminal = terminal
        self.toolsets = toolsets
        self.skip_action = skip_action
        self.dry_run = dry_run

    def update_cwd(self, new_dir: Path) -> None:
        """Update the current working directory."""
        self.current_dir = new_dir

    def set_skip_action(self, skip_action: SkipActionConfig | None) -> None:
        """Set the skip action configuration."""
        self.skip_action = skip_action

    def push_detected_colors(self, page: int) -> None:
        """Push the detected color pages to the context."""
        if self.detected_colors is None:
            self.detected_colors = []
        if page not in self.detected_colors:
            self.detected_colors.append(page)


class OrchestratorInterruptError(Exception):
    """
    Signal raised by the interrupt action to stop the action chain early.

    The orchestrator runner catches this exception and decides whether to stop
    only the current volume action chain or the whole orchestrator run,
    based on :attr:`whole_chain`.
    """

    def __init__(self, whole_chain: bool = False):
        self.whole_chain = whole_chain
        """Whether the whole volume chain should be stopped, not just the current volume"""

        super().__init__("Action chain interrupted by user")


class ActionKind(str, Enum):
    """
    All supported action kinds.

    This list is incomplete and might expand in the future.
    """

    SHIFT_RENAME = "shift_rename"
    """Shift rename of a volume"""
    SPREADS = "spreads"
    """Spreads join a volume"""
    RENAME = "rename"
    """Rename all images in a volume, similar to `nmanga releases` command rename"""
    DENOISE = "denoise"
    """Denoise all images in a volume with `nmanga ort infer`"""
    UPSCALE = "upscale"
    """Upscale all images in a volume with `nmanga ort infer`"""
    RESCALE = "rescale"
    """Rescale all images in a volume with Pillow and cykooz.resizer"""
    AUTOLEVEL = "autolevel"
    """Auto level all images with Pillow"""
    LEVEL = "level"
    """Level all images with Pillow, use this if you want to provide single level values"""
    POSTERIZE = "posterize"
    """Posterize all images with imagemagick or Pillow"""
    OPTIMIZE = "optimize"
    """Optimize the PNG and JPEG images without touching their pixels"""
    TAGGING = "tagging"
    """Add metadata tags to the images with exiftool"""
    PACK = "pack"
    """Pack the volume into an archive"""
    MOVE_COLOR = "move_color"
    """Move the tagged color images to a separate folder"""
    COLOR_JPEGIFY = "color_jpegify"
    """Convert the color images to JPEG format with jixelli"""
    JPEGIFY = "jpegify"
    """Convert images to JPEG format with jixelli (jpegli)"""
    JXLIFY = "jxlify"
    """Convert images to JPEG XL format with jixelli (jixel)"""
    COLOR_DETECT = "color_detect"
    """Detect color pages with ML-based model or Pillow"""
    PAUSE = "pause"
    """Pause the action chain until the user confirms to continue"""
    INTERRUPT = "interrupt"
    """Interrupt the action chain"""
    CHANGE_CWD = "change_cwd"
    """Change the current working directory"""


class ToolsKind(str, Enum):
    """
    All supported tool kinds for actions.
    """

    BINARY = "binary"
    """The tool is an executable binary"""
    PACKAGE = "package"
    """The tool is a python package"""
    VAPOURSYNTH = "vapoursynth"
    """The tool is a vapoursynth plugins"""


class BaseAction(BaseModel, abc.ABC):
    """
    The base action model
    """

    conditions: RuleModel | None = Field(None, title="Conditions to run the action")
    """Run the action only if a certain condition is met"""

    supported_in_target_run: ClassVar[bool] = True
    """Whether this action can run with `orchestra run-target`

    Target runs have no volume metadata (chapters, spreads, color pages), so actions that
    rely on those cannot run in this mode.
    """

    @abc.abstractmethod
    def run(self, context: WorkerContext, volume: "VolumeConfig", orchestrator: "OrchestratorConfig") -> None:
        """
        Run the action on a volume

        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        """

        pass

    def get_tools(self, orchestrator: "OrchestratorConfig") -> dict[str, ToolsKind]:
        """
        Get the required tools for the action

        :param orchestrator: The orchestrator configuration
        :return: A dictionary of tool names and their kinds
        """

        return {}


class ActionColorMixin:
    """
    Mixin for actions that operate on color images,
    providing common utilities and context handling for color-related actions.
    """

    _page_re = RegexCollection.page_re()

    def page_number(self, path: Path) -> int | None:
        """
        Read the page number out of an image name.

        :param path: The image path
        :return: The page number, or `None` when the stem carries none
        """

        title_match = self._page_re.match(path.stem)
        if title_match is None:
            return None
        return int(title_match.group("a"))

    def is_color_page(
        self, path: Path, *, context: WorkerContext, volume: VolumeConfig, orchestrator: "OrchestratorConfig"
    ) -> tuple[int | None, bool]:
        """
        Determine if a given image file is a color page based on the volume's detected colors

        :param path: The path to the image file
        :param context: The worker context
        :param volume: The volume configuration
        :param orchestrator: The orchestrator configuration
        :return: tuple of page number (p01) and whether it is a color page, or (None, False)
                 if the page number cannot be determined
        """

        p01 = self.page_number(path)
        if p01 is None:
            return None, False

        if isinstance(volume.colors, list):
            return p01, p01 in volume.colors
        if isinstance(context.detected_colors, list):
            return p01, p01 in context.detected_colors

        # Use ML-based color detection when possible
        if orchestrator.metafields.color_model is not None:
            # Read bytes
            kernel = orchestrator.metafields.color_model.get_kernel()
            img_bytes = path.read_bytes()
            is_color = detect_image_color_ml(
                img_bytes, kernel=kernel, fast_method=orchestrator.metafields.color_model.fast
            ).is_color
            if is_color:
                context.push_detected_colors(p01)  # push for caching
            return p01, is_color

        # Fall back to normal
        img_data = Image.open(path)
        detected = detect_image_color(img_data)
        img_data.close()
        if detected.is_color:
            context.push_detected_colors(p01)  # push for caching
        return p01, detected.is_color
