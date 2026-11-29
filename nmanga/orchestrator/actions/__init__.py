"""
nmanga.orchestrator.actions
~~~~~~~~~~~~~~~~~~~~~~~~~~~
This module contains all action implementations for the nmanga orchestrator.

:copyright: (c) 2022-present noaione
:license: MIT, see LICENSE for more details.
"""

from typing import Annotated, TypeAlias

from pydantic import Field

from ._base import *
from .colors import *
from .leveling import *
from .ml import *
from .optimize import *
from .pack import *
from .posterize import *
from .renamer import *
from .rescale import *
from .spreads import *
from .tagging import *
from .utils import *

__all__ = (
    "ActionAutolevel",
    "ActionChangeCwd",
    "ActionColorDetect",
    "ActionColorJpegify",
    "ActionColorMixin",
    "ActionDenoise",
    "ActionInterrupt",
    "ActionJpegify",
    "ActionJxlify",
    "ActionKind",
    "ActionLevel",
    "ActionMoveColor",
    "ActionOptimize",
    "ActionPack",
    "ActionPause",
    "ActionPosterize",
    "ActionRename",
    "ActionRescale",
    "ActionShiftName",
    "ActionSpreads",
    "ActionTagging",
    "ActionUpscale",
    "Actions",
    "BaseAction",
    "OrchestratorInterruptError",
    "RescaleTarget",
    "ThreadedResult",
    "ToolsKind",
    "WorkerContext",
)

ActionType: TypeAlias = (  # ruff: ignore[non-empty-init-module]
    ActionShiftName
    | ActionSpreads
    | ActionRename
    | ActionDenoise
    | ActionUpscale
    | ActionRescale
    | ActionAutolevel
    | ActionLevel
    | ActionPosterize
    | ActionOptimize
    | ActionTagging
    | ActionMoveColor
    | ActionColorJpegify
    | ActionJpegify
    | ActionJxlify
    | ActionColorDetect
    | ActionPack
    | ActionPause
    | ActionInterrupt
    | ActionChangeCwd
)
Actions = Annotated[ActionType, Field(discriminator="kind", description="The collection of all supported actions.")]  # ruff: ignore[non-empty-init-module]
"""
The list of all supported actions.
"""
