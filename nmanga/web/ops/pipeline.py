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

# Folder-in/folder-out orchestration: every action runs over `work/output` in order.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ...orchestrator import Actions, OrchestratorConfig, WorkerContext, build_target_volume
from ..events import EventSink, JsonTerminal
from .registry import parse_actions

if TYPE_CHECKING:
    from ...term import Console

__all__ = ("PipelineCancelledError", "run_pipeline")


class PipelineCancelledError(Exception):
    """The run was cancelled between two actions."""


def _normalize(action: Actions) -> Actions:
    """Point an action's folder fields at the one working folder."""

    changes: dict[str, Any] = {}
    if getattr(action, "base_path", None) is not None:
        changes["base_path"] = "output"
    if hasattr(action, "source_path"):
        changes["source_path"] = "output"
    return action.model_copy(update=changes) if changes else action


def run_pipeline(
    work: Path,
    raw: list[dict[str, Any]],
    sink: EventSink,
    *,
    cancel_file: Path | None = None,
) -> None:
    """
    Run the action chain over `work/output`.

    :param work: The run folder; `work/output` holds the pages
    :param raw: The client's action list
    :param sink: Where progress and log events go
    :param cancel_file: A file whose existence cancels the run between actions
    :raises PipelineCancelledError: If the cancel file appeared
    """

    actions = parse_actions(raw)
    output = work / "output"
    output.mkdir(parents=True, exist_ok=True)
    volume = build_target_volume(".", number=None)
    config = OrchestratorConfig(
        title="nmanga web",
        publisher="nmanga",
        credit="nmanga",
        email="nmanga@localhost",
        base_path=".",
        volumes=[volume],
        actions=actions,
    )
    terminal = JsonTerminal(sink)
    context = WorkerContext(
        root_dir=work,
        current_dir=output,
        terminal=cast("Console", terminal),
        toolsets={},
    )

    for index, action in enumerate(actions):
        if cancel_file is not None and cancel_file.exists():
            raise PipelineCancelledError
        normalized = _normalize(action)
        sink.emit("step", index=index, total=len(actions), kind=normalized.kind.value, state="started")
        normalized.run(context, volume, config)
        context.update_cwd(output)
        sink.emit("step", index=index, total=len(actions), kind=normalized.kind.value, state="finished")
