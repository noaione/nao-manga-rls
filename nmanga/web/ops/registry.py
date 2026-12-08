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

# What the Web UI may run: the action catalog and client input validation.

from __future__ import annotations

from typing import Any, get_args

from pydantic import TypeAdapter

from ...orchestrator import Actions
from ...orchestrator.actions import ActionKind, ActionType

__all__ = ("HIDDEN_KINDS", "action_catalog", "parse_actions")

HIDDEN_KINDS = frozenset({
    ActionKind.MOVE_COLOR,
    ActionKind.COLOR_JPEGIFY,
    ActionKind.COLOR_DETECT,
    ActionKind.PACK,
    ActionKind.PAUSE,
    ActionKind.INTERRUPT,
    ActionKind.CHANGE_CWD,
})
"""Actions that need more than a page folder, or have no image-out result."""


def action_catalog() -> list[dict[str, Any]]:
    """
    The actions the Web UI can chain, with the form schema of each.

    :return: One entry per usable action
    """

    catalog: list[dict[str, Any]] = []
    for action_cls in get_args(ActionType):
        kind = action_cls.model_fields["kind"].default
        if not isinstance(kind, ActionKind) or kind in HIDDEN_KINDS or not action_cls.supported_in_target_run:
            continue
        summary = (action_cls.__doc__ or "").strip().splitlines()
        catalog.append({
            "kind": kind.value,
            "title": action_cls.model_config.get("title") or kind.value.replace("_", " ").title(),
            "description": summary[0] if summary else "",
            "schema": TypeAdapter(action_cls).json_schema(),
        })
    return sorted(catalog, key=lambda entry: str(entry["kind"]))


def parse_actions(raw: list[dict[str, Any]]) -> list[Actions]:
    """
    Validate the client's action list.

    :param raw: The action objects the client sent
    :return: The parsed actions
    :raises ValueError: If an action is unknown or cannot run on a bare folder
    """

    adapter: TypeAdapter[Actions] = TypeAdapter(Actions)
    actions: list[Actions] = []
    for item in raw:
        action = adapter.validate_python(item)
        if not action.supported_in_target_run or action.kind in HIDDEN_KINDS:
            raise ValueError(f"{action.kind.value} cannot run in the Web UI")
        actions.append(action)
    if not actions:
        raise ValueError("the pipeline needs at least one action")
    return actions
