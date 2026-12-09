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

# The ops the Web UI offers, and the one place they are turned into runnable steps.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import FolderOp, MergeOp, OpParams, PixelOp, SplitOp
from .colors import ColorDetectOp
from .encode import AvififyOp, JpegifyOp, JxlifyOp, PngifyOp, WebpifyOp
from .graph import Ops
from .image import DeblurOp, ForceGrayOp, PosterizeOp, RescaleOp
from .leveling import AutolevelOp, ManualLevelOp
from .merge import MergeOpImpl
from .optimize import OptimizeOp
from .spreads import SpreadJoinOp, SpreadSplitOp

__all__ = ("OPS", "OPS_TABLE", "Step", "action_catalog", "parse_actions")

Op = PixelOp | FolderOp | SplitOp | MergeOp

OPS: tuple[type[Op], ...] = (
    AutolevelOp,
    ManualLevelOp,
    PosterizeOp,
    DeblurOp,
    RescaleOp,
    ForceGrayOp,
    JpegifyOp,
    JxlifyOp,
    AvififyOp,
    WebpifyOp,
    PngifyOp,
    OptimizeOp,
    ColorDetectOp,
    MergeOpImpl,
    SpreadSplitOp,
    SpreadJoinOp,
)

_BY_KIND: dict[str, type[Op]] = {op.kind: op for op in OPS}
OPS_TABLE = Ops(_BY_KIND)


@dataclass(frozen=True, slots=True)
class Step:
    """One validated step: its op and its options."""

    op: Op
    params: OpParams

    @property
    def kind(self) -> str:
        return type(self.op).kind


def action_catalog() -> list[dict[str, Any]]:
    """
    Every op, with the JSON schema of its options.

    :return: One entry per op, in registration order
    """

    return [
        {
            "kind": op.kind,
            "title": op.title,
            "description": op.description,
            "schema": op.params.model_json_schema(),
            "inputs": OPS_TABLE.inputs(op.kind),
            "outputs": OPS_TABLE.outputs(op.kind),
            "ports": list(getattr(op, "ports", ())) or None,
        }
        for op in OPS
    ]


def _step(raw: Any) -> Step:
    if not isinstance(raw, dict):
        raise ValueError("each step must be an object")
    kind = str(raw.get("kind", ""))
    op_cls = _BY_KIND.get(kind)
    if op_cls is None:
        raise ValueError(f"unknown step {kind!r}")
    values = raw.get("values", {})
    if not isinstance(values, dict):
        raise ValueError(f"{kind}: values must be an object")
    try:
        params = op_cls.params.model_validate(values)
    except ValueError as exc:
        raise ValueError(f"{kind}: {exc}") from exc
    return Step(op=op_cls(), params=params)


def parse_actions(raw: Any) -> list[Step]:
    """
    Validate the client's step list.

    :param raw: The steps the client sent
    :return: The validated steps
    :raises ValueError: If a step is unknown or its options are invalid
    """

    if not isinstance(raw, list) or not raw:
        raise ValueError("the pipeline needs at least one step")
    return [_step(item) for item in raw]
