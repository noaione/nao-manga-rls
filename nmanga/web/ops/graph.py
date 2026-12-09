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

# The node graph: parsing, layout and execution.
#
# Every edge owns a folder. A node reads the folder of the edge feeding each of its inputs and
# writes fresh folders for its outputs, so a split really branches and a merge really joins.

from __future__ import annotations

import os
import shutil
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import (
    FolderOp,
    MergeOp,
    OpContext,
    PixelOp,
    SplitOp,
    copy_pages,
    list_pages,
    load_page,
    write_page,
)

__all__ = (
    "SINK",
    "SOURCE",
    "Graph",
    "GraphEdge",
    "GraphNode",
    "Ops",
    "default_graph",
    "layout",
    "parse_graph",
    "run_graph",
)

SOURCE = "source"
SINK = "output"


@dataclass(frozen=True, slots=True)
class GraphNode:
    id: str
    kind: str
    values: dict[str, Any] = field(default_factory=dict)
    x: float | None = None
    y: float | None = None
    disabled: bool = False


@dataclass(frozen=True, slots=True)
class GraphEdge:
    src: str
    src_port: int
    dst: str
    dst_port: int


@dataclass(frozen=True, slots=True)
class Graph:
    nodes: dict[str, GraphNode]
    edges: tuple[GraphEdge, ...]

    def inputs(self, node_id: str) -> list[GraphEdge]:
        return sorted((edge for edge in self.edges if edge.dst == node_id), key=lambda edge: edge.dst_port)

    def outputs(self, node_id: str) -> list[GraphEdge]:
        return sorted((edge for edge in self.edges if edge.src == node_id), key=lambda edge: edge.src_port)


@dataclass(frozen=True, slots=True)
class Ops:
    """The op classes a graph may use, keyed by kind."""

    table: dict[str, type[PixelOp] | type[FolderOp] | type[SplitOp] | type[MergeOp]]

    def inputs(self, kind: str) -> int:
        if kind in (SOURCE,):
            return 0
        if kind == SINK:
            return 1
        cls = self.table[kind]
        return 2 if issubclass(cls, MergeOp) else 1

    def outputs(self, kind: str) -> int:
        if kind == SINK:
            return 0
        if kind == SOURCE:
            return 1
        cls = self.table[kind]
        return 2 if issubclass(cls, SplitOp) else 1


def default_graph(ops: Ops) -> dict[str, Any]:
    """A graph that just passes the pages through."""

    return {
        "nodes": [{"id": SOURCE, "kind": SOURCE}, {"id": SINK, "kind": SINK}],
        "edges": [{"src": SOURCE, "src_port": 0, "dst": SINK, "dst_port": 0}],
    }


def linear_graph(steps: list[dict[str, Any]], ops: Ops) -> dict[str, Any]:
    """Turn a legacy list of steps into a straight chain."""

    if not steps:
        return default_graph(ops)
    nodes: list[dict[str, Any]] = [{"id": SOURCE, "kind": SOURCE}]
    edges: list[dict[str, Any]] = []
    previous = SOURCE
    for index, step in enumerate(steps):
        node_id = f"n{index + 1}"
        nodes.append({"id": node_id, "kind": step.get("kind"), "values": step.get("values", {})})
        edges.append({"src": previous, "src_port": 0, "dst": node_id, "dst_port": 0})
        previous = node_id
    nodes.append({"id": SINK, "kind": SINK})
    edges.append({"src": previous, "src_port": 0, "dst": SINK, "dst_port": 0})
    return {"nodes": nodes, "edges": edges}


def parse_graph(raw: Any, ops: Ops, *, strict: bool = True) -> Graph:
    """
    Validate a client graph.

    :param raw: The graph the client sent
    :param ops: The ops it may use
    :param strict: Whether every port must be connected
    :return: The parsed graph
    :raises ValueError: If the graph is malformed, cyclic or incomplete
    """

    if not isinstance(raw, dict):
        raise ValueError("the graph must be an object")
    raw_nodes = raw.get("nodes")
    raw_edges = raw.get("edges", [])
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("the graph needs nodes")
    if not isinstance(raw_edges, list):
        raise ValueError("edges must be a list")

    nodes: dict[str, GraphNode] = {}
    for entry in raw_nodes:
        if not isinstance(entry, dict):
            raise ValueError("each node must be an object")
        node_id = str(entry.get("id", ""))
        kind = str(entry.get("kind", ""))
        if not node_id or node_id in nodes:
            raise ValueError(f"bad node id {node_id!r}")
        if kind not in (SOURCE, SINK) and kind not in ops.table:
            raise ValueError(f"unknown node kind {kind!r}")
        values = entry.get("values") or {}
        if not isinstance(values, dict):
            raise ValueError(f"{node_id}: values must be an object")
        position = _position(entry)
        nodes[node_id] = GraphNode(node_id, kind, values, *position, disabled=bool(entry.get("disabled", False)))

    sources = [node for node in nodes.values() if node.kind == SOURCE]
    sinks = [node for node in nodes.values() if node.kind == SINK]
    if len(sources) != 1:
        raise ValueError("the graph needs exactly one input node")
    if len(sinks) != 1:
        raise ValueError("the graph needs exactly one output node")

    edges: list[GraphEdge] = []
    used_inputs: set[tuple[str, int]] = set()
    used_outputs: set[tuple[str, int]] = set()
    # An output port may feed several inputs (a branch reads the same pages twice); an input
    # port still accepts exactly one edge.
    for entry in raw_edges:
        if not isinstance(entry, dict):
            raise ValueError("each edge must be an object")
        src = str(entry.get("src", ""))
        dst = str(entry.get("dst", ""))
        src_port = int(entry.get("src_port", 0))
        dst_port = int(entry.get("dst_port", 0))
        if src not in nodes or dst not in nodes:
            raise ValueError("an edge points at a missing node")
        if not 0 <= src_port < ops.outputs(nodes[src].kind):
            raise ValueError(f"{src} has no output {src_port}")
        if not 0 <= dst_port < ops.inputs(nodes[dst].kind):
            raise ValueError(f"{dst} has no input {dst_port}")
        if (dst, dst_port) in used_inputs:
            raise ValueError(f"{dst} input {dst_port} is already connected")
        used_outputs.add((src, src_port))
        used_inputs.add((dst, dst_port))
        edges.append(GraphEdge(src, src_port, dst, dst_port))

    graph = Graph(nodes, tuple(edges))
    if strict:
        for node in nodes.values():
            for port in range(ops.inputs(node.kind)):
                if (node.id, port) not in used_inputs:
                    raise ValueError(f"{node.id} input {port} is not connected")
            for port in range(ops.outputs(node.kind)):
                if (node.id, port) not in used_outputs:
                    raise ValueError(f"{node.id} output {port} is not connected")

    _order(graph, ops)
    return graph


def _position(entry: dict[str, Any]) -> tuple[float | None, float | None]:
    x = entry.get("x")
    y = entry.get("y")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return float(x), float(y)
    return None, None


def _order(graph: Graph, ops: Ops) -> list[str]:
    incoming = {node_id: 0 for node_id in graph.nodes}
    for edge in graph.edges:
        incoming[edge.dst] += 1
    ready = deque(sorted(node_id for node_id, count in incoming.items() if count == 0))
    order: list[str] = []
    while ready:
        node_id = ready.popleft()
        order.append(node_id)
        for edge in graph.outputs(node_id):
            incoming[edge.dst] -= 1
            if incoming[edge.dst] == 0:
                ready.append(edge.dst)
    if len(order) != len(graph.nodes):
        raise ValueError("the graph has a cycle")
    return order


def layout(graph: Graph, ops: Ops) -> dict[str, tuple[int, int]]:
    """
    Column and row per node, from the longest path to it.

    :param graph: The graph
    :param ops: The op table
    :return: `(column, row)` per node id
    """

    depth: dict[str, int] = {SOURCE: 0}
    for node_id in _order(graph, ops):
        if node_id == SOURCE:
            continue
        parents = graph.inputs(node_id)
        depth[node_id] = 1 + max((depth.get(edge.src, 0) for edge in parents), default=0)

    columns: dict[int, list[str]] = defaultdict(list)
    for node_id in _order(graph, ops):
        columns[depth[node_id]].append(node_id)
    positions: dict[str, tuple[int, int]] = {}
    for column, members in columns.items():
        for row, node_id in enumerate(members):
            positions[node_id] = (column, row)
    return positions


def run_graph(
    work: Path,
    raw: Any,
    ops: Ops,
    sink: Any,
    *,
    cancel_file: Path | None = None,
    color_model: Path | None = None,
    color_fast: bool = True,
    color_threads: int = 4,
    until: str | None = None,
) -> Path:
    """
    Run a graph over `work/input` and return the folder the output node reads.

    :param work: The run folder
    :param raw: The client's graph
    :param ops: The ops it may use
    :param sink: Where events go
    :param cancel_file: A file whose existence cancels the run
    :param color_model: The goresan pack, for the color split
    :param color_fast: Use the pack's fast algorithm
    :param color_threads: Pages classified at once
    :param until: Stop after this node and return its first output
    :return: The folder holding the final pages
    :raises PipelineCancelledError: If the cancel file appeared
    """

    from .pipeline import PipelineCancelledError

    graph = parse_graph(raw, ops)
    if until is not None and until not in graph.nodes:
        raise ValueError(f"no node {until!r} to run to")
    ctx = OpContext(
        sink=sink,
        cancel_file=cancel_file,
        color_model=color_model,
        color_fast=color_fast,
        color_threads=color_threads,
    )
    folders: dict[tuple[str, int], Path] = {(SOURCE, 0): work / "input"}
    order = _order(graph, ops)
    total = len(order)
    for index, node_id in enumerate(order):
        if ctx.cancelled():
            raise PipelineCancelledError
        node = graph.nodes[node_id]
        if node.kind in (SOURCE, SINK):
            if node.kind == SINK:
                sink.emit("step", index=index, total=total, kind=SINK, state="started")
                sink.emit("step", index=index, total=total, kind=SINK, state="finished")
            continue
        sink.emit("step", index=index, total=total, kind=node.kind, state="started")
        inputs = [folders[edge.src, edge.src_port] for edge in graph.inputs(node_id)]
        outputs = [_edge_dir(work, node_id, port) for port in range(ops.outputs(node.kind))]
        if node.disabled:
            # A muted step passes its pages straight through, so the rest of the graph still runs.
            copy_pages(inputs[0], outputs[0])
            for folder in outputs[1:]:
                folder.mkdir(parents=True, exist_ok=True)
            sink.emit("log", level="info", message=f"{node.kind} is muted; passing pages through")
        else:
            op = ops.table[node.kind]()
            params = op.params.model_validate(node.values)
            _execute(node.kind, op, params, inputs, outputs, ctx)
        for port, folder in enumerate(outputs):
            folders[node_id, port] = folder
            _snapshot(work, node_id, port, folder)
        if ctx.cancelled():
            raise PipelineCancelledError
        sink.emit("step", index=index, total=total, kind=node.kind, state="finished")
        if node_id == until:
            return outputs[0]

    sink_edges = graph.inputs(SINK)
    return folders[sink_edges[0].src, sink_edges[0].src_port]


def _snapshot(work: Path, node_id: str, port: int, folder: Path) -> Path:
    """Keep a node's output so the UI can preview any step, not just the end."""

    target = work / "steps" / f"{node_id}-{port}"
    target.mkdir(parents=True, exist_ok=True)
    for page in sorted(folder.iterdir()):
        if not page.is_file():
            continue
        destination = target / page.name
        try:
            os.link(page, destination)
        except OSError:
            shutil.copy2(page, destination)
    return target


def _edge_dir(work: Path, node_id: str, port: int) -> Path:
    folder = work / "edges" / f"{node_id}-{port}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _execute(
    kind: str,
    op: Any,
    params: Any,
    inputs: list[Path],
    outputs: list[Path],
    ctx: OpContext,
) -> None:
    from .pipeline import PipelineCancelledError

    if isinstance(op, MergeOp):
        op.run_merge((inputs[0], inputs[1]), outputs[0], params, ctx)
        return
    if isinstance(op, SplitOp):
        op.run_split(inputs[0], (outputs[0], outputs[1]), params, ctx)
        return
    if isinstance(op, FolderOp):
        copy_pages(inputs[0], outputs[0])
        op.run(outputs[0], params, ctx)
        return
    if isinstance(op, PixelOp):
        if not list_pages(inputs[0]):
            ctx.log("No pages to process.", "warning")
            return
        op.validate(params)
        prepared = op.prepare(list_pages(inputs[0]), params, ctx)
        pages = list_pages(inputs[0])
        progress = ctx.progress(type(op).title, len(pages))
        failures = 0
        for page in pages:
            if ctx.cancelled():
                raise PipelineCancelledError
            before = page.stat().st_size
            try:
                image = load_page(page)
                produced = op.apply(page, image, params, prepared, ctx)
                results = produced if isinstance(produced, list) else [produced]
                written = [write_page(page, result, outputs[0]) for result in results]
                after = sum(item.stat().st_size for item in written)
                ctx.page(kind, page.name, before, after)
            except Exception as exc:  # one bad page must not lose the rest
                ctx.log(f"{page.name}: {exc}", "warning")
                failures += 1
            finally:
                progress.advance()
        if failures:
            ctx.log(f"{failures} page(s) failed in this step.", "warning")
        return
    raise ValueError(f"{kind} cannot run")
