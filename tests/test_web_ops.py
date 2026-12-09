# Tests for the Web UI op graph: nodes, edges, splits, merges and the runners.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gambaran
import numpy as np
import pytest

from nmanga.encoder import open_image, save_image
from nmanga.web.events import EventSink
from nmanga.web.ops.base import page_entries, resolve_page
from nmanga.web.ops.graph import layout, linear_graph, parse_graph, run_graph
from nmanga.web.ops.pipeline import PipelineCancelledError
from nmanga.web.ops.registry import OPS_TABLE, action_catalog


class _Writer:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def write(self, text: str) -> int:
        for line in text.splitlines():
            if line:
                self.events.append(json.loads(line))
        return len(text)

    def flush(self) -> None:
        return None


class _Sink(EventSink):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        super().__init__(_Writer(self.events))


def _pages(folder: Path, count: int = 3) -> None:
    # Flat ink over paper, so the histogram has a real black peak to find.
    for index in range(count):
        ink = 30 + index * 5
        pixels = np.full((160, 120, 3), 250, dtype=np.uint8)
        pixels[:60] = ink
        save_image(gambaran.from_array(pixels), folder / f"p{index + 1:02d}.png", "png")


def _chain(steps: list[dict[str, Any]]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = [{"id": "source", "kind": "source"}]
    edges: list[dict[str, Any]] = []
    previous = "source"
    for index, step in enumerate(steps):
        node_id = f"n{index + 1}"
        nodes.append({"id": node_id, "kind": step["kind"], "values": step.get("values", {})})
        edges.append({"src": previous, "src_port": 0, "dst": node_id, "dst_port": 0})
        previous = node_id
    nodes.append({"id": "output", "kind": "output"})
    edges.append({"src": previous, "src_port": 0, "dst": "output", "dst_port": 0})
    return {"nodes": nodes, "edges": edges}


def _page(folder: Path, name: str) -> Path:
    for entry in page_entries(folder):
        if entry.name == name:
            return entry.path
    raise AssertionError(f"{name} is not in {[entry.name for entry in page_entries(folder)]}")


def _run(tmp_path: Path, steps: list[dict[str, Any]]) -> tuple[Path, list[dict[str, Any]]]:
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input")
    sink = _Sink()
    return run_graph(work, _chain(steps), OPS_TABLE, sink), sink.events


def _names(folder: Path) -> list[str]:
    # What the pages are called; the files themselves are keyed by page id.
    return sorted(entry.name for entry in page_entries(folder))


def test_catalog_carries_arity_and_schema():
    catalog = {entry["kind"]: entry for entry in action_catalog()}

    assert set(catalog) == {
        "autolevel",
        "manual_level",
        "posterize",
        "deblur",
        "rescale",
        "force_gray",
        "jpegify",
        "jxlify",
        "avifify",
        "webpify",
        "pngify",
        "optimize",
        "color_detect",
        "merge",
        "spread_split",
        "spread_join",
    }
    assert catalog["color_detect"]["outputs"] == 2
    assert catalog["color_detect"]["ports"] == ["Gray", "Color"]
    assert catalog["merge"]["inputs"] == 2
    for entry in catalog.values():
        assert entry["schema"]["properties"], entry["kind"]


def test_autolevel_levels_every_page(tmp_path: Path):
    staged = tmp_path / "work" / "input"
    staged.mkdir(parents=True)
    _pages(staged)
    original = open_image(staged / "p01.png").tobytes()

    folder, events = _run(tmp_path, [{"kind": "autolevel", "values": {"book_peak": True}}])

    assert _names(folder) == ["p01.png", "p02.png", "p03.png"]
    assert open_image(_page(folder, "p01.png")).tobytes() != original
    warnings = [event for event in events if event.get("level") == "warning"]
    assert not warnings, warnings


def test_manual_level_stretches_to_the_given_endpoints(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    # Ink and paper that stopped short of either end: 40 to 200 instead of 0 to 255.
    pixels = np.full((80, 60, 3), 200, dtype=np.uint8)
    pixels[:40] = 40
    save_image(gambaran.from_array(pixels), work / "input" / "p01.png", "png")

    folder = run_graph(
        work,
        _chain([{"kind": "manual_level", "values": {"black": 40, "white": 200}}]),
        OPS_TABLE,
        _Sink(),
    )

    assert open_image(_page(folder, "p01.png")).convert("L").extrema() == (0, 255)


def test_a_manual_level_needs_white_above_black(tmp_path: Path):
    with pytest.raises(ValueError, match="white point"):
        _run(tmp_path, [{"kind": "manual_level", "values": {"black": 120, "white": 90}}])


def test_posterize_keeps_png_names(tmp_path: Path):
    folder, _ = _run(tmp_path, [{"kind": "posterize", "values": {"bpc": 3}}])

    assert _names(folder) == ["p01.png", "p02.png", "p03.png"]


def test_deblur_sharpens_a_soft_edge(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    # A logistic edge: soft enough that a one-pixel step is only a few levels.
    ramp = 255 / (1 + np.exp(-(np.arange(120) - 60) / 2.5))
    soft = np.repeat(np.tile(ramp, (160, 1))[:, :, None], 3, axis=2).astype(np.uint8)
    save_image(gambaran.from_array(soft), work / "input" / "p01.png", "png")
    before = _edge_step(work / "input" / "p01.png")

    folder = run_graph(
        work,
        _chain([{"kind": "deblur", "values": {"radius": 3.0, "strength": 1.5}}]),
        OPS_TABLE,
        _Sink(),
    )

    assert _edge_step(_page(folder, "p01.png")) > before


def _edge_step(path: Path) -> int:
    """The steepest neighbouring step in a row, which is what sharpening raises."""

    image = open_image(path).convert("L")
    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.height, image.width)
    return int(np.abs(np.diff(pixels[image.height // 2].astype(np.int16))).max())


def test_rescale_reaches_the_target_width(tmp_path: Path):
    folder, _ = _run(tmp_path, [{"kind": "rescale", "values": {"mode": "width", "width": 60}}])

    assert open_image(_page(folder, "p01.png")).width == 60
    assert open_image(_page(folder, "p01.png")).height == 80


def test_force_gray_converts_every_page(tmp_path: Path):
    folder, _ = _run(tmp_path, [{"kind": "force_gray", "values": {"mode": "always"}}])

    assert open_image(_page(folder, "p01.png")).mode == "L"


def test_a_pixel_op_writes_png_so_a_jpeg_is_not_re_encoded(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    save_image(gambaran.new("RGB", (40, 60), (250, 250, 250)), work / "input" / "p01.jpg", "jpg")

    folder = run_graph(
        work,
        _chain([{"kind": "manual_level", "values": {"black": 10, "white": 240}}]),
        OPS_TABLE,
        _Sink(),
    )

    assert _names(folder) == ["p01.png"]


def test_a_pixel_op_can_keep_the_input_format(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    save_image(gambaran.new("RGB", (40, 60), (250, 250, 250)), work / "input" / "p01.jpg", "jpg")

    folder = run_graph(
        work,
        _chain([{"kind": "manual_level", "values": {"black": 10, "white": 240, "format": "keep"}}]),
        OPS_TABLE,
        _Sink(),
    )

    assert _names(folder) == ["p01.jpg"]


def test_an_encoder_still_decides_the_output_format(tmp_path: Path):
    folder, _ = _run(
        tmp_path,
        [
            {"kind": "posterize", "values": {"bpc": 4, "format": "webp"}},
            {"kind": "jpegify", "values": {"quality": 80}},
        ],
    )

    assert _names(folder) == ["p01.jpg", "p02.jpg", "p03.jpg"]


def test_posterize_can_write_a_lossy_format(tmp_path: Path):
    # The shades are indexed, so anything but PNG needs real pixels or the encoder refuses it.
    folder, events = _run(tmp_path, [{"kind": "posterize", "values": {"bpc": 3, "format": "webp"}}])

    assert _names(folder) == ["p01.webp", "p02.webp", "p03.webp"]
    assert not [event for event in events if event.get("level") == "warning"]


def test_encoders_change_the_extension(tmp_path: Path):
    folder, _ = _run(tmp_path, [{"kind": "jpegify", "values": {"quality": 80}}])
    assert _names(folder) == ["p01.jpg", "p02.jpg", "p03.jpg"]

    other = tmp_path / "second"
    other.mkdir()
    jxl, _ = _run(other, [{"kind": "jxlify", "values": {"distance": 1.0}}])
    assert _names(jxl) == ["p01.jxl", "p02.jxl", "p03.jxl"]


def test_optimize_runs_on_the_folder(tmp_path: Path):
    folder, events = _run(tmp_path, [{"kind": "optimize", "values": {}}])

    assert _names(folder) == ["p01.png", "p02.png", "p03.png"]
    assert any("Optimized" in str(event.get("message", "")) for event in events)


def test_steps_chain_in_order(tmp_path: Path):
    folder, _ = _run(
        tmp_path,
        [
            {"kind": "force_gray", "values": {"mode": "always"}},
            {"kind": "rescale", "values": {"mode": "width", "width": 48}},
            {"kind": "jpegify", "values": {"quality": 85}},
        ],
    )

    assert _names(folder) == ["p01.jpg", "p02.jpg", "p03.jpg"]
    assert open_image(_page(folder, "p01.jpg")).width == 48


def test_a_branch_can_feed_a_merge(tmp_path: Path):
    graph = {
        "nodes": [
            {"id": "source", "kind": "source"},
            {"id": "a", "kind": "force_gray", "values": {"mode": "always"}},
            {"id": "b", "kind": "posterize", "values": {"bpc": 4}},
            {"id": "m", "kind": "merge"},
            {"id": "output", "kind": "output"},
        ],
        "edges": [
            {"src": "source", "src_port": 0, "dst": "a", "dst_port": 0},
            {"src": "source", "src_port": 0, "dst": "b", "dst_port": 0},
            {"src": "a", "src_port": 0, "dst": "m", "dst_port": 0},
            {"src": "b", "src_port": 0, "dst": "m", "dst_port": 1},
            {"src": "m", "src_port": 0, "dst": "output", "dst_port": 0},
        ],
    }
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    _pages(work / "input")
    sink = _Sink()

    folder = run_graph(work, graph, OPS_TABLE, sink)

    assert _names(folder) == ["p01.png", "p02.png", "p03.png"]
    assert open_image(_page(folder, "p01.png")).mode == "L"


def test_layout_puts_the_source_first():
    graph = parse_graph(_chain([{"kind": "posterize", "values": {}}]), OPS_TABLE)
    positions = layout(graph, OPS_TABLE)

    assert positions["source"][0] == 0
    assert positions["output"][0] == 2


def test_legacy_chain_becomes_a_graph():
    graph = linear_graph([{"kind": "posterize", "values": {}}], OPS_TABLE)

    assert [node["id"] for node in graph["nodes"]] == ["source", "n1", "output"]
    assert len(graph["edges"]) == 2


def test_unknown_node_kind_is_refused():
    with pytest.raises(ValueError, match="unknown node kind"):
        parse_graph(_chain([{"kind": "denoise"}]), OPS_TABLE)


def test_a_cycle_is_refused():
    graph = {
        "nodes": [
            {"id": "source", "kind": "source"},
            {"id": "a", "kind": "posterize", "values": {}},
            {"id": "b", "kind": "posterize", "values": {}},
            {"id": "output", "kind": "output"},
        ],
        "edges": [
            {"src": "source", "src_port": 0, "dst": "a", "dst_port": 0},
            {"src": "a", "src_port": 0, "dst": "b", "dst_port": 0},
            {"src": "b", "src_port": 0, "dst": "a", "dst_port": 0},
            {"src": "b", "src_port": 0, "dst": "output", "dst_port": 0},
        ],
    }
    with pytest.raises(ValueError):
        parse_graph(graph, OPS_TABLE)


def test_a_disconnected_graph_is_refused():
    graph = {"nodes": [{"id": "source", "kind": "source"}, {"id": "output", "kind": "output"}], "edges": []}

    with pytest.raises(ValueError, match="not connected"):
        parse_graph(graph, OPS_TABLE)


def test_a_disconnected_graph_is_allowed_while_editing():
    graph = {"nodes": [{"id": "source", "kind": "source"}, {"id": "output", "kind": "output"}], "edges": []}

    assert parse_graph(graph, OPS_TABLE, strict=False).nodes


def test_a_bad_step_configuration_fails_before_any_page(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    _pages(work / "input")
    sink = _Sink()

    with pytest.raises(ValueError, match="needs a width"):
        run_graph(work, _chain([{"kind": "rescale", "values": {"mode": "width", "width": 0}}]), OPS_TABLE, sink)

    warnings = [event for event in sink.events if event.get("level") == "warning"]
    assert not warnings, warnings


def test_cancel_file_stops_the_run(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    _pages(work / "input")
    cancel = tmp_path / "cancel"
    cancel.write_text("1", encoding="utf-8")

    with pytest.raises(PipelineCancelledError):
        run_graph(work, _chain([{"kind": "posterize", "values": {}}]), OPS_TABLE, _Sink(), cancel_file=cancel)


def test_spread_split_turns_one_page_into_two(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    save_image(gambaran.new("RGB", (200, 300), (30, 30, 30)), work / "input" / "p01.png", "png")
    sink = _Sink()

    folder = run_graph(work, _chain([{"kind": "spread_split", "values": {}}]), OPS_TABLE, sink)

    assert _names(folder) == ["p01-1.png", "p01-2.png"]
    assert open_image(_page(folder, "p01-1.png")).width == 100


def test_spread_join_merges_a_forced_pair(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    for index in range(2):
        save_image(
            gambaran.new("RGB", (100, 300), (30 + index * 10, 30, 30)),
            work / "input" / f"p{index + 1:02d}.png",
            "png",
        )
    sink = _Sink()

    folder = run_graph(
        work,
        _chain([{"kind": "spread_join", "values": {"pairs": "1-2", "detect": False}}]),
        OPS_TABLE,
        sink,
    )

    assert _names(folder) == ["p01.png"]
    assert open_image(_page(folder, "p01.png")).width == 200


def test_spread_join_leaves_unpaired_pages_alone(tmp_path: Path):
    folder, _ = _run(tmp_path, [{"kind": "spread_join", "values": {"detect": False}}])

    assert folder.is_dir()


def test_a_muted_node_passes_its_pages_through(tmp_path: Path):
    # posterize would change the pixels; muted, the pages reach the output untouched.
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input")
    graph = _chain([{"kind": "posterize", "values": {}}])
    for node in graph["nodes"]:
        if node["id"] == "n1":
            node["disabled"] = True

    folder = run_graph(work, graph, OPS_TABLE, _Sink())

    assert _names(folder) == ["p01.png", "p02.png", "p03.png"]
    untouched = open_image(_page(folder, "p01.png"))
    assert (untouched.width, untouched.height) == (120, 160)


def test_running_to_a_node_stops_there_and_keeps_its_pages(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input")
    graph = _chain([{"kind": "rescale", "values": {"mode": "width", "width": 60}}, {"kind": "posterize"}])

    folder = run_graph(work, graph, OPS_TABLE, _Sink(), until="n1")

    # The rescale ran, the posterize after it did not.
    assert open_image(_page(folder, "p01.png")).width == 60
    assert sorted(path.name for path in (work / "steps").iterdir()) == ["n1-0"]


def test_running_to_a_missing_node_is_refused(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input", 1)

    with pytest.raises(ValueError, match="to run to"):
        run_graph(work, _chain([{"kind": "posterize"}]), OPS_TABLE, _Sink(), until="nope")


def test_every_step_keeps_a_snapshot(tmp_path: Path):
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input", 1)

    run_graph(work, _chain([{"kind": "posterize"}, {"kind": "force_gray"}]), OPS_TABLE, _Sink())

    assert sorted(path.name for path in (work / "steps").iterdir()) == ["n1-0", "n2-0"]


def test_pages_without_a_manifest_get_a_short_stable_id(tmp_path: Path):
    folder = tmp_path / "local"
    folder.mkdir()
    _pages(folder, 2)

    entries = page_entries(folder)

    assert len(entries) == 2
    for entry in entries:
        assert entry.id.startswith("p") and len(entry.id) == 16
        # The name is still what the page is called.
        assert entry.name == entry.path.name
        assert resolve_page(folder, entry.id) == entry.path
    # Derived from the name, so the same file keeps the same id across runs.
    assert [entry.id for entry in page_entries(folder)] == [entry.id for entry in entries]


def test_a_plain_folder_keeps_its_page_id_through_a_step(tmp_path: Path):
    # Input folders have no manifest; the run must still keep one id per page.
    work = tmp_path / "work"
    (work / "input").mkdir(parents=True, exist_ok=True)
    _pages(work / "input", 2)
    before = {entry.id for entry in page_entries(work / "input")}

    folder = run_graph(work, _chain([{"kind": "jpegify", "values": {}}]), OPS_TABLE, _Sink())

    after = page_entries(folder)
    assert {entry.id for entry in after} == before
    assert [entry.name for entry in after] == ["p01.jpg", "p02.jpg"]
    for entry in after:
        assert resolve_page(folder, entry.id) == entry.path


@pytest.mark.parametrize(
    ("kind", "extension"),
    [
        ("avifify", ".avif"),
        ("webpify", ".webp"),
        ("pngify", ".png"),
    ],
)
def test_the_new_encoders_write_their_format(tmp_path: Path, kind: str, extension: str):
    folder, _ = _run(tmp_path, [{"kind": kind, "values": {}}])

    entries = page_entries(folder)
    assert [entry.name.rsplit(".", 1)[-1] for entry in entries] == [extension.lstrip(".")] * 3
    assert open_image(entries[0].path).width == 120


def test_avif_can_use_either_encoder(tmp_path: Path):
    for encoder in ("libaom", "maroontree"):
        folder, _ = _run(tmp_path / encoder, [{"kind": "avifify", "values": {"encoder": encoder}}])
        assert open_image(page_entries(folder)[0].path).width == 120


def test_the_encode_titles_match_the_cli_names():
    catalog = {entry["kind"]: entry for entry in action_catalog()}

    assert catalog["jpegify"]["title"] == "JPEGify"
    assert catalog["jxlify"]["title"] == "JXLify"
    assert catalog["avifify"]["title"] == "AVIFify"
    assert catalog["webpify"]["title"] == "WEBPify"
    assert catalog["pngify"]["title"] == "PNGify"


def test_webp_can_encode_losslessly(tmp_path: Path):
    folder, events = _run(tmp_path, [{"kind": "webpify", "values": {"lossless": True, "preset": "photo"}}])

    assert [entry.name for entry in page_entries(folder)] == ["p01.webp", "p02.webp", "p03.webp"]
    assert not [event for event in events if event.get("level") == "warning"]


def test_each_page_reports_its_size_before_and_after(tmp_path: Path):
    _, events = _run(tmp_path, [{"kind": "jpegify", "values": {"quality": 40}}])

    pages = [event for event in events if event.get("type") == "page"]
    assert len(pages) == 3
    for event in pages:
        assert event["kind"] == "jpegify"
        assert event["before"] > 0
        assert event["after"] > 0
