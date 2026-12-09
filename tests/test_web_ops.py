# Tests for the Web UI op pipeline: image in, image out, with an optional folder prepass.

from __future__ import annotations

from pathlib import Path
from typing import Any

import gambaran
import numpy as np
import pytest

from nmanga.encoder import open_image, save_image
from nmanga.web.events import EventSink
from nmanga.web.ops.pipeline import PipelineCancelledError, run_pipeline
from nmanga.web.ops.registry import action_catalog, parse_actions


class _Sink(EventSink):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        super().__init__(_Writer(self.events))


class _Writer:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def write(self, text: str) -> int:
        import json

        for line in text.splitlines():
            if line:
                self.events.append(json.loads(line))
        return len(text)

    def flush(self) -> None:
        return None


def _pages(folder: Path, count: int = 3) -> None:
    # Flat ink over paper, so the histogram has a real black peak to find.
    for index in range(count):
        ink = 30 + index * 5
        pixels = np.full((160, 120, 3), 250, dtype=np.uint8)
        pixels[:60] = ink
        save_image(gambaran.from_array(pixels), folder / f"p{index + 1:02d}.png", "png")


def _run(tmp_path: Path, steps: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    folder = tmp_path / "work" / "output"
    folder.mkdir(parents=True, exist_ok=True)
    _pages(folder)
    sink = _Sink()
    run_pipeline(tmp_path / "work", steps, sink)
    return sorted(path.name for path in folder.iterdir()), sink.events


def test_catalog_covers_the_ops_and_carries_a_schema():
    catalog = {entry["kind"]: entry for entry in action_catalog()}

    assert set(catalog) == {"autolevel", "posterize", "rescale", "force_gray", "jpegify", "jxlify", "optimize"}
    for entry in catalog.values():
        assert entry["schema"]["properties"], entry["kind"]


def test_autolevel_levels_every_page(tmp_path: Path):
    before = tmp_path / "pages.png"
    folder = tmp_path / "work" / "output"
    folder.mkdir(parents=True)
    _pages(folder)
    original = open_image(folder / "p01.png").tobytes()
    before.unlink(missing_ok=True)

    names, events = _run(tmp_path, [{"kind": "autolevel", "values": {"book_peak": True}}])

    assert names == ["p01.png", "p02.png", "p03.png"]
    assert open_image(folder / "p01.png").tobytes() != original
    assert any(event.get("type") == "progress" for event in events)
    warnings = [event for event in events if event.get("level") == "warning"]
    assert not warnings, warnings


def test_posterize_writes_png_and_keeps_the_names(tmp_path: Path):
    names, _ = _run(tmp_path, [{"kind": "posterize", "values": {"bpc": 3}}])

    assert names == ["p01.png", "p02.png", "p03.png"]


def test_rescale_reaches_the_target_width(tmp_path: Path):
    _run(tmp_path, [{"kind": "rescale", "values": {"mode": "width", "width": 60}}])

    image = open_image(tmp_path / "work" / "output" / "p01.png")
    assert image.width == 60
    assert image.height == 80


def test_force_gray_converts_every_page(tmp_path: Path):
    _run(tmp_path, [{"kind": "force_gray", "values": {"mode": "always"}}])

    assert open_image(tmp_path / "work" / "output" / "p01.png").mode == "L"


def test_jpegify_and_jxlify_change_the_extension(tmp_path: Path):
    jpeg_names, _ = _run(tmp_path, [{"kind": "jpegify", "values": {"quality": 80}}])
    assert jpeg_names == ["p01.jpg", "p02.jpg", "p03.jpg"]

    other = tmp_path / "second"
    other.mkdir()
    jxl_names, _ = _run(other, [{"kind": "jxlify", "values": {"distance": 1.0}}])
    assert jxl_names == ["p01.jxl", "p02.jxl", "p03.jxl"]


def test_optimize_is_a_folder_step(tmp_path: Path):
    names, events = _run(tmp_path, [{"kind": "optimize", "values": {}}])

    assert names == ["p01.png", "p02.png", "p03.png"]
    assert any("Optimized" in str(event.get("message", "")) for event in events)


def test_steps_chain(tmp_path: Path):
    names, _ = _run(
        tmp_path,
        [
            {"kind": "force_gray", "values": {"mode": "always"}},
            {"kind": "rescale", "values": {"mode": "width", "width": 48}},
            {"kind": "jpegify", "values": {"quality": 85}},
        ],
    )

    assert names == ["p01.jpg", "p02.jpg", "p03.jpg"]
    assert open_image(tmp_path / "work" / "output" / "p01.jpg").width == 48


def test_unknown_step_is_refused():
    with pytest.raises(ValueError, match="unknown step"):
        parse_actions([{"kind": "denoise"}])


def test_invalid_options_are_refused():
    with pytest.raises(ValueError):
        parse_actions([{"kind": "rescale", "values": {"mode": "nope"}}])


def test_empty_pipeline_is_refused():
    with pytest.raises(ValueError, match="at least one step"):
        parse_actions([])


def test_cancel_file_stops_the_run(tmp_path: Path):
    work = tmp_path / "work"
    (work / "output").mkdir(parents=True)
    _pages(work / "output")
    cancel = tmp_path / "cancel"
    cancel.write_text("1", encoding="utf-8")

    with pytest.raises(PipelineCancelledError):
        run_pipeline(work, [{"kind": "posterize", "values": {}}], _Sink(), cancel_file=cancel)


def test_a_bad_step_configuration_fails_before_any_page(tmp_path: Path):
    work = tmp_path / "work"
    (work / "output").mkdir(parents=True)
    _pages(work / "output")
    sink = _Sink()

    with pytest.raises(ValueError, match="needs a width"):
        run_pipeline(work, [{"kind": "rescale", "values": {"mode": "width", "width": 0}}], sink)

    warnings = [event for event in sink.events if event.get("level") == "warning"]
    assert not warnings, warnings
