# Tests for the release naming fields, the rename plan and the publish pass.

from __future__ import annotations

from pathlib import Path

import gambaran
import pytest

from nmanga.encoder import save_image
from nmanga.web.ops.base import page_entries
from nmanga.web.release import DEFAULT_TEMPLATE, ReleaseContext, apply_names, plan_rename, publish_named


def _pages(folder: Path, count: int = 3) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        save_image(gambaran.new("RGB", (16, 24), (30, 30, 30)), folder / f"p{index + 1:02d}.png", "png")


def test_the_default_template_names_every_page(tmp_path: Path):
    _pages(tmp_path / "out")
    context = ReleaseContext(series="A Title", volume=1)

    plan = plan_rename(tmp_path / "out", context)

    assert plan.ready
    assert [entry.new_name for entry in plan.entries] == [
        "A Title v01 - p001.png",
        "A Title v01 - p002.png",
        "A Title v01 - p003.png",
    ]


def test_a_bad_template_is_reported_per_page(tmp_path: Path):
    _pages(tmp_path / "out", 1)

    plan = plan_rename(tmp_path / "out", ReleaseContext(series="X", template="{nope}"))

    assert not plan.ready
    assert "not a field" in plan.problems[0]


def test_an_empty_series_is_refused_when_the_template_needs_it(tmp_path: Path):
    _pages(tmp_path / "out", 1)

    plan = plan_rename(tmp_path / "out", ReleaseContext(template=DEFAULT_TEMPLATE))

    assert not plan.ready
    assert plan.problems[0] == "the series is empty"


def test_two_pages_rendering_the_same_name_are_flagged(tmp_path: Path):
    _pages(tmp_path / "out", 2)

    plan = plan_rename(tmp_path / "out", ReleaseContext(series="X", template="{series}"))

    assert not plan.ready
    assert "the same name as page 1" in plan.problems[0]


def test_applying_a_plan_only_changes_the_names(tmp_path: Path):
    folder = tmp_path / "out"
    _pages(folder)
    ids = [entry.id for entry in page_entries(folder)]

    changed = apply_names(folder, plan_rename(folder, ReleaseContext(series="A Title", volume=2)))

    assert changed == 3
    after = page_entries(folder)
    assert [entry.id for entry in after] == ids
    assert after[0].name == "A Title v02 - p001.png"


def test_publishing_writes_the_pages_under_their_names(tmp_path: Path):
    folder = tmp_path / "out"
    _pages(folder, 2)
    apply_names(folder, plan_rename(folder, ReleaseContext(series="A Title")))

    written = publish_named(folder, folder / "named")

    assert written == 2
    assert sorted(path.name for path in (folder / "named").iterdir()) == [
        "A Title v00 - p001.png",
        "A Title v00 - p002.png",
    ]


def test_the_context_survives_a_round_trip():
    context = ReleaseContext(series="S", title="T", volume=3, chapter=12, tags=("a", "b"), email="e@x")

    again = ReleaseContext.from_dict(context.to_dict())

    assert again == context


def test_a_form_with_a_junk_volume_still_parses():
    context = ReleaseContext.from_form({"series": "S", "volume": "nope", "chapter": "4", "tags": "a, b , "})

    assert context.volume is None
    assert context.chapter == 4
    assert context.tags == ("a", "b")


@pytest.mark.parametrize("name", ["../escape", "a/b", "x\x00y"])
def test_names_never_contain_path_separators(tmp_path: Path, name: str):
    _pages(tmp_path / "out", 1)

    plan = plan_rename(tmp_path / "out", ReleaseContext(series=name, template="{series}"))

    assert plan.ready
    assert "/" not in plan.entries[0].new_name
    assert "\\" not in plan.entries[0].new_name
