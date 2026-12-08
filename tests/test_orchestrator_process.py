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

# Tests for recursive orchestrator processing.

from __future__ import annotations

import json
from pathlib import Path

import gambaran
import pytest
from click.testing import CliRunner

from nmanga.cli import orchestrator
from nmanga.encoder import save_image


@pytest.mark.parametrize("recursive", [False, True])
def test_process_preserves_input_and_folder_structure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recursive: bool):
    source = tmp_path / "todo"
    nested = source / "book" / "chapter"
    nested.mkdir(parents=True)
    (source / "p001.png").write_bytes(b"root")
    (nested / "p001.png").write_bytes(b"nested")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({
            "title": "Test",
            "publisher": "",
            "credit": "",
            "email": "",
            "volumes": [{"path": ".", "number": 1}],
            "actions": [{"kind": "spreads", "detect": True}],
        })
    )
    monkeypatch.setattr(orchestrator, "_detect_required_tools", lambda *args, **kwargs: {})

    def run(context, volume, config, actions):
        assert context.root_dir.parent == tmp_path / "finl"
        page = context.current_dir / "p001.png"
        page.write_bytes(page.read_bytes() + b" processed")
        return False

    monkeypatch.setattr(orchestrator, "_run_volume", run)
    output = tmp_path / "finl"
    args = ["process", "--config", str(config), "-o", str(output)]
    if recursive:
        args.append("-r")
    result = CliRunner().invoke(orchestrator.orchestractor, [*args, str(source)])

    assert result.exit_code == 0, result.output
    assert (source / "p001.png").read_bytes() == b"root"
    assert (nested / "p001.png").read_bytes() == b"nested"
    assert (output / "p001.png").read_bytes() == b"root processed"
    assert (output / "book" / "chapter" / "p001.png").exists() is recursive


def test_process_refuses_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "todo"
    source.mkdir()
    (source / "p001.png").write_bytes(b"source")
    output = tmp_path / "finl"
    output.mkdir()
    (output / "p001.png").write_bytes(b"existing")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({
            "title": "Test",
            "publisher": "",
            "credit": "",
            "email": "",
            "volumes": [{"path": ".", "number": 1}],
            "actions": [{"kind": "optimize"}],
        })
    )
    monkeypatch.setattr(orchestrator, "_detect_required_tools", lambda *args, **kwargs: {})
    monkeypatch.setattr(orchestrator, "_run_volume", lambda *args: False)

    result = CliRunner().invoke(
        orchestrator.orchestractor,
        [
            "process",
            "--config",
            str(config),
            "-o",
            str(output),
            str(source),
        ],
    )

    assert result.exit_code != 0
    assert "already exists" in result.output
    assert (output / "p001.png").read_bytes() == b"existing"


def test_process_runs_color_and_optimization_actions(tmp_path: Path):
    source = tmp_path / "todo"
    source.mkdir()
    save_image(gambaran.new("RGB", (32, 32), (220, 20, 30)), source / "p001.png")
    save_image(gambaran.new("L", (32, 32), 128), source / "p002.png")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({
            "title": "Test",
            "publisher": "",
            "credit": "",
            "email": "",
            "volumes": [{"path": ".", "number": 1}],
            "actions": [
                {"kind": "color_detect"},
                {"kind": "autolevel", "skip_color": True},
                {"kind": "move_color"},
                {"kind": "color_jpegify", "quality": 100},
                {"kind": "optimize", "limiter": ".png"},
                {"kind": "optimize", "limiter": ".jpg"},
            ],
        })
    )
    output = tmp_path / "finl"
    result = CliRunner().invoke(
        orchestrator.orchestractor,
        [
            "process",
            "--config",
            str(config),
            "-o",
            str(output),
            str(source),
        ],
    )

    assert result.exit_code == 0, result.output
    assert {p.name for p in output.iterdir()} == {"p001.jpg", "p002.png"}
    assert {p.name for p in source.iterdir()} == {"p001.png", "p002.png"}
