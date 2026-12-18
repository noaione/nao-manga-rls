"""Tests for posterize SSIMULACRA2 verification using lukisan."""

from __future__ import annotations

from pathlib import Path

import gambaran
import numpy as np
from click.testing import CliRunner

from nmanga import term
from nmanga.cli.posterize import posterize_simple
from nmanga.encoder import save_image
from nmanga.orchestrator import OrchestratorConfig, ToolsKind, WorkerContext
from nmanga.orchestrator.actions.posterize import ActionPosterize, SSIMULACRA2CheckConfig


def _write_gradient_page(path: Path) -> None:
    xs = np.linspace(0, 255, 64, dtype=np.uint8)
    grid = np.tile(xs, (64, 1))
    save_image(gambaran.from_array(grid), path, "png")


def test_action_posterize_declares_lukisan_for_ssimulacra2():
    cfg = OrchestratorConfig.model_validate({
        "title": "Test",
        "publisher": "Pub",
        "credit": "C",
        "email": "c@example.com",
        "base_path": "src",
        "volumes": [{"path": "v01", "number": 1}],
        "actions": [{"kind": "posterize", "bpc": 4, "ssimulacra2": {"enabled": True}}],
    })

    assert ActionPosterize(ssimulacra2=SSIMULACRA2CheckConfig(enabled=False)).get_tools(cfg) == {}
    assert ActionPosterize(ssimulacra2=SSIMULACRA2CheckConfig(enabled=True)).get_tools(cfg) == {
        "lukisan": ToolsKind.PACKAGE,
        "numpy": ToolsKind.PACKAGE,
    }


def test_action_posterize_ssimulacra2_logs_score(tmp_path: Path):
    src = tmp_path / "src" / "v01"
    src.mkdir(parents=True)
    _write_gradient_page(src / "p01.png")

    cfg = OrchestratorConfig.model_validate({
        "title": "Test",
        "publisher": "Pub",
        "credit": "C",
        "email": "c@example.com",
        "base_path": "src",
        "volumes": [{"path": "v01", "number": 1}],
        "actions": [{"kind": "posterize", "bpc": 4, "ssimulacra2": {"enabled": True}}],
    })
    ctx = WorkerContext(
        root_dir=tmp_path,
        current_dir=src,
        terminal=term.get_console(),
        toolsets={},
    )
    cfg.actions[0].run(ctx, cfg.volumes[0], cfg)

    assert (tmp_path / "posterized" / "v01" / "p01.png").is_file()


def test_posterize_cli_ssimulacra2(tmp_path: Path):
    src = tmp_path / "in"
    src.mkdir()
    _write_gradient_page(src / "p01.png")
    out = tmp_path / "out"

    result = CliRunner().invoke(
        posterize_simple,
        [str(src), "-o", str(out), "-b", "4", "-ssim", "-t", "1"],
    )

    assert result.exit_code == 0
    assert (out / "p01.png").is_file()
    assert "Using lukisan SSIMULACRA2" in result.output
    assert "Posterized 1 images to 4 bits" in result.output
