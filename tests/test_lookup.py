"""Tests for the lookup CLI commands (`colorama`, `jpeg-quality`, `webp-quality`, `avif-quality`, `unsize`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import gambaran
import lukisan
import numpy as np
from click.testing import CliRunner

from nmanga import term
from nmanga.cli.lookup import lookup_group
from nmanga.encoder import save_image


def _write_sample_jpeg(path: Path) -> None:
    arr = np.full((32, 32, 3), 180, dtype=np.uint8)
    img = gambaran.from_array(arr)
    path.write_bytes(lukisan.encode_jpeg(img, img.width, img.height, quality=85))


def _write_sample_webp(path: Path, *, lossless: bool = False) -> None:
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    img = gambaran.from_array(arr)
    path.write_bytes(lukisan.encode_webp(img, img.width, img.height, quality=82, lossless=lossless))


def _write_sample_avif(path: Path) -> None:
    arr = np.full((32, 32, 3), 140, dtype=np.uint8)
    img = gambaran.from_array(arr)
    path.write_bytes(lukisan.encode_libaom(img, img.width, img.height, quality=75))


def test_lookup_jpeg_quality(tmp_path: Path):
    _write_sample_jpeg(tmp_path / "p01.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"not a jpeg")

    result = CliRunner().invoke(lookup_group, ["jpeg-quality", str(tmp_path), "-t", "1"])

    assert result.exit_code == 0
    assert "p01.jpg" in result.output
    assert "1 JPEG images (1 broken images)" in result.output


def test_lookup_webp_quality(tmp_path: Path):
    _write_sample_webp(tmp_path / "p01.webp", lossless=False)
    _write_sample_webp(tmp_path / "p02.webp", lossless=True)
    (tmp_path / "broken.webp").write_bytes(b"RIFF0000WEBP")

    result = CliRunner().invoke(lookup_group, ["webp-quality", str(tmp_path), "-t", "1"])

    assert result.exit_code == 0
    assert "p01.webp" in result.output
    assert "p02.webp: lossless" in result.output
    assert "2 WebP images (1 broken images)" in result.output


def test_lookup_avif_quality(tmp_path: Path):
    _write_sample_avif(tmp_path / "p01.avif")
    (tmp_path / "broken.avif").write_bytes(b"not an avif")

    result = CliRunner().invoke(lookup_group, ["avif-quality", str(tmp_path), "-t", "1"])

    assert result.exit_code == 0
    assert "p01.avif" in result.output
    assert "quantizer" in result.output
    assert "1 AVIF images (1 broken images)" in result.output


def test_lookup_unsize(monkeypatch, tmp_path: Path):
    img = gambaran.new("L", (16, 24), 128)
    save_image(img, tmp_path / "p01.png", "png")

    fake_detection = SimpleNamespace(
        widths=[
            SimpleNamespace(size=12, confidence=0.91),
            SimpleNamespace(size=14, confidence=0.62),
            SimpleNamespace(size=16, confidence=-1.0),
        ],
        heights=[
            SimpleNamespace(size=18, confidence=0.87),
            SimpleNamespace(size=20, confidence=0.61),
            SimpleNamespace(size=24, confidence=-1.0),
        ],
    )
    monkeypatch.setattr("nmanga.cli.lookup.goresan_unsize.detect", lambda *a, **kw: fake_detection)

    result = CliRunner().invoke(lookup_group, ["unsize", str(tmp_path), "-m", "sign", "--range", "8"])

    assert result.exit_code == 0
    assert "Found 1 upscaled image (0 at native size)" in result.output
    assert "p01.png (16x24): 12x18 (width 0.91, height 0.87)" in result.output
    assert "14 (0.62)" not in result.output


def test_lookup_unsize_verbose_lists_all_candidates(monkeypatch, tmp_path: Path):
    img = gambaran.new("L", (16, 24), 128)
    save_image(img, tmp_path / "p01.png", "png")

    fake_detection = SimpleNamespace(
        widths=[SimpleNamespace(size=12, confidence=0.91), SimpleNamespace(size=14, confidence=0.62)],
        heights=[SimpleNamespace(size=18, confidence=0.87), SimpleNamespace(size=20, confidence=0.61)],
    )
    monkeypatch.setattr("nmanga.cli.lookup.goresan_unsize.detect", lambda *a, **kw: fake_detection)

    lookup_console = term.get_console()
    lookup_console.enable_debug()
    try:
        result = CliRunner().invoke(lookup_group, ["unsize", str(tmp_path), "-m", "sign", "--range", "8"])
    finally:
        lookup_console.disable_debug()

    assert result.exit_code == 0
    assert "widths: 12 (0.91), 14 (0.62)" in result.output
    assert "heights: 18 (0.87), 20 (0.61)" in result.output


def test_lookup_unsize_rejects_native_size_false_positives(monkeypatch, tmp_path: Path):
    img = gambaran.new("L", (16, 24), 128)
    save_image(img, tmp_path / "p01.png", "png")

    fake_detection = SimpleNamespace(
        widths=[SimpleNamespace(size=6, confidence=0.60), SimpleNamespace(size=1, confidence=0.59)],
        heights=[SimpleNamespace(size=5, confidence=0.63), SimpleNamespace(size=2, confidence=0.62)],
    )
    monkeypatch.setattr("nmanga.cli.lookup.goresan_unsize.detect", lambda *a, **kw: fake_detection)

    result = CliRunner().invoke(lookup_group, ["unsize", str(tmp_path), "-m", "sign", "--range", "8"])

    assert result.exit_code == 0
    assert "No upscaled images detected in 1 image." in result.output
    assert "p01.png (16x24)" not in result.output


def test_colorama_gpu_requires_mclrpack_model(tmp_path: Path):
    src = tmp_path / "in"
    src.mkdir()
    out = tmp_path / "out"
    model = tmp_path / "model.npz"
    model.write_bytes(b"weights")

    result = CliRunner().invoke(
        lookup_group,
        ["colorama", str(src), "-o", str(out), "-clm", str(model), "--gpu"],
    )

    assert result.exit_code == 2
    assert ".mclrpack" in result.output


def test_colorama_rejects_removed_vapoursynth_method(tmp_path: Path):
    src = tmp_path / "in"
    src.mkdir()
    out = tmp_path / "out"
    model = tmp_path / "model.npz"
    model.write_bytes(b"weights")

    result = CliRunner().invoke(
        lookup_group,
        ["colorama", str(src), "-o", str(out), "-clm", str(model), "-m", "vs-ogsov"],
    )

    assert result.exit_code == 2
