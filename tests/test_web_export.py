# Tests for the EPUB build and the wide-page PDF fix.

from __future__ import annotations

from pathlib import Path

import gambaran
import pikepdf

from nmanga.encoder import save_image
from nmanga.web.export import expand_pdf


def _pages(folder: Path, count: int = 2) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        save_image(gambaran.new("RGB", (16, 24), (30, 30, 30)), folder / f"p{index + 1:02d}.png", "png")


def _pdf(path: Path) -> None:
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(400, 600))
    page = pdf.pages[0]
    # A crop box half the width of the media box looks like a cropped spread.
    page.CropBox = pikepdf.Array([0, 0, 150, 600])
    pdf.save(path)
    pdf.close()


def test_the_pdf_fix_widens_a_cropped_spread(tmp_path: Path):
    source = tmp_path / "in.pdf"
    _pdf(source)

    widened = expand_pdf(source, tmp_path / "fixed.pdf")

    assert widened == 1
    with pikepdf.open(tmp_path / "fixed.pdf") as pdf:
        box = [float(value) for value in pdf.pages[0].CropBox]
    assert box[2] > 150
