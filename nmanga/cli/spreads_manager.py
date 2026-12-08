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

# Join, split, and detect spreads in a directory of images.

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from shutil import move as mv
from typing import TypedDict, cast

import rich_click as click

from .. import file_handler, term
from ..common import RegexCollection, lowest_or, threaded_worker
from ..encoder import open_image, save_image
from ..spreads import SpreadDirection, detect_spreads, join_spreads, select_exts, split_spreads
from . import options
from ._deco import time_program
from .base import NMangaCommandHandler

console = term.get_console()
_SpreadsRe = re.compile(r"[\d]{1,3}(-[\d]{1,3}){1,}")


@dataclass
class _ExportedImage:
    path: Path
    prefix: str | None = None
    postfix: str | None = None


class _ExportedImages(TypedDict):
    imgs: list[_ExportedImage]
    pattern: list[int]


@dataclass
class _SplitSpreads:
    img: _ExportedImage
    a_part: int
    b_part: int


def _split_output_extension(image_path: Path, image_fmt: str) -> str:
    if image_fmt != "auto":
        return f".{image_fmt.lower()}"
    if image_path.suffix.lower() in {".png", ".webp"}:
        return ".png"
    return ".jpg"


def _save_output(image, output_path: Path, quality: float) -> None:
    """Encode one page, passing the quality only where the format takes it."""
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        save_image(image, output_path, quality=int(quality))
    else:
        save_image(image, output_path)


def _runner_spreads_split(
    split_spread: _SplitSpreads,
    output_dir: Path,
    quality: float,
    image_fmt: str,
    direction: SpreadDirection,
    gap: int,
) -> None:
    image_data = split_spread.img
    output_extension = _split_output_extension(image_data.path, image_fmt)
    first_val = split_spread.a_part
    second_val = split_spread.b_part
    prefix = image_data.prefix or ""
    postfix = image_data.postfix or ""
    first_path = output_dir / f"{prefix}p{first_val:03d}{postfix}{output_extension}"
    second_path = output_dir / f"{prefix}p{second_val:03d}{postfix}{output_extension}"

    first_image, second_image = split_spreads(open_image(image_data.path).load(), direction, gap=gap)
    _save_output(first_image, first_path, quality)
    _save_output(second_image, second_path, quality)


def _runner_spreads_split_star(
    args: tuple[_SplitSpreads, Path, float, str, SpreadDirection, int],
) -> None:
    _runner_spreads_split(*args)


quality_option = click.option(
    "-q",
    "--quality",
    "quality",
    default=100.0,
    show_default=True,
    type=click.FloatRange(1.0, 100.0),
    help="The quality of the output image",
)
reverse_direction = click.option(
    "-r",
    "--reverse",
    "reverse",
    is_flag=True,
    default=False,
    help="Reverse the order of the spreads (manga mode)",
)
format_output = click.option(
    "-f",
    "--format",
    "image_fmt",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "png", "jpg"]),
    help="The format of the output image, auto will detect the format from the input images",
)
gap_option = click.option(
    "-g",
    "--gap",
    "gap",
    default=0,
    show_default=True,
    type=click.IntRange(0),
    help=(
        "The gap (in pixels) to add on each side of an image that touches another image. "
        "The visible gap between two adjacent images will be twice this value."
    ),
)


@click.group(name="spreads", help="Manage spreads from a directory of images")
def spreads():
    pass


@spreads.command(name="join", help="Join multiple spreads into a single image", cls=NMangaCommandHandler)
@options.path_or_archive(disable_archive=True)
@quality_option
@click.option(
    "-s",
    "--spreads",
    "spreads_data",
    required=True,
    multiple=True,
    help="The spread information, can be repeated and must contain something like: 1-2",
    metavar="A-B",
)
@reverse_direction
@format_output
@gap_option
@time_program
def spreads_join(
    path_or_archive: Path,
    quality: float,
    spreads_data: list[str],
    reverse: bool,
    image_fmt: str,
    gap: int,
):
    """
    Join multiple spreads into a single image
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    # Validate spreads data
    spreads_data = [x.strip() for x in spreads_data]
    valid_spreads_data: dict[str, list[int]] = {}
    for idx, spread in enumerate(spreads_data):
        matched_data = _SpreadsRe.match(spread)
        if not matched_data:
            console.error(f"Invalid spread data: {spread}")
            return 1
        matched_data = matched_data.group(0)
        matched_data = matched_data.split("-")
        valid_spreads_data[f"spread_{idx}"] = [int(x) for x in matched_data]

    page_re = RegexCollection.page_re()

    exported_imgs: dict[str, _ExportedImages] = {x: {"imgs": [], "pattern": y} for x, y in valid_spreads_data.items()}
    console.info("Collecting image for spreads...")
    with file_handler.MangaArchive(path_or_archive) as archive:
        for image, _ in archive:
            title_match = page_re.match(image.stem)

            if title_match is None:
                console.error("Unmatching file name: {}".format(image.filename))
                return 1

            a_part = title_match.group("a")
            b_part = title_match.group("b")
            prefix_text = title_match.group("any")
            postfix_text = title_match.group("anyback")
            if b_part:
                continue
            a_part = int(a_part)
            for spd, spread_range in valid_spreads_data.items():
                if a_part in spread_range:
                    im_data = _ExportedImage(cast(Path, image.access()), prefix_text, postfix_text)
                    exported_imgs[spd]["imgs"].append(im_data)

    total_match_spread = len(list(exported_imgs.keys()))
    current = 1

    direction = SpreadDirection.RTL if reverse else SpreadDirection.LTR

    for imgs in exported_imgs.values():
        console.status(f"Joining spreads: {current}/{total_match_spread}")

        # Rename back
        pattern = imgs["pattern"]
        pattern.sort()
        first_val = pattern[0]
        last_val = pattern[-1]
        first_img = imgs["imgs"][0]
        pre_t = first_img.prefix or ""
        post_t = first_img.postfix or ""

        final_filename = f"{pre_t}p{first_val:03d}-{last_val:03d}{post_t}"

        all_img_paths = [x.path for x in imgs["imgs"]]
        loaded_images = [open_image(p).load() for p in all_img_paths]

        joined_image = join_spreads(loaded_images, direction, gap=gap)
        extension = select_exts(all_img_paths)
        if image_fmt != "auto":
            extension = f".{image_fmt}"
        final_filename += extension

        _save_output(joined_image, path_or_archive / final_filename, quality)
        current += 1
    console.stop_status(f"Joined {total_match_spread} spreads")

    BACKUP_DIR = path_or_archive / "backup"
    BACKUP_DIR.mkdir(exist_ok=True)
    console.info("Backing up old files to: {}".format(BACKUP_DIR))
    for img_data in exported_imgs.values():
        for image in img_data["imgs"]:
            try:
                mv(image.path, BACKUP_DIR / Path(image.path.name).name)
            except FileNotFoundError:
                pass


@spreads.command(name="split", help="Split a joined spreads into two images", cls=NMangaCommandHandler)
@options.path_or_archive(disable_archive=True)
@quality_option
@reverse_direction
@format_output
@gap_option
@options.threads
@time_program
def spreads_split(
    path_or_archive: Path,
    quality: float,
    reverse: bool,
    image_fmt: str,
    gap: int,
    threads: int,
):
    """
    Split a joined spreads into two images
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    image_list: list[_SplitSpreads] = []
    page_re = RegexCollection.page_re()
    console.info("Collecting image for spreads...")
    with file_handler.MangaArchive(path_or_archive) as archive:
        for image, _ in archive:
            title_match = page_re.match(image.stem)

            if title_match is None:
                console.warning("Unmatching file name: {}".format(image.filename))
                continue

            a_part = title_match.group("a")
            b_part = title_match.group("b")
            prefix_text = title_match.group("any")
            postfix_text = title_match.group("anyback")
            if not b_part:
                continue
            a_part = int(a_part)
            b_part = int(b_part)
            im_data = _ExportedImage(cast(Path, image.access()), prefix_text, postfix_text)
            split_spread = _SplitSpreads(img=im_data, a_part=a_part, b_part=b_part)
            image_list.append(split_spread)
    console.info(f"Found {len(image_list)} spreads to split")

    if image_list:
        direction = SpreadDirection.RTL if reverse else SpreadDirection.LTR
        progress = console.make_progress()
        task = progress.add_task("Splitting spreads...", finished_text="Split spreads", total=len(image_list))
        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, image_list)) as (pool, _):
            for _ in pool.imap_unordered(
                _runner_spreads_split_star,
                ((split_spread, path_or_archive, quality, image_fmt, direction, gap) for split_spread in image_list),
            ):
                progress.update(task, advance=1)
        console.stop_progress(progress, f"Split {len(image_list)} spreads")

    BACKUP_DIR = path_or_archive / "backup"
    BACKUP_DIR.mkdir(exist_ok=True)
    for image in image_list:
        try:
            mv(image.img.path, BACKUP_DIR / image.img.path.name)
        except FileNotFoundError:
            pass


@spreads.command(name="detect", help="Detect which consecutive pages form a spread", cls=NMangaCommandHandler)
@options.path_or_archive(disable_archive=True)
@reverse_direction
@click.option(
    "-t",
    "--threads",
    "threads",
    default=None,
    type=click.IntRange(1),
    help="How many pages to analyse at once, defaults to every core",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print the pairs as a JSON list instead of a table",
)
@time_program
def spreads_detect(
    path_or_archive: Path,
    reverse: bool,
    threads: int | None,
    as_json: bool,
):
    """
    Detect which consecutive pages form a spread.

    Print the pairs as `A-B`, ready to pass to `nmanga spreads join -s A-B`.
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    page_re = RegexCollection.page_re()
    pages = {}
    with file_handler.MangaArchive(path_or_archive) as archive:
        for image, _ in archive:
            title_match = page_re.match(image.stem)
            if title_match is None or title_match.group("b"):
                continue
            pages[int(title_match.group("a"))] = open_image(cast(Path, image.access()))

    if len(pages) < 2:
        console.warning(f"Found fewer than two pages in {path_or_archive}, nothing to detect.")
        return 1

    console.info(f"Detecting spreads across {len(pages)} pages...")
    results = detect_spreads(pages, rtl=reverse, threads=threads)

    pairs = [(result.left, result.right) for result in results]
    if as_json:
        console.console.print(json.dumps(pairs))
        return 0

    if not results:
        console.info("No spreads detected.")
        return 0

    for result in results:
        score = result.score
        suffix = "" if score is None else f"  ({score.reason} seam={score.seam_ratio:.2f})"
        console.info(f"  p{result.left:03d}-p{result.right:03d}{suffix}")

    console.success(f"Detected {len(pairs)} spreads.")
    console.info("Join them with: nmanga spreads join -s " + " -s ".join(f"{a}-{b}" for a, b in pairs))
    return 0
