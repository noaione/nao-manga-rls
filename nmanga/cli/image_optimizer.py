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

# Image optimizer command
# This file is part of nmanga.
from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

import rich_click as click

from .. import file_handler, term
from ..common import AsyncImageWriter
from ..encoder import encode_jpeg_bytes, encode_jxl_bytes, jxl_threads_per_page, load_image
from ..optimizer import OptimizeSummary, is_optimizable, optimize_files
from . import options
from ._deco import check_config_first, time_program
from .base import NMangaCommandHandler, WithMutuallyExclusiveOption

console = term.get_console()


@click.command(
    name="optimize",
    help="Optimize PNG and JPEG images without touching their pixels",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-ax",
    "--aggressive",
    "aggresive_mode",
    is_flag=True,
    default=False,
    show_default=True,
    help="Spend more effort on PNG, and re-encode a JPEG at quality 97 when that is smaller",
)
@click.option(
    "-l",
    "--level",
    "png_level",
    default=2,
    show_default=True,
    type=click.IntRange(0, 6),
    help="oxipng preset for PNG files, higher values spend longer for smaller files",
)
@options.threads
@options.recursive
@check_config_first
@time_program
def image_optimizer(
    path_or_archive: Path,
    aggresive_mode: bool,
    png_level: int,
    threads: int,
    recursive: bool,
):  # pragma: no cover
    """
    Optimize PNG and JPEG images without touching their pixels
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates = _collect_candidates(path_or_archive, recursive, action="optimize")

    console.info(f"Using {threads} CPU threads for processing.")
    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images: list[Path] = [img_path for img_path, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        targets = [img_path for img_path in all_images if is_optimizable(img_path)]
        if not targets:
            console.warning(f"No PNG or JPEG images found in {path_real}, skipping.")
            continue
        if len(targets) < len(all_images):
            console.info(f"Skipping {len(all_images) - len(targets)} images lukisan cannot optimize.")

        progress = console.make_progress()
        task = progress.add_task("Optimizing images...", finished_text="Optimized images", total=len(targets))

        summary = optimize_files(
            targets,
            threads=threads,
            aggressive=aggresive_mode,
            level=png_level,
            on_optimized=lambda _, bar=progress, task_id=task: bar.advance(task_id),
        )
        console.stop_progress(progress, _optimize_message(summary), skip_total=True)

    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


def _optimize_message(summary: OptimizeSummary) -> str:
    """
    Summarize a batch of optimizations.

    :param summary: The batch totals
    :return: The message to print
    """

    message = f"Optimized {summary.optimized} of {summary.optimized + summary.unchanged} images"
    if summary.before > 0:
        message += f", saved {_format_size(summary.saved)} ({summary.saved_percent:.2f}%)"
    if summary.skipped > 0:
        message += f", skipped {summary.skipped} unsupported"
    return message


def _format_size(size: int) -> str:
    """
    Render a byte count with a binary unit.

    :param size: The size in bytes
    :return: The human readable size
    """

    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} GB"


def _collect_candidates(path_or_archive: Path, recursive: bool, *, action: str = "convert") -> list[Path]:
    """
    Collect the folders to process.

    :param path_or_archive: The root folder to process
    :param recursive: Whether to walk every nested comic folder
    :param action: The verb to use when reporting the count
    :return: The folders to process
    """

    if not recursive:
        return [path_or_archive]

    console.info(f"Recursively collecting folder in {path_or_archive}...")
    candidates = list(file_handler.collect_all_comics(path_or_archive, dir_only=True))
    console.info(f"Found {len(candidates)} archives/folders to {action}.")
    return candidates


@click.command(
    name="jpegify",
    help="Convert images to JPEG to save space",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-q",
    "--quality",
    "jpeg_quality",
    default=98,
    show_default=True,
    type=click.IntRange(1, 100),
    help="Quality of the output JPEG images (1-100)",
)
@click.option(
    "-ps",
    "--progressive-search",
    "progressive_search",
    is_flag=True,
    default=False,
    show_default=True,
    help="Search the progressive scan scripts and keep the smallest output, slower to encode",
)
@options.dest_output(optional=False)
@options.threads
@options.recursive
@options.force
@check_config_first
@time_program
def image_jpegify(
    path_or_archive: Path,
    jpeg_quality: int,
    progressive_search: bool,
    dest_output: Path,
    threads: int,
    recursive: bool,
    force: bool,
):  # pragma: no cover
    """
    Convert images to JPEG to save space
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates = _collect_candidates(path_or_archive, recursive)
    encoder = partial(encode_jpeg_bytes, quality=jpeg_quality, progressive_search=progressive_search)

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        image_candidates: list[Path] = [
            img_path for img_path, _, _, _ in file_handler.collect_image_from_folder(path_real)
        ]
        total_images = len(image_candidates)
        if total_images <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name

        real_output.mkdir(parents=True, exist_ok=True)

        progress = console.make_progress()
        task = progress.add_task("Converting images...", finished_text="Converted images", total=total_images)

        console.info(f"Using {threads} CPU threads for processing.")
        with AsyncImageWriter(workers=threads, encode=encoder, on_written=partial(progress.advance, task)) as writer:
            for img_path in image_candidates:
                dest_path = real_output / f"{img_path.stem}.jpg"
                if dest_path.exists() and not force:
                    console.warning(f"Skipping existing file: {dest_path}")
                    progress.update(task, advance=1)
                    continue

                writer.submit(load_image(img_path), dest_path)
        console.stop_progress(progress, f"Converted {total_images} images to JPEG.", skip_total=True)
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


@click.command(
    name="jxlify",
    help="Convert images to JXL to save space with jixel",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-q",
    "--quality",
    "jxl_quality",
    cls=WithMutuallyExclusiveOption,
    show_default=False,
    type=click.IntRange(1, 100),
    help="Quality of the output JXL images (1-100)",
    mutex_with=["jxl_distance", "jxl_quality"],
)
@click.option(
    "-d",
    "--distance",
    "jxl_distance",
    cls=WithMutuallyExclusiveOption,
    default=1.0,
    show_default=True,
    type=click.FloatRange(0.0, 25.0),
    help="Target visual distance in JND units, range: 0.0 .. 25.0. 1.0 is visually lossless, "
    "0.0 encodes losslessly, take priority compared to --quality",
    mutex_with=["jxl_distance", "jxl_quality"],
)
@click.option(
    "-e",
    "--effort",
    "encoder_effort",
    cls=WithMutuallyExclusiveOption,
    default=9,
    show_default=True,
    type=click.IntRange(1, 10),
    help="Higher values allow more computation, generally achieving smaller output at same quality.",
)
@options.dest_output(optional=False)
@options.threads
@options.recursive
@options.force
@check_config_first
@time_program
def image_jxlify(
    path_or_archive: Path,
    jxl_quality: int | None,
    jxl_distance: float,
    encoder_effort: int,
    dest_output: Path,
    threads: int,
    recursive: bool,
    force: bool,
):  # pragma: no cover
    """
    Convert images to JPEG XL to save space
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates = _collect_candidates(path_or_archive, recursive)

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        image_candidates: list[Path] = [
            img_path for img_path, _, _, _ in file_handler.collect_image_from_folder(path_real)
        ]
        total_images = len(image_candidates)
        if total_images <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name

        real_output.mkdir(parents=True, exist_ok=True)

        progress = console.make_progress()
        task = progress.add_task("Converting images...", finished_text="Converted images", total=total_images)

        encoder = partial(
            encode_jxl_bytes,
            quality=jxl_quality,
            distance=jxl_distance,
            effort=encoder_effort,
            threads=jxl_threads_per_page(threads, total_images),
        )
        console.info(f"Using {threads} CPU threads for processing.")
        with AsyncImageWriter(workers=threads, encode=encoder, on_written=partial(progress.advance, task)) as writer:
            for img_path in image_candidates:
                dest_path = real_output / f"{img_path.stem}.jxl"
                if dest_path.exists() and not force:
                    console.warning(f"Skipping existing file: {dest_path}")
                    progress.update(task, advance=1)
                    continue

                writer.submit(load_image(img_path), dest_path)
        console.stop_progress(progress, f"Converted {total_images} images to JXL.", skip_total=True)
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


@click.command(
    name="mixmatch",
    help="Mix and match images from two directories",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True, param_name="dir_a")
@options.path_or_archive(disable_archive=True, param_name="dir_b")
@options.dest_output(optional=False)
@check_config_first
@time_program
def image_mixmatch(
    dir_a: Path,
    dir_b: Path,
    dest_output: Path,
):
    """
    Mix and match images from two directories
    """

    if not dir_a.is_dir():
        raise click.BadParameter(
            f"{dir_a} is not a directory. Please provide a directory.",
            param_hint="dir_a",
        )

    if not dir_b.is_dir():
        raise click.BadParameter(
            f"{dir_b} is not a directory. Please provide a directory.",
            param_hint="dir_b",
        )

    console.info(f"Mixing and matching images from {dir_a} and {dir_b}...")

    images_a = sorted([img_path for img_path, _, _, _ in file_handler.collect_image_from_folder(dir_a)])
    images_b = sorted([img_path for img_path, _, _, _ in file_handler.collect_image_from_folder(dir_b)])

    total_images = min(len(images_a), len(images_b))
    console.info(f"Found {len(images_a)} images in dir_a and {len(images_b)} images in dir_b.")
    console.info(f"Mixing and matching {total_images} images...")

    dest_output.mkdir(parents=True, exist_ok=True)

    progress = console.make_progress()
    task = progress.add_task(
        "Mixing and matching images...", finished_text="Mixed and matched images", total=total_images
    )

    for file_a, file_b in zip(images_a, images_b, strict=True):
        console.log(f"Dir A Image: {file_a}, Dir B Image: {file_b}")
        a_stem = file_a.stem
        b_stem = file_b.stem
        if a_stem != b_stem:
            console.warning(f"Image name mismatch: {a_stem} vs {b_stem}")
            progress.update(task, advance=1)
            continue

        a_size = file_a.stat().st_size
        b_size = file_b.stat().st_size
        console.log(f"Sizes: Dir A: {a_size}, Dir B: {b_size}")
        # Take smaller
        chosen_file = file_a if a_size <= b_size else file_b
        dest_file = dest_output / chosen_file.name
        if dest_file.exists():
            console.warning(f"Skipping existing file: {dest_file}")
        else:
            # Copy
            shutil.copy2(chosen_file, dest_file)
        progress.update(task, advance=1)

    console.stop_progress(progress, f"Mixed and matched {total_images} images.")
