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

# Image rescaler using gambaran

from __future__ import annotations

from enum import Enum
from pathlib import Path

import rich_click as click

from .. import file_handler, term
from ..common import lowest_or, threaded_worker
from ..encoder import open_image, save_image
from ..ogsov import detect_image_color
from ..resizer import KERNEL_CHOICES, ResizeKernel, ResizeMode, ResizeTarget
from ..resizer import rescale_image as rescale_image_func
from . import options
from ._deco import check_config_first, time_program
from .base import NMangaCommandHandler

console = term.get_console()


class RescaleResult(int, Enum):
    PROCESSED = 1
    SKIPPED = 2


def _runner_rescale_threaded(
    log_q: term.MessageOrInterface,
    img_path: Path,
    output_dir: Path,
    target: ResizeTarget,
    kernel: ResizeKernel,
    force: bool = False,
) -> RescaleResult:
    cnsl = term.with_thread_queue(log_q)

    dest_path = output_dir / f"{img_path.stem}.png"
    if dest_path.exists() and not force:
        cnsl.warning(f"Skipping existing file: {dest_path}")
        return RescaleResult.SKIPPED

    rescaled_img = rescale_image_func(open_image(img_path).load(), target=target, kernel=kernel)
    save_image(rescaled_img, dest_path, "png")
    return RescaleResult.PROCESSED


def _runner_rescale_threaded_star(
    args: tuple[term.MessageQueue, Path, Path, ResizeTarget, ResizeKernel, bool],
) -> RescaleResult:
    return _runner_rescale_threaded(*args)


def _runner_rescale2_threaded(
    log_q: term.MessageOrInterface,
    img_path: Path,
    output_dir: Path,
    target: ResizeTarget,
    color_kernel: ResizeKernel,
    gray_kernel: ResizeKernel,
    force: bool = False,
) -> RescaleResult:
    cnsl = term.with_thread_queue(log_q)
    dest_path = output_dir / f"{img_path.stem}.png"
    if dest_path.exists() and not force:
        cnsl.warning(f"Skipping existing file: {dest_path}")
        return RescaleResult.SKIPPED

    img = open_image(img_path).load()
    kernel = gray_kernel if not detect_image_color(img).is_color else color_kernel
    rescaled_img = rescale_image_func(img, target=target, kernel=kernel)
    save_image(rescaled_img, dest_path, "png")
    return RescaleResult.PROCESSED


def _runner_rescale2_threaded_star(
    args: tuple[
        term.MessageQueue,
        Path,
        Path,
        ResizeTarget,
        ResizeKernel,
        ResizeKernel,
        bool,
    ],
) -> RescaleResult:
    return _runner_rescale2_threaded(*args)


@click.command(
    "rescale",
    help="Rescale images in a directory using various algorithms.",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output()
@click.option(
    "-k",
    "--kernel",
    type=click.Choice(KERNEL_CHOICES),
    required=True,
    help="Rescaling kernel to use, one of gambaran's own kernels.",
)
@click.option(
    "-fr",
    "--factor",
    type=options.FLOAT_INT,
    help="Scaling factor to rescale images by (e.g., 2 for 2x upscaling).",
    required=False,
)
@click.option(
    "-w",
    "--width",
    type=options.POSITIVE_INT,
    help="Target width to resize images to.",
    required=False,
)
@click.option(
    "-ht",
    "--height",
    type=options.POSITIVE_INT,
    help="Target height to resize images to.",
    required=False,
)
@click.option(
    "-m",
    "--mode",
    type=click.Choice(ResizeMode),
    show_default=True,
    default=ResizeMode.Fit,
    help="Resizing mode to use when both width and height are specified.",
)
@options.recursive
@options.threads_alt
@options.force
@check_config_first
@time_program
def rescale_image(
    path_or_archive: Path,
    dest_output: Path,
    kernel: ResizeKernel,
    factor: float | int | None,
    width: int | None,
    height: int | None,
    mode: ResizeMode,
    recursive: bool,
    threads: int,
    force: bool,
) -> None:
    """Rescale images in a directory using various algorithms."""
    real_kernel = ResizeKernel(kernel)
    console.info("Preparing rescaling task...")

    candidates: list[Path] = []
    if not recursive:
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively collecting folder in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} archives/folders to denoise.")

    real_target = ResizeTarget(mode=mode, factor=factor, width=width, height=height)
    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")

        all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        total_files = len(all_files)
        if total_files <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        console.info(f"Found {total_files} files in the directory.")

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
        real_output.mkdir(parents=True, exist_ok=True)

        results: list[RescaleResult] = []
        progress = console.make_progress()
        task = progress.add_task("Processing images...", finished_text="Processed images", total=total_files)

        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
            for result in pool.imap_unordered(
                _runner_rescale_threaded_star,
                ((log_q, img_path, real_output, real_target, real_kernel, force) for img_path in all_files),
            ):
                results.append(result)
                progress.update(task, advance=1)

        console.stop_progress(progress, f"Processed {total_files} images.")
        processed_count = sum(1 for r in results if r == RescaleResult.PROCESSED)
        ignored_count = sum(1 for r in results if r == RescaleResult.SKIPPED)

        if processed_count > 0:
            console.info(f"Rescaled {processed_count} images.")
        if ignored_count > 0:
            console.info(f"Skipped {ignored_count} existing images.")
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


@click.command(
    "rescale2",
    help="Rescale images using separate kernels for color and gray pages.",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output()
@click.option(
    "-ck",
    "--color-kernel",
    type=click.Choice(KERNEL_CHOICES),
    required=True,
    help="Resampling kernel for color pages, one of gambaran's own kernels.",
)
@click.option(
    "-gk",
    "--gray-kernel",
    type=click.Choice(KERNEL_CHOICES),
    required=True,
    help="Resampling kernel for gray pages, one of gambaran's own kernels.",
)
@click.option(
    "-fr",
    "--factor",
    type=options.FLOAT_INT,
    help="Scaling factor to rescale images by (e.g., 2 for 2x upscaling).",
    required=False,
)
@click.option(
    "-w",
    "--width",
    type=options.POSITIVE_INT,
    help="Target width to resize images to.",
    required=False,
)
@click.option(
    "-ht",
    "--height",
    type=options.POSITIVE_INT,
    help="Target height to resize images to.",
    required=False,
)
@click.option(
    "-m",
    "--mode",
    type=click.Choice(ResizeMode),
    show_default=True,
    default=ResizeMode.Fit,
    help="Resizing mode to use when both width and height are specified.",
)
@options.recursive
@options.threads_alt
@options.force
@check_config_first
@time_program
def rescale2(
    path_or_archive: Path,
    dest_output: Path,
    color_kernel: ResizeKernel,
    gray_kernel: ResizeKernel,
    factor: float | int | None,
    width: int | None,
    height: int | None,
    mode: ResizeMode,
    recursive: bool,
    threads: int,
    force: bool,
) -> None:
    """Rescale images with one kernel for color pages and another for gray pages."""
    real_color_kernel = ResizeKernel(color_kernel)
    real_gray_kernel = ResizeKernel(gray_kernel)
    console.info("Preparing rescaling task...")

    candidates: list[Path] = []
    if not recursive:
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively collecting folder in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} archives/folders to rescale.")

    real_target = ResizeTarget(mode=mode, factor=factor, width=width, height=height)
    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")

        all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        total_files = len(all_files)
        if total_files <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        console.info(f"Found {total_files} files in the directory.")

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
        real_output.mkdir(parents=True, exist_ok=True)

        results: list[RescaleResult] = []
        progress = console.make_progress()
        task = progress.add_task("Processing images...", finished_text="Processed images", total=total_files)

        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
            for result in pool.imap_unordered(
                _runner_rescale2_threaded_star,
                (
                    (
                        log_q,
                        img_path,
                        real_output,
                        real_target,
                        real_color_kernel,
                        real_gray_kernel,
                        force,
                    )
                    for img_path in all_files
                ),
            ):
                results.append(result)
                progress.update(task, advance=1)

        console.stop_progress(progress, f"Processed {total_files} images.")
        processed_count = sum(1 for result in results if result == RescaleResult.PROCESSED)
        ignored_count = sum(1 for result in results if result == RescaleResult.SKIPPED)

        if processed_count > 0:
            console.info(f"Rescaled {processed_count} images.")
        if ignored_count > 0:
            console.info(f"Skipped {ignored_count} existing images.")
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")
