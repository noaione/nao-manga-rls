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

# Automatically posterize images based on shade analysis

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import lukisan
import rich_click as click

from .. import file_handler, term
from ..autolevel import (
    PosterizePointMethod,
    analyze_gray_shades,
    analyze_gray_shades_raw,
    detect_nearest_bpc,
    npow2,
    posterize_image_by_bits,
    posterize_image_by_shades,
)
from ..common import lowest_or, threaded_worker
from ..encoder import open_image, save_image
from ..lazy import get_numpy
from . import options
from ._deco import time_program
from .base import NMangaCommandHandler

console = term.get_console()


class PosterizedResult(int, Enum):
    PROCESSED = 1
    COPIED = 2


@dataclass
class SsimOption:
    enabled: bool
    minimum: float


def _posterize_simple_wrapper(
    log_q: term.MessageQueue,
    img_path: Path,
    dest_output: Path,
    num_bits: int,
    method: PosterizePointMethod,
    ssim: SsimOption,
) -> PosterizedResult:
    img = open_image(img_path).load()

    posterized = posterize_image_by_bits(img, num_bits, method=method)

    dest_path = dest_output / img_path.with_suffix(".png").name
    if ssim.enabled:
        np = get_numpy()
        cnsl = term.with_thread_queue(log_q)
        ref_rgb = np.ascontiguousarray(img.convert("RGB", bit_depth=8), dtype=np.uint8)
        dist_rgb = np.ascontiguousarray(posterized.convert("RGB", bit_depth=8), dtype=np.uint8)
        score = lukisan.ssimulacra2(ref_rgb, dist_rgb, img.width, img.height, format="rgb8")
        cnsl.log(f"SSIM score for {img_path.name}: {score}")
        # if score is lower than minimum, copy file
        if score < ssim.minimum:
            if dest_path.exists():
                cnsl.warning(f"Skipping existing file: {dest_path}")
                return PosterizedResult.COPIED
            shutil.copy2(img_path, dest_path)
            return PosterizedResult.COPIED

    save_image(posterized, dest_path, "png")
    return PosterizedResult.PROCESSED


def _posterize_simple_wrapper_star(args: tuple[term.MessageQueue, Path, Path, int, PosterizePointMethod, SsimOption]):
    return _posterize_simple_wrapper(*args)


@click.command(
    name="posterize",
    help="Force posterize images to a specific bit depth",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output(optional=False)
@click.option(
    "-b",
    "--bits",
    "num_bits",
    type=click.IntRange(1, 8),
    default=4,
    show_default=True,
    help="The number of bits to posterize the image to (1-8)",
)
@click.option(
    "-m",
    "--method",
    "posterize_method",
    type=click.Choice(["even", "lloyd"], case_sensitive=False),
    default="lloyd",
    show_default=True,
    help="The method to use for posterization",
)
@click.option(
    "-ssim",
    "--use-ssimulacra2",
    "use_ssimulacra2",
    is_flag=True,
    default=False,
    help="Try to detect and fix bad posterization using SSIMULACRA2",
)
@click.option(
    "-smin",
    "--ssim-min",
    "ssim_min",
    type=click.FloatRange(0.0, 100.0),
    default=80.0,  # anything above 80% is good
    show_default=True,
    help="The minimum SSIM score for an image to be considered good",
)
@options.threads
@options.recursive
@time_program
def posterize_simple(
    path_or_archive: Path,
    dest_output: Path,
    num_bits: int,
    posterize_method: str,
    use_ssimulacra2: bool,
    ssim_min: float,
    threads: int,
    recursive: bool,
):
    """
    Posterize images in a directory to a specific bit depth.

    This will always use PNG as the output format.
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates: list[Path] = []
    if not recursive:
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively collecting folder in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} archives/folders to posterize.")

    if not candidates and recursive:
        console.warning("No valid folders found to posterize.")
        return 1

    post_method = PosterizePointMethod.from_str(posterize_method)

    if use_ssimulacra2:
        console.info(f"Using lukisan SSIMULACRA2 to detect and fix bad posterization... (minimum score {ssim_min})")

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        total_files = len(all_files)
        if total_files <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        console.info(f"Found {total_files} files in the directory.")
        ssim_opt = SsimOption(enabled=use_ssimulacra2, minimum=ssim_min)

        progress = console.make_progress()
        task = progress.add_task("Posterizing images...", finished_text="Posterized images", total=total_files)

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
        real_output.mkdir(parents=True, exist_ok=True)

        results: list[PosterizedResult] = []
        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
            for result in pool.imap_unordered(
                _posterize_simple_wrapper_star,
                [(log_q, img_path, real_output, num_bits, post_method, ssim_opt) for img_path in all_files],
            ):
                results.append(result)
                progress.update(task, advance=1)

        console.stop_progress(progress, f"Posterized {total_files} images to {num_bits} bits.", skip_total=True)

        posterized_count = sum(1 for result in results if result == PosterizedResult.PROCESSED)
        copied_count = sum(1 for result in results if result == PosterizedResult.COPIED)

        if copied_count > 0:
            console.info(f"Copied {copied_count} images without posterization.")
        if posterized_count > 0:
            console.info(f"Posterized {posterized_count} images.")
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


def _autoposterize_wrapper(
    log_q: term.MessageOrInterface, img_path: Path, dest_output: Path, threshold: float, use_palette_mode: bool
) -> PosterizedResult:
    img = open_image(img_path).load()
    dest_path = dest_output / img_path.with_suffix(".png").name

    shades = analyze_gray_shades_raw(img, threshold)
    shade_count = len(shades.shades)
    bpc_count = npow2(max(math.ceil(math.log2(shade_count)), 1)) if shade_count > 1 else 1
    if bpc_count >= 8:
        # same 8bpc, just copy the image
        if dest_path.exists():
            cnsl = term.with_thread_queue(log_q)
            cnsl.warning(f"Skipping existing file: {dest_path}")
            return PosterizedResult.COPIED
        shutil.copy2(img_path, dest_path)
        return PosterizedResult.COPIED

    if use_palette_mode:
        posterized = posterize_image_by_bits(img, bpc_count)
    else:
        posterized = posterize_image_by_shades(img, shades)

    save_image(posterized, dest_path, "png")
    return PosterizedResult.PROCESSED


def _autoposterize_wrapper_star(args: tuple[term.MessageQueue, Path, Path, float, bool]) -> PosterizedResult:
    return _autoposterize_wrapper(*args)


@click.command(
    name="autoposterize",
    help="(Experimental) Analyze and posterize images to optimal bit depth",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output(optional=False)
@click.option(
    "-th",
    "--threshold",
    "threshold_pct",
    type=click.FloatRange(0.0, 100.0),
    default=0.01,
    show_default=True,
    help="The threshold percentage to consider a shade as significant (0-100%)",
)
@click.option(
    "-pm",
    "--palette-mode",
    "use_palette_mode",
    is_flag=True,
    default=False,
    help="Use palette mode for posterization instead of direct color mapping (may produce better results)",
)
@options.threads
@options.recursive
@time_program
def auto_posterize(
    path_or_archive: Path,
    dest_output: Path,
    threshold_pct: float,
    use_palette_mode: bool,
    threads: int,
    recursive: bool,
):
    """
    Automatically analyze and posterize images in a directory to an optimal bit depth using Pillow.

    This will always use PNG as the output format.
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    if math.isclose(threshold_pct, 0.0):
        raise click.BadParameter(
            "Threshold percentage cannot be 0.0, as this will consider all shades as significant.",
            param_hint="threshold_pct",
        )

    candidates: list[Path] = []
    if not recursive:
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively collecting folder in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} archives/folders to autoposterize.")

    if not candidates and recursive:
        console.warning("No valid folders found to autoposterize.")
        return 1

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")

        all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        total_files = len(all_files)
        if total_files <= 0:
            console.warning(f"No images found in {path_real}, skipping.")
            continue
        console.info(f"Found {total_files} files in the directory.")

        progress = console.make_progress()
        taks = progress.add_task(
            "Auto-posterizing images...", finished_text="Auto-posterized images", total=total_files
        )

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
        real_output.mkdir(parents=True, exist_ok=True)

        results: list[PosterizedResult] = []
        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
            for result in pool.imap_unordered(
                _autoposterize_wrapper_star,
                [(log_q, img_path, real_output, threshold_pct, use_palette_mode) for img_path in all_files],
            ):
                results.append(result)
                progress.update(taks, advance=1)

        console.stop_progress(progress, f"Auto-posterized {total_files} images.")
        posterized_count = sum(1 for result in results if result == PosterizedResult.PROCESSED)
        copied_count = sum(1 for result in results if result == PosterizedResult.COPIED)

        if copied_count > 0:
            console.info(f"Copied {copied_count} images without autoposterize.")
        if posterized_count > 0:
            console.info(f"Posterized {posterized_count} images.")

    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


@click.command(
    name="analyze-shades",
    help="(Experimental) Analyze and show the gray shades in images in a directory using Pillow",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-th",
    "--threshold",
    "threshold_pct",
    type=click.FloatRange(0.0, 100.0),
    default=0.01,
    show_default=True,
    help="The threshold percentage to consider a shade as significant (0-100%)",
)
@time_program
def analyze_shades(
    path_or_archive: Path,
    threshold_pct: float,
):
    """
    Analyze and show the gray shades in images in a directory using Pillow.
    """
    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    if math.isclose(threshold_pct, 0.0):
        raise click.BadParameter(
            "Threshold percentage cannot be 0.0, as this will consider all shades as significant.",
            param_hint="threshold_pct",
        )

    all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]
    total_files = len(all_files)
    console.info(f"Found {total_files} files in the directory.")

    progress = console.make_progress()
    task = progress.add_task("Analyzing images...", finished_text="Analyzed images", total=total_files)
    for image_path in all_files:
        shades = analyze_gray_shades(open_image(image_path).load(), threshold_pct)
        if len(shades) == 0:
            console.info(f"No significant shades found in {image_path}")
            continue

        closest_bpc = detect_nearest_bpc(shades)
        total_shades = len(shades)
        console.info(f"Shades found in {image_path}: (Total: {total_shades}, Closest bpc: {closest_bpc}bpp)")
        progress.update(task, advance=1)

    console.stop_progress(progress, f"Analyzed {total_files} images!")
