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

# Automatically adjust image levels with goresan.

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence, TypedDict

import rich_click as click

from .. import file_handler, term
from ..autolevel import (
    LevellingPolicy,
    PagePeakAnalysis,
    ResolvedPageLevels,
    analyze_book_peak_page_star,
    apply_levels,
    find_local_peak,
    find_local_peak_legacy,
    gamma_correction,
    resolve_book_peaks,
)
from ..common import lowest_or, threaded_worker
from ..encoder import open_image, save_image
from . import options
from ._deco import time_program
from .base import NMangaCommandHandler

console = term.get_console()


class AutoLevelResult(int, Enum):
    PROCESSED = 1
    GRAYSCALED = 2
    COPIED = 3


def _analyze_book_peak_pages(
    img_paths: Sequence[Path],
    upper_limit: int,
    peak_min_pct: float | None,
    peak_prom_pct: float | None,
    no_white: bool,
    threads: int,
) -> dict[Path, PagePeakAnalysis]:
    pages: dict[Path, PagePeakAnalysis] = {}
    progress = console.make_progress()
    task = progress.add_task("Analyzing book peaks...", finished_text="Analyzed book peaks", total=len(img_paths))
    with threaded_worker(console, lowest_or(threads, img_paths)) as (pool, _):
        for img_path, page in pool.imap_unordered(
            analyze_book_peak_page_star,
            ((path, upper_limit, peak_min_pct, peak_prom_pct, no_white) for path in img_paths),
        ):
            pages[img_path] = page
            progress.update(task, advance=1)
    console.stop_progress(progress, f"Analyzed book peaks for {len(img_paths)} images.")
    return pages


@dataclass
class Autolevel2Config:
    upper_limit: int
    peak_offset: int
    peak_min_pct: float | None
    peak_prom_pct: float | None
    force_gray: bool
    keep_colorspace: bool
    image_fmt: str
    no_white: bool
    levelling_lower_limit: int = 8
    levelling_upper_limit: int = 55
    book_peak_tolerance: int = 6
    book_peak_fallback: bool = True

    @property
    def policy(self) -> LevellingPolicy:
        """How this config decides what a page is levelled by."""
        return LevellingPolicy(
            lower_limit=self.levelling_lower_limit,
            upper_limit=self.levelling_upper_limit,
            peak_offset=self.peak_offset,
            book_peak_tolerance=self.book_peak_tolerance,
            book_peak_fallback=self.book_peak_fallback,
        )


def _autolevel2_wrapper(
    log_q: term.MessageOrInterface,
    img_path: Path,
    dest_output: Path,
    config: Autolevel2Config,
    is_legacy: bool,
    resolved_levels: ResolvedPageLevels | None = None,
) -> AutoLevelResult:
    img = open_image(img_path).load()
    if resolved_levels is not None:
        black_level = resolved_levels.black_level or 0
        white_level = resolved_levels.white_level
        skip_levels = resolved_levels.black_level is None
    elif not is_legacy:
        black_level, white_level, _ = find_local_peak(
            img,
            upper_limit=config.upper_limit,
            peak_percentage=config.peak_min_pct,
            peak_prominence=config.peak_prom_pct,
            skip_white_check=config.no_white,
        )
        skip_levels = False
    else:
        black_level, white_level, _ = find_local_peak_legacy(
            img, upper_limit=config.upper_limit, skip_white_peaks=config.no_white
        )
        skip_levels = False

    cnsl = term.with_thread_queue(log_q)

    is_black_bad = black_level <= 0
    is_white_bad = white_level >= 255 if not config.no_white else False

    if (
        skip_levels
        or (is_black_bad and is_white_bad and not config.no_white)  # both levels are bad
        or (is_black_bad and config.no_white)
        or black_level > config.upper_limit
    ):
        dest_path = dest_output / img_path.name
        if config.force_gray:
            save_image(img.convert("L"), dest_path.with_suffix(".png"), "png")
            return AutoLevelResult.GRAYSCALED

        if dest_path.exists():
            cnsl.warning(f"Skipping existing file: {dest_path}")
            return AutoLevelResult.COPIED
        shutil.copy2(img_path, dest_path)
        return AutoLevelResult.COPIED

    dest_path = dest_output / img_path.with_suffix(f".{config.image_fmt}").name
    if dest_path.exists():
        cnsl.warning(f"Skipping existing file: {dest_path}")
        return AutoLevelResult.COPIED

    if not config.keep_colorspace:
        # Force convert to grayscale
        img = img.convert("L")
    gamma_correct = gamma_correction(black_level)
    adjusted_img = apply_levels(
        img,
        black_point=black_level + config.peak_offset,
        white_point=255 if config.no_white else white_level,
        gamma=gamma_correct,
    )

    # if jpeg, set quality to 98
    params = {}
    if config.image_fmt == "jpg":
        params["quality"] = 98
    save_image(adjusted_img, dest_path, config.image_fmt, **params)
    return AutoLevelResult.PROCESSED


def _autolevel2_wrapper_star(
    args: tuple[term.MessageQueue, Path, Path, Autolevel2Config, bool, ResolvedPageLevels | None],
) -> AutoLevelResult:
    return _autolevel2_wrapper(*args)


@click.command(
    name="autolevel2",
    help="Automatically adjust the levels of images in a directory (experimental)",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output()
@click.option(
    "-ul",
    "--upper-limit",
    "upper_limit",
    type=click.IntRange(1, 255),
    default=64,
    show_default=True,
    help="The upper limit for finding local peaks in the histogram",
)
@click.option(
    "-pmp",
    "--peak-min-pct",
    "peak_min_pct",
    type=click.FloatRange(0.0, 100.0),
    default=0.25,
    show_default=True,
    help="The minimum percentage of pixels for a peak to be considered valid",
)
@click.option(
    "-ppm",
    "--peak-prominence-pct",
    "peak_prom_pct",
    type=click.FloatRange(0.0, 100.0),
    default=None,
    show_default=True,
    help="Minimum prominence relative to nearby shades to be considered a peak.",
)
@click.option(
    "-po",
    "--peak-offset",
    "peak_offset",
    type=click.IntRange(-100, 100),
    default=0,
    show_default=True,
    help="The offset to add to the detected black level percentage",
)
@click.option(
    "-nbp",
    "--no-book-peak-fallback",
    "no_book_peak_fallback",
    is_flag=True,
    default=False,
    help="Do not use the book's majority peak for pages without a usable local black peak",
)
@click.option(
    "-bpt",
    "--book-peak-tolerance",
    "book_peak_tolerance",
    type=click.IntRange(0, 127),
    default=6,
    show_default=True,
    help=(
        "Pages whose own black peak is more than this above the book's usual peak are a dark tone "
        "rather than their black, so they are levelled by the book's peak"
    ),
)
@click.option(
    "-gr",
    "--force-gray",
    "force_gray",
    is_flag=True,
    default=False,
    help="Force convert all images to grayscale for image that is not autoleveled",
)
@click.option(
    "-kc",
    "--keep-colorspace",
    "keep_colorspace",
    is_flag=True,
    default=False,
    help="Keep the original colorspace of the image instead of converting to grayscale",
)
@click.option(
    "-f",
    "--format",
    "image_fmt",
    default="png",
    show_default=True,
    type=click.Choice(["png", "jpg"]),
    help="The format of the output image",
)
@click.option(
    "--no-white",
    "no_white",
    is_flag=True,
    default=False,
    help="Do not adjust white level, only adjust black level",
)
@click.option(
    "--legacy",
    is_flag=True,
    default=False,
    help="Use legacy autolevel analysis",
)
@options.threads
@options.recursive
@time_program
def autolevel2(
    path_or_archive: Path,
    dest_output: Path,
    upper_limit: int,
    peak_min_pct: float | None,
    peak_prom_pct: float | None,
    peak_offset: int,
    no_book_peak_fallback: bool,
    book_peak_tolerance: int,
    force_gray: bool,
    keep_colorspace: bool,
    image_fmt: str,
    no_white: bool,
    legacy: bool,
    threads: int,
    recursive: bool,
):  # pragma: no cover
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
        console.info(f"Found {len(candidates)} archives/folders to autolevel.")

    if not candidates and recursive:
        console.warning("No valid folders found to autolevel.")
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
        if legacy and not no_book_peak_fallback:
            console.warning("Book-peak fallback needs the current peak analysis and is disabled with --legacy.")
        full_config = Autolevel2Config(
            upper_limit=upper_limit,
            peak_offset=peak_offset,
            peak_min_pct=peak_min_pct,
            peak_prom_pct=peak_prom_pct,
            force_gray=force_gray,
            keep_colorspace=keep_colorspace,
            image_fmt=image_fmt,
            no_white=no_white,
            book_peak_fallback=not no_book_peak_fallback and not legacy,
            book_peak_tolerance=book_peak_tolerance,
        )

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
        real_output.mkdir(parents=True, exist_ok=True)

        resolved_by_path: dict[Path, ResolvedPageLevels] | None = None
        if full_config.book_peak_fallback:
            analyzed_pages = _analyze_book_peak_pages(
                all_files,
                upper_limit,
                peak_min_pct,
                peak_prom_pct,
                no_white,
                threads,
            )
            shared_peak, resolved_by_path = resolve_book_peaks(analyzed_pages, full_config.policy)
            if shared_peak is None:
                console.info("No majority book peak found; pages without a usable local black peak will be skipped.")
            else:
                console.info(f"Using book-wide black peak {shared_peak} for pages without a usable local black peak.")

        results: list[AutoLevelResult] = []
        progress = console.make_progress()
        task = progress.add_task("Processing images...", finished_text="Processed images", total=total_files)

        console.info(f"Using {threads} CPU threads for processing.")
        with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
            for result in pool.imap_unordered(
                _autolevel2_wrapper_star,
                (
                    (
                        log_q,
                        img_path,
                        real_output,
                        full_config,
                        legacy,
                        resolved_by_path.get(img_path) if resolved_by_path is not None else None,
                    )
                    for img_path in all_files
                ),
            ):
                results.append(result)
                progress.update(task, advance=1)

        console.stop_progress(progress, f"Processed {total_files} images.")
        autolevel_count = sum(1 for result in results if result == AutoLevelResult.PROCESSED)
        copied_count = sum(1 for result in results if result == AutoLevelResult.COPIED)
        grayscaled_count = sum(1 for result in results if result == AutoLevelResult.GRAYSCALED)

        if copied_count > 0:
            console.info(f"Copied {copied_count} images without autolevel.")
        if autolevel_count > 0:
            console.info(f"Autoleveled {autolevel_count} images.")
        if grayscaled_count > 0:
            console.info(f"Grayscaled {grayscaled_count} images.")
    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")


def _forcegray_page(log_q: term.MessageOrInterface, img_path: Path, dest_path: Path) -> None:
    """Convert one page to grayscale, keeping only its luminance."""
    cnsl = term.with_thread_queue(log_q)
    try:
        save_image(open_image(img_path).load().convert("L"), dest_path, "png")
    except Exception as exc:
        cnsl.error(f"Could not convert {img_path.name} to grayscale: {exc}")


def _forcegray_page_star(args: tuple[term.MessageQueue, Path, Path]) -> None:
    return _forcegray_page(*args)


@click.command(
    name="forcegray",
    help="Force convert all images in a directory to grayscale",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output(optional=True)
@options.threads
@time_program
def force_gray(
    path_or_archive: Path,
    dest_output: Path | None,
    threads: int,
):
    """
    Force convert all images in a directory to grayscale.

    This will always use PNG as the output format.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]

    console.info(f"Found {len(all_files)} files in the directory.")
    targets: list[tuple[Path, Path]] = []

    total_files = len(all_files)
    progress = console.make_progress()
    task_prep = progress.add_task("Preparing images...", finished_text="Prepared images", total=total_files)

    in_place = dest_output is None or dest_output == path_or_archive
    for img_path in all_files:
        if not in_place and dest_output is not None:
            dest_output.mkdir(parents=True, exist_ok=True)
            dest_path = dest_output / img_path.with_suffix(".png").name
        else:
            dest_path = img_path.with_suffix(".png")
        targets.append((img_path, dest_path))
        progress.update(task_prep, advance=1)

    progress.update(task_prep, completed=total_files)

    backup_dir = path_or_archive / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # An in-place run writes over the source path, so the original is moved out of the way first
    # and the pages are read back from the backup.
    if in_place:
        console.info(f"Backing up original files to {backup_dir}...")
        moved: list[tuple[Path, Path]] = []
        for img_path, dest_path in targets:
            backup_path = backup_dir / img_path.name
            img_path.rename(backup_path)
            moved.append((backup_path, dest_path))
        targets = moved
        console.info(f"Backed up original files to {backup_dir}.")

    task_proc = progress.add_task("Processing images...", finished_text="Processed images", total=len(targets))
    console.info(f"Using {threads} CPU threads for processing.")
    with threaded_worker(console, lowest_or(threads, all_files)) as (pool, log_q):
        for _ in pool.imap_unordered(_forcegray_page_star, [(log_q, src, dest) for src, dest in targets]):
            progress.update(task_proc, advance=1)

    console.stop_progress(progress, f"Processed {len(targets)} images to grayscale.")


class AutolevelAnalyzeResult(TypedDict):
    image: str
    black: int
    white: int
    gamma: float
    force_gray: bool


def _analyze_levels_wrapper(img_path: Path, config: Autolevel2Config, is_legacy: bool) -> AutolevelAnalyzeResult:
    img = open_image(img_path).load()
    if not is_legacy:
        black_level, white_level, force_gray = find_local_peak(
            img,
            upper_limit=config.upper_limit,
            peak_percentage=config.peak_min_pct,
            peak_prominence=config.peak_prom_pct,
            skip_white_check=config.no_white,
        )
    else:
        black_level, white_level, force_gray = find_local_peak_legacy(
            img, upper_limit=config.upper_limit, skip_white_peaks=config.no_white
        )

    gamma_correct = gamma_correction(black_level)
    return {
        "image": str(img_path),
        "black": black_level,
        "white": white_level,
        "gamma": gamma_correct,
        "force_gray": force_gray,
    }


def _analyze_level_wrapper_star(args: tuple[Path, Autolevel2Config, bool]) -> AutolevelAnalyzeResult:
    return _analyze_levels_wrapper(*args)


@click.command(
    name="analyze-peaks",
    help="Do a peak level analysis on images in a directory and output the results to a JSON file",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-ul",
    "--upper-limit",
    "upper_limit",
    type=click.IntRange(1, 255),
    default=64,
    show_default=True,
    help="The upper limit for finding local peaks in the histogram",
)
@click.option(
    "-pmp",
    "--peak-min-pct",
    "peak_min_pct",
    type=click.FloatRange(0.0, 100.0),
    default=0.25,
    show_default=True,
    help="The minimum percentage of pixels for a peak to be considered valid",
)
@click.option(
    "-ppm",
    "--peak-prominence-pct",
    "peak_prom_pct",
    type=click.FloatRange(0.0, 100.0),
    default=None,
    show_default=True,
    help="Minimum prominence relative to nearby shades to be considered a peak.",
)
@click.option(
    "-po",
    "--peak-offset",
    "peak_offset",
    type=click.IntRange(-100, 100),
    default=0,
    show_default=True,
    help="The offset to add to the detected black level percentage",
)
@click.option(
    "--no-white",
    "no_white",
    is_flag=True,
    default=False,
    help="Do not adjust white level, only adjust black level",
)
@click.option(
    "--legacy",
    is_flag=True,
    default=False,
    help="Use legacy autolevel analysis",
)
@options.threads
@time_program
def analyze_level(
    path_or_archive: Path,
    upper_limit: int,
    peak_min_pct: float | None,
    peak_prom_pct: float | None,
    peak_offset: int,
    no_white: bool,
    legacy: bool,
    threads: int,
):  # pragma: no cover
    """
    Analyze the peak levels of all images in a directory and output the results to a JSON file.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]
    total_files = len(all_files)
    console.info(f"Found {total_files} files in the directory.")

    full_config = Autolevel2Config(
        upper_limit=upper_limit,
        peak_offset=peak_offset,
        peak_min_pct=peak_min_pct,
        peak_prom_pct=peak_prom_pct,
        no_white=no_white,
        # Mocked values
        force_gray=False,
        keep_colorspace=False,
        image_fmt="png",
    )

    results: list[AutolevelAnalyzeResult] = []
    progress = console.make_progress()
    task = progress.add_task("Analzying images...", finished_text="Analyzed images", total=total_files)

    console.info(f"Using {threads} CPU threads for processing.")
    with threaded_worker(console, lowest_or(threads, all_files)) as (pool, _):
        for result in pool.imap_unordered(
            _analyze_level_wrapper_star,
            ((img_path, full_config, legacy) for img_path in all_files),
        ):
            results.append(result)
            progress.update(task, advance=1)

    console.stop_progress(progress, f"Analyzed {total_files} images peak levels.")

    results.sort(key=lambda x: x["image"])
    complete_name = f"{path_or_archive.name}_autolevel.json"
    dump_path = Path.cwd() / complete_name
    dumped_data = json.dumps(results, indent=4)
    dump_path.write_text(dumped_data, encoding="utf-8")
    console.info(f"Dumped autolevel analysis data to: {dump_path}")
