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

# Collection of lookup commands

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

import lukisan
import rich_click as click
from natsort import natsorted

from .. import file_handler, term
from ..common import lowest_or, threaded_worker
from ..encoder import load_image, open_image, save_image
from ..lazy import get_vapoursynth
from ..ogsov import (
    detect_image_color_ml_bulk,
    register_color_model,
    register_ogsov_instance,
    register_ogsox_instance,
)
from ..vapour import (
    vs_analyze_ogsov_frame,
    vs_attach_logger,
    vs_find_missing_plugins,
    vs_iter_frames_async,
    vs_prepare_image_bulk_raw,
)
from . import options
from ._deco import time_program
from .base import NMangaCommandHandler

console = term.get_console()


@click.group(
    name="lookup",
    help="Lookup information from files or directories",
)
def lookup_group():
    """Lookup information from files or directories"""
    pass


@lookup_group.command(
    name="imagesize",
    help="Lookup image sizes inside a manga archive or folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive()
@options.recursive
@time_program
def lookup_imagesize(path_or_archive: Path, recursive: bool):
    """
    Lookup image sizes inside a manga archive or folder
    """

    if recursive and not path_or_archive.is_dir():
        console.warning("The --recursive option is only applicable when a folder is given.")
        raise click.UsageError("The --recursive option is only applicable when a folder is given.")

    candidates: list[Path] = []
    if not recursive:
        console.info(f"Looking up image sizes in {path_or_archive}...")
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively looking up image sizes in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} archives/folders to lookup.")

    if not candidates:
        console.warning("No valid archives or folders found to lookup.")
        return

    for candidate in candidates:
        if recursive:
            console.info(f"Processing: {candidate}")
        grouped_size: dict[str, list[str]] = {}
        with file_handler.MangaArchive(candidate) as archive:
            for image, _ in archive:
                img_read = archive.read(image)
                img = open_image(img_read)
                img_size = f"{img.width}x{img.height}"
                if img_size not in grouped_size:
                    grouped_size[img_size] = []
                grouped_size[img_size].append(image.filename)

        console.info("Found the following image sizes:")
        for img_size, image_list in grouped_size.items():
            console.info(f" - {img_size}: {len(image_list)} images")
            if console.debugged:
                for img_name in image_list:
                    console.log(f"    - {img_name}")


def _batch_lookup_nongray(img_path: Path) -> tuple[bool, Path]:
    if open_image(img_path).mode not in ("L", "LA"):
        return True, img_path
    return False, img_path


@lookup_group.command(
    name="nongray",
    help="Lookup non-L/LA images inside a folder, then split them into a separate folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output(optional=False)
@options.recursive
@options.threads
@options.force
@time_program
def lookup_nongray_images(
    path_or_archive: Path,
    dest_output: Path,
    recursive: bool,
    threads: int,
    force: bool,
):
    """
    Lookup non-L/LA images inside a folder, then split them into a separate folder.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates: list[Path] = []
    if not recursive:
        console.info(f"Looking up images in {path_or_archive}...")
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively looking up images in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} folders to lookup.")

    if recursive and not candidates:
        console.warning("No valid folders found to lookup.")
        return

    dest_output.mkdir(parents=True, exist_ok=True)

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        if not all_images:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
            real_output.mkdir(parents=True, exist_ok=True)
        console.info(f"Using {threads} CPU threads for processing.")
        progress = console.make_progress()
        task_collect = progress.add_task(
            "Processing images...", finished_text="Processed images", total=len(all_images)
        )
        gray_images: list[Path] = []
        with threaded_worker(console, lowest_or(threads, all_images)) as (pool, _):
            for result, img_path in pool.imap_unordered(
                _batch_lookup_nongray,
                (image for image in all_images),
            ):
                if result:
                    gray_images.append(img_path)
                progress.update(task_collect, advance=1)

        if not gray_images:
            console.info("No non-grayscale images found in this folder.")
            console.stop_progress(progress)
            continue

        console.info(f"Found {len(gray_images)} non-grayscale images, copying to {real_output}...")
        task_copy = progress.add_task("Copying images...", finished_text="Copied images", total=len(gray_images))
        for img_path in gray_images:
            dest_file = real_output / img_path.name
            if force and dest_file.exists():
                dest_file.unlink()
            if force:
                shutil.move(img_path, dest_file)
            else:
                shutil.copy2(img_path, dest_file)
            progress.update(task_copy, advance=1)
        console.stop_progress(progress, f"Completed processing {path_real}")

    if recursive:
        console.info("Completed processing all folders.")


@lookup_group.command(
    name="colorama",
    help="Find color images inside a folder, then split them into a separate folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output(optional=False)
@click.option(
    "-clm",
    "--color-model",
    "color_model_path",
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
    help="The path to the color model or weights or lookup file to use for our lookup.",
    required=True,
)
@click.option(
    "-csm",
    "--classifier-model",
    "classifier_model_path",
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
    help="The path to the classifier model file to use for our lookup, only used in ogsox mode",
    required=False,
    default=None,
)
@click.option(
    "-m",
    "--method",
    "lookup_method",
    type=click.Choice(["ogsov", "ogsox", "vs-ogsox", "vs-ogsov"]),
    help="The method to use for lookup, a .mclrpack model implies the family, vs-* is VapourSynth",
    default="ogsov",
)
@click.option(
    "--gpu",
    "vs_gpu",
    is_flag=True,
    default=False,
    help="Use GPU for VapourSynth processing, only works with vs-* methods",
)
@click.option(
    "-fm",
    "--opt-fast",
    "py_fast_method",
    is_flag=True,
    default=False,
    help="Use fast method for python processing, only works with ogsov and ogsox methods",
)
@click.option(
    "-gr",
    "--force-gray",
    "force_gray",
    is_flag=True,
    default=False,
    help="Force convert all images to grayscale for image that is detected as non-color and is not gray yet",
)
@options.recursive
@options.force
@options.threads
@time_program
def lookup_color_images(
    path_or_archive: Path,
    dest_output: Path,
    color_model_path: Path,
    classifier_model_path: Path | None,
    lookup_method: Literal["ogsov", "ogsox", "vs-ogsov", "vs-ogsox"],
    vs_gpu: bool,
    py_fast_method: bool,
    force_gray: bool,
    recursive: bool,
    force: bool,
    threads: int,
):
    """
    Find color images inside a folder, then split them into a separate folder.

    We also support ML based approach if you provided a color model file.
    This can be more accurate rather than the naive approach.

    Threads classify the pages in parallel, for both the Python and VapourSynth methods.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates: list[Path] = []
    if not recursive:
        console.info(f"Looking up images in {path_or_archive}...")
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively looking up images in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} folders to lookup.")

    if recursive and not candidates:
        console.warning("No valid folders found to lookup.")
        return

    if lookup_method.startswith("vs-"):
        console.info(f"Using VapourSynth ({lookup_method.replace('vs-', '')}) for color lookup...")
        vs_attach_logger(console)
        missing_plugins = vs_find_missing_plugins(["xyz.n4o.mangacolor", "xyz.n4o.imgseqs"])
        if missing_plugins:
            console.warning(f"Missing vapoursynth plugins: {', '.join(missing_plugins)}")
            raise click.Abort()
        if vs_gpu:
            console.info("Using GPU for VapourSynth processing.")

    is_model_pack = color_model_path.suffix.lower() == ".mclrpack"
    if is_model_pack and lookup_method.startswith("vs-"):
        raise click.BadParameter(
            "A .mclrpack model runs on goresan, pick `ogsov` or `ogsox` instead of the VapourSynth methods.",
            param_hint="lookup_method",
        )

    if lookup_method == "ogsox" and not is_model_pack:
        if classifier_model_path is None:
            raise click.BadParameter(
                "Classifier model path is required for ogsox method.",
                param_hint="classifier_model_path",
            )
        if not classifier_model_path.exists():
            raise click.BadParameter(
                f"Classifier model path {classifier_model_path} does not exist.",
                param_hint="classifier_model_path",
            )

    dest_output.mkdir(parents=True, exist_ok=True)

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        if not all_images:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        real_output = dest_output
        if recursive:
            real_output = dest_output / path_real.name
            real_output.mkdir(parents=True, exist_ok=True)
        progress = console.make_progress()
        task_moving = progress.add_task("Processing images...", finished_text="Processed images", total=len(all_images))
        found_img = 0
        grayscaled_img = 0
        if lookup_method.startswith("vs-"):
            core = get_vapoursynth().core
            clip = vs_prepare_image_bulk_raw(
                all_images,
                debug=console.debugged,
                prefetch=threads,
            )

            if lookup_method == "vs-ogsov":
                analyzed = core.mangacolor.OGSOV(clip, debug=console.debugged, gpu=vs_gpu)
            else:
                analyzed = core.mangacolor.OGSOX(clip, debug=console.debugged, gpu=vs_gpu)

            # A window of frames in flight: the classifier (and the decoder
            # under it) overlaps while this loop does the file moves on the
            # side.  Keep it bounded: a chapter of raw frames is tens of
            # megabytes each.
            for _, frame in vs_iter_frames_async(analyzed, window=max(2, min(threads, 16))):
                detected, img_path = vs_analyze_ogsov_frame(frame)
                if detected.is_color:
                    dest_file = real_output / img_path.name
                    if force and dest_file.exists():
                        dest_file.unlink()
                    if force:
                        shutil.move(img_path, dest_file)
                    else:
                        shutil.copy2(img_path, dest_file)
                    found_img += 1
                elif not detected.is_color and detected.should_convert and force_gray:
                    # Check if this lossless image
                    if img_path.suffix.lower() in (".png", ".bmp", ".tiff", ".tif"):
                        # Convert to grayscale and save back to the same path
                        save_image(open_image(img_path).load().convert("L"), img_path, "png")
                        grayscaled_img += 1
                progress.update(task_moving, advance=1)
            del clip
            del analyzed
        else:
            if is_model_pack:
                instance = register_color_model(color_model_path)
            elif lookup_method == "ogsox" and classifier_model_path is not None:
                instance = register_ogsox_instance(color_model_path, classifier_model_path)
            else:
                instance = register_ogsov_instance(color_model_path)
            console.info(f"Using {threads} CPU threads for processing.")
            for img_path, detected in detect_image_color_ml_bulk(
                all_images, kernel=instance, fast_method=py_fast_method, threads=threads
            ):
                if detected.is_color:
                    dest_file = real_output / img_path.name
                    if force and dest_file.exists():
                        dest_file.unlink()
                    if force:
                        shutil.move(img_path, dest_file)
                    else:
                        shutil.copy2(img_path, dest_file)
                    found_img += 1
                elif not detected.is_color and detected.should_convert and force_gray:
                    # Check if this lossless image
                    if img_path.suffix.lower() in (".png", ".bmp", ".tiff", ".tif"):
                        # Convert to grayscale and save back to the same path
                        save_image(open_image(img_path).load().convert("L"), img_path, "png")
                        grayscaled_img += 1
                progress.update(task_moving, advance=1)

        console.stop_progress(progress, f"Completed processing {path_real}")
        if found_img:
            console.info(f"Found {found_img} color images in {path_real}.")
        if grayscaled_img:
            console.info(
                f"Grayscaled {grayscaled_img} images in {path_real} that are detected as non-color but not grayscale."
            )

    if recursive:
        console.info("Completed processing all folders.")


def _batch_lookup_broken(img_path: Path, interface: term.MessageQueue) -> tuple[bool, Path]:
    cnsl = term.with_thread_queue(interface)
    try:
        load_image(img_path)
        return False, img_path
    except Exception as exc:
        cnsl.log(f"Image {img_path} is broken: {exc}")
        return True, img_path


def _batch_lookup_broken_star(args: tuple[Path, term.MessageQueue]) -> tuple[bool, Path]:
    return _batch_lookup_broken(*args)


@lookup_group.command(
    name="broken-images",
    help="Lookup for broken images inside a folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.recursive
@options.threads
@time_program
def lookup_broken_images(
    path_or_archive: Path,
    recursive: bool,
    threads: int,
):
    """
    Lookup for broken images inside a folder
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates: list[Path] = []
    if not recursive:
        console.info(f"Looking up images in {path_or_archive}...")
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively looking up images in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} folders to lookup.")

    if recursive and not candidates:
        console.warning("No valid folders found to lookup.")
        return

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        if not all_images:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        console.info(f"Using {threads} CPU threads for processing.")
        progress = console.make_progress()
        task_collect = progress.add_task(
            "Processing images...", finished_text="Processed images", total=len(all_images)
        )
        broken_images: list[Path] = []
        with threaded_worker(console, lowest_or(threads, all_images)) as (pool, log_q):
            for result, img_path in pool.imap_unordered(
                _batch_lookup_broken_star,
                [(image, log_q) for image in all_images],
            ):
                if result:
                    broken_images.append(img_path)
                progress.update(task_collect, advance=1)

        if not broken_images:
            console.success("No broken images found in this folder.")
            console.stop_progress(progress)
            continue

        console.warning(f"Found {len(broken_images)} broken images:")
        for img_path in broken_images:
            console.warning(f" - {img_path}")
        console.stop_progress(progress, f"Completed processing {path_real}")

    if recursive:
        console.info("Completed processing all folders.")


def _batch_lookup_jpeg_quality(img_path: Path) -> tuple[Path, lukisan.JpegQualityEstimate | None]:
    try:
        quality = lukisan.estimate_jpeg_quality(img_path.read_bytes())
        return img_path, quality
    except ValueError:
        return img_path, None


@lookup_group.command(
    name="jpeg-quality",
    help="Lookup the JPEG quality for a given folders",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.recursive
@options.threads
@time_program
def lookup_jpeg_quality(
    path_or_archive: Path,
    recursive: bool,
    threads: int,
):
    """
    Lookup for broken images inside a folder
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    candidates: list[Path] = []
    if not recursive:
        console.info(f"Looking up images in {path_or_archive}...")
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively looking up images in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} folders to lookup.")

    if recursive and not candidates:
        console.warning("No valid folders found to lookup.")
        return

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [
            file_path
            for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)
            if file_path.suffix in (".jpg", ".jpeg")
        ]
        if not all_images:
            console.warning(f"No JPEG images found in {path_real}, skipping.")
            continue

        console.info(f"Using {threads} CPU threads for processing.")
        progress = console.make_progress()
        task_collect = progress.add_task(
            "Processing images...", finished_text="Processed images", total=len(all_images)
        )
        quality_mappings: list[tuple[Path, lukisan.JpegQualityEstimate | None]] = []
        with threaded_worker(console, lowest_or(threads, all_images)) as (pool, _):
            for tg_img, qual_img in pool.imap_unordered(
                _batch_lookup_jpeg_quality,
                [image for image in all_images],
            ):
                if tg_img:
                    quality_mappings.append((tg_img, qual_img))
                progress.update(task_collect, advance=1)

        # natsort by filename
        quality_mappings = natsorted(quality_mappings, lambda x: x[0].name)
        final_mappings = [(ig[0], ig[1]) for ig in quality_mappings if ig[1] is not None]
        broken_diff = len(quality_mappings) - len(final_mappings)
        console.warning(f"Found {len(final_mappings)} JPEG images ({broken_diff} broken images):")
        for img_path, quality in final_mappings:
            details = f"quality {quality.quality or -1}, table {quality.table}"
            if quality.distance is not None:
                details += f", distance {quality.distance:.2f}"
            if quality.xyb:
                details += ", XYB"
            console.info(f"- {img_path.name}: {details}")
        console.stop_progress(progress, f"Completed processing {path_real}")

    if recursive:
        console.info("Completed processing all folders.")
