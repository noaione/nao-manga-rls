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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import lukisan
import rich_click as click
from goresan import gpu as goresan_gpu
from goresan import unsize as goresan_unsize
from natsort import natsorted

from .. import file_handler, term
from ..common import lowest_or, threaded_worker
from ..encoder import load_image, open_image, save_image
from ..ogsov import (
    detect_image_color_ml_bulk,
    register_color_model,
    register_ogsov_instance,
    register_ogsox_instance,
)
from . import options
from ._deco import time_program
from .base import NMangaCommandHandler

console = term.get_console()

_QualityT = TypeVar("_QualityT")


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
    type=click.Choice(["ogsov", "ogsox"]),
    help="The method to use for lookup, a .mclrpack model implies the family",
    default="ogsov",
)
@click.option(
    "--gpu",
    "use_gpu",
    is_flag=True,
    default=False,
    help="Use Vulkan GPU acceleration via goresan, only works with .mclrpack models",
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
    lookup_method: Literal["ogsov", "ogsox"],
    use_gpu: bool,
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
    """

    candidates = _collect_candidate_dirs(path_or_archive, recursive)
    if recursive and not candidates:
        return

    is_model_pack = color_model_path.suffix.lower() == ".mclrpack"
    if use_gpu:
        if not is_model_pack:
            raise click.BadParameter(
                "GPU color detection requires a .mclrpack model.",
                param_hint="use_gpu",
            )
        if not goresan_gpu.is_built():
            raise click.BadParameter(
                "goresan was built without Vulkan GPU support.",
                param_hint="use_gpu",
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

        if is_model_pack:
            instance = register_color_model(color_model_path)
        elif lookup_method == "ogsox" and classifier_model_path is not None:
            instance = register_ogsox_instance(color_model_path, classifier_model_path)
        else:
            instance = register_ogsov_instance(color_model_path)

        console.info(f"Using {threads} {'Vulkan GPU threads' if use_gpu else 'CPU threads'} for processing.")
        for img_path, detected in detect_image_color_ml_bulk(
            all_images, kernel=instance, fast_method=py_fast_method, threads=threads, gpu=use_gpu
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


def _collect_candidate_dirs(path_or_archive: Path, recursive: bool) -> list[Path]:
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
    return candidates


def _run_quality_lookup(
    *,
    path_or_archive: Path,
    recursive: bool,
    threads: int,
    label: str,
    suffixes: tuple[str, ...],
    worker: Callable[[Any], tuple[Path, _QualityT | None]],
    work_items: Callable[[list[Path]], Sequence[Any]],
    formatter: Callable[[_QualityT], str],
) -> None:
    candidates = _collect_candidate_dirs(path_or_archive, recursive)
    if recursive and not candidates:
        return

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [
            file_path
            for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)
            if file_path.suffix.lower() in suffixes
        ]
        if not all_images:
            console.warning(f"No {label} images found in {path_real}, skipping.")
            continue

        console.info(f"Using {threads} CPU threads for processing.")
        progress = console.make_progress()
        task_collect = progress.add_task(
            "Processing images...", finished_text="Processed images", total=len(all_images)
        )
        quality_mappings: list[tuple[Path, _QualityT | None]] = []
        with threaded_worker(console, lowest_or(threads, all_images)) as (pool, _):
            for tg_img, qual_img in pool.imap_unordered(worker, work_items(all_images)):
                if tg_img:
                    quality_mappings.append((tg_img, qual_img))
                progress.update(task_collect, advance=1)

        quality_mappings = natsorted(quality_mappings, lambda x: x[0].name)
        final_mappings = [(ig[0], ig[1]) for ig in quality_mappings if ig[1] is not None]
        broken_diff = len(quality_mappings) - len(final_mappings)
        console.warning(f"Found {len(final_mappings)} {label} images ({broken_diff} broken images):")
        for img_path, quality in final_mappings:
            console.info(f"- {img_path.name}: {formatter(quality)}")
        console.stop_progress(progress, f"Completed processing {path_real}")

    if recursive:
        console.info("Completed processing all folders.")


def _batch_lookup_jpeg_quality(img_path: Path) -> tuple[Path, lukisan.JpegQualityEstimate | None]:
    try:
        return img_path, lukisan.estimate_jpeg_quality(img_path)
    except (OSError, ValueError):
        return img_path, None


def _format_jpeg_quality(quality: lukisan.JpegQualityEstimate) -> str:
    details = f"quality {quality.quality or -1}, table {quality.table}"
    if quality.distance is not None:
        details += f", distance {quality.distance:.2f}"
    if quality.xyb:
        details += ", XYB"
    return details


@lookup_group.command(
    name="jpeg-quality",
    help="Lookup the JPEG quality for a given folder",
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
    """Lookup the JPEG quality of images inside a folder."""

    _run_quality_lookup(
        path_or_archive=path_or_archive,
        recursive=recursive,
        threads=threads,
        label="JPEG",
        suffixes=(".jpg", ".jpeg"),
        worker=_batch_lookup_jpeg_quality,
        work_items=lambda imgs: imgs,
        formatter=_format_jpeg_quality,
    )


def _batch_lookup_webp_quality(img_path: Path) -> tuple[Path, lukisan.WebpQualityEstimate | None]:
    try:
        return img_path, lukisan.estimate_webp_quality(img_path)
    except (OSError, ValueError):
        return img_path, None


def _format_webp_quality(quality: lukisan.WebpQualityEstimate) -> str:
    if quality.lossless:
        return "lossless"
    q_value = quality.quality if quality.quality is not None else -1
    details = f"quality {q_value}, quantizer {quality.quantizer}"
    if quality.segments:
        details += f", segments {list(quality.segments)}"
    return details


@lookup_group.command(
    name="webp-quality",
    help="Lookup the WebP quality for a given folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.recursive
@options.threads
@time_program
def lookup_webp_quality(
    path_or_archive: Path,
    recursive: bool,
    threads: int,
):
    """Lookup the WebP quality of images inside a folder."""

    _run_quality_lookup(
        path_or_archive=path_or_archive,
        recursive=recursive,
        threads=threads,
        label="WebP",
        suffixes=(".webp",),
        worker=_batch_lookup_webp_quality,
        work_items=lambda imgs: imgs,
        formatter=_format_webp_quality,
    )


def _batch_lookup_avif_quality_star(
    args: tuple[Path, str, Literal["libaom", "maroontree"]],
) -> tuple[Path, lukisan.AvifQualityEstimate | None]:
    img_path, tune, encoder = args
    try:
        return img_path, lukisan.estimate_avif_quality(img_path, tune=tune, encoder=encoder)
    except (OSError, ValueError):
        return img_path, None


def _format_avif_quality(quality: lukisan.AvifQualityEstimate) -> str:
    low, high = quality.quality_range
    details = f"quality {quality.quality}"
    if low != high:
        details += f" ({low}-{high})"
    details += f", quantizer {quality.quantizer}, base_q_idx {quality.base_q_idx}"
    return details


@lookup_group.command(
    name="avif-quality",
    help="Lookup the AVIF quality for a given folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.recursive
@options.threads
@click.option(
    "-e",
    "--encoder",
    "encoder",
    type=click.Choice(["libaom", "maroontree"]),
    default="libaom",
    help="The encoder quality curve to invert",
)
@click.option(
    "--tune",
    "tune",
    type=click.Choice([t.value for t in lukisan.LibaomTune]),
    default=lukisan.LibaomTune.IQ.value,
    help="The libaom tune curve used when estimating libaom quality",
)
@time_program
def lookup_avif_quality(
    path_or_archive: Path,
    recursive: bool,
    threads: int,
    encoder: Literal["libaom", "maroontree"],
    tune: str,
):
    """Lookup the AVIF quality of images inside a folder."""

    _run_quality_lookup(
        path_or_archive=path_or_archive,
        recursive=recursive,
        threads=threads,
        label="AVIF",
        suffixes=(".avif",),
        worker=_batch_lookup_avif_quality_star,
        work_items=lambda imgs: [(img, tune, encoder) for img in imgs],
        formatter=_format_avif_quality,
    )


_UNSIZE_MIN_SCALE = 0.1
_UNSIZE_SCALE_TOLERANCE = 0.05


def _format_unsize_candidates(candidates: Sequence[goresan_unsize.Resolution]) -> str:
    if not candidates:
        return "none"
    return ", ".join(f"{candidate.size} ({candidate.confidence:.2f})" for candidate in candidates)


def _find_unsize_estimate(
    width: int,
    height: int,
    detection: goresan_unsize.Detection,
) -> tuple[goresan_unsize.Resolution, goresan_unsize.Resolution] | None:
    # An upscale keeps the aspect ratio, so both axes must imply the same scale factor.
    # Dropping candidates under 10% also ignores unrealistic >10x upscales from page content.
    width_cands = [
        candidate
        for candidate in detection.widths
        if candidate.confidence >= 0 and candidate.size / width >= _UNSIZE_MIN_SCALE
    ]
    height_cands = [
        candidate
        for candidate in detection.heights
        if candidate.confidence >= 0 and candidate.size / height >= _UNSIZE_MIN_SCALE
    ]
    best: tuple[float, goresan_unsize.Resolution, goresan_unsize.Resolution] | None = None
    for width_cand in width_cands:
        width_scale = width_cand.size / width
        for height_cand in height_cands:
            height_scale = height_cand.size / height
            if abs(width_scale - height_scale) / max(width_scale, height_scale) > _UNSIZE_SCALE_TOLERANCE:
                continue
            score = (width_cand.confidence + height_cand.confidence) / 2
            if best is None or score > best[0]:
                best = (score, width_cand, height_cand)
    if best is None:
        return None
    return best[1], best[2]


@lookup_group.command(
    name="unsize",
    help="Estimate pre-downscale resolutions for images inside a folder",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.recursive
@options.threads
@click.option(
    "-m",
    "--method",
    "method",
    type=click.Choice([m.value for m in goresan_unsize.Method]),
    default=goresan_unsize.Method.SIGN.value,
    help="Edge correlation scoring method",
)
@click.option(
    "--range",
    "range_steps",
    type=click.IntRange(min=1),
    default=12,
    help="Number of candidate steps to test per axis",
)
@click.option(
    "-th",
    "--threshold",
    "threshold",
    type=click.FloatRange(min=0.0, max=1.0),
    default=None,
    help="Minimum normalized confidence to keep a candidate",
)
@time_program
def lookup_unsize(
    path_or_archive: Path,
    recursive: bool,
    threads: int,
    method: str,
    range_steps: int,
    threshold: float | None,
):
    """Estimate likely pre-downscale widths and heights for images inside a folder."""

    candidates = _collect_candidate_dirs(path_or_archive, recursive)
    if recursive and not candidates:
        return

    for path_real in candidates:
        if recursive:
            console.info(f"Processing: {path_real}")
        all_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_real)]
        if not all_images:
            console.warning(f"No images found in {path_real}, skipping.")
            continue

        all_images = natsorted(all_images, lambda x: x.name)
        progress = console.make_progress()
        task_collect = progress.add_task(
            "Processing images...", finished_text="Processed images", total=len(all_images)
        )
        results: list[tuple[Path, int, int, goresan_unsize.Detection]] = []
        for img_path in all_images:
            image = open_image(img_path).load()
            detection = goresan_unsize.detect(
                image,
                method=method,
                range=range_steps,
                threshold=threshold,
                threads=threads,
            )
            results.append((img_path, image.width, image.height, detection))
            progress.update(task_collect, advance=1)

        console.stop_progress(progress, f"Completed processing {path_real}")
        detected = []
        for img_path, width, height, detection in results:
            estimate = _find_unsize_estimate(width, height, detection)
            if estimate is not None:
                detected.append((img_path, width, height, estimate, detection))

        if not detected:
            label = "image" if len(results) == 1 else "images"
            console.success(f"No upscaled images detected in {len(results)} {label}.")
            continue
        label = "image" if len(detected) == 1 else "images"
        console.warning(f"Found {len(detected)} upscaled {label} ({len(results) - len(detected)} at native size):")
        for img_path, width, height, (width_est, height_est), detection in detected:
            console.info(
                f"- {img_path.name} ({width}x{height}): {width_est.size}x{height_est.size} "
                f"(width {width_est.confidence:.2f}, height {height_est.confidence:.2f})"
            )
            if console.debugged:
                width_cands = [r for r in detection.widths if r.confidence >= 0]
                height_cands = [r for r in detection.heights if r.confidence >= 0]
                console.log(f"    widths: {_format_unsize_candidates(width_cands)}")
                console.log(f"    heights: {_format_unsize_candidates(height_cands)}")

    if recursive:
        console.info("Completed processing all folders.")
