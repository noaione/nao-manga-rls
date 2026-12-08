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

# Image tagging command

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import rich_click as click

from nmanga import file_handler

from .. import term
from .._ntypes import VolumeNumberT
from ..common import (
    ALLOWED_TAG_EXTENSIONS,
    format_archive_filename,
    format_volume_text,
    lowest_or,
    threaded_worker,
)
from ..constants import MangaPublication
from ..metadata import strip_image_metadata, tag_image
from . import options
from ._deco import check_config_first, time_program
from .base import NMangaCommandHandler

console = term.get_console()


def _is_taggable(image_path: Path) -> bool:
    return image_path.suffix.lower().lstrip(".") in ALLOWED_TAG_EXTENSIONS


def _threaded_tagging(
    log_q: term.MessageOrInterface,
    image_path: Path,
    image_title: str,
    rls_email: str,
) -> None:
    """Threaded helper for tagging images"""
    cnsl = term.with_thread_queue(log_q)
    if not _is_taggable(image_path):
        cnsl.warning(f"Skipping unsupported image format for tagging: {image_path.name}")
        return
    try:
        tag_image(image_path, title=image_title, email=rls_email)
    except Exception as exc:
        cnsl.warning(f"Failed to tag image: {image_path.name} ({exc})")


def _threaded_tagging_star(args: tuple[term.MessageQueue, Path, str, str]) -> None:
    """Star wrapper for threaded tagging"""
    return _threaded_tagging(*args)


def _threaded_strip_metadata(
    log_q: term.MessageOrInterface,
    image_path: Path,
    keep_color_space: bool,
) -> None:
    """Threaded helper for stripping all metadata from images"""
    cnsl = term.with_thread_queue(log_q)
    if not _is_taggable(image_path):
        cnsl.warning(f"Skipping unsupported image format for metadata stripping: {image_path.name}")
        return
    try:
        strip_image_metadata(image_path, keep_color_space=keep_color_space)
    except Exception as exc:
        cnsl.warning(f"Failed to strip metadata from image: {image_path.name} ({exc})")


def _threaded_strip_metadata_star(args: tuple[term.MessageQueue, Path, bool]) -> None:
    """Star wrapper for threaded metadata stripping"""
    return _threaded_strip_metadata(*args)


@click.command(
    name="tag",
    help="Tag images with metadata",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-t",
    "--title",
    "manga_title",
    required=True,
    help="The title of the series",
)
@options.manga_volume
@options.manga_chapter
@options.manga_year
@options.manga_publication_type()
@options.rls_credit
@options.rls_email
@options.rls_revision
@options.rls_extra_metadata
@options.use_bracket_type
@options.threads_alt
@check_config_first
@time_program
def image_tagging(
    path_or_archive: Path,
    manga_title: str,
    manga_volume: VolumeNumberT | None,
    manga_chapter: int | float | None,
    manga_year: int,
    manga_publication_type: MangaPublication,
    rls_credit: str,
    rls_email: str,
    rls_revision: int,
    rls_extra_metadata: str | None,
    bracket_type: Literal["square", "round", "curly"],
    threads: int,
):  # pragma: no cover
    """
    Tag images with metadata
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    current_pst = datetime.now(timezone(timedelta(hours=-8)))
    current_year = manga_year or current_pst.year

    volume_text = format_volume_text(manga_volume=manga_volume, manga_chapter=manga_chapter)
    if volume_text is None:
        raise click.BadParameter(
            "Please provide either a chapter or a volume number.",
            param_hint="manga_volume",
        )

    archive_filename = format_archive_filename(
        manga_title=manga_title,
        manga_year=current_year,
        publication_type=manga_publication_type,
        ripper_credit=rls_credit,
        bracket_type=bracket_type,
        manga_volume_text=volume_text,
        rls_revision=rls_revision,
        extra_metadata=rls_extra_metadata,
    )

    console.info("Tagging images with exif metadata...")
    progress = console.make_progress()

    precollect_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]
    precollect_images.sort(key=lambda p: p.name)

    task = progress.add_task("Tagging images...", finished_text="Tagged images", total=len(precollect_images))

    console.info(f"Using {threads} CPU threads for processing.")

    with threaded_worker(console, lowest_or(threads, precollect_images)) as (pool, log_q):
        for _ in pool.imap_unordered(
            _threaded_tagging_star,
            ((log_q, image, archive_filename, rls_email) for image in precollect_images),
        ):
            progress.update(task, advance=1)
    console.stop_progress(progress, "Tagged all possible images with exif metadata.")


@click.command(
    name="rawtag",
    help="Tag images with provided metadata",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-t",
    "--title",
    "manga_title",
    required=True,
    help="The title of the series",
)
@options.rls_email
@options.threads_alt
@check_config_first
@time_program
def image_tagging_raw(
    path_or_archive: Path,
    manga_title: str,
    rls_email: str,
    threads: int,
):  # pragma: no cover
    """
    Tag images with anything provided by user.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    console.info("Tagging images with exif metadata...")
    progress = console.make_progress()

    precollect_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]
    precollect_images.sort(key=lambda p: p.name)

    task = progress.add_task("Tagging images...", finished_text="Tagged images", total=len(precollect_images))

    console.info(f"Using {threads} CPU threads for processing.")

    with threaded_worker(console, lowest_or(threads, precollect_images)) as (pool, log_q):
        for _ in pool.imap_unordered(
            _threaded_tagging_star,
            ((log_q, image, manga_title, rls_email) for image in precollect_images),
        ):
            progress.update(task, advance=1)
    console.stop_progress(progress, "Tagged all possible images with exif metadata.")


@click.command(
    name="strip",
    help="Strip all metadata from images",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@click.option(
    "-k",
    "--keep-colorspace",
    "keep_colorspace",
    is_flag=True,
    default=False,
    help=(
        "Keep colour-space related tags (ICC profile, ColorSpace, etc.). "
        "Removing them may shift the colors of the image."
    ),
    panel="Metadata Options",
)
@options.threads_alt
@check_config_first
@time_program
def image_tagging_strip(
    path_or_archive: Path,
    keep_colorspace: bool,
    threads: int,
):  # pragma: no cover
    """
    Strip all metadata from images.
    """

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    precollect_images = [file_path for file_path, _, _, _ in file_handler.collect_image_from_folder(path_or_archive)]
    if not precollect_images:
        console.warning(f"No images found in {path_or_archive}, nothing to strip.")
        return
    precollect_images.sort(key=lambda p: p.name)

    console.info("Stripping all metadata from images...")
    progress = console.make_progress()

    task = progress.add_task("Stripping metadata...", finished_text="Stripped metadata", total=len(precollect_images))

    console.info(f"Using {threads} CPU threads for processing.")

    with threaded_worker(console, lowest_or(threads, precollect_images)) as (pool, log_q):
        for _ in pool.imap_unordered(
            _threaded_strip_metadata_star,
            ((log_q, image, keep_colorspace) for image in precollect_images),
        ):
            progress.update(task, advance=1)
    console.stop_progress(progress, "Stripped all possible images of their metadata.")
