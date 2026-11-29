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

from __future__ import annotations

import logging
import logging.handlers
import multiprocessing as mp
import re
import signal
import subprocess as sp
import threading
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from multiprocessing.pool import Pool as MpPool
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Callable, Generator, Iterable, Match, Pattern, cast, overload

from . import config, term, utils
from ._ntypes import STOP_SIGNAL, VolumeNumberT
from .constants import TARGET_FORMAT, TARGET_FORMAT_ALT, TARGET_TITLE, MangaPublication

if TYPE_CHECKING:
    from PIL import Image

__all__ = (
    "ALLOWED_TAG_EXTENSIONS",
    "BRACKET_MAPPINGS",
    "AsyncImageWriter",
    "BoundedWritePool",
    "ChapterRange",
    "PseudoChapterMatch",
    "RegexCollection",
    "actual_or_fallback",
    "check_cbz_exist",
    "create_chapter",
    "default_cpu_threads",
    "format_archive_filename",
    "format_daiz_like_filename",
    "format_elapsed_time",
    "format_volume_text",
    "inject_metadata",
    "inquire_chapter_ranges",
    "is_pingo_alpha",
    "lowest_or",
    "make_metadata_command",
    "make_strip_metadata_command",
    "optimize_images",
    "parse_volume_number",
    "run_pingo_and_verify",
    "safe_int",
    "threaded_worker",
    "validate_volume_number",
)


console = term.get_console()
conf = config.get_config()


BRACKET_MAPPINGS = {
    "square": ["[", "]"],
    "round": ["(", ")"],
    "curly": ["{", "}"],
}
# List of image extension that supports exif tagging
ALLOWED_TAG_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "tiff", "avif", "jxl"]


def _worker_initializer(log_queue: term.MessageQueue, log_level: int):
    """Initializer for worker processes to handle keyboard interrupts properly."""
    signal.signal(signal.SIGABRT, signal.SIG_DFL)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    handler = logging.handlers.QueueHandler(log_queue)
    root_logger.addHandler(handler)

    root_logger.setLevel(log_level)


class FakePool:
    """A fake pool that executes tasks serially."""

    def imap_unordered(self, func, iterable):
        """Single threaded imap_unordered implementation."""
        for item in iterable:
            yield func(item)


@contextmanager
def threaded_worker(
    console: term.Console, threads: int
) -> Generator[tuple[MpPool | FakePool, term.MessageQueue], None, None]:
    """
    Initialize a "smart" worker pool with:
    - logging queue handler
    - keyboard interrupt handling
    - automatically executes code serially if threads is set to 1
    """

    with mp.Manager() as manager:
        log_queue = manager.Queue()
        root_logger = logging.getLogger()

        listener = threading.Thread(
            target=term.thread_queue_callback,
            args=(log_queue, console),
            daemon=True,
        )
        listener.start()

        # When threads is 1, we don't need to create a pool
        if threads > 1:
            with mp.Pool(
                processes=threads, initializer=_worker_initializer, initargs=(log_queue, root_logger.level)
            ) as pool:
                try:
                    yield pool, log_queue
                except KeyboardInterrupt as ke:
                    console.warning("Process interrupted by user, terminating workers...")
                    pool.terminate()
                    pool.join()
                    raise RuntimeError("Process interrupted by user.") from ke
                except Exception as e:
                    console.error(f"An error occurred: {e}, terminating workers...")
                    traceback.print_exc()
                    pool.terminate()
                    pool.join()
                    raise e
                finally:
                    log_queue.put_nowait(STOP_SIGNAL)
                    listener.join()
        else:
            try:
                # Still use logging queue even on single thread for consistency
                yield FakePool(), log_queue
            except KeyboardInterrupt as ke:
                console.warning("Process interrupted by user, terminating workers...")
                raise RuntimeError("Process interrupted by user.") from ke
            finally:
                log_queue.put_nowait(STOP_SIGNAL)
                listener.join()


def get_sized(obj: Any) -> int | None:
    """Check if an object is iterable."""
    try:
        return len(obj)
    except TypeError:
        return False


def lowest_or(base: int | Iterable[Any], others: int | Iterable[Any]) -> int:
    """Get the lowest value between base and others."""
    # Check if iterable or len-able
    if base_len := get_sized(base):
        base_value = base_len
    elif isinstance(base, int):
        base_value = base
    else:
        raise TypeError("Base must be an int or iterable/sized.")

    if other_len := get_sized(others):
        other_value = other_len
    elif isinstance(others, int):
        other_value = others
    else:
        raise TypeError("Others must be an int or iterable/sized.")

    return min(base_value, other_value)


def default_cpu_threads() -> int:
    """
    The default worker thread count for commands and actions.

    A machine with more than eight threads keeps four of them free, a smaller one hands
    over half of what it has.

    :return: The number of threads to use
    """

    total = mp.cpu_count()
    if total > 8:
        return max(total - 4, 1)
    return max(total // 2, 1)


def assert_proc(stuff: IO[bytes] | None) -> None:
    if stuff is None:
        raise ValueError("Subprocess stream is None, cannot proceed.")


class PseudoChapterMatch:
    """
    Simulate a Regex match object for the chapter regex.

    Used mostly in `manualsplit` command.
    """

    def __init__(self):
        self._contents: dict[str, str] = {}

    def set(self, key: str, value: str):
        self._contents[key] = value

    def get(self, key: str):
        return self._contents.get(key)

    def group(self, key: str | int):
        if isinstance(key, int):
            try:
                actual = list(self._contents.keys())[key]
            except IndexError:
                return None
            return self.get(actual)
        return self.get(key)


def format_daiz_like_numbering(
    number: int | float, digit: int = 3, use_minus: bool = True, separator: str = conf.defaults.ch_special_tag
):
    if isinstance(number, int):
        return f"{number:0{digit}d}"
    base, floating = str(number).split(".")
    floating = int(floating)
    if floating - 4 >= 1 and use_minus:
        # Handle split chapter (.1, .2, etc)
        floating -= 4
    return f"{int(base):0{digit}d}{separator}{floating}"


class ChapterRange:
    def __init__(
        self,
        number: int | float,
        name: str | None = None,
        range: list[int] | None = None,
        is_single: bool = False,
        *,
        volume: VolumeNumberT | None = None,
    ):
        self.number = number
        self.name = name
        self.range: list[int] = range or []
        self.is_single = is_single
        # Optional per-chapter volume, may be a tuple for omnibus ranges (e.g. ``(1, 2)``).
        self.volume: VolumeNumberT | None = volume

    def __repr__(self):
        if isinstance(self.number, float):
            return f"<ChapterRange c{self.number} - {self.name} [p{self.page_num_str}]>"
        return f"<ChapterRange c{self.number:03d} - {self.name} [p{self.page_num_str}]>"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ChapterRange):
            return self.number == other.number
        if isinstance(other, (int, float)):
            return self.number == other
        return False

    @property
    def page_num_str(self) -> str:
        if self.is_single:
            return f"{self.range[0]:03d}-end"

        pages = sorted(set(self.range))
        if pages == list(range(pages[0], pages[-1] + 1)):
            return f"{pages[0]:03d}-{pages[-1]:03d}"

        # Pages were picked by hand, so spell out the skipped ones as gaps.
        return format_page_numbers(pages)

    @property
    def bnum(self):
        return format_daiz_like_numbering(self.number)

    @property
    def base(self):
        if isinstance(self.number, int):
            return self.number
        b, _ = str(self.number).split(".")
        return int(b)

    @property
    def floating(self) -> int | None:
        if not isinstance(self.number, float):
            return None
        _, f = str(self.number).split(".")
        return int(f)

    @property
    def has_volume(self) -> bool:
        """Return True if this chapter range carries its own volume."""
        return self.volume is not None

    @property
    def is_omnibus(self) -> bool:
        """Return True if the chapter volume is an omnibus range (e.g. ``(1, 2)``)."""
        return isinstance(self.volume, tuple)

    def with_volume(self, volume: VolumeNumberT | None) -> ChapterRange:
        """Return a copy of this chapter range with a different volume."""
        return ChapterRange(self.number, self.name, list(self.range), self.is_single, volume=volume)


def check_cbz_exist(base_path: Path, filename: str):
    full_path = base_path / f"{filename}.cbz"
    return full_path.exists() and full_path.is_file()


def actual_or_fallback(actual_ch: str | None, chapter_num: int) -> str:
    proper_ch = f"{chapter_num:03d}"
    if not actual_ch:
        return proper_ch
    if "." in actual_ch:
        try:
            base, floating = str(float(actual_ch)).split(".", 1)
        except ValueError:
            return proper_ch
        try:
            return f"{int(base):03d}.{floating}"
        except ValueError:  # pragma: no cover (unreachable)
            return proper_ch
    try:
        return f"{int(actual_ch):03d}"
    except ValueError:
        return proper_ch


def create_chapter(match: Match[str] | PseudoChapterMatch, has_publisher: bool = False):
    chapter_num = int(cast(str, match.group("ch")))
    chapter_extra = match.group("ex")
    chapter_vol = match.group("vol")
    chapter_actual = match.group("actual")
    chapter_vol_ex = match.group("volex")
    if chapter_vol is not None:
        if utils.is_not_volume_number(chapter_vol):
            chapter_vol = 0
        else:
            if chapter_vol_ex is not None:
                chapter_vol = chapter_vol.replace(chapter_vol_ex, "")
                chapter_vol_ex = int(chapter_vol_ex[1:]) + 4
                chapter_vol = float(f"{chapter_vol[1:]}.{chapter_vol_ex}")
            else:
                chapter_vol = int(chapter_vol[1:])

    chapter_title: str | None = None
    try:
        chapter_title = match.group("title")
        if chapter_title is not None:
            chapter_title = utils.clean_title(chapter_title)
    except IndexError:  # pragma: no cover (unreachable)
        pass

    act_ch_num = actual_or_fallback(chapter_actual, chapter_num)

    if chapter_vol is not None:
        chapter_data = f"{format_daiz_like_numbering(chapter_vol, 2, False, '.')}.{act_ch_num}"
    else:
        chapter_data = act_ch_num
    if chapter_extra is not None and chapter_actual is None:
        add_num = int(chapter_extra[1:])
        if "." not in chapter_extra:
            add_num += 4
        chapter_data += f".{add_num}"
    if chapter_title is not None:
        chapter_data += f" - {chapter_title}"
    if chapter_title is None and has_publisher and chapter_extra is not None:
        ch_ex = int(chapter_extra[1:])
        chapter_data += f" - Extra {ch_ex}"

    return chapter_data


def safe_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def format_elapsed_time(seconds: int | float) -> str:
    """Format elapsed seconds into a compact human-readable duration."""
    if seconds < 0:
        raise ValueError("Elapsed time cannot be negative.")

    seconds = int(seconds)
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if seconds or not parts:
        parts.append(f"{seconds}s")

    return "".join(parts)


def int_or_float(value: str) -> int | float | None:
    if "." in value:
        try:
            return float(value)
        except ValueError:
            pass
    return safe_int(value)


def _parse_ch_segment(segment: str, *, open_ended: bool) -> tuple[list[int], bool]:
    """
    Parse a single ``x`` or ``x-y`` part of a chapter range expression.

    Parameters
    ----------
    segment: :class:`str`
        The part to parse, already stripped.
    open_ended: :class:`bool`
        Whether a bare page should be reported as open-ended.

    Returns
    -------
    :class:`tuple` of (:class:`list` of :class:`int`, :class:`bool`)
        The pages covered, and the open-ended flag.

    Raises
    ------
    ValueError
        If the part is not a page number, or a range ends before it starts.
    """
    if "-" not in segment:
        page = safe_int(segment)
        if page is None:
            raise ValueError(f"Invalid page number {segment!r}")
        return [page], open_ended

    first, _, second = segment.partition("-")
    start = safe_int(first.strip())
    end = safe_int(second.strip())
    if start is None or end is None:
        raise ValueError(f"Invalid page range {segment!r}")
    if end < start:
        raise ValueError(f"Page range {segment!r} ends before it starts")
    return list(range(start, end + 1)), False


def parse_ch_ranges(data: str) -> tuple[list[int], bool]:
    """
    Parse a chapter range expression into the pages it covers.

    Three forms are accepted:

    - ``21``: page 21 to the end, reported as open-ended.
    - ``1-20``: pages 1 through 20.
    - ``1,5-20``: page 1 and pages 5 through 20, so pages 2 to 4 are skipped.

    A comma means the pages were picked by hand, so a bare page inside a list is
    only that page and never opens up to the end.

    Parameters
    ----------
    data: :class:`str`
        The expression to parse, e.g. ``"1,5-20"``.

    Returns
    -------
    :class:`tuple` of (:class:`list` of :class:`int`, :class:`bool`)
        The pages covered in the order they were written, and whether the
        expression was the open-ended single page form.

    Raises
    ------
    ValueError
        If a part is not a page number, or a range ends before it starts.
    """
    segments = [segment.strip() for segment in data.split(",")]
    if any(not segment for segment in segments):
        raise ValueError(f"Invalid chapter range {data!r}: empty page or range")

    if len(segments) == 1:
        return _parse_ch_segment(segments[0], open_ended=True)

    pages: list[int] = []
    for segment in segments:
        segment_pages, _ = _parse_ch_segment(segment, open_ended=False)
        pages.extend(segment_pages)
    return list(dict.fromkeys(pages)), False


def format_page_numbers(numbers: Iterable[int], *, limit: int | None = None) -> str:
    """
    Format page numbers, collapsing consecutive ones into ranges.

    Parameters
    ----------
    numbers: :class:`~collections.abc.Iterable` of :class:`int`
        The page numbers to format, in any order; duplicates are ignored.
    limit: :class:`int`, optional
        Maximum number of entries to render. The rest is summarized as
        ``… (+N more)``, which keeps a one-line status bar readable.

    Returns
    -------
    :class:`str`
        ``[3, 4, 5, 9]`` becomes ``"003-005, 009"``.
    """
    entries: list[str] = []
    run: list[int] = []
    for number in sorted(set(numbers)):
        if run and number == run[-1] + 1:
            run.append(number)
            continue
        if run:
            entries.append(_format_page_run(run))
        run = [number]
    if run:
        entries.append(_format_page_run(run))
    if limit is not None and len(entries) > limit:
        return ", ".join(entries[:limit]) + f", … (+{len(entries) - limit} more)"
    return ", ".join(entries)


def _format_page_run(run: list[int]) -> str:
    """Format a run of consecutive page numbers as ``003`` or ``003-005``."""
    if len(run) == 1:
        return f"{run[0]:03d}"
    return f"{run[0]:03d}-{run[-1]:03d}"


def parse_volume_number(data: str) -> VolumeNumberT | None:
    """
    Parse a volume number input into either an int, a float, or an omnibus tuple.

    Accepts a plain number (``1``, ``1.5``), an omnibus range (``1-2``), and both
    of those with a leading ``v`` (``v01``, ``v01-02``) so it can round-trip the
    output of :func:`format_volume_text`. Returns ``None`` when the input is
    empty or not a valid volume number.

    Examples
    --------
    >>> parse_volume_number("1")
    1
    >>> parse_volume_number("v01-02")
    (1, 2)
    >>> parse_volume_number("")
    """
    data = data.strip()
    if data[:1] in ("v", "V"):
        data = data[1:].strip()
    if not data:
        return None

    if "-" in data:
        first, _, second = data.partition("-")
        start = int_or_float(first.strip())
        end = int_or_float(second.strip())
        if start is None or end is None or start == end:
            return None
        return (start, end)

    return int_or_float(data)


def validate_volume_number(current: str) -> bool:
    """Return True if ``current`` is a parseable volume number (single or omnibus)."""
    return parse_volume_number(current) is not None


def validate_volume_number_or_empty(current: str) -> bool:
    """Like :func:`validate_volume_number`, but also accepts an empty input."""
    if not current.strip():
        return True
    return parse_volume_number(current) is not None


def validate_ch_ranges(current: str) -> bool:
    """Return True if ``current`` is a parseable chapter range expression."""
    try:
        parse_ch_ranges(current)
    except ValueError:
        return False
    return True


def inquire_chapter_ranges(
    initial_prompt: str,
    continue_prompt: str,
    ask_title: bool = False,
    ask_volume: bool = False,
    default_volume: VolumeNumberT | None = None,
) -> list[ChapterRange]:  # pragma: no cover
    """
    Interactively collect chapter ranges.

    When ``ask_volume`` is enabled the user is also asked for a volume for each
    chapter range, which may be an omnibus range such as ``1-2``. Leaving the
    prompt empty falls back to ``default_volume``.
    """
    chapter_ranges: list[ChapterRange] = []
    if default_volume is not None:
        default_volume_text: str | None = format_volume_text(manga_volume=default_volume)
    else:
        default_volume_text = None

    while True:
        console.info(initial_prompt)

        ch_number = console.inquire("Chapter number", lambda y: int_or_float(y) is not None)
        ch_number = cast(int | float, int_or_float(ch_number))

        ch_ranges = console.inquire("Chapter ranges (x-y, x, or a comma list like 1,5-20)", validate_ch_ranges)
        actual_ranges, is_single = parse_ch_ranges(ch_ranges)

        ch_title: str | None = None
        if ask_title:
            ch_title = console.inquire("Chapter title", lambda y: len(y.strip()) > 0)

        ch_volume: VolumeNumberT | None = default_volume
        if ask_volume:
            volume_input = console.inquire(
                "Chapter volume (1, 1.5, or 1-2 for omnibus; empty for none)",
                validate_volume_number_or_empty,
                default=default_volume_text,
            )
            if volume_input:
                ch_volume = parse_volume_number(volume_input)

        simple_range = ChapterRange(ch_number, ch_title, actual_ranges, is_single, volume=ch_volume)
        chapter_ranges.append(simple_range)

        do_more = console.confirm(continue_prompt)
        if not do_more:
            break

    return chapter_ranges


def make_metadata_command(exiftool_path: str, image_title: str, image_email: str) -> list[str]:  # pragma: no cover
    base_cmd = [exiftool_path, "-charset", "filename=utf8"]
    update_tags = {
        "XPComment": image_email,
        "Artist": image_email,
        "XPAuthor": image_email,
        "XPTitle": image_title,
        "ImageDescription": image_title,
        "Title": image_title,
        "Description": image_title,
    }
    for tag, value in update_tags.items():
        base_cmd.append(f"-{tag}={value}")
    base_cmd.append("-overwrite_original_in_place")
    return base_cmd


def make_strip_metadata_command(exiftool_path: str, keep_color_space: bool = False) -> list[str]:  # pragma: no cover
    """
    Make a command to strip all metadata from an image with exiftool

    :param exiftool_path: Path to the exiftool executable
    :param keep_color_space: Keep colour space related tags (ICC profile, ColorSpace, etc.)
    :return: The base exiftool command
    """
    base_cmd = [exiftool_path, "-all=", "-P"]
    if keep_color_space:
        # `-all=` also removes the colour space information, which may shift the colours of the image.
        # Copy the colour space tags back from the original file after the deletion.
        base_cmd.extend(["-tagsFromFile", "@", "-ColorSpaceTags"])
    base_cmd.append("-overwrite_original_in_place")
    return base_cmd


def inject_metadata(exiftool_dir: str, current_directory: Path, image_title: str, image_email: str):  # pragma: no cover
    resolve_dir = current_directory.resolve()
    any_jpg = len(list(resolve_dir.glob("*.jpg"))) > 0
    any_tiff = len(list(resolve_dir.glob("*.tiff"))) > 0
    png_files = list(resolve_dir.glob("*.png"))
    any_png = len(png_files) > 0
    if not any_jpg and not any_tiff and not any_png:
        console.warning("No valid images found in directory, skipping metadata injection")
        return
    base_cmd = [exiftool_dir]
    update_tags = {
        "XPComment": image_email,
        "Artist": image_email,
        "XPAuthor": image_email,
        "XPTitle": image_title,
        "ImageDescription": image_title,
        "Title": image_title,
        "Description": image_title,
    }
    for tag, value in update_tags.items():
        base_cmd.append(f"-{tag}={value}")
    base_cmd.append("-overwrite_original_in_place")
    if any_jpg:
        full_dir = current_directory.resolve() / "*.jpg"
        base_cmd.append(str(full_dir))
        console.info("Injecting metadata into JP(e)G files...")
        proc = sp.Popen(base_cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
        proc.communicate()
        base_cmd.pop()
    if any_tiff:
        full_dir = current_directory.resolve() / "*.tiff"
        base_cmd.append(str(full_dir))
        console.info("Injecting metadata into TIFF files...")
        proc = sp.Popen(base_cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
        proc.communicate()
        base_cmd.pop()
    if any_png:
        full_dir = current_directory.resolve() / "*.png"
        base_cmd.append(str(full_dir))
        console.info("Injecting metadata into PNG files...")
        proc = sp.Popen(base_cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
        proc.communicate()


def run_pingo_and_verify(pingo_cmd: list[str]):  # pragma: no cover
    proc = sp.Popen(pingo_cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
    # `communicate()` drains both pipes; calling `wait()` first can deadlock once the
    # child fills the OS pipe buffer (pingo prints one line per optimized file).
    stdout_b, stderr_b = proc.communicate()
    stdout = stdout_b.decode("utf-8")
    stderr = stderr_b.decode("utf-8")
    # Merge both stdout and stderr
    output = stdout + stderr

    # The pingo output is formatted like this:
    # pingo - (87.76s):
    # -----------------------------------------------------------------
    # 188 files => 12.32 MB - (5.39%) saved
    # -----------------------------------------------------------------
    # We want to extract the last line, which contains the percentage
    for line in output.splitlines():
        line = line.strip()
        if line.endswith("\n"):
            line = line[:-1]
        if line.casefold().endswith("saved"):
            return line
    return None  # unknown result


def is_pingo_alpha(pingo_path: str) -> bool:  # pragma: no cover
    console.info("Checking if pingo is alpha version...")
    proc = sp.Popen([pingo_path, "-help"], stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
    stdout_b, stderr_b = proc.communicate()
    stdout = stdout_b.decode("utf-8")
    stderr = stderr_b.decode("utf-8")
    # Merge both stdout and stderr
    output = stdout + stderr

    # The output for help format is like this:
    # -----------------------------------------------------------------
    # pingo aXX (v1) - experimental web image optimizer (64-bit)
    # -----------------------------------------------------------------

    is_alpha_ver = "bad command. type 'pingo' for help" in output.casefold()
    console.info(f"Using {'alpha' if is_alpha_ver else 'stable'} version of pingo")
    return is_alpha_ver


def optimize_images(pingo_path: str, target_directory: Path, aggresive: bool = False):  # pragma: no cover
    alpha_ver = is_pingo_alpha(pingo_path)
    resolve_dir = target_directory.resolve()
    any_jpg = len(list(resolve_dir.glob("*.jpg"))) > 0
    any_png = len(list(resolve_dir.glob("*.png"))) > 0
    any_webp = len(list(resolve_dir.glob("*.webp"))) > 0

    base_cmd = [pingo_path, "-strip"] if alpha_ver else [pingo_path, "-notime", "-lossless", "-s4"]
    if any_jpg:
        pingo_cmd = base_cmd[:]
        if alpha_ver:
            pingo_cmd.append("-s0")
        if aggresive:
            if alpha_ver:
                pingo_cmd.append("-jpgtype=1")
            else:
                pingo_cmd.remove("-lossless")
                pingo_cmd.append("-q=97")
        pingo_cmd.append(str(resolve_dir / "*.jpg"))
        console.status("Optimizing JP(e)G files...")
        proc = run_pingo_and_verify(pingo_cmd)
        end_msg = "Optimized JPG files!"
        if proc is not None:
            end_msg += f" [{proc}]"
        console.stop_status(end_msg)
        console.enter()

    if any_png:
        pingo_cmd = base_cmd[:]
        if alpha_ver:
            pingo_cmd.append("-sb")
        pingo_cmd.append(str(resolve_dir / "*.png"))
        console.status("Optimizing PNG files...")
        proc = run_pingo_and_verify(pingo_cmd)
        end_msg = "Optimized PNG files!"
        if proc is not None:
            end_msg += f" [{proc}]"
        console.stop_status(end_msg)
        console.enter()

    if any_webp:
        pingo_cmd = base_cmd[:]
        if alpha_ver:
            pingo_cmd.append("-s9")
        if aggresive and not alpha_ver:
            pingo_cmd.remove("-lossless")
            pingo_cmd.append("-webp")
        pingo_cmd.append(str(resolve_dir / "*.webp"))
        console.status("Optimizing WEBP files...")
        proc = run_pingo_and_verify(pingo_cmd)
        end_msg = "Optimized WEBP files!"
        if proc is not None:
            end_msg += f" [{proc}]"
        console.stop_status(end_msg)
        console.enter()


def format_archive_filename(
    *,
    manga_title: str,
    manga_year: int,
    publication_type: MangaPublication,
    ripper_credit: str,
    bracket_type: str,
    manga_volume_text: str | None = None,
    extra_metadata: str | None = None,
    rls_revision: int | None = None,
):
    pair_left, pair_right = BRACKET_MAPPINGS.get(bracket_type.lower(), BRACKET_MAPPINGS["square"])

    if extra_metadata is not None:
        extra_metadata = "(" + extra_metadata.strip() + ") "

    act_vol = ""
    if manga_volume_text is not None:
        act_vol = f" {manga_volume_text}"
    archive_filename = TARGET_TITLE.format(
        mt=manga_title,
        vol=act_vol,
        year=manga_year,
        pt=publication_type.archive,
        c=ripper_credit,
        cpa=pair_left,
        cpb=pair_right,
        ex=extra_metadata or "",
    )

    if rls_revision is not None and rls_revision > 1:
        archive_filename += " (v%d)" % rls_revision

    return archive_filename


@overload
def format_volume_text(
    *,
    manga_volume: VolumeNumberT,
) -> str: ...


@overload
def format_volume_text(
    *,
    manga_chapter: int,
) -> str: ...


@overload
def format_volume_text(
    *,
    manga_chapter: float,
) -> str: ...


@overload
def format_volume_text(
    *,
    manga_volume: None,
    manga_chapter: None,
) -> None: ...


@overload
def format_volume_text(
    *,
    manga_volume: VolumeNumberT | None,
    manga_chapter: int | float | None,
) -> str | None: ...


def format_volume_text(
    *,
    manga_volume: VolumeNumberT | None = None,
    manga_chapter: int | float | None = None,
) -> str | None:
    tag_sep = conf.defaults.ch_special_tag

    volume_text: str | None = None
    if manga_chapter is not None:
        if isinstance(manga_chapter, float):
            float_string = str(manga_chapter)
            base_float, decimal_float = float_string.split(".")
            dec_float = int(decimal_float)
            if dec_float - 4 > 0:
                dec_float -= 4
            volume_text = f"{int(base_float):03d}{tag_sep}{dec_float}"
        else:
            volume_text = f"{manga_chapter:03d}"
        if conf.defaults.ch_add_c_prefix:  # pragma: no cover
            volume_text = f"c{volume_text}"  # pragma: no cover
    if manga_volume is not None:
        if isinstance(manga_volume, tuple):
            start_vol, end_vol = manga_volume
            start_text = format_daiz_like_numbering(start_vol, 2, False, ".")
            end_text = format_daiz_like_numbering(end_vol, 2, False, ".")
            volume_text = f"v{start_text}-{end_text}"
        else:
            volume_text = f"v{format_daiz_like_numbering(manga_volume, 2, False, '.')}"

    return volume_text


def format_daiz_like_filename(
    *,
    manga_title: str,
    manga_publisher: str,
    manga_year: int,
    chapter_info: ChapterRange,
    page_number: str,
    publication_type: MangaPublication,
    ripper_credit: str,
    bracket_type: str,
    manga_volume: int | float | None = None,
    extra_metadata: str | None = None,
    image_quality: str | None = None,  # {HQ}/{LQ} thing
    rls_revision: int | None = None,
    chapter_extra_maps: dict[int, list[ChapterRange]] | None = None,
    extra_archive_metadata: str | None = None,
    fallback_volume_name: str = "OShot",
):
    pub_type = ""
    chapter_extra_maps = chapter_extra_maps or {}
    if publication_type.image:
        pub_type = f"[{publication_type.image}]"

    chapter_num = f"{chapter_info.base:03d}"

    chapter_ex_data = ""
    if chapter_extra_maps:
        pack_data = chapter_extra_maps[chapter_info.base]
        pack_data.sort(key=lambda x: x.number)
        if len(pack_data) > 1:
            smallest = pack_data[1].floating
            for pack in pack_data:
                if pack.floating is not None and smallest is not None and pack.floating < smallest:
                    smallest = pack.floating
            if smallest is not None and chapter_info.floating is not None:
                # Check if we should append the custom float data
                if smallest >= 5:
                    # We don't need to append the float data
                    float_act = chapter_info.floating - 4
                    chapter_num += f"x{float_act}"
                else:
                    idx = pack_data.index(chapter_info)
                    chapter_ex_data = f" (c{chapter_num}.{chapter_info.floating})"
                    chapter_num += f"x{idx + 1}"
        else:
            floaty = chapter_info.floating
            if floaty is not None:
                if floaty >= 5:
                    chapter_num += f"x{floaty - 4}"
                else:
                    chapter_ex_data = f" (c{chapter_num}.{floaty})"
                    chapter_num += "x1"
    else:
        if chapter_info.floating is not None:
            if chapter_info.floating >= 5:
                chapter_num += f"x{chapter_info.floating - 4}"
            else:
                chapter_ex_data = f" (c{chapter_num}.{chapter_info.floating})"
                chapter_num += "x1"

    act_vol = fallback_volume_name
    if manga_volume is not None:
        act_vol = f"v{format_daiz_like_numbering(manga_volume, 2, separator='x')}"

    extra_name = " "
    if extra_metadata is not None:
        extra_name = f" [{extra_metadata}]"

    if not pub_type and not extra_name.strip():
        extra_name = ""
    elif pub_type and extra_name.strip():
        pub_type = f" {pub_type}"

    # if extra_archive_metadata is not None:
    #     manga_title = f"{manga_title} [{extra_archive_metadata.lower()}]"

    image_filename = TARGET_FORMAT_ALT.format(
        mt=manga_title,
        ch=chapter_num,
        chex=chapter_ex_data,
        vol=act_vol,
        pg=page_number,
        ex=extra_name,
        pt=pub_type,
        pb=manga_publisher or "Unknown Publisher",
        c=ripper_credit,
    )
    if chapter_info.name is not None:
        image_filename = TARGET_FORMAT.format(
            mt=manga_title,
            ch=chapter_num,
            chex=chapter_ex_data,
            vol=act_vol,
            pg=page_number,
            ex=extra_name,
            t=chapter_info.name,
            pt=pub_type,
            pb=manga_publisher or "Unknown Publisher",
            c=ripper_credit,
        )

    if image_quality is not None:
        image_filename += " {" + image_quality + "}"

    if rls_revision is not None and rls_revision > 1:
        image_filename += " {r%d}" % rls_revision

    return image_filename, format_archive_filename(
        manga_title=manga_title,
        manga_year=manga_year,
        publication_type=publication_type,
        ripper_credit=ripper_credit,
        bracket_type=bracket_type,
        manga_volume_text=format_volume_text(manga_volume=manga_volume, manga_chapter=chapter_info.number),
        rls_revision=rls_revision,
        extra_metadata=extra_archive_metadata,
    )


_PublicationRegexMatch = [
    "dig",
    "web",
    "c2c",
    "mag",
    "scan",
    "paper",
    "raw",
    # Exist on danke-repack
    re.escape("raw-d"),
    re.escape("raw-dig"),
    re.escape("raw-digital"),
    re.escape("raw-m"),
    re.escape("raw-mag"),
    re.escape("raw-magazine"),
]


class RegexCollection:
    _VolumeRegex = r"CHANGETHIS v(\d+\.?[\d]{1,2}?).*"  # pragma: no cover
    _OneShotRegex = r"CHANGETHIS .*"  # pragma: no cover
    # fmt: off
    _ChapterTitleRe = r"CHANGETHIS - c(?P<ch>\d+)(?P<ex>[\#x.][\d]{1,2})? \(?c?(?P<actual>[\d]{1,4}[\.][\d]{1,4})?\)?" \
                      r" ?\(?(?P<vol>v[\d]+(?P<volex>[\#x][\d]{1,3})?|[A-Za-z\-]+)?\)?" \
                      r" ?- p[\d]+x?[\d]?\-?[\d]+x?[\d]?.* \[(?:PUBREPLACE)] (?:\[(?P<title>.*)\] )" \
                      r"?\[CHANGEPUBLISHER.*"  # pragma: no cover
    _ChapterBasicRe = r"CHANGETHIS - c(?P<ch>\d+)(?P<ex>[\#x.][\d]{1,2})? \(?c?(?P<actual>[\d]{1,4}[\.][\d]{1,4})?\)?" \
                      r" ?\(?(?P<vol>v[\d]+(?P<volex>[\#x][\d]{1,3})?|[A-Za-z\-]+)?\)?" \
                      r" ?- p[\d]+x?[\d]?\-?[\d]+x?[\d]?.*"  # pragma: no cover
    # fmt: on

    @classmethod
    def volume_re(cls, title: str, limit_credit: str | None = None) -> Pattern[str]:
        re_fmt = cls._VolumeRegex.replace("CHANGETHIS", re.escape(title))
        if limit_credit is not None:
            re_fmt += r"[\[\(]" + limit_credit + r".*"
        return re.compile(re_fmt)

    @overload
    @classmethod
    def chapter_re(cls, title: str) -> Pattern[str]:  # pragma: no cover
        ...

    @overload
    @classmethod
    def chapter_re(cls, title: str, publisher: str) -> Pattern[str]:  # pragma: no cover
        ...

    @overload
    @classmethod
    def chapter_re(cls, title: str, publisher: None) -> Pattern[str]:  # pragma: no cover
        ...

    @classmethod
    def chapter_re(cls, title: str, publisher: str | None = None) -> Pattern[str]:
        if publisher is None:
            return re.compile(cls._ChapterBasicRe.replace("CHANGETHIS", re.escape(title)))
        return re.compile(
            cls._ChapterTitleRe
            .replace("CHANGETHIS", re.escape(title))
            .replace("CHANGEPUBLISHER", re.escape(publisher))
            .replace("PUBREPLACE", "|".join(_PublicationRegexMatch))
        )

    @classmethod
    def cmx_re(cls) -> Pattern[str]:
        return re.compile(
            r"(?P<t>[\w\W\D\d\S\s]+?)(?:\- (?P<vol>v[\d]{1,3}))?(?P<volex>\.[\d]{1,2})? \- "
            r"p(?P<a>[\d]{1,3})\-?(?P<b>[\d]{1,3})?"
        )

    @classmethod
    def page_re(cls) -> Pattern[str]:
        return re.compile(r"(?P<any>.*)p(?P<a>[\d]{1,3})\-?(?P<b>[\d]{1,3})?(?P<anyback>.*)")


class BoundedWritePool:
    """
    Write completed pages on a thread pool, keeping the frame loop on the main thread.

    Pillow releases the GIL while it encodes a PNG, so the write is the one stage of
    `autolevel3` and `posterize2` that parallelises with threads. The VapourSynth side is left
    alone: the frames are pulled one at a time in page order, because that is what keeps the
    decoder readahead useful and the plugin's per frame log in order.

    At most `workers` pages are held, so the pool cannot outrun the loop and pile up decoded
    images in memory. `submit` waits as soon as every worker is busy and returns whichever
    pages finished while it waited, so a slow page never holds back the next one.
    """

    def __init__(self, workers: int):
        self._workers = max(workers, 1)
        self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="nmanga-write")
        self._pending: list[Future] = []

    def submit(self, fn, *args) -> list[Future]:
        """Queue one page, returning the pages that finished while waiting for a free worker."""
        finished: list[Future] = []
        while len(self._pending) >= self._workers:
            done, not_done = wait(self._pending, return_when=FIRST_COMPLETED)
            finished.extend(done)
            self._pending = list(not_done)
        self._pending.append(self._pool.submit(fn, *args))
        return finished

    def pending(self) -> list[Future]:
        """Take the queued futures, oldest first, leaving the pool empty."""
        pending, self._pending = self._pending, []
        return pending

    def __enter__(self) -> BoundedWritePool:
        return self

    def __exit__(self, exc_type, exc, tb):
        # On an error the pending writes are dropped rather than waited on, so the original
        # exception is what reaches the user.
        if exc_type is not None:
            for future in self._pending:
                future.cancel()
            self._pending.clear()
        self._pool.shutdown(wait=exc_type is None)
        return False


def _save_and_close_image(
    image: Image.Image,
    destination: Path,
    image_format: str,
    encode: Callable[[Image.Image], bytes] | None = None,
) -> None:
    """Save or encode a PIL image to `destination` and always close it."""
    try:
        if encode is None:
            image.save(destination, format=image_format)
        else:
            destination.write_bytes(encode(image))
    finally:
        image.close()


class AsyncImageWriter:
    """
    Write output PIL images on a bounded thread pool so encoding overlaps with inference.

    By default Pillow saves the image; pass `encode` to hand the PIL image to a callable that
    returns the file bytes instead, which is how jixelli writes JPEG and JPEG XL.
    Ownership of each submitted image transfers to the writer, which closes it after saving.
    """

    def __init__(
        self,
        workers: int = 2,
        *,
        image_format: str = "PNG",
        encode: Callable[[Image.Image], bytes] | None = None,
        on_written: Callable[[], None] | None = None,
    ) -> None:
        self._pool = BoundedWritePool(workers)
        self._image_format = image_format
        self._encode = encode
        self._on_written = on_written

    def submit(self, image: Image.Image, destination: Path) -> None:
        """Queue `image` to be saved at `destination`, draining finished writes when every worker is busy."""
        try:
            finished = self._pool.submit(_save_and_close_image, image, destination, self._image_format, self._encode)
        except Exception:
            image.close()
            raise
        for future in finished:
            future.result()
            if self._on_written is not None:
                self._on_written()

    def flush(self) -> None:
        """Wait for every queued image write to finish and surface any failure."""
        for future in self._pool.pending():
            future.result()
            if self._on_written is not None:
                self._on_written()

    def __enter__(self) -> AsyncImageWriter:
        self._pool.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if exc_type is None:
                self.flush()
        finally:
            self._pool.__exit__(exc_type, exc, tb)
        return False
