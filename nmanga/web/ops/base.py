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

# The op contract: image-in/image-out steps, with an optional pass over the whole folder first.

from __future__ import annotations

import abc
import json
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...common import default_cpu_threads
from ...encoder import encode_image_bytes, load_image

if TYPE_CHECKING:
    import gambaran

__all__ = (
    "MANIFEST",
    "FolderOp",
    "ImageResult",
    "OpContext",
    "OpParams",
    "Page",
    "PageCancelledError",
    "PixelFormat",
    "PixelFormatParams",
    "PixelOp",
    "ProgressHandle",
    "copy_pages",
    "id_of",
    "list_pages",
    "page_entries",
    "page_id",
    "read_names",
    "resolve_page",
    "write_names",
    "write_page",
    "written_format",
)


class PageCancelledError(Exception):
    """The run was cancelled while working on a page."""


DEFAULT_THREADS = default_cpu_threads()
"""The machine's thread count, fixed at import so the form has a real default."""


class OpParams(BaseModel):
    """Fields every op shares."""

    model_config = ConfigDict(extra="forbid")

    threads: int = Field(DEFAULT_THREADS, ge=1, title="Threads")
    """Pages processed at once."""


PixelFormat = Literal["png", "keep", "jpg", "webp", "jxl"]


class PixelFormatParams(OpParams):
    """Params for an op that only changes pixels, so the page has to be written back out."""

    format: PixelFormat = Field("png", title="Write as")
    """`png` keeps a chain lossless; `keep` writes whatever the page came in as."""


@dataclass(frozen=True, slots=True)
class ImageResult:
    """What an op hands back for one page."""

    image: gambaran.Image | None = None
    """The processed page, or None when `data` is already encoded."""

    image_format: str | None = None
    """The format to write; the page's own extension when unset."""

    options: dict[str, Any] = field(default_factory=dict)
    """Encoder options for `encode_image_bytes`."""

    data: bytes | None = None
    """Pre-encoded bytes, written as-is (JPEG XL, for example)."""

    name: str | None = None
    """The written stem, when the op turns one page into several."""


@dataclass(slots=True)
class ProgressHandle:
    """A counter reported as `progress` events."""

    sink: Any
    description: str
    total: int
    completed: int = 0
    task: int = 0
    _lock: Lock = field(default_factory=Lock, repr=False)

    def _report(self) -> None:
        self.sink.emit(
            "progress",
            task=self.task,
            description=self.description,
            total=self.total,
            completed=self.completed,
        )

    def start(self) -> None:
        self._report()

    def advance(self, amount: int = 1) -> None:
        with self._lock:
            self.completed += amount
            self._report()


@dataclass(slots=True)
class OpContext:
    """What an op may use while it runs."""

    sink: Any
    cancel_file: Path | None = None
    color_model: Path | None = None
    color_fast: bool = True
    color_threads: int = 4
    _tasks: int = 0

    def cancelled(self) -> bool:
        return self.cancel_file is not None and self.cancel_file.exists()

    def log(self, message: str, level: str = "info") -> None:
        self.sink.emit("log", level=level, message=message)

    def page(self, kind: str, name: str, before: int, after: int) -> None:
        """Report one page's size before and after the step."""

        self.sink.emit("page", kind=kind, name=name, before=before, after=after)

    def progress(self, description: str, total: int) -> ProgressHandle:
        self._tasks += 1
        handle = ProgressHandle(self.sink, description, total, task=self._tasks)
        handle.start()
        return handle


class PixelOp(abc.ABC):
    """A step that maps one page to one page."""

    kind: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    params: ClassVar[type[OpParams]]

    def validate(self, params: Any) -> None:
        """Reject a configuration the op cannot run; called once before any page."""
        return None

    def prepare(self, paths: list[Path], params: Any, ctx: OpContext) -> Any:
        """Study the whole folder before any page is touched; `None` when not needed."""
        return None

    @abc.abstractmethod
    def apply(
        self,
        source: Path,
        image: gambaran.Image,
        params: Any,
        prepared: Any,
        ctx: OpContext,
    ) -> ImageResult | list[ImageResult]:
        """Process one decoded page; several results mean it became several pages."""


class SplitOp(abc.ABC):
    """A step that sorts one input folder into two output folders."""

    kind: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    params: ClassVar[type[OpParams]]
    ports: ClassVar[tuple[str, str]] = ("A", "B")
    """What the two outputs hold, in port order."""

    @abc.abstractmethod
    def run_split(
        self,
        source: Path,
        outputs: tuple[Path, Path],
        params: Any,
        ctx: OpContext,
    ) -> None:
        """Sort every page of `source` into `outputs[0]` or `outputs[1]`."""


class MergeOp(abc.ABC):
    """A step that joins two input folders into one."""

    kind: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    params: ClassVar[type[OpParams]]

    @abc.abstractmethod
    def run_merge(self, sources: tuple[Path, Path], output: Path, params: Any, ctx: OpContext) -> None:
        """Copy every page of both `sources` into `output`."""


class FolderOp(abc.ABC):
    """A step that works on the folder as a whole."""

    kind: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    params: ClassVar[type[OpParams]]

    @abc.abstractmethod
    def run(self, folder: Path, params: Any, ctx: OpContext) -> None:
        """Process the pages in `folder`, rewriting them in place."""


MANIFEST = "_pages.json"
"""Per-folder map of page id to the file name it should be published under."""


def page_id(name: str) -> str:
    """A stable id for a file name, so a page keeps its identity across steps."""

    import hashlib

    # Not a security hash: it only has to be stable and short.
    return "p" + hashlib.sha1(name.encode("utf-8"), usedforsecurity=False).hexdigest()[:15]


def read_names(folder: Path) -> dict[str, str]:
    """The page id to display name map of a folder; empty when it has none."""

    path = folder / MANIFEST
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items()}


def write_names(folder: Path, names: dict[str, str]) -> None:
    """Replace a folder's page name map."""

    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).write_text(json.dumps(names, indent=0, sort_keys=True), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Page:
    """One page in a folder: its id, the name it carries, and where it lives."""

    id: str
    name: str
    path: Path


def id_of(path: Path, names: dict[str, str]) -> str:
    """The id of one file: its stem when the folder names files by id, else a derived one."""

    return path.stem if path.stem in names else page_id(path.name)


def page_entries(folder: Path) -> list[Page]:
    """The pages of `folder`, ordered by the name they carry rather than by id."""

    from natsort import natsorted

    from ..paths import is_image_name

    if not folder.is_dir():
        return []
    names = read_names(folder)
    pages = []
    for path in folder.iterdir():
        if not path.is_file() or not is_image_name(path.name):
            continue
        # Stored pages are already named by id; anything else (a local folder, an old workspace)
        # gets an id derived from its name, so links stay short and stable without writing a manifest.
        identifier = id_of(path, names)
        pages.append(Page(identifier, names.get(identifier, path.name), path))
    return natsorted(pages, key=lambda page: page.name)


def resolve_page(folder: Path, page: str) -> Path | None:
    """The file backing a page id, or None when the folder has no such page."""

    from ..paths import BadPathError, is_image_name, resolve_within

    try:
        direct = resolve_within(folder, page)
    except BadPathError:
        return None
    if direct.is_file() and is_image_name(direct.name):
        return direct
    for path in folder.glob(f"{page}.*"):
        if path.is_file() and is_image_name(path.name) and path.stem == page:
            return path
    # A folder without a manifest names its pages by the id derived from the file name.
    for entry in page_entries(folder):
        if entry.id == page:
            return entry.path
    return None


def list_pages(folder: Path) -> list[Path]:
    """The decodable pages in `folder`, in the order they are shown."""

    return [page.path for page in page_entries(folder)]


def copy_pages(folder: Path, target: Path) -> int:
    """
    Copy every page of `folder` into `target`.

    :param folder: The folder to read
    :param target: The folder to fill
    :return: How many pages were copied
    """

    import shutil

    target.mkdir(parents=True, exist_ok=True)
    pages = page_entries(folder)
    names = read_names(target)
    for page in pages:
        shutil.copy2(page.path, target / f"{page.id}{page.path.suffix}")
        names[page.id] = page.name
    write_names(target, names)
    return len(pages)


def written_format(params: PixelFormatParams) -> str | None:
    """The format a pixel op asks for, or None to keep whatever the page came in as."""

    return None if params.format == "keep" else params.format


def write_page(source: Path, result: ImageResult, folder: Path) -> Path:
    """
    Write a processed page next to `source`, replacing it when the format is unchanged.

    :param source: The page that was read
    :param result: What the op produced
    :param folder: The step's folder
    :return: The path written
    """

    suffix = f".{result.image_format}" if result.image_format else source.suffix
    # The file is keyed by page id; a split gives each half a new id of its own.
    origin = read_names(source.parent)
    identifier = result.name or id_of(source, origin)
    target = folder / f"{identifier}{suffix}"
    names = read_names(folder)
    carried = names.get(identifier) or origin.get(source.stem) or source.name
    names[identifier] = f"{result.name or carried.rsplit('.', 1)[0]}{suffix}"
    data = result.data
    if data is None:
        if result.image is None:
            raise ValueError("the op returned neither an image nor encoded data")
        data = encode_image_bytes(result.image, result.image_format or source.suffix, **result.options)
    temporary = folder / f".{source.name}.part"
    temporary.write_bytes(data)
    Path(temporary).replace(target)
    write_names(folder, names)
    if target != source:
        source.unlink(missing_ok=True)
    return target


def load_page(path: Path) -> gambaran.Image:
    """Decode a page fully."""

    return load_image(path)
