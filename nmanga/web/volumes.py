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

# Which folders a workspace processes: its uploads, or a folder on this machine.

from __future__ import annotations

import sqlite3
from pathlib import Path

from .db import Db
from .paths import is_image_name

__all__ = ("has_pages", "resolve_volumes", "scan_volumes", "validate_local_folder")


def has_pages(folder: Path) -> bool:
    """Whether `folder` holds at least one image directly."""

    if not folder.is_dir():
        return False
    return any(page.is_file() and is_image_name(page.name) for page in folder.iterdir())


def scan_volumes(root: Path, recursive: bool) -> list[tuple[str, Path]]:
    """
    The folders to process, named by their path under `root`.

    :param root: The folder chosen for the workspace
    :param recursive: Whether to treat each nested folder as its own volume
    :return: `(name, folder)` pairs; the name is "" when the root itself is the volume
    """

    if not recursive:
        return [("", root)] if has_pages(root) else []
    volumes: list[tuple[str, Path]] = [("", root)] if has_pages(root) else []
    for folder in sorted(path for path in root.rglob("*") if path.is_dir()):
        if has_pages(folder):
            volumes.append((folder.relative_to(root).as_posix(), folder))
    return volumes


def validate_local_folder(raw: str) -> Path:
    """
    Resolve an admin-supplied folder path.

    :param raw: The path as typed
    :return: The resolved folder
    :raises ValueError: If it is not an existing directory
    """

    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError("use an absolute path")
    if not path.is_dir():
        raise ValueError(f"{path} is not a folder")
    return path.resolve()


def resolve_volumes(
    db: Db,
    workspace: sqlite3.Row,
    data_dir: Path,
) -> list[tuple[str, Path]]:
    """
    The volumes a run should process for `workspace`.

    :param db: The database
    :param workspace: The workspace row
    :param data_dir: The server's data folder
    :return: `(name, folder)` pairs; empty when local mode has nothing to read
    """

    config = db.get_input(str(workspace["id"]))
    if config["mode"] != "local":
        return [("", data_dir / "workspaces" / str(workspace["id"]) / "upload")]
    root = Path(config["path"])
    if not root.is_dir():
        return []
    return scan_volumes(root, bool(config["recursive"]))
