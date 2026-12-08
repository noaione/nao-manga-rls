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

# Storage accounting and the idle-workspace sweep.

from __future__ import annotations

import shutil
import time
from pathlib import Path

from .db import Db

__all__ = ("cleanup_expired", "dir_usage")


def dir_usage(folder: Path) -> int:
    """Bytes used by the files under `folder`."""

    total = 0
    if not folder.is_dir():
        return total
    for item in folder.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def cleanup_expired(db: Db, data_dir: Path, ttl_seconds: float) -> list[str]:
    """
    Delete workspaces idle for longer than `ttl_seconds`.

    :param db: The database
    :param data_dir: The server's data folder
    :param ttl_seconds: Idle time; 0 disables the sweep
    :return: The ids that were removed
    """

    if ttl_seconds <= 0:
        return []
    cutoff = time.time() - ttl_seconds
    removed: list[str] = []
    for row in db.all("SELECT id FROM workspaces WHERE updated < ?", cutoff):
        workspace_id = str(row["id"])
        shutil.rmtree(data_dir / "workspaces" / workspace_id, ignore_errors=True)
        db.delete_workspace(workspace_id)
        removed.append(workspace_id)
    return removed
