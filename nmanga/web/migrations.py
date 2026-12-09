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

# Versioned schema migrations, tracked in SQLite's `PRAGMA user_version`.
#
# To change the schema, append a Migration with the next version. Never edit a released migration:
# a fresh database runs all of them, an existing one runs only the versions above its user_version.

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ("MIGRATIONS", "Migration", "applied_version", "latest_version", "migrate")

_INITIAL = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        key_hash TEXT NOT NULL UNIQUE,
        is_admin INTEGER NOT NULL DEFAULT 0,
        disabled INTEGER NOT NULL DEFAULT 0,
        created REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workspaces (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        created REAL NOT NULL,
        updated REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        state TEXT NOT NULL,
        actions TEXT NOT NULL,
        error TEXT,
        created REAL NOT NULL,
        started REAL,
        finished REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS runs_workspace ON runs(workspace_id)",
    "CREATE INDEX IF NOT EXISTS workspaces_user ON workspaces(user_id)",
)


def _initial(connection: sqlite3.Connection) -> None:
    for statement in _INITIAL:
        connection.execute(statement)


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    apply: Callable[[sqlite3.Connection], None]


def _pipeline_draft(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
    if "pipeline" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN pipeline TEXT NOT NULL DEFAULT '[]'")


def _graph_column(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
    if "graph" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN graph TEXT NOT NULL DEFAULT ''")


def _local_input(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
    if "input_mode" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN input_mode TEXT NOT NULL DEFAULT 'upload'")
    if "input_path" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN input_path TEXT NOT NULL DEFAULT ''")
    if "input_recursive" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN input_recursive INTEGER NOT NULL DEFAULT 0")
    if "output_path" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN output_path TEXT NOT NULL DEFAULT ''")


def _run_until(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
    if "until" not in columns:
        connection.execute("ALTER TABLE runs ADD COLUMN until TEXT")


def _release_fields(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
    if "release" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN release TEXT NOT NULL DEFAULT ''")


def _chapter_marks(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
    if "chapters" not in columns:
        connection.execute("ALTER TABLE workspaces ADD COLUMN chapters TEXT NOT NULL DEFAULT ''")


MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "initial schema", _initial),
    Migration(2, "pipeline draft", _pipeline_draft),
    Migration(3, "graph", _graph_column),
    Migration(4, "local input", _local_input),
    Migration(5, "run until", _run_until),
    Migration(6, "release fields", _release_fields),
    Migration(7, "chapter marks", _chapter_marks),
)


def _validate() -> None:
    for expected, migration in enumerate(MIGRATIONS, start=1):
        if migration.version != expected:
            raise RuntimeError(f"migration {migration.name!r} has version {migration.version}, expected {expected}")


_validate()


def latest_version() -> int:
    """The newest migration version."""

    return MIGRATIONS[-1].version if MIGRATIONS else 0


def applied_version(connection: sqlite3.Connection) -> int:
    """The version the database reports."""

    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def migrate(connection: sqlite3.Connection) -> list[Migration]:
    """
    Apply every migration above the database's version, each in its own transaction.

    :param connection: The database connection
    :return: The migrations that ran
    """

    previous_isolation = connection.isolation_level
    connection.isolation_level = None
    applied: list[Migration] = []
    try:
        current = applied_version(connection)
        for migration in MIGRATIONS:
            if migration.version <= current:
                continue
            connection.execute("BEGIN")
            try:
                migration.apply(connection)
                connection.execute(f"PRAGMA user_version = {migration.version}")
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            applied.append(migration)
        return applied
    finally:
        connection.isolation_level = previous_isolation
