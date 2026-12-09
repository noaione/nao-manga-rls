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

# The Web UI's SQLite store: users, workspaces and runs. Standard library only.

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Any
from uuid import uuid4

from .migrations import migrate

__all__ = ("Db", "hash_key", "new_key")


def hash_key(key: str) -> str:
    """Hash a user key so the database never stores the key itself."""

    return sha256(key.encode()).hexdigest()


def new_key() -> str:
    """Create a fresh user key."""

    return token_urlsafe(32)


class Db:
    """A small helper over one SQLite file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            self.migrations = migrate(conn)
        self.mark_interrupted()

    def schema_version(self) -> int:
        """The migration version the database is on."""

        row = self.one("PRAGMA user_version")
        return int(row[0]) if row is not None else 0

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a connection, committing on a clean exit."""

        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def run(self, sql: str, *params: Any) -> None:
        """Execute a write statement."""

        with self.connect() as conn:
            conn.execute(sql, params)

    def one(self, sql: str, *params: Any) -> sqlite3.Row | None:
        """Fetch one row."""

        with self.connect() as conn:
            return conn.execute(sql, params).fetchone()

    def all(self, sql: str, *params: Any) -> list[sqlite3.Row]:
        """Fetch every row."""

        with self.connect() as conn:
            return conn.execute(sql, params).fetchall()

    def mark_interrupted(self) -> None:
        """Mark runs a previous server process left behind."""

        self.run(
            "UPDATE runs SET state = 'failed', error = 'server restarted', finished = ? "
            "WHERE state IN ('queued', 'running')",
            time.time(),
        )

    def add_user(self, name: str, *, is_admin: bool = False) -> str:
        """Create a user and return the key; only its hash is stored."""

        key = new_key()
        self.run(
            "INSERT INTO users (id, name, key_hash, is_admin, created) VALUES (?, ?, ?, ?, ?)",
            uuid4().hex,
            name,
            hash_key(key),
            int(is_admin),
            time.time(),
        )
        return key

    def count_users(self) -> int:
        """How many users exist."""

        row = self.one("SELECT COUNT(*) AS total FROM users")
        return int(row["total"]) if row is not None else 0

    def create_first_admin(self, name: str) -> str | None:
        """
        Create the first user as an admin, atomically.

        :param name: The admin name
        :return: The key, or None when the database already has a user
        """

        key = new_key()
        with self.connect() as conn:
            exists = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if exists:
                return None
            conn.execute(
                "INSERT INTO users (id, name, key_hash, is_admin, created) VALUES (?, ?, ?, 1, ?)",
                (uuid4().hex, name, hash_key(key), time.time()),
            )
        return key

    def set_admin(self, name: str, admin: bool) -> bool:
        """Grant or revoke admin rights; False when the user is missing."""

        if self.user_by_name(name) is None:
            return False
        self.run("UPDATE users SET is_admin = ? WHERE name = ?", int(admin), name)
        return True

    def user_by_key(self, key: str) -> sqlite3.Row | None:
        """Look a user up by an unhashed key."""

        if not key:
            return None
        return self.one(
            "SELECT * FROM users WHERE key_hash = ? AND disabled = 0",
            hash_key(key),
        )

    def user_by_name(self, name: str) -> sqlite3.Row | None:
        """Look a user up by name."""

        return self.one("SELECT * FROM users WHERE name = ?", name)

    def list_users(self) -> list[sqlite3.Row]:
        """Every user, ordered by name."""

        return self.all("SELECT * FROM users ORDER BY name")

    def rotate_key(self, name: str) -> str | None:
        """Replace a user's key and return the new one."""

        if self.user_by_name(name) is None:
            return None
        key = new_key()
        self.run("UPDATE users SET key_hash = ? WHERE name = ?", hash_key(key), name)
        return key

    def set_disabled(self, name: str, disabled: bool) -> bool:
        """Enable or disable a user's logins."""

        if self.user_by_name(name) is None:
            return False
        self.run("UPDATE users SET disabled = ? WHERE name = ?", int(disabled), name)
        return True

    def delete_user(self, name: str) -> bool:
        """Delete a user; the foreign key removes their workspaces and runs."""

        if self.user_by_name(name) is None:
            return False
        self.run("DELETE FROM users WHERE name = ?", name)
        return True

    def create_workspace(self, user_id: str, name: str) -> str:
        """Create a workspace and return its id."""

        ws_id = uuid4().hex
        now = time.time()
        self.run(
            "INSERT INTO workspaces (id, user_id, name, created, updated) VALUES (?, ?, ?, ?, ?)",
            ws_id,
            user_id,
            name,
            now,
            now,
        )
        return ws_id

    def list_workspaces(self, user_id: str) -> list[sqlite3.Row]:
        """A user's workspaces, newest first."""

        return self.all(
            "SELECT * FROM workspaces WHERE user_id = ? ORDER BY updated DESC",
            user_id,
        )

    def get_workspace(self, ws_id: str) -> sqlite3.Row | None:
        """Fetch one workspace."""

        return self.one("SELECT * FROM workspaces WHERE id = ?", ws_id)

    def get_input(self, ws_id: str) -> dict[str, Any]:
        """Where the workspace reads its pages from."""

        row = self.one(
            "SELECT input_mode, input_path, input_recursive, output_path FROM workspaces WHERE id = ?",
            ws_id,
        )
        if row is None:
            return {"mode": "upload", "path": "", "recursive": False, "output": ""}
        return {
            "mode": str(row["input_mode"]),
            "path": str(row["input_path"]),
            "recursive": bool(row["input_recursive"]),
            "output": str(row["output_path"]),
        }

    def set_input(self, ws_id: str, mode: str, path: str, recursive: bool, output: str = "") -> None:
        """Point the workspace at local folders, or back at its uploads."""

        self.run(
            "UPDATE workspaces SET input_mode = ?, input_path = ?, input_recursive = ?, output_path = ?, "
            "updated = ? WHERE id = ?",
            mode,
            path,
            int(recursive),
            output,
            time.time(),
            ws_id,
        )

    def get_graph(self, ws_id: str) -> dict[str, Any]:
        """The workspace's node graph, built from a legacy step list when it has none."""

        row = self.one("SELECT graph FROM workspaces WHERE id = ?", ws_id)
        if row is not None and str(row["graph"]):
            try:
                data = json.loads(str(row["graph"]))
            except ValueError:
                data = None
            if isinstance(data, dict):
                return data
        from .ops.graph import linear_graph
        from .ops.registry import OPS_TABLE

        return linear_graph(self.get_pipeline(ws_id), OPS_TABLE)

    def get_release(self, ws_id: str) -> str:
        """The release fields saved for a workspace, as JSON."""

        row = self.one("SELECT release FROM workspaces WHERE id = ?", ws_id)
        return str(row["release"]) if row is not None else ""

    def set_release(self, ws_id: str, payload: str) -> None:
        """Save a workspace's release fields."""

        self.run("UPDATE workspaces SET release = ?, updated = ? WHERE id = ?", payload, time.time(), ws_id)

    def get_chapters(self, ws_id: str) -> str:
        """The chapter start marks saved for a workspace, as JSON."""

        row = self.one("SELECT chapters FROM workspaces WHERE id = ?", ws_id)
        return str(row["chapters"]) if row is not None else ""

    def set_chapters(self, ws_id: str, payload: str) -> None:
        """Save a workspace's chapter start marks."""

        self.run("UPDATE workspaces SET chapters = ?, updated = ? WHERE id = ?", payload, time.time(), ws_id)

    def set_graph(self, ws_id: str, graph: dict[str, Any]) -> None:
        """Replace a workspace's node graph."""

        self.run(
            "UPDATE workspaces SET graph = ?, updated = ? WHERE id = ?",
            json.dumps(graph),
            time.time(),
            ws_id,
        )

    def get_pipeline(self, ws_id: str) -> list[dict[str, Any]]:
        """The saved pipeline draft for a workspace."""

        row = self.one("SELECT pipeline FROM workspaces WHERE id = ?", ws_id)
        if row is None:
            return []
        try:
            data = json.loads(str(row["pipeline"]))
        except ValueError:
            return []
        return data if isinstance(data, list) else []

    def set_pipeline(self, ws_id: str, pipeline: list[dict[str, Any]]) -> None:
        """Replace a workspace's pipeline draft."""

        self.run(
            "UPDATE workspaces SET pipeline = ?, updated = ? WHERE id = ?", json.dumps(pipeline), time.time(), ws_id
        )

    def touch_workspace(self, ws_id: str) -> None:
        """Mark a workspace as used."""

        self.run("UPDATE workspaces SET updated = ? WHERE id = ?", time.time(), ws_id)

    def delete_workspace(self, ws_id: str) -> None:
        """Delete a workspace and its runs."""

        self.run("DELETE FROM workspaces WHERE id = ?", ws_id)

    def create_run(self, ws_id: str, actions: str, until: str | None = None) -> str:
        """Create a queued run and return its id."""

        run_id = uuid4().hex
        self.run(
            "INSERT INTO runs (id, workspace_id, state, actions, until, created) VALUES (?, ?, 'queued', ?, ?, ?)",
            run_id,
            ws_id,
            actions,
            until,
            time.time(),
        )
        return run_id

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        """Fetch one run."""

        return self.one("SELECT * FROM runs WHERE id = ?", run_id)

    def delete_runs(self, ws_id: str) -> int:
        """Forget a workspace's runs; returns how many rows were removed."""

        with self.connect() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE workspace_id = ?", (ws_id,))
            return cursor.rowcount

    def list_runs(self, ws_id: str, limit: int = 20) -> list[sqlite3.Row]:
        """A workspace's recent runs, newest first."""

        return self.all(
            "SELECT * FROM runs WHERE workspace_id = ? ORDER BY created DESC LIMIT ?",
            ws_id,
            limit,
        )

    def update_run(self, run_id: str, *, state: str | None = None, error: str | None = None) -> None:
        """Update a run's state; timestamps follow the state."""

        fields: dict[str, Any] = {}
        if state is not None:
            fields["state"] = state
            if state == "running":
                fields["started"] = time.time()
            elif state in {"done", "failed", "cancelled"}:
                fields["finished"] = time.time()
        if error is not None:
            fields["error"] = error
        if not fields:
            return
        columns = ", ".join(f"{name} = ?" for name in fields)
        # `columns` is built from the fixed field names above, never from client input.
        self.run(f"UPDATE runs SET {columns} WHERE id = ?", *fields.values(), run_id)  # ruff: ignore[hardcoded-sql-expression]
