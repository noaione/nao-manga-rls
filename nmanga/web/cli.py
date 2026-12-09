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

# `nmanga web`: run the Web UI and manage its users.

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import rich_click as click

from ..term import get_console
from .db import Db

console = get_console()

__all__ = ("default_data_dir", "web_group")


def default_data_dir() -> Path:
    """Where the Web UI keeps its database, workspaces and thumbnails."""

    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "nmanga" / "web"


def _open(data_dir: Path | None) -> Db:
    return Db((data_dir or default_data_dir()) / "web.sqlite3")


@click.group("web", help="Run the nmanga Web UI and manage its users")
def web_group() -> None:
    """The browser interface."""


@web_group.command("serve", help="Run the Web UI")
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on")
@click.option("--port", default=8000, show_default=True, type=click.IntRange(1, 65535), help="Port to listen on")
@click.option(
    "--data-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Where to keep the database and workspaces",
)
@click.option("--secure-cookies", is_flag=True, help="Only send the login cookie over HTTPS")
@click.option("--trust-proxy", is_flag=True, help="Read X-Forwarded-For/-Proto from a reverse proxy")
@click.option(
    "--max-storage-gb",
    default=20.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Storage per user; 0 disables the check",
)
@click.option(
    "--max-workspaces",
    default=25,
    show_default=True,
    type=click.IntRange(min=0),
    help="Workspaces per user; 0 disables the check",
)
@click.option(
    "--ttl-hours",
    default=48.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Delete workspaces idle this long; 0 disables the sweep",
)
@click.option(
    "--color-model",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A goresan .mclrpack; enables the Color report",
)
@click.option("--color-fast/--no-color-fast", default=True, show_default=True, help="Use the model's fast algorithm")
@click.option(
    "--color-threads",
    default=4,
    show_default=True,
    type=click.IntRange(min=1),
    help="Pages to classify at once",
)
@click.option("--reload", is_flag=True, help="Restart when the nmanga source changes (development)")
def serve(
    host: str,
    port: int,
    data_dir: Path | None,
    secure_cookies: bool,
    trust_proxy: bool,
    max_storage_gb: float,
    max_workspaces: int,
    ttl_hours: float,
    color_model: Path | None,
    color_fast: bool,
    color_threads: int,
    reload: bool,
) -> None:
    """Run the Web UI with uvicorn."""

    try:
        import uvicorn

        from .app import create_app
    except ModuleNotFoundError as exc:
        console.error("The nmanga Web UI needs FastAPI, which is not installed.")
        console.info("Install it with `uv sync --extra web` or `pip install 'nmanga[web]'`.")
        raise click.ClickException("the web extra is missing") from exc

    if color_model is not None and color_model.suffix.lower() != ".mclrpack":
        raise click.ClickException("--color-model expects a goresan .mclrpack")

    data = data_dir or default_data_dir()
    data.mkdir(parents=True, exist_ok=True)
    console.info(f"Serving nmanga web from {data}")
    if color_model is not None:
        console.info(f"Color detection: {color_model.name}")
    options = dict(
        secure_cookies=secure_cookies,
        trust_proxy=trust_proxy,
        max_storage_gb=max_storage_gb,
        max_workspaces=max_workspaces,
        ttl_hours=ttl_hours,
        color_model=color_model,
        color_fast=color_fast,
        color_threads=color_threads,
    )
    if not reload:
        uvicorn.run(create_app(data, **options), host=host, port=port, log_level="info")
        return

    from .asgi import RUNTIME_ENV, runtime_payload

    runtime = data / "runtime.json"
    runtime.write_text(json.dumps(runtime_payload(data, **options)), encoding="utf-8")
    os.environ[RUNTIME_ENV] = str(runtime)
    console.info("Reloading on changes under nmanga/")
    uvicorn.run(
        "nmanga.web.asgi:create",
        factory=True,
        reload=True,
        reload_dirs=[str(Path(__file__).resolve().parent.parent)],
        reload_includes=["*.py", "*.css", "*.js"],
        host=host,
        port=port,
        log_level="info",
    )


@web_group.command("add-user", help="Create a user; the key is printed once")
@click.argument("name")
@click.option("--admin", is_flag=True, help="Grant server settings access")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def add_user(name: str, admin: bool, data_dir: Path | None) -> None:
    db = _open(data_dir)
    if db.user_by_name(name) is not None:
        raise click.ClickException(f"{name} exists already; use rotate-key for a new key")
    key = db.add_user(name, is_admin=admin)
    console.info(f"Key for {name} (shown once): {key}")


@web_group.command("list-users", help="Show every user")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def list_users(data_dir: Path | None) -> None:
    db = _open(data_dir)
    rows: list[Any] = db.list_users()
    if not rows:
        console.info("No users yet.")
        return
    for row in rows:
        state = "disabled" if row["disabled"] else "active"
        role = "admin" if row["is_admin"] else "member"
        count = len(db.list_workspaces(str(row["id"])))
        console.info(f"{row['name']}: {state}, {role}, {count} workspace(s), id {row['id']}")


@web_group.command("rotate-key", help="Replace a user's key")
@click.argument("name")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def rotate_key(name: str, data_dir: Path | None) -> None:
    key = _open(data_dir).rotate_key(name)
    if key is None:
        raise click.ClickException(f"no user {name}")
    console.info(f"New key for {name} (shown once): {key}")


@web_group.command("disable-user", help="Block a user's logins, keeping their workspaces")
@click.argument("name")
@click.option("--enable", is_flag=True, help="Let them back in instead")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def disable_user(name: str, enable: bool, data_dir: Path | None) -> None:
    if not _open(data_dir).set_disabled(name, not enable):
        raise click.ClickException(f"no user {name}")
    console.info("Done.")


@web_group.command("set-admin", help="Grant or revoke server settings access")
@click.argument("name")
@click.option("--disable", is_flag=True, help="Revoke instead of grant")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def set_admin(name: str, disable: bool, data_dir: Path | None) -> None:
    if not _open(data_dir).set_admin(name, not disable):
        raise click.ClickException(f"no user {name}")
    console.info("Done.")


@web_group.command("remove-user", help="Delete a user with their workspaces")
@click.argument("name")
@click.option("--yes", is_flag=True, help="Skip the confirmation")
@click.option("--data-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def remove_user(name: str, yes: bool, data_dir: Path | None) -> None:
    data = data_dir or default_data_dir()
    db = Db(data / "web.sqlite3")
    user = db.user_by_name(name)
    if user is None:
        raise click.ClickException(f"no user {name}")
    spaces = db.list_workspaces(str(user["id"]))
    if not yes and not click.confirm(f"Delete {name} and {len(spaces)} workspace(s)?"):
        console.info("Nothing deleted.")
        return
    for workspace in spaces:
        shutil.rmtree(data / "workspaces" / str(workspace["id"]), ignore_errors=True)
    db.delete_user(name)
    console.info("Deleted.")
