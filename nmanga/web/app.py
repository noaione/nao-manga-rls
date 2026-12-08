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

# The Web UI server: auth, workspaces, uploads, thumbnails, downloads and the run queue.

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sqlite3
import zipfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from natsort import natsorted
from pydantic import BaseModel, Field

from .._metadata import __version__
from ..encoder import open_image, save_image
from .auth import COOKIE, CSRF_HEADER, LoginLimiter, User, client_ip
from .db import Db
from .maintenance import cleanup_expired, dir_usage
from .ops import action_catalog, parse_actions
from .ops.analyze import broken_pages, color_pages, non_gray_pages, page_sizes
from .paths import BadPathError, check_name, is_image_name, resolve_within
from .runs import RunManager
from .settings import WebSettings, load_settings, save_settings, settings_payload

STATIC = Path(__file__).parent / "static"
MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".jxl": "image/jxl",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
TERMINAL = frozenset({"done", "failed", "cancelled"})
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}
MAX_UPLOAD = 1 << 30
MAX_ZIP_ENTRIES = 5000
MAX_ZIP_BYTES = 1 << 30
MAX_MEGAPIXELS = 200

__all__ = ("create_app",)


class LoginBody(BaseModel):
    key: str


class WorkspaceBody(BaseModel):
    name: str


class RunBody(BaseModel):
    actions: list[dict[str, Any]]


class BootstrapBody(BaseModel):
    name: str


class SettingsBody(BaseModel):
    max_storage_gb: float = Field(ge=0)
    max_workspaces: int = Field(ge=0)
    ttl_hours: float = Field(ge=0)
    color_model: str | None = None
    color_fast: bool = True
    color_threads: int = Field(ge=1, le=64)


def _admin(user: sqlite3.Row) -> None:
    if not bool(user["is_admin"]):
        raise HTTPException(403, "admin only")


def _set_login_cookie(response: Response, request: Request, key: str, settings: WebSettings) -> None:
    secure = settings.secure_cookies
    if settings.trust_proxy:
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        secure = secure or proto == "https"
    response.set_cookie(
        COOKIE,
        key,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=30 * 24 * 60 * 60,
        path="/",
    )


def _workspace(request: Request, user: sqlite3.Row, ws_id: str) -> sqlite3.Row:
    db: Db = request.app.state.db
    row = db.get_workspace(ws_id)
    if row is None or str(row["user_id"]) != str(user["id"]):
        raise HTTPException(404, "workspace not found")
    return row


def _run_for(request: Request, user: sqlite3.Row, run_id: str) -> tuple[sqlite3.Row, sqlite3.Row]:
    db: Db = request.app.state.db
    row = db.get_run(run_id)
    if row is None:
        raise HTTPException(404, "run not found")
    workspace = db.get_workspace(str(row["workspace_id"]))
    if workspace is None or str(workspace["user_id"]) != str(user["id"]):
        raise HTTPException(404, "run not found")
    return row, workspace


def _ws_dir(request: Request, workspace: sqlite3.Row) -> Path:
    return Path(request.app.state.data) / "workspaces" / str(workspace["id"])


def _used_storage(request: Request, user_id: str) -> int:
    db: Db = request.app.state.db
    data: Path = request.app.state.data
    return sum(dir_usage(data / "workspaces" / str(row["id"])) for row in db.list_workspaces(user_id))


def _folder(workspace_dir: Path, kind: str) -> Path:
    if kind not in {"upload", "output"}:
        raise HTTPException(400, "unknown folder")
    return workspace_dir / kind


def _list_pages(folder: Path) -> list[dict[str, Any]]:
    if not folder.is_dir():
        return []
    pages = [page for page in folder.iterdir() if page.is_file() and is_image_name(page.name)]
    return [{"name": page.name, "size": page.stat().st_size} for page in natsorted(pages, key=lambda p: p.name)]


def _make_thumb(source: Path, cache: Path, size: int) -> None:
    image = open_image(source)
    thumb = image.thumbnail((size, size))
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_image(thumb, cache, "webp")


def _validate_folder(folder: Path) -> int:
    valid = 0
    for page in folder.iterdir():
        if not page.is_file() or not is_image_name(page.name):
            continue
        try:
            image = open_image(page)
            if image.width * image.height > MAX_MEGAPIXELS * 1_000_000:
                page.unlink(missing_ok=True)
                continue
        except Exception:
            page.unlink(missing_ok=True)
            continue
        valid += 1
    if valid == 0:
        raise ValueError("no usable pages")
    return valid


def _extract_archive(archive: Path, target: Path) -> list[str]:
    if not zipfile.is_zipfile(archive):
        raise ValueError("upload is not a readable cbz/zip")
    total = 0
    entries = 0
    written: list[str] = []
    seen: set[str] = set()
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                entries += 1
                total += info.file_size
                if entries > MAX_ZIP_ENTRIES or total > MAX_ZIP_BYTES:
                    raise ValueError("archive is too large")
                name = check_name(Path(info.filename).name)
                if name in seen or not is_image_name(name):
                    continue
                seen.add(name)
                with bundle.open(info) as source, (target / name).open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                written.append(name)
    except Exception:
        for name in written:
            (target / name).unlink(missing_ok=True)
        raise
    if not written:
        raise ValueError("archive has no images")
    return written


async def _receive(request: Request, destination: Path, *, limit: int | None = None) -> int:
    handle = await asyncio.to_thread(destination.open, "wb")
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_UPLOAD:
                raise HTTPException(413, "upload too large")
            if limit is not None and total > limit:
                raise HTTPException(413, "storage limit reached")
            await asyncio.to_thread(handle.write, chunk)
    finally:
        await asyncio.to_thread(handle.close)
    return total


def _zip_folder(folder: Path, destination: Path) -> None:
    destination.unlink(missing_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as bundle:
        for page in sorted(folder.rglob("*")):
            if page.is_file():
                bundle.write(page, page.relative_to(folder).as_posix())


def _read_new(path: Path, offset: int) -> tuple[list[str], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read()
    if not data:
        return [], offset
    text = data.decode("utf-8", "replace")
    parts = text.split("\n")
    remainder = parts.pop()
    lines = [line for line in parts if line]
    return lines, offset + len(text) - len(remainder)


MAINTENANCE_INTERVAL = 600
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def create_app(
    data_dir: Path,
    *,
    secure_cookies: bool = False,
    trust_proxy: bool = False,
    max_storage_gb: float = 20.0,
    max_workspaces: int = 25,
    ttl_hours: float = 48.0,
    color_model: Path | None = None,
    color_fast: bool = True,
    color_threads: int = 4,
) -> FastAPI:
    """Build the FastAPI application."""

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "workspaces").mkdir(parents=True, exist_ok=True)
    db = Db(data_dir / "web.sqlite3")
    manager = RunManager(data_dir, db)
    base = WebSettings(
        max_storage_bytes=int(max_storage_gb * 1_000_000_000),
        max_workspaces=max(0, max_workspaces),
        ttl_seconds=max(0.0, ttl_hours * 3600),
        trust_proxy=trust_proxy,
        secure_cookies=secure_cookies,
        color_model=color_model,
        color_fast=color_fast,
        color_threads=max(1, color_threads),
    )
    settings = load_settings(data_dir, base)

    async def sweep(get_settings: Callable[[], WebSettings]) -> None:
        while True:
            await asyncio.to_thread(cleanup_expired, db, data_dir, get_settings().ttl_seconds)
            await asyncio.sleep(MAINTENANCE_INTERVAL)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        maintenance = asyncio.create_task(sweep(lambda: application.state.settings))
        await application.state.manager.start()
        try:
            yield
        finally:
            maintenance.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await maintenance
            await application.state.manager.stop()

    app = FastAPI(title="nmanga web", version=__version__, lifespan=lifespan)
    app.state.db = db
    app.state.data = data_dir
    app.state.manager = manager
    app.state.limiter = LoginLimiter()
    app.state.settings = settings

    def apply_headers(response: Response) -> Response:
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        return response

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        bearer = request.headers.get("authorization", "").lower().startswith("bearer ")
        if (
            request.method in UNSAFE_METHODS
            and request.url.path != "/api/login"
            and not bearer
            and request.headers.get(CSRF_HEADER) != "1"
        ):
            return apply_headers(JSONResponse({"detail": "missing request header"}, status_code=403))
        return apply_headers(await call_next(request))

    @app.get("/api/version")
    def version() -> dict[str, str]:
        return {"version": __version__}

    @app.get("/api/bootstrap")
    def bootstrap_status(request: Request) -> dict[str, bool]:
        return {"needed": request.app.state.db.count_users() == 0}

    @app.post("/api/bootstrap")
    def bootstrap(body: BootstrapBody, request: Request, response: Response) -> dict[str, Any]:
        name = body.name.strip()[:80]
        if not name:
            raise HTTPException(400, "a name is required")
        key = request.app.state.db.create_first_admin(name)
        if key is None:
            raise HTTPException(409, "already initialized")
        user = request.app.state.db.user_by_name(name)
        if user is None:
            raise HTTPException(500, "could not create the admin")
        _set_login_cookie(response, request, key, request.app.state.settings)
        return {"id": user["id"], "name": name, "is_admin": True, "key": key}

    @app.get("/api/settings")
    def get_settings(request: Request, user: User) -> dict[str, Any]:
        _admin(user)
        return settings_payload(request.app.state.settings)

    @app.put("/api/settings")
    def put_settings(body: SettingsBody, request: Request, user: User) -> dict[str, Any]:
        _admin(user)
        current: WebSettings = request.app.state.settings
        model: Path | None = None
        if body.color_model and body.color_model.strip():
            candidate = Path(body.color_model.strip()).expanduser()
            if candidate.suffix.lower() != ".mclrpack":
                raise HTTPException(400, "color model must be a .mclrpack")
            if not candidate.is_file():
                raise HTTPException(400, "color model not found")
            model = candidate.resolve()
        updated = WebSettings(
            max_storage_bytes=int(body.max_storage_gb * 1_000_000_000),
            max_workspaces=body.max_workspaces,
            ttl_seconds=body.ttl_hours * 3600,
            trust_proxy=current.trust_proxy,
            secure_cookies=current.secure_cookies,
            color_model=model,
            color_fast=body.color_fast,
            color_threads=body.color_threads,
        )
        save_settings(Path(request.app.state.data), updated)
        request.app.state.settings = updated
        return settings_payload(updated)

    @app.post("/api/login")
    def login(body: LoginBody, request: Request, response: Response) -> dict[str, Any]:
        current: WebSettings = request.app.state.settings
        address = client_ip(request, trust_proxy=current.trust_proxy)
        limiter: LoginLimiter = request.app.state.limiter
        if not limiter.allowed(address):
            raise HTTPException(429, "too many attempts")
        user = request.app.state.db.user_by_key(body.key)
        if user is None:
            limiter.note_failure(address)
            raise HTTPException(401, "invalid key")
        _set_login_cookie(response, request, body.key, current)
        return {"id": user["id"], "name": user["name"], "is_admin": bool(user["is_admin"])}

    @app.post("/api/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/me")
    def me(user: User) -> dict[str, Any]:
        return {"id": user["id"], "name": user["name"], "is_admin": bool(user["is_admin"])}

    @app.get("/api/ops")
    def ops(request: Request, user: User) -> dict[str, Any]:
        settings: WebSettings = request.app.state.settings
        return {"ops": action_catalog(), "color": settings.color_model is not None}

    @app.get("/api/ws")
    def list_workspaces(request: Request, user: User) -> dict[str, Any]:
        rows = request.app.state.db.list_workspaces(str(user["id"]))
        return {"workspaces": [dict(row) for row in rows]}

    @app.post("/api/ws")
    def create_workspace(body: WorkspaceBody, request: Request, user: User) -> dict[str, Any]:
        name = body.name.strip()[:80]
        if not name:
            raise HTTPException(400, "a workspace needs a name")
        settings: WebSettings = request.app.state.settings
        if (
            settings.max_workspaces
            and len(request.app.state.db.list_workspaces(str(user["id"]))) >= settings.max_workspaces
        ):
            raise HTTPException(409, "workspace limit reached")
        ws_id = request.app.state.db.create_workspace(str(user["id"]), name)
        folder = Path(request.app.state.data) / "workspaces" / ws_id
        for child in ("upload", "output", "thumbs", "runs"):
            (folder / child).mkdir(parents=True, exist_ok=True)
        return {"id": ws_id, "name": name}

    @app.get("/api/ws/{ws_id}")
    def get_workspace(ws_id: str, request: Request, user: User) -> dict[str, Any]:
        workspace = _workspace(request, user, ws_id)
        folder = _ws_dir(request, workspace)
        return {
            "id": workspace["id"],
            "name": workspace["name"],
            "upload": _list_pages(folder / "upload"),
            "output": _list_pages(folder / "output"),
            "runs": [dict(row) for row in request.app.state.db.list_runs(ws_id)],
        }

    @app.delete("/api/ws/{ws_id}")
    def delete_workspace(ws_id: str, request: Request, user: User) -> dict[str, bool]:
        workspace = _workspace(request, user, ws_id)
        shutil.rmtree(_ws_dir(request, workspace), ignore_errors=True)
        request.app.state.db.delete_workspace(ws_id)
        return {"ok": True}

    @app.put("/api/ws/{ws_id}/upload")
    async def upload(
        ws_id: str,
        request: Request,
        user: User,
        name: Annotated[str, Query()],
    ) -> dict[str, int]:
        workspace = _workspace(request, user, ws_id)
        try:
            safe = check_name(name)
        except BadPathError as exc:
            raise HTTPException(400, str(exc)) from exc
        upload_dir = _ws_dir(request, workspace) / "upload"
        upload_dir.mkdir(parents=True, exist_ok=True)
        destination = upload_dir / safe
        settings: WebSettings = request.app.state.settings
        limit: int | None = None
        if settings.max_storage_bytes:
            limit = max(0, settings.max_storage_bytes - _used_storage(request, str(user["id"])))
        try:
            await _receive(request, destination, limit=limit)
        except HTTPException:
            destination.unlink(missing_ok=True)
            raise
        written: list[str] = []
        if destination.suffix.lower() in {".zip", ".cbz"}:
            try:
                written = await asyncio.to_thread(_extract_archive, destination, upload_dir)
            except ValueError as exc:
                destination.unlink(missing_ok=True)
                raise HTTPException(400, str(exc)) from exc
            destination.unlink(missing_ok=True)
            if settings.max_storage_bytes and _used_storage(request, str(user["id"])) > settings.max_storage_bytes:
                for name in written:
                    (upload_dir / name).unlink(missing_ok=True)
                raise HTTPException(413, "storage limit reached")
        elif not is_image_name(destination.name):
            destination.unlink(missing_ok=True)
            raise HTTPException(400, "unsupported file")
        try:
            files = await asyncio.to_thread(_validate_folder, upload_dir)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        request.app.state.db.touch_workspace(ws_id)
        return {"files": files}

    @app.get("/api/ws/{ws_id}/files")
    def list_files(
        ws_id: str,
        request: Request,
        user: User,
        kind: Annotated[str, Query()] = "upload",
    ) -> dict[str, Any]:
        workspace = _workspace(request, user, ws_id)
        return {"files": _list_pages(_folder(_ws_dir(request, workspace), kind))}

    @app.get("/api/ws/{ws_id}/analyze")
    async def analyze(
        ws_id: str,
        request: Request,
        user: User,
        kind: Annotated[str, Query()],
        folder: Annotated[str, Query()] = "upload",
    ) -> dict[str, Any]:
        workspace = _workspace(request, user, ws_id)
        target = _folder(_ws_dir(request, workspace), folder)
        if kind == "sizes":
            return {"kind": kind, "rows": await asyncio.to_thread(page_sizes, target)}
        if kind == "nongray":
            return {"kind": kind, "rows": await asyncio.to_thread(non_gray_pages, target)}
        if kind == "broken":
            return {"kind": kind, "rows": await asyncio.to_thread(broken_pages, target)}
        if kind == "color":
            settings: WebSettings = request.app.state.settings
            if settings.color_model is None:
                raise HTTPException(400, "color detection is not configured")
            return {
                "kind": kind,
                "rows": await asyncio.to_thread(
                    color_pages,
                    target,
                    settings.color_model,
                    fast=settings.color_fast,
                    threads=settings.color_threads,
                ),
            }
        raise HTTPException(400, "unknown analysis")

    @app.get("/api/ws/{ws_id}/thumb")
    def thumb(
        ws_id: str,
        request: Request,
        user: User,
        name: Annotated[str, Query()],
        kind: Annotated[str, Query()] = "upload",
        size: Annotated[int, Query(ge=32, le=2048)] = 256,
    ) -> FileResponse:
        workspace = _workspace(request, user, ws_id)
        folder = _folder(_ws_dir(request, workspace), kind)
        try:
            source = resolve_within(folder, name)
        except BadPathError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not source.is_file():
            raise HTTPException(404, "page not found")
        cache = _ws_dir(request, workspace) / "thumbs" / kind / f"{source.name}.{size}.webp"
        if not cache.is_file():
            try:
                _make_thumb(source, cache, size)
            except Exception as exc:
                raise HTTPException(500, "thumbnail failed") from exc
        return FileResponse(cache, media_type="image/webp")

    @app.get("/api/ws/{ws_id}/file")
    def page_file(
        ws_id: str,
        request: Request,
        user: User,
        name: Annotated[str, Query()],
        kind: Annotated[str, Query()] = "output",
    ) -> FileResponse:
        workspace = _workspace(request, user, ws_id)
        folder = _folder(_ws_dir(request, workspace), kind)
        try:
            source = resolve_within(folder, name)
        except BadPathError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not source.is_file():
            raise HTTPException(404, "page not found")
        media = MEDIA_TYPES.get(source.suffix.lower(), "application/octet-stream")
        return FileResponse(source, media_type=media)

    @app.get("/api/ws/{ws_id}/download")
    async def download(ws_id: str, request: Request, user: User) -> FileResponse:
        workspace = _workspace(request, user, ws_id)
        folder = _ws_dir(request, workspace) / "output"
        if not any(folder.glob("*")):
            raise HTTPException(404, "no output yet")
        archive = _ws_dir(request, workspace) / "download.zip"
        await asyncio.to_thread(_zip_folder, folder, archive)
        return FileResponse(archive, media_type="application/zip", filename=f"{workspace['name']}.zip")

    @app.get("/api/ws/{ws_id}/runs")
    def list_runs(ws_id: str, request: Request, user: User) -> dict[str, Any]:
        _workspace(request, user, ws_id)
        rows = request.app.state.db.list_runs(ws_id)
        return {"runs": [dict(row) for row in rows]}

    @app.post("/api/ws/{ws_id}/runs")
    def create_run(ws_id: str, body: RunBody, request: Request, user: User) -> dict[str, str]:
        _workspace(request, user, ws_id)
        try:
            parse_actions(body.actions)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        run_id = request.app.state.db.create_run(ws_id, json.dumps(body.actions))
        request.app.state.manager.enqueue(run_id)
        return {"id": run_id, "state": "queued"}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, request: Request, user: User) -> dict[str, Any]:
        row, _ = _run_for(request, user, run_id)
        return dict(row)

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, request: Request, user: User) -> dict[str, bool]:
        _run_for(request, user, run_id)
        await request.app.state.manager.cancel(run_id)
        return {"ok": True}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request, user: User) -> StreamingResponse:
        _, workspace = _run_for(request, user, run_id)
        events = _ws_dir(request, workspace) / "runs" / run_id / "events.jsonl"

        async def stream() -> AsyncIterator[str]:
            offset = 0
            while True:
                if await request.is_disconnected():
                    break
                lines, offset = await asyncio.to_thread(_read_new, events, offset)
                for line in lines:
                    yield f"data: {line}\n\n"
                row = request.app.state.db.get_run(run_id)
                if row is not None and str(row["state"]) in TERMINAL and not lines:
                    break
                await asyncio.sleep(0.3)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
