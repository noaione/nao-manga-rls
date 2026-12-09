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

# Server-rendered HTMX routes: pages and fragments backed by `htmy` components.

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fasthx.htmy import HTMY
from htmy import Component, ComponentType, Context, XBool, html

from . import volumes as web_volumes
from .auth import COOKIE
from .chapters import chapters_of, split, suggest_marks, toggle
from .components import (
    AnalysisProps,
    AppProps,
    AuthProps,
    BrowseProps,
    GraphProps,
    HistoryProps,
    InputProps,
    PagesProps,
    PreviewProps,
    RunProps,
    RunRow,
    SettingsProps,
    ToolRow,
    WebContext,
    analysis_fragment,
    analysis_panel,
    app_page,
    auth_card,
    auth_page,
    chapters_tool_panel,
    epub_tool_panel,
    folder_browser,
    history_panel,
    input_panel,
    pages_fragment,
    pages_panel,
    pdf_tool_panel,
    pipeline_panel,
    preview_modal,
    release_tool_panel,
    resolve_prop,
    run_fragment,
    settings_panel,
    tools_index,
)
from .export import expand_pdf
from .maintenance import dir_usage
from .ops import action_catalog
from .ops.analyze import broken_pages, color_pages, non_gray_pages, page_sizes
from .ops.base import resolve_page
from .ops.graph import layout, parse_graph
from .ops.registry import OPS_TABLE
from .paths import BadPathError, check_name, is_image_name
from .release import ReleaseContext, apply_names, plan_rename, publish_named, strip_folder, tag_folder
from .settings import WebSettings, save_settings
from .storage import (
    delete_page,
    extract_archive,
    list_pages,
    make_thumb,
    move_page,
    receive_upload,
    rename_page,
    store_page,
    validate_folder,
)
from .tools import ToolError, clean_output, epub_diff, epub_extract, epub_render, resolve_folder
from .volumes import resolve_volumes, validate_local_folder

MAX_GRAPH_BYTES = 512 * 1024
"""A graph file larger than this is not a graph anyone means to import."""

router = APIRouter()


def _optional_user(request: Request) -> sqlite3.Row | None:
    key = request.cookies.get(COOKIE, "")
    if not key:
        return None
    user: sqlite3.Row | None = request.app.state.db.user_by_key(key)
    return user


def _web_context(request: Request) -> Context:
    state = request.app.state
    return {
        WebContext: WebContext(
            db=state.db,
            settings=state.settings,
            data=Path(state.data),
            user=_optional_user(request),
        )
    }


htmy = HTMY(request_processors=[_web_context])


async def _render(request: Request, component: Component) -> HTMLResponse:
    return HTMLResponse(await htmy.render_component(component, request))


async def _render_component(request: Request, component: Component) -> str:
    return await htmy.render_component(component, request)


def _require_user(request: Request) -> sqlite3.Row:
    user = _optional_user(request)
    if user is None:
        raise HTTPException(303, headers={"Location": "/login"})
    return user


HtmlUser = Annotated[sqlite3.Row, Depends(_require_user)]


def _db(request: Request) -> Any:
    return request.app.state.db


def _data(request: Request) -> Path:
    return Path(request.app.state.data)


def _settings(request: Request) -> WebSettings:
    settings: WebSettings = request.app.state.settings
    return settings


def _set_cookie(response: Response, request: Request, key: str, settings: WebSettings) -> None:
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


def _redirect(url: str) -> Response:
    return Response(status_code=200, headers={"HX-Redirect": url})


def _workspace(request: Request, user: sqlite3.Row, ws_id: str) -> sqlite3.Row:
    row = _db(request).get_workspace(ws_id)
    if row is None or str(row["user_id"]) != str(user["id"]):
        raise HTTPException(404, "workspace not found")
    return row


def _ws_dir(request: Request, workspace: sqlite3.Row) -> Path:
    return _data(request) / "workspaces" / str(workspace["id"])


def _input_config(request: Request, workspace: sqlite3.Row) -> dict[str, Any]:
    config: dict[str, Any] = _db(request).get_input(str(workspace["id"]))
    return config


# MARK: Auth


@router.get("/")
async def index(request: Request) -> Response:
    if _db(request).count_users() == 0:
        return await _render(request, auth_page(AuthProps(setup=True)))
    if _optional_user(request) is not None:
        return RedirectResponse("/app", status_code=303)
    return await _render(request, auth_page(AuthProps()))


@router.get("/login")
async def login_page(request: Request) -> Response:
    if _db(request).count_users() == 0:
        return RedirectResponse("/", status_code=303)
    if _optional_user(request) is not None:
        return RedirectResponse("/app", status_code=303)
    return await _render(request, auth_page(AuthProps()))


@router.get("/setup")
async def setup_page(request: Request) -> Response:
    if _db(request).count_users() > 0:
        return RedirectResponse("/login", status_code=303)
    return await _render(request, auth_page(AuthProps(setup=True)))


@router.post("/login")
async def login_submit(request: Request, key: Annotated[str, Form()]) -> Response:
    user = _db(request).user_by_key(key)
    if user is None:
        return await _render(request, auth_card(AuthProps(error="invalid key")))
    response = _redirect("/app")
    _set_cookie(response, request, key, _settings(request))
    return response


@router.post("/setup")
async def setup_submit(request: Request, name: Annotated[str, Form()]) -> Response:
    clean = name.strip()[:80]
    if not clean:
        return await _render(request, auth_card(AuthProps(setup=True, error="a name is required")))
    key = _db(request).create_first_admin(clean)
    if key is None:
        return await _render(request, auth_card(AuthProps(setup=True, error="already initialized")))
    body = await htmy.render_component(auth_card(AuthProps(key=key)), request)
    response = HTMLResponse(body)
    _set_cookie(response, request, key, _settings(request))
    return response


@router.post("/logout")
async def logout() -> Response:
    response = _redirect("/")
    response.delete_cookie(COOKIE, path="/")
    return response


# MARK: App shell


def _media_root(request: Request, workspace: sqlite3.Row, kind: str) -> Path:
    return web_volumes.media_root(_input_config(request, workspace), _ws_dir(request, workspace), kind)


def _media_dir(request: Request, workspace: sqlite3.Row, kind: str, volume: str = "", step: str = "") -> Path:
    """The folder for one volume, or the root when no volume is named."""

    config = _input_config(request, workspace)
    try:
        folder = web_volumes.media_dir(config, _ws_dir(request, workspace), kind, volume, step)
    except BadPathError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not folder.is_dir():
        raise HTTPException(404, "folder not found")
    return folder


def _volume_names(request: Request, workspace: sqlite3.Row, kind: str, step: str = "") -> list[str]:
    return web_volumes.volume_names(_input_config(request, workspace), _ws_dir(request, workspace), kind, step)


def _source(value: str) -> tuple[str, str]:
    """Split a pages-panel source (`upload`, `output`, `step:<node>-<port>`) into kind and step."""

    if value.startswith("step:"):
        return "step", value[5:]
    return (value if value in ("upload", "output") else "upload"), ""


def _step_entries(request: Request, workspace: sqlite3.Row, volume: str = "") -> tuple[tuple[str, str], ...]:
    """Every step the last run kept, labelled with the node that produced it."""

    ws_dir = _ws_dir(request, workspace)
    base = ws_dir / "steps"
    config = _input_config(request, workspace)
    if volume and config["mode"] == "local":
        base = base / volume
    if not base.is_dir():
        return ()
    kinds = {
        str(node.get("id")): str(node.get("kind"))
        for node in _db(request).get_graph(str(workspace["id"])).get("nodes", [])
    }
    catalog = _catalog()
    entries: list[tuple[str, str]] = []
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        node_id, _, port = folder.name.rpartition("-")
        title = str(catalog.get(kinds.get(node_id, ""), {}).get("title") or node_id or folder.name)
        entries.append((folder.name, title if port in ("", "0") else f"{title} {port}"))
    return tuple(entries)


def _upload_peer(request: Request, workspace: sqlite3.Row, volume: str) -> Path:
    return web_volumes.upload_peer(_input_config(request, workspace), _ws_dir(request, workspace), volume)


def _pages_props(
    request: Request,
    workspace: sqlite3.Row,
    kind: str = "upload",
    error: str | None = None,
    volume: str = "",
    step: str = "",
) -> PagesProps:
    volumes = _volume_names(request, workspace, kind, step)
    if volume not in volumes:
        volume = volumes[0] if volumes else ""
    folder = (
        _media_dir(request, workspace, kind, volume, step) if kind != "step" or step else _ws_dir(request, workspace)
    )
    peer = _upload_peer(request, workspace, volume if kind in ("output", "step") else "")
    uploads = {page["id"] for page in list_pages(peer)}
    pages = list_pages(folder) if folder.is_dir() else []
    for page in pages:
        page["before"] = page["id"] if kind in ("output", "step") and page["id"] in uploads else None
    return PagesProps(
        workspace=workspace,
        kind=kind,
        pages=pages,
        error=error,
        volume=volume,
        volumes=tuple(volumes),
        step=step,
        steps=_step_entries(request, workspace, volume),
    )


def _events(request: Request, workspace: sqlite3.Row, run_id: str) -> list[dict[str, Any]]:
    path = _ws_dir(request, workspace) / "runs" / run_id / "events.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def _run_props(
    request: Request, workspace: sqlite3.Row, run: sqlite3.Row | None = None, error: str | None = None
) -> RunProps:
    if run is None:
        rows = _db(request).list_runs(str(workspace["id"]), 1)
        run = rows[0] if rows else None
    events = _events(request, workspace, str(run["id"])) if run is not None else []
    active = run is not None and str(run["state"]) in {"queued", "running"}
    return RunProps(workspace=workspace, run=run, events=events, active=active, error=error)


def _volume_list(request: Request, workspace: sqlite3.Row) -> list[tuple[str, int, int]]:
    config = _db(request).get_input(str(workspace["id"]))
    volumes = resolve_volumes(_db(request), workspace, _data(request))
    out_root = Path(str(config["output"])) if config["output"] else None
    rows: list[tuple[str, int, int]] = []
    for name, folder in volumes:
        target = (out_root / name) if out_root is not None and name else out_root
        produced = len(list_pages(target)) if target is not None else 0
        rows.append((name, len(list_pages(folder)), produced))
    return rows


def _input_props(request: Request, workspace: sqlite3.Row, user: sqlite3.Row, error: str | None = None) -> InputProps:
    config = _db(request).get_input(str(workspace["id"]))
    volumes = _volume_list(request, workspace) if config["mode"] == "local" else []
    return InputProps(
        workspace=workspace,
        config=config,
        volumes=volumes,
        is_admin=bool(user["is_admin"]),
        error=error,
    )


def _workspace_body(request: Request, workspace: sqlite3.Row) -> ComponentType:
    ws_id = str(workspace["id"])
    user = _optional_user(request)
    if user is None:
        raise HTTPException(401, "not logged in")
    config = _db(request).get_input(ws_id)
    local = config["mode"] == "local"

    actions: list[ComponentType] = []
    if not local:
        actions = [
            html.label("Upload", for_="file-input", class_="btn"),
            html.input_(
                id="file-input",
                type="file",
                name="file",
                multiple=XBool.true,
                hidden=XBool.true,
                hx_post=f"/app/ws/{ws_id}/upload",
                hx_encoding="multipart/form-data",
                hx_target="#pages",
                hx_swap="outerHTML",
                hx_trigger="change",
            ),
            html.label("Pick folder", for_="folder-input", class_="btn"),
            html.input_(
                id="folder-input",
                type="file",
                multiple=XBool.true,
                webkitdirectory="true",
                hidden=XBool.true,
                hx_post=f"/app/ws/{ws_id}/upload",
                hx_encoding="multipart/form-data",
                hx_target="#pages",
                hx_swap="outerHTML",
                hx_trigger="change",
            ),
            html.a("History", href=f"/app/ws/{ws_id}/history", class_="btn"),
            html.a("Download", href=f"/api/ws/{ws_id}/download", class_="btn"),
        ]
    topbar = html.header(
        html.h1(str(workspace["name"])),
        html.div(
            *actions,
            # The page keeps a socket open to its workspace, so this is the live/offline indicator.
            html.span("Connecting", id="conn", class_="conn", data_state="wait"),
            class_="top-actions",
        ),
        class_="topbar",
    )

    if local:
        # Nothing to upload or download, but the volumes on disk can still be browsed and previewed.
        kind = "output" if config["output"] else "upload"
        props = _pages_props(request, workspace, kind)
        return html.div(
            topbar,
            input_panel(_input_props(request, workspace, user)),
            html.div(
                _graph_component(request, workspace),
                pages_panel(props),
                analysis_panel(
                    AnalysisProps(
                        workspace=workspace,
                        kind="",
                        rows=[],
                        color=_settings(request).color_model is not None,
                        folder=kind,
                        volume=props.volume,
                        step=props.step,
                    )
                ),
                class_="workspace",
            ),
            data_stream=f"/app/ws/{ws_id}/run/stream",
        )

    analysis = analysis_panel(
        AnalysisProps(
            workspace=workspace,
            kind="",
            rows=[],
            color=_settings(request).color_model is not None,
        )
    )
    return html.div(
        topbar,
        input_panel(_input_props(request, workspace, user)),
        html.div(
            _graph_component(request, workspace),
            pages_panel(_pages_props(request, workspace)),
            analysis,
            class_="workspace",
        ),
        data_stream=f"/app/ws/{ws_id}/run/stream",
    )


def _app_props(
    request: Request,
    user: sqlite3.Row,
    selected: sqlite3.Row | None,
    body: ComponentType | None = None,
) -> AppProps:
    workspaces = _db(request).list_workspaces(str(user["id"]))
    if selected is None and workspaces:
        selected = workspaces[0]
    if body is None:
        body = (
            _workspace_body(request, selected)
            if selected is not None
            else html.p("Create a workspace to start.", class_="empty")
        )
    return AppProps(user=user, workspaces=workspaces, selected=selected, body=body)


@router.get("/app")
async def app_index(request: Request, user: HtmlUser) -> Response:
    return await _render(request, app_page(_app_props(request, user, None)))


@router.get("/app/ws/{ws_id}")
async def app_workspace(ws_id: str, request: Request, user: HtmlUser) -> Response:
    return await _render(request, app_page(_app_props(request, user, _workspace(request, user, ws_id))))


@router.post("/app/ws")
async def create_workspace(request: Request, user: HtmlUser, name: Annotated[str, Form()]) -> Response:
    clean = name.strip()[:80]
    if not clean:
        return _redirect("/app")
    settings = _settings(request)
    if settings.max_workspaces and len(_db(request).list_workspaces(str(user["id"]))) >= settings.max_workspaces:
        return _redirect("/app")
    ws_id = _db(request).create_workspace(str(user["id"]), clean)
    folder = _data(request) / "workspaces" / ws_id
    for child in ("upload", "output", "thumbs", "runs"):
        (folder / child).mkdir(parents=True, exist_ok=True)
    return _redirect(f"/app/ws/{ws_id}")


@router.post("/app/ws/{ws_id}/delete")
async def delete_workspace(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    shutil.rmtree(_ws_dir(request, workspace), ignore_errors=True)
    _db(request).delete_workspace(ws_id)
    return _redirect("/app")


# MARK: Pages / upload / preview


@router.get("/app/ws/{ws_id}/pages")
async def pages(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    kind: Annotated[str, Query()] = "upload",
    volume: Annotated[str, Query()] = "",
    step: Annotated[str, Query()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    props = _pages_props(request, workspace, kind, None, volume, step)
    return await _render(request, pages_fragment(props))


@router.get("/app/ws/{ws_id}/pages-panel")
async def pages_panel_view(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    kind: Annotated[str, Query()] = "upload",
    volume: Annotated[str, Query()] = "",
    step: Annotated[str, Query()] = "",
    source: Annotated[str, Query()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    if source:
        kind, step = _source(source)
    return await _render(request, pages_panel(_pages_props(request, workspace, kind, None, volume, step)))


@router.post("/app/ws/{ws_id}/pages/delete")
async def pages_delete(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    page: Annotated[str, Form()],
    kind: Annotated[str, Form()] = "upload",
    volume: Annotated[str, Form()] = "",
    step: Annotated[str, Form()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    folder = _media_dir(request, workspace, kind, volume, step)
    delete_page(folder, page)
    return await _render(request, pages_panel(_pages_props(request, workspace, kind, None, volume, step)))


@router.post("/app/ws/{ws_id}/pages/rename")
async def pages_rename(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    page: Annotated[str, Form()],
    kind: Annotated[str, Form()] = "upload",
    volume: Annotated[str, Form()] = "",
    step: Annotated[str, Form()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    folder = _media_dir(request, workspace, kind, volume, step)
    name = request.headers.get("HX-Prompt", "")
    try:
        rename_page(folder, page, name)
    except (ValueError, BadPathError):
        # A blank or unusable name simply leaves the page as it was.
        pass
    return await _render(request, pages_panel(_pages_props(request, workspace, kind, None, volume, step)))


@router.post("/app/ws/{ws_id}/pages/move")
async def pages_move(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    page: Annotated[str, Form()],
    direction: Annotated[str, Form()],
    kind: Annotated[str, Form()] = "upload",
    volume: Annotated[str, Form()] = "",
    step: Annotated[str, Form()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    folder = _media_dir(request, workspace, kind, volume, step)
    move_page(folder, page, direction)
    return await _render(request, pages_panel(_pages_props(request, workspace, kind, None, volume, step)))


@router.post("/app/ws/{ws_id}/upload")
async def upload(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    files: Annotated[list[UploadFile], File(alias="file")],
) -> Response:
    workspace = _workspace(request, user, ws_id)
    upload_dir = _ws_dir(request, workspace) / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    settings = _settings(request)
    error: str | None = None

    for upload_file in files:
        if not upload_file.filename:
            continue
        try:
            safe = check_name(upload_file.filename)
        except BadPathError as exc:
            error = str(exc)
            break
        destination = store_page(upload_dir, safe)
        used = sum(
            dir_usage(_data(request) / "workspaces" / str(row["id"]))
            for row in _db(request).list_workspaces(str(user["id"]))
        )
        limit = max(0, settings.max_storage_bytes - used) if settings.max_storage_bytes else None
        try:
            await receive_upload(upload_file, destination, limit=limit)
        except HTTPException as exc:
            destination.unlink(missing_ok=True)
            error = exc.detail
            break
        written: list[str] = []
        if destination.suffix.lower() in {".zip", ".cbz"}:
            try:
                written = await asyncio.to_thread(extract_archive, destination, upload_dir)
            except ValueError as exc:
                destination.unlink(missing_ok=True)
                error = str(exc)
                break
            destination.unlink(missing_ok=True)
            used = sum(
                dir_usage(_data(request) / "workspaces" / str(row["id"]))
                for row in _db(request).list_workspaces(str(user["id"]))
            )
            if settings.max_storage_bytes and used > settings.max_storage_bytes:
                for name in written:
                    (upload_dir / name).unlink(missing_ok=True)
                error = "storage limit reached"
                break
        elif not is_image_name(destination.name):
            destination.unlink(missing_ok=True)
            error = "unsupported file"
            break

    if error is None:
        try:
            await asyncio.to_thread(validate_folder, upload_dir)
        except ValueError as exc:
            error = str(exc)
        _db(request).touch_workspace(ws_id)
    return await _render(request, pages_fragment(_pages_props(request, workspace, "upload", error)))


@router.get("/app/ws/{ws_id}/thumb")
async def thumb(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    page: Annotated[str, Query()],
    kind: Annotated[str, Query()] = "upload",
    volume: Annotated[str, Query()] = "",
    step: Annotated[str, Query()] = "",
    size: Annotated[int, Query(ge=32, le=2048)] = 256,
) -> FileResponse:
    workspace = _workspace(request, user, ws_id)
    folder = _media_dir(request, workspace, kind, volume, step)
    source = resolve_page(folder, page)
    if source is None:
        raise HTTPException(404, "page not found")
    cache = _ws_dir(request, workspace) / "thumbs" / kind / volume / step / f"{source.name}.{size}.webp"
    if not cache.is_file():
        await asyncio.to_thread(make_thumb, source, cache, size)
    return FileResponse(cache, media_type="image/webp")


@router.get("/app/ws/{ws_id}/preview")
async def preview(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    kind: Annotated[str, Query()],
    page: Annotated[str, Query()],
    before: Annotated[str, Query()] = "",
    volume: Annotated[str, Query()] = "",
    step: Annotated[str, Query()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    folder = _media_dir(request, workspace, kind, volume, step)
    label = next((entry["name"] for entry in list_pages(folder) if entry["id"] == page), page)
    props = PreviewProps(
        workspace=workspace, kind=kind, page=page, before=before or None, volume=volume, step=step, label=label
    )
    previous, following = _preview_neighbours(request, workspace, props)
    strip = _preview_strip(request, workspace, props)
    return await _render(
        request,
        preview_modal(
            PreviewProps(
                workspace=workspace,
                kind=kind,
                page=page,
                before=before or None,
                volume=volume,
                step=step,
                previous=previous,
                following=following,
                sources=_preview_sources(request, workspace, props),
                label=label,
                strip=strip,
            )
        ),
    )


def _preview_strip(
    request: Request, workspace: sqlite3.Row, props: PreviewProps
) -> tuple[tuple[str, str, str, bool], ...]:
    """The folder as a strip of thumbnails, so the viewer can jump by eye instead of paging."""

    ws_id = str(workspace["id"])
    folder = _media_dir(request, workspace, props.kind, props.volume, props.step)
    peer_folder = _upload_peer(request, workspace, props.volume if props.kind in ("output", "step") else "")
    uploads = {page["id"] for page in list_pages(peer_folder)}
    entries: list[tuple[str, str, str, bool]] = []
    for page in list_pages(folder)[:200]:
        thumb = urlencode({
            "kind": props.kind,
            "volume": props.volume,
            "step": props.step,
            "page": page["id"],
            "size": 128,
        })
        base = {"kind": props.kind, "volume": props.volume, "step": props.step, "page": page["id"]}
        base["before"] = page["id"] if props.kind != "upload" and page["id"] in uploads else ""
        entries.append((
            str(page["name"]),
            f"/app/ws/{ws_id}/thumb?{thumb}",
            f"/app/ws/{ws_id}/preview?{urlencode(base)}",
            page["id"] == props.page,
        ))
    return tuple(entries)


def _preview_sources(
    request: Request, workspace: sqlite3.Row, props: PreviewProps
) -> tuple[tuple[str, str, bool], ...]:
    """Every folder holding this page, so the viewer can jump from the upload to any step.

    Steps may change the extension (`jpegify` writes `.jpg`), so pages are matched by stem.
    """

    ws_id = str(workspace["id"])
    steps_dir = _ws_dir(request, workspace) / "steps"

    def ids_of(folder: Path) -> set[str]:
        if not folder.is_dir():
            return set()
        return {page["id"] for page in list_pages(folder)}

    uploads = ids_of(_upload_peer(request, workspace, props.volume))
    candidates: list[tuple[str, str, str, set[str]]] = [("upload", "Input", "", uploads)]
    for name, label in _step_entries(request, workspace, props.volume):
        candidates.append(("step", label, name, ids_of(steps_dir / name)))
    # Local workspaces publish into the folder the admin named, not into the workspace.
    candidates.append(("output", "Output", "", ids_of(_media_dir(request, workspace, "output", props.volume))))

    sources: list[tuple[str, str, bool]] = []
    for kind, label, step, pages in candidates:
        if props.page not in pages:
            continue
        base = {"kind": kind, "volume": props.volume, "step": step, "page": props.page}
        base["before"] = props.page if kind != "upload" and props.page in uploads else ""
        url = f"/app/ws/{ws_id}/preview?{urlencode(base)}"
        active = kind == props.kind and step == props.step
        sources.append((label, url, active))
    return tuple(sources)


def _preview_neighbours(request: Request, workspace: sqlite3.Row, props: PreviewProps) -> tuple[str, str]:
    """The pages either side of this one, so the viewer can page through without closing."""

    folder = _media_dir(request, workspace, props.kind, props.volume, props.step)
    pages = list_pages(folder)
    ids = [page["id"] for page in pages]
    if props.page not in ids:
        return "", ""
    peer_folder = _upload_peer(request, workspace, props.volume if props.kind in ("output", "step") else "")
    uploads = {page["id"] for page in list_pages(peer_folder)}
    index = ids.index(props.page)
    base = {"kind": props.kind, "volume": props.volume, "step": props.step}
    peers: list[str] = []
    for offset in (-1, 1):
        neighbour = ids[index + offset] if 0 <= index + offset < len(ids) else None
        if neighbour is None:
            peers.append("")
            continue
        before = neighbour if props.kind != "upload" and neighbour in uploads else ""
        query = urlencode({**base, "page": neighbour, "before": before})
        peers.append(f"/app/ws/{workspace['id']}/preview?{query}")
    return peers[0], peers[1]


@router.get("/app/empty")
async def empty() -> HTMLResponse:
    return HTMLResponse("")


# MARK: Analysis


@router.get("/app/ws/{ws_id}/analyze")
async def analyze(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    kind: Annotated[str, Query()],
    folder: Annotated[str, Query()] = "upload",
    volume: Annotated[str, Query()] = "",
    step: Annotated[str, Query()] = "",
) -> Response:
    workspace = _workspace(request, user, ws_id)
    target = _media_dir(request, workspace, folder, volume, step)
    error: str | None = None
    rows: list[Any] = []
    if kind == "sizes":
        rows = await asyncio.to_thread(page_sizes, target)
    elif kind == "nongray":
        rows = await asyncio.to_thread(non_gray_pages, target)
    elif kind == "broken":
        rows = await asyncio.to_thread(broken_pages, target)
    elif kind == "color":
        model = _settings(request).color_model
        if model is None:
            error = "Color detection is not configured; an admin can set it in Settings."
        else:
            rows = await asyncio.to_thread(
                color_pages,
                target,
                model,
                fast=_settings(request).color_fast,
                threads=_settings(request).color_threads,
            )
    else:
        raise HTTPException(400, "unknown analysis")
    return await _render(
        request,
        analysis_fragment(
            AnalysisProps(
                workspace=workspace,
                kind=kind,
                rows=rows,
                color=_settings(request).color_model is not None,
                folder=folder,
                volume=volume,
                error=error,
            )
        ),
    )


# MARK: Graph


def _catalog() -> dict[str, dict[str, Any]]:
    return {str(item["kind"]): item for item in action_catalog()}


def _concrete(prop: dict[str, Any]) -> dict[str, Any]:
    if prop.get("type"):
        return prop
    typed = [v for v in prop.get("anyOf", []) if v.get("type") and v.get("type") != "null"]
    return {**prop, **typed[0]} if len(typed) == 1 else prop


def _type_of(prop: dict[str, Any]) -> str | None:
    value = prop.get("type")
    if isinstance(value, list):
        return next((item for item in value if item != "null"), None)
    return value


def _coerce(schema: dict[str, Any], prop: dict[str, Any], key: str, form: Any) -> Any:
    prop = resolve_prop(schema, prop)
    shape = _concrete(prop)
    type_name = _type_of(shape)
    if type_name == "boolean":
        return key in form
    raw = form.get(key)
    if raw is None:
        return None
    raw = str(raw).strip()
    choices = shape.get("enum") or prop.get("enum")
    if isinstance(choices, list) and choices:
        return next((choice for choice in choices if str(choice) == raw), raw)
    if type_name == "integer":
        return None if raw == "" else int(raw)
    if type_name == "number":
        return None if raw == "" else float(raw)
    if (
        "$ref" in prop
        or "$ref" in shape
        or type_name in ("array", "object")
        or prop.get("oneOf")
        or (not type_name and prop.get("anyOf"))
    ):
        return None if raw == "" else json.loads(raw)
    return None if raw == "" else raw


def _defaults(schema: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, prop in schema.get("properties", {}).items():
        if key in ("kind", "conditions"):
            continue
        if "default" in prop:
            values[key] = prop["default"]
    return values


def _history(request: Request) -> dict[str, dict[str, list[str]]]:
    stack = getattr(request.app.state, "graph_history", None)
    if stack is None:
        stack = {}
        request.app.state.graph_history = stack
    return stack


def _remember(request: Request, ws_id: str, graph: dict[str, Any]) -> None:
    """Keep the graph as it was, so an edit can be undone."""

    entry = _history(request).setdefault(ws_id, {"undo": [], "redo": []})
    entry["undo"].append(json.dumps(graph))
    del entry["undo"][:-30]
    entry["redo"].clear()


def _graph_of(request: Request, ws_id: str) -> dict[str, Any]:
    return _db(request).get_graph(ws_id)


def _save(request: Request, ws_id: str, graph: dict[str, Any]) -> None:
    _db(request).set_graph(ws_id, graph)


def _node(graph: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    for entry in graph.get("nodes", []):
        if entry.get("id") == node_id:
            return entry
    return None


def _edge_into(graph: dict[str, Any], node_id: str, port: int) -> dict[str, Any] | None:
    for edge in graph.get("edges", []):
        if edge.get("dst") == node_id and int(edge.get("dst_port", 0)) == port:
            return edge
    return None


def _drop_edges(graph: dict[str, Any], *, node_id: str | None = None, edge: dict[str, Any] | None = None) -> None:
    def keep(candidate: dict[str, Any]) -> bool:
        if edge is not None and candidate == edge:
            return False
        return node_id is None or (candidate.get("src") != node_id and candidate.get("dst") != node_id)

    graph["edges"] = [candidate for candidate in graph.get("edges", []) if keep(candidate)]


def _free_spot(graph: dict[str, Any], positions: dict[str, tuple[int, int]]) -> tuple[float, float]:
    """A place below the graph for a node that has no position yet."""

    points: list[tuple[float, float]] = []
    for node in graph.get("nodes", []):
        x = node.get("x")
        y = node.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            points.append((float(x), float(y)))
            continue
        column, row = positions.get(str(node.get("id")), (0, 0))
        points.append((column * 320.0 + 16, row * 250.0 + 16))
    if not points:
        return 16.0, 16.0
    return min(point[0] for point in points), max(point[1] for point in points) + 260


def _graph_component(request: Request, workspace: sqlite3.Row, error: str | None = None) -> ComponentType:
    graph = _graph_of(request, str(workspace["id"]))
    try:
        positions = layout(parse_graph(graph, OPS_TABLE, strict=False), OPS_TABLE)
    except ValueError:
        positions = {}
    return pipeline_panel(
        GraphProps(
            workspace=workspace,
            catalog=action_catalog(),
            graph=graph,
            positions=positions,
            error=error,
        ),
        run_fragment(_run_props(request, workspace)),
    )


@router.get("/app/ws/{ws_id}/pipeline")
async def pipeline_view(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/add")
async def pipeline_add(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    kind: Annotated[str, Form()],
    x: Annotated[float | None, Form()] = None,
    y: Annotated[float | None, Form()] = None,
) -> Response:
    workspace = _workspace(request, user, ws_id)
    catalog = _catalog()
    if kind not in catalog:
        return await _render(request, _graph_component(request, workspace, "unknown step"))
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    node_id = f"n{max(len(graph.get('nodes', [])), 1)}"
    while _node(graph, node_id) is not None:
        node_id = f"{node_id}x"
    if x is None or y is None:
        positions = layout(parse_graph(graph, OPS_TABLE, strict=False), OPS_TABLE) if graph.get("nodes") else {}
        x, y = _free_spot(graph, positions)
    graph.setdefault("nodes", []).append({
        "id": node_id,
        "kind": kind,
        "values": _defaults(catalog[kind].get("schema", {})),
        "x": x,
        "y": y,
    })
    _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/remove")
async def pipeline_remove(ws_id: str, request: Request, user: HtmlUser, node: Annotated[str, Form()]) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    entry = _node(graph, node)
    catalog = _catalog()
    error: str | None = None
    if entry is None or node in ("source", "output"):
        error = "that node cannot be removed"
    elif entry["kind"] in catalog and (
        catalog[entry["kind"]].get("inputs", 1) != 1 or catalog[entry["kind"]].get("outputs", 1) != 1
    ):
        error = "only single-input steps can be removed"
    else:
        into = _edge_into(graph, node, 0)
        out = next(
            (edge for edge in graph.get("edges", []) if edge.get("src") == node and int(edge.get("src_port", 0)) == 0),
            None,
        )
        _drop_edges(graph, node_id=node)
        graph["nodes"] = [item for item in graph["nodes"] if item.get("id") != node]
        if into is not None and out is not None:
            graph["edges"].append({
                "src": into["src"],
                "src_port": into.get("src_port", 0),
                "dst": out["dst"],
                "dst_port": out.get("dst_port", 0),
            })
        _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace, error))


@router.post("/app/ws/{ws_id}/pipeline/connect")
async def pipeline_connect(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    src: Annotated[str, Form()],
    dst: Annotated[str, Form()] = "",
    dst_port: Annotated[int, Form()] = 0,
) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    src_node, _, src_port_text = src.partition(":")
    src_port = int(src_port_text or 0)
    src = src_node
    error: str | None = None
    if src == dst or _node(graph, src) is None or _node(graph, dst) is None:
        error = "that connection is not possible"
    else:
        existing = _edge_into(graph, dst, dst_port)
        if existing is not None:
            _drop_edges(graph, edge=existing)
        new_edge = {"src": src, "src_port": src_port, "dst": dst, "dst_port": dst_port}
        graph.setdefault("edges", []).append(new_edge)
        try:
            parse_graph(graph, OPS_TABLE, strict=False)
        except ValueError as exc:
            _drop_edges(graph, edge=new_edge)
            error = str(exc)
        else:
            _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace, error))


@router.post("/app/ws/{ws_id}/pipeline/disconnect")
async def pipeline_disconnect(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    dst: Annotated[str, Form()],
    dst_port: Annotated[int, Form()] = 0,
) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    existing = _edge_into(graph, dst, dst_port)
    if existing is not None:
        _drop_edges(graph, edge=existing)
        _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/position")
async def pipeline_position(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    node: Annotated[str, Form()],
    x: Annotated[float, Form()],
    y: Annotated[float, Form()],
) -> Response:
    _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    entry = _node(graph, node)
    if entry is not None:
        entry["x"] = round(x, 1)
        entry["y"] = round(y, 1)
        _save(request, ws_id, graph)
    return HTMLResponse("")


@router.post("/app/ws/{ws_id}/pipeline/toggle")
async def pipeline_toggle(ws_id: str, request: Request, user: HtmlUser, node: Annotated[str, Form()]) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    _remember(request, ws_id, graph)
    entry = _node(graph, node)
    if entry is None or node in ("source", "output"):
        return await _render(request, _graph_component(request, workspace, "that node cannot be muted"))
    entry["disabled"] = not bool(entry.get("disabled", False))
    _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/undo")
async def pipeline_undo(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    entry = _history(request).setdefault(ws_id, {"undo": [], "redo": []})
    if not entry["undo"]:
        return await _render(request, _graph_component(request, workspace, "nothing to undo"))
    entry["redo"].append(json.dumps(_graph_of(request, ws_id)))
    _db(request).set_graph(ws_id, json.loads(entry["undo"].pop()))
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/redo")
async def pipeline_redo(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    entry = _history(request).setdefault(ws_id, {"undo": [], "redo": []})
    if not entry["redo"]:
        return await _render(request, _graph_component(request, workspace, "nothing to redo"))
    entry["undo"].append(json.dumps(_graph_of(request, ws_id)))
    _db(request).set_graph(ws_id, json.loads(entry["redo"].pop()))
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/duplicate")
async def pipeline_duplicate(ws_id: str, request: Request, user: HtmlUser, node: Annotated[str, Form()]) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    entry = _node(graph, node)
    if entry is None or node in ("source", "output"):
        return await _render(request, _graph_component(request, workspace, "that node cannot be duplicated"))
    _remember(request, ws_id, graph)
    numbers = [int(part[1:]) for part in _all_node_ids(graph) if part[1:].isdigit()]
    copy = dict(entry)
    copy["id"] = f"n{max(numbers, default=1) + 1}"
    copy["x"] = float(entry.get("x", 0) or 0) + 40
    copy["y"] = float(entry.get("y", 0) or 0) + 40
    graph.setdefault("nodes", []).append(copy)
    _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


def _all_node_ids(graph: dict[str, Any]) -> list[str]:
    return [str(node.get("id", "")) for node in graph.get("nodes", [])]


@router.get("/app/ws/{ws_id}/pipeline/export")
async def pipeline_export(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _graph_of(request, ws_id)
    name = str(workspace["name"]).strip().replace("/", "-") or "pipeline"
    payload = json.dumps(graph, indent=2)
    return Response(
        payload,
        media_type="application/json",
        headers={"content-disposition": f'attachment; filename="{name}.nmanga-graph.json"'},
    )


@router.post("/app/ws/{ws_id}/pipeline/import")
async def pipeline_import(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    file: Annotated[UploadFile, File(alias="file")],
) -> Response:
    workspace = _workspace(request, user, ws_id)
    raw = await file.read(MAX_GRAPH_BYTES + 1)
    if len(raw) > MAX_GRAPH_BYTES:
        return await _render(request, _graph_component(request, workspace, "that graph file is too large"))
    try:
        graph = json.loads(raw.decode("utf-8"))
        parse_graph(graph, OPS_TABLE)
    except (UnicodeDecodeError, ValueError) as exc:
        return await _render(request, _graph_component(request, workspace, f"that is not a graph: {exc}"))
    _remember(request, ws_id, _graph_of(request, ws_id))
    _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


@router.post("/app/ws/{ws_id}/pipeline/node")
async def pipeline_node(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    form = await request.form()
    node_id = str(form.get("node", ""))
    graph = _graph_of(request, ws_id)
    entry = _node(graph, node_id)
    if entry is None:
        return await _render(request, _graph_component(request, workspace, "unknown node"))
    schema = _catalog().get(str(entry["kind"]), {}).get("schema", {})
    values = dict(entry.get("values", {}))
    try:
        for key, prop in schema.get("properties", {}).items():
            if key in ("kind", "conditions"):
                continue
            values[key] = _coerce(schema, prop, key, form)
        _check_node(str(entry["kind"]), values)
    except ValueError as exc:
        return await _render(request, _graph_component(request, workspace, f"invalid value: {exc}"))
    entry["values"] = values
    _save(request, ws_id, graph)
    return await _render(request, _graph_component(request, workspace))


def _check_node(kind: str, values: dict[str, Any]) -> None:
    """Run the op's own check on save, so a setting it cannot work with is refused where it was typed."""

    op_cls = OPS_TABLE.table.get(kind)
    if op_cls is None:
        return
    op = op_cls()
    params = op.params.model_validate(values)
    # Only pixel ops have a check of their own; folder, split and merge ops take their params as they are.
    check = getattr(op, "validate", None)
    if check is not None:
        check(params)


def _validate_output_folder(raw: str, source: Path) -> Path:
    """Resolve the output folder, which may not exist yet but must not be the input."""

    if not raw.strip():
        raise ValueError("set an output folder; local runs write there")
    target = Path(raw.strip()).expanduser()
    if not target.is_absolute():
        raise ValueError("use an absolute output path")
    if target.exists() and not target.is_dir():
        raise ValueError(f"{target} is not a folder")
    resolved = target.resolve()
    if resolved == source:
        raise ValueError("the output folder must differ from the input folder")
    return resolved


def _browse_folders(raw: str) -> tuple[Path, list[Path], str | None]:
    """Resolve a folder and list its subfolders, off the event loop."""

    target = Path(raw).expanduser() if raw.strip() else Path.home()
    error: str | None = None
    if not target.is_dir():
        error = f"{target} is not a folder"
        target = Path.home()
    try:
        entries = [entry for entry in target.iterdir() if entry.is_dir() and not entry.name.startswith(".")]
    except OSError as exc:
        return target, [], str(exc)
    return target, sorted(entries, key=lambda entry: entry.name.lower())[:500], error


@router.get("/app/browse")
async def browse(
    request: Request,
    user: HtmlUser,
    field: Annotated[str, Query()] = "path",
    path: Annotated[str, Query()] = "",
) -> Response:
    _admin(user)
    target, entries, error = await asyncio.to_thread(_browse_folders, path)
    return await _render(request, folder_browser(BrowseProps(path=target, entries=entries, field=field, error=error)))


@router.post("/app/ws/{ws_id}/input")
async def set_input(
    ws_id: str,
    request: Request,
    user: HtmlUser,
    mode: Annotated[str, Form()] = "upload",
    path: Annotated[str, Form()] = "",
    output: Annotated[str, Form()] = "",
    recursive: Annotated[bool, Form()] = False,
) -> Response:
    workspace = _workspace(request, user, ws_id)
    error: str | None = None
    if mode == "local":
        if not bool(user["is_admin"]):
            error = "only an admin can use local folders"
        else:
            try:
                folder = await asyncio.to_thread(validate_local_folder, path)
                target = await asyncio.to_thread(_validate_output_folder, output, folder)
            except ValueError as exc:
                error = str(exc)
            else:
                _db(request).set_input(ws_id, "local", str(folder), recursive, str(target))
                # The shell differs per mode (upload controls, pages, analyze), so reload it.
                return _redirect(f"/app/ws/{ws_id}")
    else:
        _db(request).set_input(ws_id, "upload", "", False, "")
        return _redirect(f"/app/ws/{ws_id}")
    props = _input_props(request, workspace, user, error)
    return await _render(request, input_panel(props))


# MARK: Tools
#
# One-and-done tools over a folder on this machine. They keep no state between visits, and only an
# admin may use them because they read and write paths outside the server's storage.


def _tools_app(request: Request, user: sqlite3.Row, body: ComponentType) -> AppProps:
    return _app_props(request, user, None, body=body)


def _tool_folder(raw: str, *, must_exist: bool = True) -> Path:
    try:
        return resolve_folder(raw, must_exist=must_exist)
    except ToolError as exc:
        raise HTTPException(400, str(exc)) from exc


def _tool_reason(exc: Exception) -> str:
    detail = getattr(exc, "detail", None)
    return str(detail if detail is not None else exc)


def _tool_values(form: dict[str, Any]) -> dict[str, str]:
    keys = (
        "folder",
        "target",
        "series",
        "title",
        "volume",
        "chapter",
        "tags",
        "email",
        "template",
        "epub",
        "old",
        "new",
        "pdf",
        "pdf_target",
    )
    return {key: str(form.get(key, "")) for key in keys}


@router.get("/tools")
async def tools_home(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    return await _render(request, app_page(_tools_app(request, user, tools_index())))


@router.get("/tools/thumb")
async def tools_thumb(
    request: Request,
    user: HtmlUser,
    path: Annotated[str, Query()],
    page: Annotated[str, Query()],
    size: Annotated[int, Query(ge=32, le=512)] = 96,
) -> FileResponse:
    _admin(user)
    folder = _tool_folder(path)
    source = resolve_page(folder, page)
    if source is None:
        raise HTTPException(404, "page not found")
    digest = hashlib.sha1(f"{source}:{size}".encode(), usedforsecurity=False).hexdigest()
    cache = Path(tempfile.gettempdir()) / "nmanga-tools-thumbs" / f"{digest}.webp"
    if not cache.is_file():
        await asyncio.to_thread(make_thumb, source, cache, size)
    return FileResponse(cache, media_type="image/webp")


@router.get("/tools/release")
async def release_tool(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    body = release_tool_panel({})
    return await _render(request, app_page(_tools_app(request, user, body)))


@router.post("/tools/release")
async def release_tool_run(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    form = dict(await request.form())
    action = str(form.get("action", ""))
    message = error = ""
    rows: tuple[tuple[str, str, str], ...] = ()
    try:
        folder = _tool_folder(str(form.get("folder", "")))
        context = ReleaseContext.from_form(form)
        if action == "preview":
            plan = plan_rename(folder, context)
            rows = tuple((entry.page.name, entry.new_name, entry.problem) for entry in plan.entries)
            if plan.problems:
                error = "; ".join(dict.fromkeys(plan.problems))
            else:
                message = f"{len(plan.entries)} page(s) would be renamed."
        elif action == "apply":
            changed = apply_names(folder, plan_rename(folder, context))
            message = f"Renamed {changed} page(s)."
        elif action == "publish":
            target = _tool_folder(str(form.get("target", "")), must_exist=False)
            written = publish_named(folder, target)
            message = f"Wrote {written} page(s) into {target}."
        elif action == "tag":
            tagged = tag_folder(folder, context)
            message = f'Tagged {tagged} page(s) with "{context.heading}".'
        elif action == "strip":
            stripped = strip_folder(folder)
            message = f"Stripped metadata from {stripped} page(s)."
    except (HTTPException, ToolError, ValueError, OSError) as exc:
        error = _tool_reason(exc)
    return await _render(request, release_tool_panel(_tool_values(form), rows, message=message, error=error))


def _chapter_rows(folder: Path, marks: list[int]) -> tuple[tuple[ToolRow, ...], list[int]]:
    pages = list_pages(folder)
    chapters = chapters_of(len(pages), marks)
    starts = {chapter.first for chapter in chapters}
    rows = tuple(
        ToolRow(index=index, page_id=str(page["id"]), name=str(page["name"]), starts=index in starts)
        for index, page in enumerate(pages, start=1)
    )
    return rows, [chapter.first for chapter in chapters]


@router.get("/tools/chapters")
async def chapters_tool(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    body = chapters_tool_panel((), (), {})
    return await _render(request, app_page(_tools_app(request, user, body)))


@router.post("/tools/chapters")
async def chapters_tool_run(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    form = dict(await request.form())
    action = str(form.get("action", ""))
    marks = [int(part) for part in str(form.get("marks", "")).split(",") if part.strip().isdigit()]
    message = error = ""
    rows: tuple[ToolRow, ...] = ()
    try:
        folder = _tool_folder(str(form.get("folder", "")))
        pages = list_pages(folder)
        if action.startswith("toggle:"):
            marks = toggle(marks, int(action.split(":", 1)[1]), len(pages))
        elif action == "clear":
            marks = []
        elif action == "suggest":
            marks = suggest_marks(folder)
            message = f"Suggested {len(marks)} chapter start(s) from the page numbers."
        elif action == "split":
            target = _tool_folder(str(form.get("target", "")), must_exist=False)
            written = split(folder, marks, target)
            message = f"Wrote {len(written)} chapter folder(s) into {target}."
        rows, marks = _chapter_rows(folder, marks)
    except (HTTPException, ToolError, ValueError, OSError) as exc:
        error = _tool_reason(exc)
    return await _render(
        request, chapters_tool_panel(rows, tuple(marks), _tool_values(form), message=message, error=error)
    )


@router.get("/tools/epub")
async def epub_tool(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    body = epub_tool_panel({})
    return await _render(request, app_page(_tools_app(request, user, body)))


@router.post("/tools/epub")
async def epub_tool_run(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    form = dict(await request.form())
    action = str(form.get("action", ""))
    message = error = ""
    rows: tuple[tuple[str, str, str], ...] = ()
    try:
        if action == "extract":
            source = _tool_folder(str(form.get("epub", "")))
            target = clean_output(_tool_folder(str(form.get("target", "")), must_exist=False))
            written = epub_extract(source, target)
            message = f"Extracted {written} file(s) into {target}."
        elif action == "render":
            source = _tool_folder(str(form.get("epub", "")))
            target = clean_output(_tool_folder(str(form.get("target", "")), must_exist=False))
            written = epub_render(source, target)
            message = f"Rendered {written} page(s) into {target}."
        elif action == "diff":
            old = _tool_folder(str(form.get("old", "")))
            new = _tool_folder(str(form.get("new", "")))
            report = epub_diff(old, new, strict_metadata=bool(form.get("strict")))
            if report.identical:
                message = f"Identical: {report.pages_total} page(s), {report.files_total} file(s)."
            else:
                message = (
                    f"{report.pages_changed}/{report.pages_total} page(s) and "
                    f"{report.files_changed}/{report.files_total} file(s) changed."
                )
            rows = report.details
    except (HTTPException, ToolError, ValueError, OSError) as exc:
        error = _tool_reason(exc)
    return await _render(request, epub_tool_panel(_tool_values(form), rows, message=message, error=error))


@router.get("/tools/pdf")
async def pdf_tool(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    body = pdf_tool_panel({})
    return await _render(request, app_page(_tools_app(request, user, body)))


@router.post("/tools/pdf")
async def pdf_tool_run(request: Request, user: HtmlUser) -> Response:
    _admin(user)
    form = dict(await request.form())
    message = error = ""
    try:
        source = _tool_folder(str(form.get("pdf", "")))
        target = _tool_folder(str(form.get("pdf_target", "")), must_exist=False)
        widened = expand_pdf(source, target)
        message = f"Widened {widened} page(s) into {target}."
    except (HTTPException, ToolError, ValueError, OSError) as exc:
        error = _tool_reason(exc)
    return await _render(request, pdf_tool_panel(_tool_values(form), message=message, error=error))


# MARK: History


def _history_props(request: Request, workspace: sqlite3.Row, *, run_id: str = "", message: str = "") -> HistoryProps:
    ws_id = str(workspace["id"])
    rows: list[RunRow] = []
    for run in _db(request).list_runs(ws_id, 30):
        events = _events(request, workspace, str(run["id"]))
        steps = sum(1 for event in events if event.get("type") == "step" and event.get("state") == "finished")
        rows.append(
            RunRow(
                run_id=str(run["id"]),
                state=str(run["state"]),
                when=time.strftime("%Y-%m-%d %H:%M", time.localtime(float(run["created"]))),
                until=str(run["until"] or ""),
                steps=f"{steps} step(s)" if steps else "",
            )
        )
    log = ""
    if run_id:
        events = _events(request, workspace, run_id)
        log = "".join(
            f"[{event.get('level', event.get('type', 'log'))}] {event.get('message', event.get('kind', ''))}\n"
            for event in events
        )
    return HistoryProps(workspace=workspace, rows=tuple(rows), run_id=run_id, log=log, message=message)


@router.get("/app/ws/{ws_id}/history")
async def history_view(ws_id: str, request: Request, user: HtmlUser, run: Annotated[str, Query()] = "") -> Response:
    workspace = _workspace(request, user, ws_id)
    body = history_panel(_history_props(request, workspace, run_id=run))
    return await _render(request, app_page(_app_props(request, user, workspace, body=body)))


@router.post("/app/ws/{ws_id}/history/reuse")
async def history_reuse(ws_id: str, request: Request, user: HtmlUser, run: Annotated[str, Form()]) -> Response:
    workspace = _workspace(request, user, ws_id)
    row = _db(request).get_run(run)
    if row is None or str(row["workspace_id"]) != ws_id:
        return await _render(request, history_panel(_history_props(request, workspace, message="no such run")))
    try:
        graph = json.loads(str(row["actions"]))
        parse_graph(graph, OPS_TABLE)
    except ValueError as exc:
        return await _render(
            request, history_panel(_history_props(request, workspace, message=f"that graph cannot be reused: {exc}"))
        )
    _remember(request, ws_id, _graph_of(request, ws_id))
    _save(request, ws_id, graph)
    return await _render(
        request,
        history_panel(_history_props(request, workspace, message="The graph from that run is now the pipeline.")),
    )


# MARK: Runs


@router.post("/app/ws/{ws_id}/run")
async def start_run(ws_id: str, request: Request, user: HtmlUser, until: Annotated[str, Form()] = "") -> Response:
    workspace = _workspace(request, user, ws_id)
    graph = _db(request).get_graph(ws_id)
    target = until or None
    try:
        parsed = parse_graph(graph, OPS_TABLE)
        if target is not None and target not in parsed.nodes:
            raise ValueError("that node is not in the graph")
    except ValueError as exc:
        return await _render(request, run_fragment(_run_props(request, workspace, run=None, error=str(exc))))
    run_id = _db(request).create_run(ws_id, json.dumps(graph), target)
    request.app.state.manager.enqueue(run_id)
    return await _render(request, run_fragment(_run_props(request, workspace, _db(request).get_run(run_id))))


def _run_for(request: Request, user: sqlite3.Row, run_id: str) -> tuple[sqlite3.Row, sqlite3.Row]:
    run = _db(request).get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    workspace = _workspace(request, user, str(run["workspace_id"]))
    return run, workspace


# Long enough not to chatter, short enough to stay under the usual 30-60 s proxy idle timeout.
HEARTBEAT_SECONDS = 15.0


@router.websocket("/app/ws/{ws_id}/run/stream")
async def run_stream(websocket: WebSocket, ws_id: str) -> None:
    """Stream a workspace's run events as they happen, until the socket closes."""

    db = websocket.app.state.db
    key = websocket.cookies.get(COOKIE, "")
    user = db.user_by_key(key) if 0 < len(key) <= 200 else None
    workspace = db.get_workspace(ws_id) if user is not None else None
    if user is None or workspace is None or str(workspace["user_id"]) != str(user["id"]):
        await websocket.close(code=4403)
        return
    manager = websocket.app.state.manager
    channel = str(workspace["id"])
    queue = manager.subscribe(channel)
    await websocket.accept()
    closed = asyncio.Event()

    async def read_until_closed() -> None:
        # Nothing arrives on this socket, but reading answers keepalive pings and notices a close
        # instead of finding out on the next send, which can be minutes later on an idle workspace.
        try:
            while True:
                await websocket.receive()
        except (WebSocketDisconnect, RuntimeError):
            closed.set()

    reader = asyncio.create_task(read_until_closed())
    try:
        # Whatever already happened, so a reconnect lands on the current state.
        for event in _events_raw(websocket, workspace)[-500:]:
            await websocket.send_json(event)
        while not closed.is_set():
            try:
                # A heartbeat keeps proxies and idle timeouts from dropping a quiet connection.
                event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
            except TimeoutError:
                await websocket.send_json({"type": "ping"})
                continue
            await websocket.send_json(event)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        closed.set()
        reader.cancel()
        with suppress(asyncio.CancelledError):
            await reader
        manager.unsubscribe(channel, queue)


def _events_raw(websocket: WebSocket, workspace: sqlite3.Row) -> list[dict[str, Any]]:
    runs = websocket.app.state.db.list_runs(str(workspace["id"]), 1)
    if not runs:
        return []
    run_id = str(runs[0]["id"])
    directory = websocket.app.state.data / "workspaces" / str(workspace["id"]) / "runs" / run_id
    events_path = directory / "events.jsonl"
    if not events_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]:
        try:
            events.append({**json.loads(line), "run": run_id})
        except ValueError:
            continue
    return events


@router.get("/app/runs/{run_id}")
async def run_status(run_id: str, request: Request, user: HtmlUser) -> Response:
    run, workspace = _run_for(request, user, run_id)
    props = _run_props(request, workspace, run)
    body = await _render_component(request, run_fragment(props))
    response = HTMLResponse(body)
    if not props.active:
        response.headers["HX-Trigger"] = "pages-changed"
    return response


@router.post("/app/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request, user: HtmlUser) -> Response:
    run, workspace = _run_for(request, user, run_id)
    await request.app.state.manager.cancel(run_id)
    return await _render(request, run_fragment(_run_props(request, workspace, _db(request).get_run(str(run["id"])))))


@router.post("/app/ws/{ws_id}/reset")
async def reset_workspace(ws_id: str, request: Request, user: HtmlUser) -> Response:
    workspace = _workspace(request, user, ws_id)
    folder = _ws_dir(request, workspace)
    _db(request).delete_runs(ws_id)
    for child in ("runs", "output"):
        shutil.rmtree(folder / child, ignore_errors=True)
        (folder / child).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(folder / "thumbs" / "output", ignore_errors=True)
    body = await _render_component(request, run_fragment(_run_props(request, workspace)))
    response = HTMLResponse(body)
    response.headers["HX-Trigger"] = "pages-changed"
    return response


# MARK: Settings


def _admin(user: sqlite3.Row) -> None:
    if not bool(user["is_admin"]):
        raise HTTPException(403, "admin only")


def _validate_model(raw: str) -> tuple[Path | None, str | None]:
    candidate = Path(raw.strip()).expanduser()
    if candidate.suffix.lower() != ".mclrpack":
        return None, "expected a .mclrpack"
    if not candidate.is_file():
        return None, "color model not found"
    return candidate.resolve(), None


async def _settings_page(request: Request, user: sqlite3.Row, props: SettingsProps) -> Response:
    if bool(user["is_admin"]):
        body: ComponentType = settings_panel(props)
    else:
        body = html.section(
            html.div(html.h2("Server settings"), class_="panel-head"),
            html.p("Server settings need an admin account.", class_="muted"),
            class_="panel settings-panel",
        )
    return await _render(request, app_page(_app_props(request, user, None, body=body)))


@router.get("/app/settings")
async def settings_view(request: Request, user: HtmlUser, saved: Annotated[bool, Query()] = False) -> Response:
    return await _settings_page(request, user, SettingsProps(settings=_settings(request), saved=saved))


@router.post("/app/settings")
async def settings_save(
    request: Request,
    user: HtmlUser,
    max_storage_gb: Annotated[float, Form()],
    max_workspaces: Annotated[int, Form()],
    ttl_hours: Annotated[float, Form()],
    color_model: Annotated[str, Form()] = "",
    color_fast: Annotated[bool, Form()] = False,
    color_threads: Annotated[int, Form()] = 4,
) -> Response:
    _admin(user)
    current = _settings(request)
    model: Path | None = None
    if color_model.strip():
        model, model_error = await asyncio.to_thread(_validate_model, color_model)
        if model_error is not None:
            return await _render(request, settings_panel(SettingsProps(settings=current, error=model_error)))
    updated = WebSettings(
        max_storage_bytes=int(max_storage_gb * 1_000_000_000),
        max_workspaces=max(0, max_workspaces),
        ttl_seconds=max(0.0, ttl_hours * 3600),
        trust_proxy=current.trust_proxy,
        secure_cookies=current.secure_cookies,
        color_model=model,
        color_fast=color_fast,
        color_threads=max(1, color_threads),
    )
    save_settings(_data(request), updated)
    request.app.state.settings = updated
    return _redirect("/app/settings?saved=1")
