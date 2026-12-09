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

# `htmy` components for the server-rendered Web UI.

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from htmy import Component, ComponentType, Context, XBool, html

from .._metadata import __version__
from .db import Db
from .ops.registry import OPS_TABLE
from .settings import WebSettings

__all__ = (
    "AnalysisProps",
    "AppProps",
    "AuthProps",
    "BrowseProps",
    "GraphProps",
    "InputProps",
    "PagesProps",
    "PreviewProps",
    "RunProps",
    "SettingsProps",
    "analysis_fragment",
    "analysis_panel",
    "app_page",
    "app_shell",
    "auth_card",
    "auth_page",
    "folder_browser",
    "input_panel",
    "pages_fragment",
    "pages_panel",
    "pipeline_panel",
    "preview_modal",
    "run_fragment",
    "settings_panel",
)


@dataclass(frozen=True, slots=True)
class WebContext:
    db: Db
    settings: WebSettings
    data: Path
    user: sqlite3.Row | None

    @classmethod
    def from_context(cls, context: Context) -> "WebContext":
        value = context[cls]
        if isinstance(value, cls):
            return value
        raise TypeError("invalid WebContext")


def _seq(*children: ComponentType | None) -> list[ComponentType]:
    return [child for child in children if child is not None]


_STATIC = Path(__file__).parent / "static"


def _asset(relative: str) -> str:
    """URL for a static file, stamped with its mtime so edits are never served stale."""

    try:
        stamp = int((_STATIC / relative).stat().st_mtime)
    except OSError:
        stamp = 0
    return f"/static/{relative}?v={stamp}"


def _stem(name: str) -> str:
    return name.rsplit(".", 1)[0].lower()


def _hx_headers() -> str:
    return json.dumps({"X-Nmanga": "1"})


# MARK: Layout


def base_page(title: str, body: ComponentType) -> Component:
    return (
        html.DOCTYPE.html,
        html.html(
            html.head(
                html.meta(charset="utf-8"),
                html.meta(name="viewport", content="width=device-width, initial-scale=1"),
                html.title(title),
                html.link(rel="stylesheet", href=_asset("app.css")),
            ),
            html.body(
                body,
                html.div(id="toast", class_="toast", hidden=XBool.true),
                html.script(src=_asset("vendor/htmx.min.js")),
                html.script(type="module", src=_asset("js/app.js")),
                hx_headers=_hx_headers(),
            ),
            lang="en",
        ),
    )


# MARK: Auth


@dataclass(frozen=True, slots=True)
class AuthProps:
    error: str | None = None
    setup: bool = False
    key: str | None = None


def _login_card(error: str | None) -> ComponentType:
    children: list[ComponentType] = [
        html.h1("nmanga ", html.span("web")),
        html.p("Paste the key from ", html.code("nmanga web add-user"), "."),
        html.input_(
            id="login-key",
            name="key",
            type="password",
            placeholder="User key",
            autocomplete="current-password",
            required=XBool.true,
        ),
        html.button("Sign in", type="submit", class_="btn primary"),
    ]
    if error:
        children.append(html.p(error, class_="error"))
    return html.form(
        *children,
        id="login-form",
        class_="login-card",
        hx_post="/login",
        hx_target="#view",
        hx_swap="innerHTML",
    )


def _setup_card(error: str | None) -> ComponentType:
    children: list[ComponentType] = [
        html.h1("Set up nmanga ", html.span("web")),
        html.p("Create the first admin account. Server options can be changed afterwards."),
        html.input_(id="bootstrap-name", name="name", type="text", placeholder="Admin name", required=XBool.true),
        html.button("Create admin", type="submit", class_="btn primary"),
    ]
    if error:
        children.append(html.p(error, class_="error"))
    return html.form(
        *children,
        id="bootstrap-form",
        class_="login-card",
        hx_post="/setup",
        hx_target="#view",
        hx_swap="innerHTML",
    )


def _key_card(key: str) -> ComponentType:
    return html.div(
        html.h1("Save your key"),
        html.p("This key is shown once. Keep it to sign in on other devices."),
        html.code(key, class_="key"),
        html.div(
            html.button("Copy", type="button", class_="btn tiny", data_copy=key),
            html.a("Continue", href="/app", class_="btn primary"),
            class_="row",
        ),
        id="bootstrap-key",
        class_="login-card",
    )


def auth_card(props: AuthProps) -> ComponentType:
    if props.key:
        return _key_card(props.key)
    if props.setup:
        return _setup_card(props.error)
    return _login_card(props.error)


def auth_page(props: AuthProps) -> Component:
    return base_page("nmanga web", html.div(auth_card(props), id="view", class_="auth"))


# MARK: Shell


@dataclass(frozen=True, slots=True)
class AppProps:
    user: sqlite3.Row
    workspaces: list[sqlite3.Row]
    selected: sqlite3.Row | None
    body: ComponentType


def _sidebar(props: AppProps) -> ComponentType:
    links: list[ComponentType] = []
    for workspace in props.workspaces:
        ws_id = str(workspace["id"])
        links.append(
            html.div(
                html.a(
                    str(workspace["name"]),
                    href=f"/app/ws/{ws_id}",
                    class_="pick on"
                    if props.selected is not None and props.selected["id"] == workspace["id"]
                    else "pick",
                ),
                html.button(
                    "\u00d7",
                    type="button",
                    class_="drop",
                    title="Delete workspace",
                    hx_post=f"/app/ws/{ws_id}/delete",
                    hx_confirm=f'Delete "{workspace["name"]}"?',
                    hx_swap="none",
                ),
                class_="ws",
            )
        )

    tools: list[ComponentType] = [
        html.form(
            html.input_(name="name", placeholder="New workspace", required=XBool.true),
            html.button("Add", type="submit", class_="btn tiny"),
            class_="ws-new",
            hx_post="/app/ws",
            hx_target="body",
            hx_swap="none",
        )
    ]
    settings_attrs = {} if bool(props.user["is_admin"]) else {"title": "Needs an admin account"}
    tools.append(html.a("Tools", href="/tools", class_="btn block", **settings_attrs))
    tools.append(html.a("Settings", href="/app/settings", class_="btn block", **settings_attrs))

    return html.aside(
        html.div("nmanga ", html.span("web"), class_="brand"),
        html.div(
            html.span(str(props.user["name"])),
            html.button("Out", type="button", class_="btn tiny", hx_post="/logout", hx_swap="none"),
            class_="who",
        ),
        *tools,
        html.nav(*links, class_="ws-list"),
        html.div(class_="spacer"),
        html.small(f"v{__version__}", class_="muted"),
        class_="sidebar",
    )


def app_shell(props: AppProps) -> ComponentType:
    return html.div(
        _sidebar(props),
        html.main(
            props.body,
            html.div(id="modal"),
            class_="main",
        ),
        id="app",
        class_="app",
    )


def app_page(props: AppProps) -> Component:
    return base_page("nmanga web", app_shell(props))


# MARK: Pages


@dataclass(frozen=True, slots=True)
class BrowseProps:
    path: Path
    entries: list[Path]
    field: str
    error: str | None = None


def folder_browser(props: BrowseProps) -> ComponentType:
    """A server-side directory list; the browser cannot hand us a path by itself."""

    def use_button(path: Path, label: str) -> ComponentType:
        return html.button(
            label,
            type="button",
            class_="btn tiny folder-use",
            data_path=str(path),
            data_field=props.field,
        )

    parent = props.path.parent
    rows: list[ComponentType] = []
    if parent != props.path:
        rows.append(
            html.div(
                html.button(
                    "..",
                    type="button",
                    class_="browser-name",
                    hx_get=f"/app/browse?field={props.field}&path={parent}",
                    hx_target="#folder-picker",
                    hx_swap="innerHTML",
                ),
                use_button(parent, "Use"),
                class_="browser-row",
            )
        )
    for entry in props.entries:
        rows.append(
            html.div(
                html.button(
                    entry.name,
                    type="button",
                    class_="browser-name",
                    hx_get=f"/app/browse?field={props.field}&path={entry}",
                    hx_target="#folder-picker",
                    hx_swap="innerHTML",
                ),
                use_button(entry, "Use"),
                class_="browser-row",
            )
        )
    if not rows:
        rows.append(html.p("No subfolders here.", class_="muted"))

    return html.div(
        html.div(
            html.span(str(props.path), class_="browser-path"),
            use_button(props.path, "Use this folder"),
            class_="browser-head",
        ),
        html.p(props.error, class_="error") if props.error else None,
        html.div(*rows, class_="browser-list"),
        class_="browser",
    )


@dataclass(frozen=True, slots=True)
class InputProps:
    workspace: sqlite3.Row
    config: dict[str, Any]
    volumes: list[tuple[str, int, int]]
    is_admin: bool
    error: str | None = None


def _path_row(label: str, name: str, value: str, *, workspace: str, disabled: bool) -> ComponentType:
    attrs = {"disabled": XBool.true} if disabled else {}
    return html.div(
        html.span(label, class_="row-label"),
        html.div(
            html.input_(type="text", name=name, value=value, class_="control", **attrs),
            html.button(
                "Browse",
                type="button",
                class_="btn tiny",
                hx_get=f"/app/browse?field={name}&path=",
                hx_target="#folder-picker",
                hx_swap="innerHTML",
            )
            if not disabled
            else None,
            class_="row-control",
        ),
        class_="input-row",
    )


def input_panel(props: InputProps) -> ComponentType:
    ws_id = str(props.workspace["id"])
    local = props.config.get("mode") == "local"
    editable = props.is_admin
    disabled = not editable
    modes = html.select(
        html.option("Uploaded pages", value="upload", selected=XBool.true if not local else XBool.false),
        html.option(
            "Local folders",
            value="local",
            selected=XBool.true if local else XBool.false,
            disabled=XBool.false if editable else XBool.true,
        ),
        name="mode",
        class_="control",
    )

    rows: list[ComponentType] = [
        html.input_(type="hidden", name="ws", value=ws_id),
        html.div(html.span("Source", class_="row-label"), modes, class_="input-row"),
        _path_row("Input folder", "path", str(props.config.get("path") or ""), workspace=ws_id, disabled=disabled),
        _path_row("Output folder", "output", str(props.config.get("output") or ""), workspace=ws_id, disabled=disabled),
        html.div(
            html.span("Recursive", class_="row-label"),
            html.label(
                html.input_(
                    type="checkbox",
                    name="recursive",
                    **({"checked": XBool.true} if props.config.get("recursive") else {}),
                ),
                html.span("Treat each subfolder as its own volume"),
                class_="check-line",
            ),
            class_="input-row",
        ),
        html.div(
            html.span("This computer", class_="row-label"),
            html.div(
                html.label("Choose folder…", for_="local-folder", class_="btn tiny"),
                html.input_(
                    id="local-folder",
                    type="file",
                    multiple=XBool.true,
                    webkitdirectory="true",
                    hidden=XBool.true,
                    data_ws=ws_id,
                ),
                html.span("copies the folder into this workspace", class_="muted hint"),
                class_="row-control",
            ),
            class_="input-row",
        ),
        html.div(
            html.button("Save", type="submit", class_="btn primary"),
            class_="input-row input-actions",
        ),
    ]

    body: list[ComponentType] = [
        html.form(
            *rows,
            html.p(props.error, class_="error") if props.error else None,
            html.div(id="folder-picker", class_="folder-picker"),
            class_="input-form",
            hx_post=f"/app/ws/{ws_id}/input",
            hx_target="#input-panel",
            hx_swap="outerHTML",
        )
    ]
    if local:
        if not props.config.get("output"):
            body.append(html.p("Set an output folder before running.", class_="error"))
        if props.volumes:
            rows = [
                html.tr(
                    html.td(name or "(the folder itself)"),
                    html.td(str(pages), class_="num"),
                    html.td(str(out), class_="num"),
                )
                for name, pages, out in props.volumes
            ]
            body.append(
                html.table(
                    html.thead(html.tr(html.th("Volume"), html.th("In"), html.th("Out"))),
                    html.tbody(*rows),
                    class_="volumes",
                )
            )
        else:
            body.append(html.p("No pages found in the input folder.", class_="muted"))
    else:
        body.append(html.p("Pages are read from this workspace's uploads.", class_="muted"))
    if not editable:
        body.append(html.p("Only an admin can use local folders.", class_="muted"))

    return html.section(
        html.div(html.h2("Input"), class_="panel-head"),
        *body,
        id="input-panel",
        class_="panel",
    )


@dataclass(frozen=True, slots=True)
class PagesProps:
    workspace: sqlite3.Row
    kind: str
    pages: list[dict[str, Any]]
    error: str | None = None
    volume: str = ""
    volumes: tuple[str, ...] = ()
    step: str = ""
    steps: tuple[tuple[str, str], ...] = ()


def pages_fragment(props: PagesProps) -> ComponentType:
    ws_id = str(props.workspace["id"])
    base = {"kind": props.kind, "volume": props.volume, "step": props.step}
    query = urlencode(base)
    cards: list[ComponentType] = []
    for page in props.pages:
        params = urlencode({**base, "page": page["id"], "before": page.get("before") or ""})
        thumb = urlencode({**base, "page": page["id"], "size": 256})
        common = {
            "hx_target": "#pages-panel",
            "hx_swap": "outerHTML",
            "class_": "page-edit",
        }
        fields = (
            html.input_(type="hidden", name="page", value=page["id"]),
            html.input_(type="hidden", name="kind", value=props.kind),
            html.input_(type="hidden", name="volume", value=props.volume),
            html.input_(type="hidden", name="step", value=props.step),
        )
        cards.append(
            html.div(
                html.button(
                    html.img(src=f"/app/ws/{ws_id}/thumb?{thumb}", alt=page["name"]),
                    html.span(page["name"]),
                    type="button",
                    class_="page",
                    hx_get=f"/app/ws/{ws_id}/preview?{params}",
                    hx_target="#modal",
                    hx_swap="innerHTML",
                ),
                html.div(
                    html.form(
                        *fields,
                        html.input_(type="hidden", name="direction", value="up"),
                        html.button("\u2191", type="submit", class_="drop", title="Move earlier"),
                        hx_post=f"/app/ws/{ws_id}/pages/move",
                        **common,
                    ),
                    html.form(
                        *fields,
                        html.input_(type="hidden", name="direction", value="down"),
                        html.button("\u2193", type="submit", class_="drop", title="Move later"),
                        hx_post=f"/app/ws/{ws_id}/pages/move",
                        **common,
                    ),
                    html.form(
                        *fields,
                        html.button("\u270e", type="submit", class_="drop", title="Rename"),
                        hx_post=f"/app/ws/{ws_id}/pages/rename",
                        hx_prompt="New name for this page",
                        **common,
                    ),
                    html.form(
                        *fields,
                        html.button("\u00d7", type="submit", class_="drop", title="Delete"),
                        hx_post=f"/app/ws/{ws_id}/pages/delete",
                        hx_confirm="Delete this page?",
                        **common,
                    ),
                    class_="page-tools",
                ),
                class_="page-cell",
            )
        )
    if props.error:
        cards.append(html.p(props.error, class_="error"))
    elif not cards:
        cards.append(
            html.p(
                "Drop pages here, or use Upload." if props.kind == "upload" else "Run a pipeline to produce output.",
                class_="muted",
            )
        )
    return html.div(
        *cards,
        id="pages",
        class_="pages",
        hx_get=f"/app/ws/{ws_id}/pages?{query}",
        hx_trigger="pages-changed from:body",
        hx_swap="outerHTML",
    )


def pages_panel(props: PagesProps) -> ComponentType:
    ws_id = str(props.workspace["id"])
    # Input first, each step the last run kept in run order, and the output last.
    sources = [("upload", "Input")]
    sources.extend((f"step:{name}", label) for name, label in props.steps)
    sources.append(("output", "Output"))
    current_source = f"step:{props.step}" if props.kind == "step" else props.kind
    head: list[ComponentType] = [
        html.h2("Pages"),
        html.select(
            *[
                html.option(
                    label,
                    value=value,
                    selected=XBool.true if value == current_source else XBool.false,
                )
                for value, label in sources
            ],
            name="source",
            class_="source-select",
            hx_get=f"/app/ws/{ws_id}/pages-panel?volume={props.volume}",
            hx_target="#pages-panel",
            hx_swap="outerHTML",
        ),
    ]
    if props.volumes:
        head.append(
            html.select(
                *[
                    html.option(
                        name,
                        value=name,
                        selected=XBool.true if name == props.volume else XBool.false,
                    )
                    for name in props.volumes
                ],
                name="volume",
                class_="volume-select",
                hx_get=f"/app/ws/{ws_id}/pages-panel?kind={props.kind}&step={props.step}",
                hx_target="#pages-panel",
                hx_swap="outerHTML",
            )
        )
    return html.section(
        html.div(*head, class_="panel-head"),
        pages_fragment(props),
        id="pages-panel",
        class_="panel",
        data_upload=f"/app/ws/{ws_id}/upload",
    )


# MARK: Analysis


@dataclass(frozen=True, slots=True)
class AnalysisProps:
    workspace: sqlite3.Row
    kind: str
    rows: list[Any]
    color: bool
    folder: str = "upload"
    error: str | None = None
    volume: str = ""
    step: str = ""


def analysis_fragment(props: AnalysisProps) -> ComponentType:
    if props.error:
        body: ComponentType = html.p(props.error, class_="error")
    elif not props.kind:
        body = html.p("Pick a report for the current folder.", class_="muted")
    elif not props.rows:
        message = {
            "nongray": "Every page is grayscale.",
            "broken": "No broken pages.",
            "color": "No color pages.",
        }.get(props.kind, "No pages.")
        body = html.p(message, class_="muted")
    elif props.kind == "sizes":
        rows: list[ComponentType] = []
        for row in props.rows:
            rows.append(
                html.tr(
                    html.td(row["name"]),
                    html.td("—" if row.get("error") else f"{row['width']}\u00d7{row['height']}", class_="num"),
                    html.td(row.get("error") or row.get("mode", "—")),
                    html.td(str(row.get("bits") or "—"), class_="num"),
                    html.td(f"{row['bytes']:,}" if row.get("bytes") is not None else "—", class_="num"),
                )
            )
        body = html.table(
            html.thead(html.tr(html.th("Page"), html.th("Size"), html.th("Mode"), html.th("Bits"), html.th("Bytes"))),
            html.tbody(*rows),
        )
    else:
        body = html.ul(*[html.li(str(name)) for name in props.rows])
    return html.div(body, id="analysis", class_="analysis")


def analysis_panel(props: AnalysisProps) -> ComponentType:
    ws_id = str(props.workspace["id"])

    def url(kind: str) -> str:
        query = {"kind": kind, "folder": props.folder, "volume": props.volume, "step": props.step}
        return f"/app/ws/{ws_id}/analyze?" + urlencode(query)

    buttons: list[ComponentType] = []
    for kind, label in (("sizes", "Sizes"), ("nongray", "Non-gray"), ("broken", "Broken")):
        buttons.append(
            html.button(
                label,
                type="button",
                class_="btn tiny on" if props.kind == kind else "btn tiny",
                data_analysis=kind,
                hx_get=url(kind),
                hx_target="#analysis",
                hx_swap="outerHTML",
            )
        )
    buttons.append(
        html.button(
            "Color",
            type="button",
            class_="btn tiny on" if props.kind == "color" else "btn tiny",
            title="Classify pages with the goresan pack" if props.color else "Needs --color-model",
            data_analysis="color",
            hx_get=url("color"),
            hx_target="#analysis",
            hx_swap="outerHTML",
        )
    )
    return html.section(
        html.div(html.h2("Analyze"), html.span("Read-only", class_="muted"), class_="panel-head"),
        html.div(*buttons, class_="analysis-actions"),
        analysis_fragment(props),
        class_="panel analyze",
    )


# MARK: Pipeline


def resolve_prop(schema: dict[str, Any], prop: dict[str, Any]) -> dict[str, Any]:
    """Follow `$ref` through the schema's `$defs`."""

    seen = 0
    while isinstance(prop, dict) and "$ref" in prop and seen < 5:
        name = str(prop["$ref"]).rsplit("/", 1)[-1]
        target = schema.get("$defs", {}).get(name)
        if not isinstance(target, dict):
            break
        prop = target
        seen += 1
    return prop


def _type_of(prop: dict[str, Any]) -> str | None:
    value = prop.get("type")
    if isinstance(value, list):
        return next((item for item in value if item != "null"), None)
    return value


def _concrete(prop: dict[str, Any]) -> dict[str, Any]:
    if prop.get("type"):
        return prop
    typed = [v for v in prop.get("anyOf", []) if v.get("type") and v.get("type") != "null"]
    return {**prop, **typed[0]} if len(typed) == 1 else prop


def _is_json(prop: dict[str, Any]) -> bool:
    shape = _concrete(prop)
    return (
        "$ref" in prop
        or "$ref" in shape
        or _type_of(shape) in ("array", "object")
        or bool(prop.get("oneOf"))
        or (not _type_of(shape) and bool(prop.get("anyOf")))
    )


def _field(schema: dict[str, Any], key: str, prop: dict[str, Any], value: Any) -> ComponentType:
    resolved = resolve_prop(schema, prop)
    shape = _concrete(resolved)
    title = str(prop.get("title") or resolved.get("title") or shape.get("title") or key)
    type_name = _type_of(shape)
    input_component: Component
    choices = shape.get("enum") or prop.get("enum")
    if type_name == "boolean":
        # XBool.false still renders the attribute, so an unchecked box omits it entirely.
        input_component = html.input_(type="checkbox", name=key, **({"checked": XBool.true} if value else {}))
    elif isinstance(choices, list) and choices:
        input_component = html.select(
            *[
                html.option(
                    str(choice),
                    value=str(choice),
                    selected=XBool.true if str(value) == str(choice) else XBool.false,
                )
                for choice in choices
            ],
            name=key,
        )
    elif type_name in ("integer", "number"):
        number_attrs = {"step": "any"} if type_name == "number" else {}
        input_component = html.input_(
            type="number",
            name=key,
            value="" if value is None else str(value),
            **number_attrs,
        )
    elif _is_json(resolved):
        input_component = html.textarea(
            json.dumps(value, indent=2) if value is not None else "null",
            name=key,
            rows="3",
        )
    else:
        input_component = html.input_(type="text", name=key, value="" if value is None else str(value))
    return html.label(html.span(title, class_="field-name"), input_component, class_="field")


@dataclass(frozen=True, slots=True)
class GraphProps:
    workspace: sqlite3.Row
    catalog: list[dict[str, Any]]
    graph: dict[str, Any]
    positions: dict[str, tuple[int, int]]
    error: str | None = None


NODE_W = 260
NODE_H = 210
COL_W = NODE_W + 60
ROW_H = NODE_H + 40


def _port_label(op: dict[str, Any], port: int) -> str:
    ports = op.get("ports") or []
    if isinstance(ports, list) and port < len(ports):
        return str(ports[port])
    return f"out {port + 1}"


def _outputs(graph: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Every output port in the graph, as `(id:port, label)`."""

    options: list[tuple[str, str]] = [("source:0", "Input")]
    for node in graph.get("nodes", []):
        node_id = str(node.get("id"))
        kind = str(node.get("kind"))
        if kind in ("source", "output"):
            continue
        op = catalog.get(kind, {})
        for port in range(int(op.get("outputs", 1))):
            label = _port_label(op, port) if int(op.get("outputs", 1)) > 1 else "out"
            options.append((f"{node_id}:{port}", f"{op.get('title', kind)} · {label}"))
    return options


def _wired(graph: dict[str, Any], node_id: str, port: int) -> str:
    for edge in graph.get("edges", []):
        if edge.get("dst") == node_id and int(edge.get("dst_port", 0)) == port:
            return f"{edge.get('src')}:{int(edge.get('src_port', 0))}"
    return ""


def _label_for(options: list[tuple[str, str]], value: str) -> str:
    for option_value, label in options:
        if option_value == value:
            return label
    return ""


def _input_rows(
    ws_id: str,
    node: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    count: int,
) -> ComponentType:
    """One drop target per input port; a wire is dragged onto it."""

    node_id = str(node["id"])
    options = _outputs(graph, catalog)
    rows: list[ComponentType] = []
    for port in range(count):
        current = _wired(graph, node_id, port)
        label = _label_for(options, current) if current else "drop a wire"
        rows.append(
            html.div(
                html.span(label),
                html.button(
                    "\u00d7",
                    type="button",
                    class_="wire-detach",
                    title="Remove this wire",
                    hx_post=f"/app/ws/{ws_id}/pipeline/disconnect",
                    hx_vals=json.dumps({"dst": node_id, "dst_port": port}),
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                )
                if current
                else None,
                class_="port-drop wired" if current else "port-drop",
                data_dst=node_id,
                data_port=str(port),
            )
        )
    return html.div(*rows, class_="gnode-in")


def _node_card(
    ws_id: str,
    node: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    position: tuple[int, int],
) -> ComponentType:
    node_id = str(node.get("id"))
    kind = str(node.get("kind"))
    op = catalog.get(kind, {})
    x = node.get("x")
    y = node.get("y")
    left = int(x) if isinstance(x, (int, float)) else position[0] * COL_W + 16
    top = int(y) if isinstance(y, (int, float)) else position[1] * ROW_H + 16
    title = {"source": "Input", "output": "Output"}.get(kind, str(op.get("title") or kind))
    inputs = 0 if kind == "source" else (2 if int(op.get("inputs", 1)) == 2 else 1)
    outputs = 0 if kind == "output" else int(op.get("outputs", 1))

    head: list[ComponentType] = [
        html.span("\u283f", class_="grip", title="Drag to move"),
        html.strong(title),
    ]
    muted = bool(node.get("disabled"))
    if kind not in ("source", "output"):
        head.append(
            html.div(
                html.form(
                    html.input_(type="hidden", name="node", value=node_id),
                    html.input_(type="hidden", name="until", value=node_id),
                    html.button("\u25b6", type="submit", class_="drop", title="Run up to this node"),
                    class_="node-action",
                    hx_post=f"/app/ws/{ws_id}/run",
                    hx_target="#run",
                    hx_swap="outerHTML",
                ),
                html.form(
                    html.input_(type="hidden", name="node", value=node_id),
                    html.button(
                        "\u23f8" if muted else "\u25cb",
                        type="submit",
                        class_="drop" + (" on" if muted else ""),
                        title="Muted; run it again" if muted else "Mute this step",
                    ),
                    class_="node-action",
                    hx_post=f"/app/ws/{ws_id}/pipeline/toggle",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                html.form(
                    html.input_(type="hidden", name="node", value=node_id),
                    html.button("\u29c9", type="submit", class_="drop", title="Duplicate node"),
                    class_="node-action",
                    hx_post=f"/app/ws/{ws_id}/pipeline/duplicate",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                html.form(
                    html.input_(type="hidden", name="node", value=node_id),
                    html.button("\u00d7", type="submit", class_="drop", title="Remove node"),
                    class_="node-action",
                    hx_post=f"/app/ws/{ws_id}/pipeline/remove",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                class_="node-remove",
            )
        )

    parts: list[ComponentType] = [html.div(*head, class_="gnode-head")]
    if inputs:
        parts.append(_input_rows(ws_id, node, catalog, graph, inputs))

    if kind not in ("source", "output"):
        schema = op.get("schema", {})
        values = node.get("values", {})
        fields: list[ComponentType] = [html.input_(type="hidden", name="node", value=node_id)]
        for key, prop in schema.get("properties", {}).items():
            if key in ("kind", "conditions"):
                continue
            fields.append(_field(schema, key, prop, values.get(key, prop.get("default"))))
        parts.append(
            html.form(
                *fields,
                html.button("Save", type="submit", class_="btn tiny"),
                class_="gnode-body",
                hx_post=f"/app/ws/{ws_id}/pipeline/node",
                hx_target="#pipeline",
                hx_swap="outerHTML",
            )
        )

    if outputs:
        chips = [
            html.span(
                _port_label(op, port) if outputs > 1 else "out",
                class_="port-chip",
                data_port=str(port),
                title="Drag a wire from here",
            )
            for port in range(outputs)
        ]
        parts.append(html.div(*chips, class_="gnode-out"))

    return html.div(
        *parts,
        class_=f"gnode node-{kind}" + (" muted" if muted else ""),
        data_node=node_id,
        style=f"left:{left}px;top:{top}px",
    )


def pipeline_panel(props: GraphProps, run: ComponentType | None = None) -> ComponentType:
    ws_id = str(props.workspace["id"])
    catalog = {str(item["kind"]): item for item in props.catalog}
    nodes = props.graph.get("nodes", [])
    cards = [
        _node_card(ws_id, node, catalog, props.graph, props.positions.get(str(node.get("id")), (0, 0)))
        for node in nodes
    ]
    palette = [
        html.button(
            str(item["title"]),
            type="button",
            class_="chip",
            title=str(item.get("description") or item["kind"]),
            draggable="true",
            data_kind=str(item["kind"]),
            hx_post=f"/app/ws/{ws_id}/pipeline/add",
            hx_vals=json.dumps({"kind": item["kind"]}),
            hx_target="#pipeline",
            hx_swap="outerHTML",
        )
        for item in props.catalog
    ]
    return html.section(
        html.div(
            html.h2("Pipeline"),
            html.div(
                html.button("-", type="button", class_="btn tiny", id="graph-zoom-out", title="Zoom out"),
                html.span("100%", class_="muted", id="graph-zoom-label"),
                html.button("+", type="button", class_="btn tiny", id="graph-zoom-in", title="Zoom in"),
                html.button("Fit", type="button", class_="btn tiny", id="graph-fit", title="Fit the graph"),
                html.button(
                    "\u21b6",
                    type="submit",
                    class_="btn tiny",
                    title="Undo (ctrl+z)",
                    hx_post=f"/app/ws/{ws_id}/pipeline/undo",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                html.button(
                    "\u21b7",
                    type="submit",
                    class_="btn tiny",
                    title="Redo (ctrl+shift+z)",
                    hx_post=f"/app/ws/{ws_id}/pipeline/redo",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                html.a("Save", href=f"/app/ws/{ws_id}/pipeline/export", class_="btn tiny", title="Download the graph"),
                html.form(
                    html.input_(
                        type="file",
                        name="file",
                        accept="application/json,.json",
                        class_="graph-import",
                        onchange="this.form.requestSubmit()",
                        title="Load a graph file",
                    ),
                    hx_post=f"/app/ws/{ws_id}/pipeline/import",
                    hx_encoding="multipart/form-data",
                    hx_target="#pipeline",
                    hx_swap="outerHTML",
                ),
                html.span("drag empty space to pan · drag a node to move · drag a wire to connect", class_="muted"),
                class_="graph-tools",
            ),
            class_="panel-head",
        ),
        html.div(*palette, class_="palette"),
        html.div(
            html.div(
                html.svg(class_="graph-wires", id="graph-wires"),
                *cards,
                id="graph-world",
                class_="graph-world",
            ),
            id="graph-viewport",
            class_="graph-viewport",
            data_ws=ws_id,
        ),
        html.script(json.dumps(props.graph.get("edges", [])), type="application/json", id="graph-edges"),
        html.script(
            json.dumps({str(item["kind"]): str(item["title"]) for item in props.catalog}),
            type="application/json",
            id="op-titles",
        ),
        *_seq(html.p(props.error, class_="error") if props.error else None, run),
        id="pipeline",
        class_="panel",
        data_ws=ws_id,
    )


# MARK: Runs


@dataclass(frozen=True, slots=True)
class RunProps:
    workspace: sqlite3.Row
    run: sqlite3.Row | None
    events: list[dict[str, Any]]
    active: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RunProgress:
    """What the events say about where the run is, and what it has changed so far."""

    steps_done: int = 0
    steps_total: int = 0
    step_label: str = ""
    page_done: int = 0
    page_total: int = 0
    before: int = 0
    after: int = 0
    # (step, page, before, after): two steps touch the same pages, so a size only means something
    # next to the step that produced it.
    pages: tuple[tuple[str, str, int, int], ...] = ()

    @property
    def step_fraction(self) -> float:
        return self.steps_done / self.steps_total if self.steps_total else 0.0

    @property
    def page_fraction(self) -> float:
        return self.page_done / self.page_total if self.page_total else 0.0


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def step_title(kind: str) -> str:
    """The name a step goes by in the UI: the op's title, or the node name for source and output."""

    op = OPS_TABLE.table.get(kind)
    return op.title if op is not None else (kind or "step")


def _run_progress(events: list[dict[str, Any]]) -> RunProgress:
    steps_done = steps_total = 0
    step_label = ""
    page_done = page_total = 0
    before = after = 0
    pages: list[tuple[str, str, int, int]] = []
    for event in events:
        kind = event.get("type")
        if kind == "step":
            total = int(event.get("total") or 0)
            if total:
                steps_total = max(steps_total, total)
                steps_done = max(steps_done, int(event.get("index") or 0) + 1)
            step_label = step_title(str(event.get("kind") or step_label))
        elif kind == "progress":
            total = event.get("total")
            if isinstance(total, (int, float)) and total:
                page_total = int(total)
                page_done = int(event.get("completed") or 0)
        elif kind == "page":
            size_before = int(event.get("before") or 0)
            size_after = int(event.get("after") or 0)
            before += size_before
            after += size_after
            step = step_title(str(event.get("kind") or step_label))
            pages.append((step, str(event.get("name") or ""), size_before, size_after))
    return RunProgress(
        steps_done=steps_done,
        steps_total=steps_total,
        step_label=step_label,
        page_done=page_done,
        page_total=page_total,
        before=before,
        after=after,
        pages=tuple(pages[-12:]),
    )


def run_fragment(props: RunProps) -> ComponentType:
    ws_id = str(props.workspace["id"])
    if props.run is None:
        return html.div(
            *_seq(
                html.p(props.error, class_="error") if props.error else None,
                html.button(
                    "Run",
                    type="button",
                    class_="btn primary",
                    hx_post=f"/app/ws/{ws_id}/run",
                    hx_target="#run",
                    hx_swap="outerHTML",
                ),
                html.span("Idle", class_="muted"),
            ),
            id="run",
            class_="run-bar",
        )

    run_id = str(props.run["id"])
    state = str(props.run["state"])
    log_lines: list[ComponentType] = []
    progress = _run_progress(props.events)
    for event in props.events[-80:]:
        kind = event.get("type")
        if kind == "log":
            level = str(event.get("level", "log"))
            log_lines.append(
                html.span(
                    f"[{level}] {event.get('message', '')}\n",
                    class_="err" if level == "error" else ("warn" if level == "warning" else ""),
                )
            )
        elif kind == "step":
            index = event.get("index", 0) + 1
            total = event.get("total", 0)
            step = step_title(str(event.get("kind") or ""))
            log_lines.append(html.span(f"[log] {index}/{total} {step} {event.get('state')}\n"))
        elif kind == "error":
            log_lines.append(html.span(f"[error] {event.get('message', '')}\n", class_="err"))

    # Live updates come from the socket; this fragment is the first paint and the final word.
    attrs: dict[str, Any] = {}

    # A run replaces the output folder, so another run never needs a reset first.
    bar: list[ComponentType] = [
        html.span(state, class_="muted"),
        html.button(
            "Cancel",
            type="button",
            class_="btn danger",
            hx_post=f"/app/runs/{run_id}/cancel",
            hx_target="#run",
            hx_swap="outerHTML",
        )
        if props.active
        else html.button(
            "Run again",
            type="button",
            class_="btn primary",
            hx_post=f"/app/ws/{ws_id}/run",
            hx_target="#run",
            hx_swap="outerHTML",
        ),
        html.button(
            "Reset",
            type="button",
            class_="btn",
            title="Clear the run log and the output folder",
            hx_post=f"/app/ws/{ws_id}/reset",
            hx_target="#run",
            hx_swap="outerHTML",
            hx_confirm="Clear the run result and the output folder?",
        ),
    ]
    gauges: list[ComponentType] = []
    if progress.steps_total:
        gauges.append(
            html.div(
                html.span(
                    f"{progress.steps_done}/{progress.steps_total} steps"
                    + (f" \u00b7 {progress.step_label}" if progress.step_label else ""),
                    class_="gauge-label",
                ),
                html.div(html.span(style=f"width: {progress.step_fraction * 100:.0f}%"), class_="gauge"),
                class_="gauge-row",
            )
        )
    if progress.page_total:
        gauges.append(
            html.div(
                html.span(f"{progress.page_done}/{progress.page_total} pages", class_="gauge-label"),
                html.div(html.span(style=f"width: {progress.page_fraction * 100:.0f}%"), class_="gauge"),
                class_="gauge-row",
            )
        )
    if progress.before:
        # Same sign as the rows below: negative is smaller than it came in.
        percent = (progress.after - progress.before) / progress.before * 100
        gauges.append(
            html.div(
                html.span(
                    f"{_format_bytes(progress.before)} \u2192 {_format_bytes(progress.after)} ({percent:+.1f}%)",
                    class_="gauge-label",
                ),
                class_="gauge-row totals",
            )
        )
    stats: ComponentType = None
    if progress.pages:
        rows: list[ComponentType] = []
        previous = ""
        for step, name, size_before, size_after in progress.pages:
            if step != previous:
                previous = step
                rows.append(html.tr(html.td(step, colspan="4"), class_="stat-step"))
            rows.append(
                html.tr(
                    html.td(name, class_="stat-name"),
                    html.td(_format_bytes(size_before), class_="muted"),
                    html.td(_format_bytes(size_after)),
                    html.td(
                        f"{(size_after - size_before) / size_before * 100:+.1f}%" if size_before else "\u2014",
                        class_="muted",
                    ),
                )
            )
        stats = html.table(
            html.thead(html.tr(html.th("Page"), html.th("Before"), html.th("After"), html.th(""))),
            html.tbody(*rows),
            class_="stat-table",
        )
    return html.div(
        html.p(props.error, class_="error") if props.error else None,
        html.div(*_seq(*bar), class_="run-bar"),
        html.div(*gauges, class_="run-gauges") if gauges else None,
        stats,
        html.pre(*log_lines, class_="log"),
        id="run",
        **attrs,
    )


# MARK: Settings


@dataclass(frozen=True, slots=True)
class SettingsProps:
    settings: WebSettings
    error: str | None = None
    saved: bool = False


def settings_panel(props: SettingsProps) -> ComponentType:
    settings = props.settings
    return html.section(
        html.form(
            html.div(
                html.h2("Server settings"),
                html.p("Admin only · saved to settings.json", class_="muted"),
                class_="panel-head",
            ),
            html.label(
                html.span("Color model (.mclrpack)", class_="field-name"),
                html.input_(
                    id="set-color-model",
                    name="color_model",
                    type="text",
                    value=str(settings.color_model) if settings.color_model else "",
                    placeholder="/path/to/pack.mclrpack",
                ),
                html.small("Leave empty to disable the Color report.", class_="muted"),
                class_="field",
            ),
            html.label(
                html.span("Fast color algorithm", class_="field-name"),
                html.input_(
                    type="checkbox", name="color_fast", checked=XBool.true if settings.color_fast else XBool.false
                ),
                class_="field",
            ),
            html.label(
                html.span("Color threads", class_="field-name"),
                html.input_(type="number", name="color_threads", min="1", max="64", value=str(settings.color_threads)),
                class_="field",
            ),
            html.label(
                html.span("Storage per user (GB)", class_="field-name"),
                html.input_(
                    type="number",
                    name="max_storage_gb",
                    min="0",
                    step="0.1",
                    value=str(settings.max_storage_bytes / 1_000_000_000),
                ),
                class_="field",
            ),
            html.label(
                html.span("Workspaces per user", class_="field-name"),
                html.input_(type="number", name="max_workspaces", min="0", value=str(settings.max_workspaces)),
                class_="field",
            ),
            html.label(
                html.span("Idle TTL (hours)", class_="field-name"),
                html.input_(type="number", name="ttl_hours", min="0", step="1", value=str(settings.ttl_seconds / 3600)),
                class_="field",
            ),
            html.p(
                "Saved to settings.json and applied immediately. 0 disables a limit; "
                "proxy and cookie flags stay on the CLI.",
                class_="muted",
            ),
            *_seq(
                html.p(props.error, class_="error") if props.error else None,
                html.p("Saved.", class_="muted") if props.saved else None,
            ),
            html.button("Save", type="submit", class_="btn primary"),
            class_="settings-form",
            hx_post="/app/settings",
            hx_target="#settings",
            hx_swap="outerHTML",
        ),
        id="settings",
        class_="panel settings-panel",
    )


# MARK: Tools


@dataclass(frozen=True, slots=True)
class ToolRow:
    index: int
    page_id: str
    name: str
    starts: bool = False


def tools_index() -> ComponentType:
    cards = [
        html.a(html.strong(title), html.span(text, class_="muted"), href=href, class_="tool-card")
        for href, title, text in (
            ("/tools/release", "Release", "Name a folder's pages, publish them under those names, tag or strip."),
            ("/tools/chapters", "Chapters", "Mark where chapters start and split the folder into one per chapter."),
            ("/tools/epub", "EPUB", "Render an EPUB into pages, or diff two EPUBs."),
            ("/tools/pdf", "PDF", "Widen the spreads a PDF was cropped down to."),
        )
    ]
    return html.div(
        html.div(html.h2("Tools"), html.span("one folder at a time", class_="muted"), class_="panel-head"),
        html.div(*cards, class_="tool-grid"),
        html.div(id="folder-picker"),
        class_="panel tools-panel",
    )


def _tool_head(section: str) -> ComponentType:
    return html.div(html.h2(section), html.a("\u2190 Tools", href="/tools", class_="btn tiny"), class_="panel-head")


def _tool_input(label: str, name: str, value: str, placeholder: str = "", *, browse: bool = False) -> ComponentType:
    field = html.input_(
        type="text",
        name=name,
        value=value,
        placeholder=placeholder,
        id=f"tool-{name}",
        class_="control",
    )
    if browse:
        return html.div(
            html.label(label, for_=f"tool-{name}"),
            html.div(
                field,
                html.button(
                    "Browse",
                    type="button",
                    class_="btn tiny",
                    hx_get=f"/app/browse?field={name}&path={value}",
                    hx_target="#folder-picker",
                    hx_swap="innerHTML",
                ),
                class_="tool-pick",
            ),
            class_="input-row",
        )
    return html.div(html.label(label, for_=f"tool-{name}"), field, class_="input-row")


def _tool_table(rows: tuple[ToolRow, ...]) -> ComponentType:
    body = [html.tr(html.td(f"{row.index:02d}", class_="muted"), html.td(row.name)) for row in rows[:80]]
    return html.table(html.thead(html.tr(html.th(""), html.th("Pages"))), html.tbody(*body))


def release_tool_panel(
    values: dict[str, str], rows: tuple[tuple[str, str, str], ...] = (), *, message: str = "", error: str = ""
) -> ComponentType:
    preview: ComponentType = (
        html.table(
            html.thead(html.tr(html.th("Now"), html.th("Becomes"), html.th(""))),
            html.tbody(*[
                html.tr(html.td(old, class_="muted"), html.td(new), html.td(problem, class_="error"))
                for old, new, problem in rows
            ]),
        )
        if rows
        else None
    )
    return html.div(
        _tool_head("Release"),
        html.form(
            _tool_input("Folder", "folder", values.get("folder", ""), browse=True, placeholder="/path/to/pages"),
            _tool_input("Publish into", "target", values.get("target", ""), browse=True, placeholder="/path/to/output"),
            _tool_input("Series", "series", values.get("series", ""), "Manga Title"),
            _tool_input("Title", "title", values.get("title", ""), "Optional subtitle"),
            _tool_input("Volume", "volume", values.get("volume", ""), "1"),
            _tool_input("Chapter", "chapter", values.get("chapter", ""), "1"),
            _tool_input("Tags", "tags", values.get("tags", ""), "comma separated"),
            _tool_input("Email", "email", values.get("email", ""), "credit@example.com"),
            _tool_input(
                "Name template", "template", values.get("template", ""), "{series} v{volume:02d} - p{page:03d}"
            ),
            html.div(
                html.button("Preview names", type="submit", name="action", value="preview", class_="btn primary"),
                html.button("Apply names", type="submit", name="action", value="apply", class_="btn"),
                html.button("Publish files", type="submit", name="action", value="publish", class_="btn"),
                html.button("Tag pages", type="submit", name="action", value="tag", class_="btn"),
                html.button("Strip metadata", type="submit", name="action", value="strip", class_="btn"),
                class_="row release-actions",
            ),
            class_="tool-form",
            hx_post="/tools/release",
            hx_target="#tool",
            hx_swap="outerHTML",
        ),
        html.p(message, class_="ok") if message else None,
        html.p(error, class_="error") if error else None,
        preview,
        html.div(id="folder-picker"),
        id="tool",
        class_="panel tools-panel",
    )


def chapters_tool_panel(
    rows: tuple[ToolRow, ...],
    marks: tuple[int, ...],
    values: dict[str, str],
    *,
    message: str = "",
    error: str = "",
) -> ComponentType:
    numbers = {mark: number for number, mark in enumerate(marks, start=1)}
    items: list[ComponentType] = []
    for position, row in enumerate(rows, start=1):
        thumb = urlencode({"path": values.get("folder", ""), "page": row.page_id, "size": 128})
        if position > 1:
            # The gap between two pages is where a chapter boundary lives, so it is a control.
            items.append(
                html.button(
                    html.span("\u2502", class_="break-mark"),
                    type="submit",
                    name="action",
                    value=f"toggle:{position}",
                    class_="chapter-break" + (" on" if row.starts else ""),
                    title="End the chapter before this page" if row.starts else "Start a chapter at this page",
                )
            )
        items.append(
            html.div(
                html.span(f"{row.index:02d}", class_="chapter-index"),
                html.img(src=f"/tools/thumb?{thumb}", alt=row.name, loading="lazy"),
                html.span(row.name, class_="chapter-name"),
                html.span(f"Chapter {numbers[row.index]:02d}", class_="chapter-badge")
                if row.starts and row.index in numbers
                else None,
                class_="chapter-card" + (" starts" if row.starts else ""),
                title=row.name,
            )
        )
    summary = ", ".join(f"{number}: {first}\u2013{last}" for number, first, last in _ranges(marks, len(rows)))
    return html.div(
        _tool_head("Chapters"),
        html.form(
            _tool_input("Folder", "folder", values.get("folder", ""), "/path/to/pages", browse=True),
            _tool_input("Split into", "target", values.get("target", ""), "/path/to/chapters", browse=True),
            html.input_(type="hidden", name="marks", value=",".join(str(mark) for mark in marks)),
            html.div(
                html.button("Load pages", type="submit", name="action", value="load", class_="btn"),
                html.button(
                    "Suggest starts",
                    type="submit",
                    name="action",
                    value="suggest",
                    class_="btn",
                    title="Guess the boundaries from the page numbers",
                ),
                html.button("Split into folders", type="submit", name="action", value="split", class_="btn primary"),
                html.button("Clear marks", type="submit", name="action", value="clear", class_="btn"),
                html.span(summary or "click between two pages to start a chapter", class_="muted chapter-summary"),
                class_="row chapter-actions",
            ),
            html.p(message, class_="ok") if message else None,
            html.p(error, class_="error") if error else None,
            html.div(*items, class_="chapter-strip"),
            class_="tool-form",
            hx_post="/tools/chapters",
            hx_target="#tool",
            hx_swap="outerHTML",
        ),
        html.div(id="folder-picker"),
        id="tool",
        class_="panel tools-panel",
    )


def _ranges(marks: tuple[int, ...], total: int) -> list[tuple[int, int, int]]:
    starts = sorted({mark for mark in marks if 1 <= mark <= max(total, 1)} | {1}) if total else []
    ranges: list[tuple[int, int, int]] = []
    for number, first in enumerate(starts, start=1):
        last = starts[number] - 1 if number < len(starts) else total
        ranges.append((number, first, last))
    return ranges


def epub_tool_panel(
    values: dict[str, str], rows: tuple[tuple[str, str, str], ...] = (), *, message: str = "", error: str = ""
) -> ComponentType:
    detail: ComponentType = (
        html.table(
            html.thead(html.tr(html.th(""), html.th("Entry"), html.th("Change"))),
            html.tbody(*[
                html.tr(html.td(kind, class_="muted"), html.td(name), html.td(change))
                for kind, name, change in rows[:80]
            ]),
        )
        if rows
        else None
    )
    return html.div(
        _tool_head("EPUB"),
        html.form(
            _tool_input("EPUB", "epub", values.get("epub", ""), browse=True, placeholder="/path/to/book.epub"),
            _tool_input(
                "Render or extract into",
                "target",
                values.get("target", ""),
                "/path/to/pages",
                browse=True,
            ),
            html.div(
                html.button("Render pages", type="submit", name="action", value="render", class_="btn primary"),
                html.button(
                    "Extract",
                    type="submit",
                    name="action",
                    value="extract",
                    class_="btn",
                    title="Unpack the book into the folder above",
                ),
                class_="row",
            ),
            class_="tool-form",
            hx_post="/tools/epub",
            hx_target="#tool",
            hx_swap="outerHTML",
        ),
        html.form(
            _tool_input("Old EPUB", "old", values.get("old", ""), browse=True, placeholder="/path/to/old.epub"),
            _tool_input("New EPUB", "new", values.get("new", ""), browse=True, placeholder="/path/to/new.epub"),
            html.div(
                html.button("Diff", type="submit", name="action", value="diff", class_="btn"),
                html.label(html.input_(type="checkbox", name="strict"), " count metadata"),
                class_="row",
            ),
            class_="tool-form",
            hx_post="/tools/epub",
            hx_target="#tool",
            hx_swap="outerHTML",
        ),
        html.p(message, class_="ok") if message else None,
        html.p(error, class_="error") if error else None,
        detail,
        html.div(id="folder-picker"),
        id="tool",
        class_="panel tools-panel",
    )


def pdf_tool_panel(values: dict[str, str], *, message: str = "", error: str = "") -> ComponentType:
    return html.div(
        _tool_head("PDF"),
        html.form(
            _tool_input("PDF", "pdf", values.get("pdf", ""), browse=True, placeholder="/path/to/book.pdf"),
            _tool_input(
                "Fixed copy", "pdf_target", values.get("pdf_target", ""), browse=True, placeholder="/path/to/fixed.pdf"
            ),
            html.div(
                html.button("Widen cropped spreads", type="submit", name="action", value="pdf", class_="btn primary"),
                class_="row",
            ),
            class_="tool-form",
            hx_post="/tools/pdf",
            hx_target="#tool",
            hx_swap="outerHTML",
        ),
        html.p(message, class_="ok") if message else None,
        html.p(error, class_="error") if error else None,
        html.div(id="folder-picker"),
        id="tool",
        class_="panel tools-panel",
    )


# MARK: History


@dataclass(frozen=True, slots=True)
class RunRow:
    run_id: str
    state: str
    when: str
    until: str
    steps: str


@dataclass(frozen=True, slots=True)
class HistoryProps:
    workspace: sqlite3.Row
    rows: tuple[RunRow, ...] = ()
    run_id: str = ""
    log: str = ""
    message: str = ""


def history_panel(props: HistoryProps) -> ComponentType:
    ws_id = str(props.workspace["id"])
    rows: list[ComponentType] = []
    for row in props.rows:
        rows.append(
            html.tr(
                html.td(row.when),
                html.td(row.state),
                html.td(row.steps or "\u2014"),
                html.td(row.until or "the whole graph"),
                html.td(
                    html.div(
                        html.a("Log", href=f"/app/ws/{ws_id}/history?run={row.run_id}", class_="btn tiny"),
                        html.form(
                            html.input_(type="hidden", name="run", value=row.run_id),
                            html.button("Reuse graph", type="submit", class_="btn tiny"),
                            hx_post=f"/app/ws/{ws_id}/history/reuse",
                            hx_target="#history",
                            hx_swap="outerHTML",
                        ),
                        class_="row",
                    )
                ),
            )
        )
    detail: ComponentType = (
        html.pre(props.log, class_="log") if props.run_id and props.log else html.p("", class_="muted")
    )
    return html.div(
        html.div(html.h2("Run history"), html.span("graph and log only", class_="muted"), class_="panel-head"),
        html.p(
            "Step images and outputs are cleared between runs; a past run keeps its graph and its log.",
            class_="muted",
        ),
        html.p(props.message, class_="ok") if props.message else None,
        html.table(
            html.thead(html.tr(html.th("When"), html.th("State"), html.th("Steps"), html.th("Ran to"), html.th(""))),
            html.tbody(*rows),
        )
        if rows
        else html.p("No runs yet.", class_="muted"),
        detail,
        id="history",
        class_="panel history-panel",
    )


# MARK: Preview


@dataclass(frozen=True, slots=True)
class PreviewProps:
    workspace: sqlite3.Row
    kind: str
    page: str
    before: str | None
    volume: str = ""
    step: str = ""
    previous: str = ""
    following: str = ""
    sources: tuple[tuple[str, str, bool], ...] = ()
    label: str = ""
    strip: tuple[tuple[str, str, str, bool], ...] = ()


def preview_modal(props: PreviewProps) -> ComponentType:
    return html.div(
        html.div(
            html.div(
                html.button("\u2212", type="button", class_="btn tiny", id="preview-zoom-out", title="Zoom out (-)"),
                html.span("100%", id="preview-zoom", class_="preview-zoom"),
                html.button("+", type="button", class_="btn tiny", id="preview-zoom-in", title="Zoom in (+)"),
                html.button(
                    "Fit",
                    html.kbd("0", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-fit",
                    title="Fit the page and reset pan (0)",
                ),
                html.button(
                    html.span("1:1", class_="preview-label"),
                    html.kbd("1", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-actual",
                    title="Show actual pixels (1)",
                ),
                html.button(
                    html.span("Compare", class_="preview-label"),
                    html.kbd("C", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-compare",
                    title="Wipe between the two pages (C)",
                ),
                html.button(
                    html.span("Input", class_="preview-label"),
                    html.kbd("S", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-swap",
                    title="Show the input page (S)",
                ),
                html.button(
                    "Centre",
                    html.kbd("\u21e7C", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-centre",
                    title="Move the line to the middle of the view (Shift+C)",
                ),
                html.div(
                    *[
                        html.a(
                            label,
                            href=url,
                            class_="preview-source on" if active else "preview-source",
                            data_url=url,
                            title=f"Jump to {label}",
                        )
                        for label, url, active in props.sources
                    ],
                    id="preview-sources",
                    class_="preview-sources",
                )
                if props.sources
                else None,
                html.button(
                    "\u2039",
                    type="button",
                    class_="btn tiny",
                    id="preview-previous",
                    title="Previous page ([)",
                    disabled=XBool.true if not props.previous else XBool.false,
                ),
                html.button(
                    "\u203a",
                    type="button",
                    class_="btn tiny",
                    id="preview-next",
                    title="Next page (])",
                    disabled=XBool.true if not props.following else XBool.false,
                ),
                html.button(
                    "Close",
                    html.kbd("Esc", class_="key"),
                    type="button",
                    class_="btn tiny",
                    id="preview-close",
                    title="Close (Esc)",
                ),
                class_="preview-tools",
            ),
            class_="preview-bar",
        ),
        html.div(
            html.div(
                html.div(html.canvas(), id="pane-after", class_="preview-pane after"),
                html.div(html.canvas(), id="pane-before", class_="preview-pane before"),
                html.div(
                    html.div(class_="preview-wiper-grip"),
                    id="preview-wiper",
                    class_="preview-wiper",
                    hidden=XBool.true,
                    title="Drag to move the comparison line",
                ),
                id="preview-content",
                class_="preview-content",
            ),
            id="preview-stage",
            class_="preview-stage",
        ),
        html.div(html.strong(props.label or props.page), class_="preview-title"),
        html.div(
            *[
                html.a(
                    html.img(src=thumb, alt=name, loading="lazy"),
                    html.span(f"{index:02d}", class_="strip-index"),
                    href=url,
                    class_="strip-page on" if current else "strip-page",
                    data_url=url,
                    title=name,
                )
                for index, (name, thumb, url, current) in enumerate(props.strip, start=1)
            ],
            class_="preview-strip",
        )
        if props.strip
        else None,
        id="preview",
        class_="preview",
        data_workspace=str(props.workspace["id"]),
        data_kind=props.kind,
        data_page=props.page,
        data_label=props.label or props.page,
        data_before=props.before or "",
        data_volume=props.volume,
        data_step=props.step,
        data_previous=props.previous,
        data_next=props.following,
    )
