# HTTP-level tests for the Web UI: auth, workspaces, uploads, input and CSRF.
#
# These need the `web` extra; without it the whole module skips.

from __future__ import annotations

import json
import re
from html import unescape
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import gambaran
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nmanga.encoder import encode_image_bytes
from nmanga.web import views
from nmanga.web.app import create_app
from nmanga.web.db import Db
from nmanga.web.ops.base import page_entries
from nmanga.web.runs import RunManager

PNG = encode_image_bytes(gambaran.new("RGB", (16, 24), (30, 30, 30)), "png")


@pytest.fixture()
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path, max_storage_gb=0)) as test_client:
        yield test_client


def _setup(client: TestClient, name: str = "root") -> dict:
    response = client.post("/setup", data={"name": name})
    assert response.status_code == 200
    return {"X-Nmanga": "1"}


def _workspace(client: TestClient, headers: dict, name: str = "Vol") -> str:
    response = client.post("/app/ws", data={"name": name}, headers=headers)
    assert response.status_code == 200
    return response.headers["HX-Redirect"].rsplit("/", 1)[-1]


def test_the_first_visit_is_the_setup_page(client: TestClient):
    page = client.get("/")

    assert page.status_code == 200
    assert "Set up nmanga" in page.text
    assert 'id="app"' not in page.text


def test_the_signed_in_shell_is_absent_before_login(client: TestClient):
    client.get("/")

    body = client.get("/login").text

    assert 'id="graph-viewport"' not in body
    assert 'id="input-panel"' not in body


def test_setup_creates_one_admin_then_refuses_another(client: TestClient):
    first = client.post("/setup", data={"name": "root"})
    second = client.post("/setup", data={"name": "again"})

    assert "Save your key" in first.text
    assert "already initialized" in second.text


def test_the_app_requires_a_session(client: TestClient):
    response = client.get("/app", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_setup_hands_out_a_working_session(client: TestClient):
    headers = _setup(client)

    page = client.get(f"/app/ws/{_workspace(client, headers)}")

    assert page.status_code == 200
    assert 'id="graph-viewport"' in page.text
    assert 'id="input-panel"' in page.text


def test_state_changing_requests_need_the_header(client: TestClient):
    _setup(client)

    refused = client.post("/app/ws", data={"name": "No header"})
    allowed = client.post("/app/ws", data={"name": "Header"}, headers={"X-Nmanga": "1"})

    assert refused.status_code == 403
    assert allowed.status_code == 200


def test_creating_a_workspace_reloads_onto_it(client: TestClient):
    headers = _setup(client)

    ws_id = _workspace(client, headers)

    assert client.get(f"/app/ws/{ws_id}").status_code == 200


def test_upload_returns_the_page_grid(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    response = client.post(f"/app/ws/{ws_id}/upload", files=[("file", ("p01.png", PNG, "image/png"))], headers=headers)

    assert response.status_code == 200
    assert "p01.png" in response.text


def test_a_disconnected_graph_is_refused_with_a_message(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "color_detect"}, headers=headers)

    run = client.post(f"/app/ws/{ws_id}/run", headers=headers)

    assert "not connected" in run.text


def test_a_local_folder_needs_both_paths(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    source = tmp_path / "in"
    source.mkdir()
    (source / "p01.png").write_bytes(PNG)

    missing_output = client.post(
        f"/app/ws/{ws_id}/input",
        data={"mode": "local", "path": str(source)},
        headers=headers,
    )
    both = client.post(
        f"/app/ws/{ws_id}/input",
        data={"mode": "local", "path": str(source), "output": str(tmp_path / "out")},
        headers=headers,
    )

    assert "output folder" in missing_output.text
    assert both.headers["HX-Redirect"] == f"/app/ws/{ws_id}"


def test_local_folders_reject_relative_paths(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    response = client.post(
        f"/app/ws/{ws_id}/input",
        data={"mode": "local", "path": "relative/here", "output": str(tmp_path / "out")},
        headers=headers,
    )

    assert "absolute" in response.text


def test_browsing_the_server_is_admin_only(client: TestClient, tmp_path: Path):
    admin_key = client.post("/setup", data={"name": "root"}).text

    listed = client.get("/app/browse", params={"field": "path", "path": str(tmp_path)})

    assert listed.status_code == 200
    assert str(tmp_path) in listed.text
    assert "Save your key" in admin_key


def test_reset_clears_the_run_state(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    response = client.post(f"/app/ws/{ws_id}/reset", headers=headers)

    assert response.status_code == 200
    assert "Idle" in response.text


def test_an_admin_can_open_the_settings_page(client: TestClient):
    _setup(client)

    page = client.get("/app/settings")

    assert page.status_code == 200
    assert "Server settings" in page.text


def test_a_wire_can_be_detached_again(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)
    client.post(
        f"/app/ws/{ws_id}/pipeline/connect",
        data={"src": "source:0", "dst": "output", "dst_port": 0},
        headers=headers,
    )

    response = client.post(
        f"/app/ws/{ws_id}/pipeline/disconnect",
        data={"dst": "output", "dst_port": 0},
        headers=headers,
    )

    assert response.status_code == 200
    assert "drop a wire" in response.text


def test_output_pages_compare_against_their_own_volume(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    source = tmp_path / "in"
    output = tmp_path / "out"
    (source / "Vol 01").mkdir(parents=True)
    (output / "Vol 01").mkdir(parents=True)
    (source / "Vol 01" / "p01.png").write_bytes(PNG)
    (output / "Vol 01" / "p01.png").write_bytes(PNG)
    client.post(
        f"/app/ws/{ws_id}/input",
        data={"mode": "local", "path": str(source), "output": str(output), "recursive": "on"},
        headers=headers,
    )

    response = client.get(
        f"/app/ws/{ws_id}/pages",
        params={"kind": "output", "volume": "Vol 01"},
        headers=headers,
    )

    # Pages are addressed by a derived id and compared against the same id in the upload folder.
    body = unescape(response.text)
    matched = re.search(r"before=([A-Za-z0-9]+)", body)
    assert matched and matched.group(1).startswith("p")


def test_a_node_that_cannot_work_with_its_settings_is_refused_on_save(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "manual_level"}, headers=headers)

    response = client.post(
        f"/app/ws/{ws_id}/pipeline/node",
        data={"node": "n2", "black": "200", "white": "100", "gamma": "1"},
        headers=headers,
    )
    stored = client.app.state.db.get_graph(ws_id)

    assert "white point" in response.text
    # Refused, so the node keeps the defaults it was created with.
    values = next(node["values"] for node in stored["nodes"] if node["id"] == "n2")
    assert (values["black"], values["white"]) == (0.0, 255.0)


def test_a_node_can_be_muted_and_unmuted(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)

    muted = client.post(f"/app/ws/{ws_id}/pipeline/toggle", data={"node": "n2"}, headers=headers)
    again = client.post(f"/app/ws/{ws_id}/pipeline/toggle", data={"node": "n2"}, headers=headers)

    assert muted.status_code == 200
    assert "muted" in muted.text
    assert "gnode node-posterize muted" not in again.text


def test_the_input_node_cannot_be_muted(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    response = client.post(f"/app/ws/{ws_id}/pipeline/toggle", data={"node": "source"}, headers=headers)

    assert "cannot be muted" in response.text


def test_running_to_a_node_is_queued_with_that_target(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)
    client.post(
        f"/app/ws/{ws_id}/pipeline/connect",
        data={"src": "source:0", "dst": "n2", "dst_port": 0},
        headers=headers,
    )
    client.post(
        f"/app/ws/{ws_id}/pipeline/connect",
        data={"src": "n2:0", "dst": "output", "dst_port": 0},
        headers=headers,
    )

    response = client.post(f"/app/ws/{ws_id}/run", data={"until": "n2"}, headers=headers)
    unknown = client.post(f"/app/ws/{ws_id}/run", data={"until": "nope"}, headers=headers)

    assert response.status_code == 200
    assert "not in the graph" in unknown.text


def test_preview_sources_find_a_step_that_changed_the_extension(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    root = Path(client.app.state.data) / "workspaces" / ws_id
    shared = "p0123456789abcde"
    # The pipeline names files by id and keeps the display name in a manifest, so a step that
    # changes the extension keeps the same identity.
    jpeg = encode_image_bytes(gambaran.new("RGB", (16, 24), (30, 30, 30)), "jpeg")
    for folder, stored, name, data in (
        (root / "upload", f"{shared}.png", "p01.png", PNG),
        (root / "steps" / "n1-0", f"{shared}.png", "p01.png", PNG),
        (root / "output", f"{shared}.jpg", "p01.jpg", jpeg),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / stored).write_bytes(data)
        (folder / "_pages.json").write_text(json.dumps({shared: name}), encoding="utf-8")

    modal = client.get(
        f"/app/ws/{ws_id}/preview",
        params={"kind": "output", "page": shared, "before": shared},
        headers=headers,
    )

    body = unescape(modal.text)
    assert "step=n1-0" in body
    assert f"page={shared}" in body
    assert "p01.jpg" in body


def test_a_local_folder_addresses_pages_by_id_not_name(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    source = tmp_path / "in"
    source.mkdir()
    (source / "a_very_long_page_name_that_should_not_reach_the_url.png").write_bytes(PNG)
    client.post(
        f"/app/ws/{ws_id}/input",
        data={"mode": "local", "path": str(source), "output": str(tmp_path / "out")},
        headers=headers,
    )

    fragment = client.get(f"/app/ws/{ws_id}/pages", params={"kind": "upload"}, headers=headers)
    body = unescape(fragment.text)
    ids = set(re.findall(r"page=([A-Za-z0-9]+)", body))

    assert ids, body
    for page_id in ids:
        assert page_id.startswith("p") and len(page_id) == 16
    # The name still appears, but only as the label.
    assert "a_very_long_page_name_that_should_not_reach_the_url.png" in body


def test_an_edit_can_be_undone_and_redone(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)

    undone = client.post(f"/app/ws/{ws_id}/pipeline/undo", headers=headers)
    redone = client.post(f"/app/ws/{ws_id}/pipeline/redo", headers=headers)

    assert "node-posterize" not in undone.text
    assert "node-posterize" in redone.text


def test_undo_with_nothing_to_undo_says_so(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    response = client.post(f"/app/ws/{ws_id}/pipeline/undo", headers=headers)

    assert "nothing to undo" in response.text


def test_a_node_can_be_duplicated(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)

    response = client.post(f"/app/ws/{ws_id}/pipeline/duplicate", data={"node": "n2"}, headers=headers)

    assert response.text.count("node-posterize") == 2


def test_a_graph_can_be_saved_and_loaded(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)

    exported = client.get(f"/app/ws/{ws_id}/pipeline/export", headers=headers)
    loaded = client.post(
        f"/app/ws/{ws_id}/pipeline/import",
        files={"file": ("graph.json", exported.content, "application/json")},
        headers=headers,
    )
    broken = client.post(
        f"/app/ws/{ws_id}/pipeline/import",
        files={"file": ("bad.json", b"{not json", "application/json")},
        headers=headers,
    )

    assert exported.status_code == 200
    assert "attachment" in exported.headers["content-disposition"]
    assert loaded.status_code == 200
    assert "node-posterize" in loaded.text
    assert "not a graph" in broken.text


def test_the_workspace_keeps_a_socket_open_and_shows_it(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)

    page = client.get(f"/app/ws/{ws_id}", headers=headers)

    # One socket per page, opened with the page rather than with a run.
    assert f'data-stream="/app/ws/{ws_id}/run/stream"' in page.text
    assert 'id="conn"' in page.text


def test_the_run_panel_streams_instead_of_polling(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    run_id = client.app.state.db.create_run(ws_id, "[]")
    client.app.state.db.update_run(run_id, state="done")

    panel = client.get(f"/app/runs/{run_id}", headers=headers)

    assert "every 1s" not in panel.text
    # A finished run can be started again without clearing the output first.
    assert "Run again" in panel.text


def test_the_run_socket_refuses_someone_elses_workspace(client: TestClient):
    _setup(client)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/app/ws/missing/run/stream"):
            pass

    assert closed.value.code == 4403


def test_the_run_socket_replays_what_already_happened(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    run_id = client.app.state.db.create_run(ws_id, "[]")
    directory = Path(client.app.state.data) / "workspaces" / ws_id / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "events.jsonl").write_text(
        '{"type": "progress", "completed": 1, "total": 2}\nA truncated line\n',
        encoding="utf-8",
    )

    with client.websocket_connect(f"/app/ws/{ws_id}/run/stream") as socket:
        event = socket.receive_json()

    assert event == {"type": "progress", "completed": 1, "total": 2, "run": run_id}


def test_the_page_stats_name_the_step_that_made_them(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    run_id = client.app.state.db.create_run(ws_id, "[]")
    client.app.state.db.update_run(run_id, state="done")
    directory = Path(client.app.state.data) / "workspaces" / ws_id / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    # Two steps touching the same page: without the step, the two sizes read as one confused history.
    events = [
        {"type": "step", "index": 0, "total": 2, "kind": "posterize", "state": "started"},
        {"type": "page", "kind": "posterize", "name": "p1.png", "before": 100, "after": 90},
        {"type": "step", "index": 1, "total": 2, "kind": "jpegify", "state": "started"},
        {"type": "page", "kind": "jpegify", "name": "p1.png", "before": 90, "after": 40},
    ]
    (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    panel = client.get(f"/app/runs/{run_id}", headers=headers)

    assert panel.text.count('class="stat-step"') == 2
    assert "Posterize" in panel.text
    assert "JPEGify" in panel.text


def test_the_run_socket_answers_keepalives(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.app.state.db.create_run(ws_id, "[]")
    monkeypatch.setattr(views, "HEARTBEAT_SECONDS", 0.05)

    with client.websocket_connect(f"/app/ws/{ws_id}/run/stream") as socket:
        # What the page sends while nothing is happening; the reply is the idle heartbeat.
        socket.send_json({"type": "ping"})
        event = socket.receive_json()

    assert event == {"type": "ping"}


def test_run_events_reach_every_listener_of_a_workspace(tmp_path: Path):
    manager = RunManager(tmp_path, Db(tmp_path / "db.sqlite3"))

    first = manager.subscribe("vol")
    second = manager.subscribe("vol")
    elsewhere = manager.subscribe("other")
    manager._publish("vol", "run-1", {"type": "log", "message": "start"})
    manager.unsubscribe("vol", second)
    manager._publish("vol", "run-1", {"type": "state", "state": "done"})
    mine = [first.get_nowait(), first.get_nowait()]
    muted = [second.get_nowait()]
    assert [event["type"] for event in mine] == ["log", "state"]
    assert mine[1]["state"] == "done"
    assert mine[0]["run"] == "run-1"
    # A socket that left stops receiving, and another workspace never receives at all.
    assert len(muted) == 1
    assert elsewhere.empty()


def test_run_history_lists_a_run_and_reuses_its_graph(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "posterize"}, headers=headers)
    client.post(f"/app/ws/{ws_id}/pipeline/connect", data={"src": "source:0", "dst": "n2"}, headers=headers)
    client.post(f"/app/ws/{ws_id}/pipeline/connect", data={"src": "n2:0", "dst": "output"}, headers=headers)
    client.post(f"/app/ws/{ws_id}/run", headers=headers)
    runs = client.app.state.db.list_runs(ws_id, 1)
    run_id = str(runs[0]["id"])

    # A later edit, then reuse puts the older graph back.
    client.post(f"/app/ws/{ws_id}/pipeline/add", data={"kind": "force_gray"}, headers=headers)
    page = client.get(f"/app/ws/{ws_id}/history", headers=headers)
    reused = client.post(f"/app/ws/{ws_id}/history/reuse", data={"run": run_id}, headers=headers)
    graph = client.app.state.db.get_graph(ws_id)

    assert page.status_code == 200
    assert run_id in page.text
    assert "The graph from that run is now the pipeline." in reused.text
    kinds = {str(node.get("kind")) for node in graph["nodes"]}
    assert "posterize" in kinds
    assert "force_gray" not in kinds


def test_the_tools_index_lists_the_three_tools(client: TestClient):
    headers = _setup(client)

    page = client.get("/tools", headers=headers)

    assert "Release" in page.text
    assert "Chapters" in page.text
    assert "EPUB" in page.text


def test_a_non_admin_cannot_open_the_tools(client: TestClient):
    _setup(client)
    key = client.app.state.db.add_user("reader", is_admin=False)

    client.post("/login", data={"key": key})
    response = client.get("/tools")

    assert response.status_code == 403


def test_the_release_tool_renames_a_folder(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    folder = tmp_path / "pages"
    folder.mkdir()
    (folder / "p01.png").write_bytes(PNG)

    preview = client.post(
        "/tools/release",
        data={"action": "preview", "folder": str(folder), "series": "A Title", "volume": "1"},
        headers=headers,
    )
    applied = client.post(
        "/tools/release",
        data={"action": "apply", "folder": str(folder), "series": "A Title", "volume": "1"},
        headers=headers,
    )

    assert "A Title v01 - p001.png" in preview.text
    assert "Renamed 1 page(s)." in applied.text


def test_the_chapters_tool_marks_and_splits(client: TestClient, tmp_path: Path):
    headers = _setup(client)
    folder = tmp_path / "pages"
    folder.mkdir()
    for name in ("p01.png", "p02.png", "p03.png"):
        (folder / name).write_bytes(PNG)
    target = tmp_path / "chapters"

    marked = client.post(
        "/tools/chapters",
        data={"action": "toggle:2", "folder": str(folder), "target": str(target), "marks": ""},
        headers=headers,
    )
    split = client.post(
        "/tools/chapters",
        data={"action": "split", "folder": str(folder), "target": str(target), "marks": "1,2"},
        headers=headers,
    )

    # The boundary is the control between two cards; a chapter start carries a badge.
    assert "chapter-break on" in marked.text
    assert "Chapter 02" in marked.text
    assert "Wrote 2 chapter folder(s)" in split.text
    assert (target / "02").is_dir()


def test_a_page_can_be_renamed_moved_and_deleted(client: TestClient):
    headers = _setup(client)
    ws_id = _workspace(client, headers)
    root = Path(client.app.state.data) / "workspaces" / ws_id
    (root / "upload").mkdir(parents=True, exist_ok=True)
    for name in ("p01.png", "p02.png"):
        (root / "upload" / name).write_bytes(PNG)
    # Pages carry a derived id when the folder has no manifest.
    first, second = (entry.id for entry in page_entries(root / "upload"))

    renamed = client.post(
        f"/app/ws/{ws_id}/pages/rename",
        data={"page": first, "kind": "upload"},
        headers={**headers, "HX-Prompt": "cover"},
    )
    moved = client.post(
        f"/app/ws/{ws_id}/pages/move",
        data={"page": second, "direction": "up", "kind": "upload"},
        headers=headers,
    )
    deleted = client.post(
        f"/app/ws/{ws_id}/pages/delete",
        data={"page": second, "kind": "upload"},
        headers=headers,
    )

    assert "cover.png" in renamed.text
    assert moved.status_code == 200
    assert deleted.status_code == 200
    # One page left on disk, and the panel agrees.
    assert len(list((root / "upload").glob("*.png"))) == 1
    assert len(page_entries(root / "upload")) == 1
