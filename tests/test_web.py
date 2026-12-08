# Tests for the Web UI's path checks, limits and cleanup.

from __future__ import annotations

import time
from pathlib import Path

import pytest
from starlette.requests import Request

from nmanga.encoder import save_image
from nmanga.web.auth import client_ip
from nmanga.web.db import Db
from nmanga.web.maintenance import cleanup_expired, dir_usage
from nmanga.web.ops.analyze import broken_pages, color_pages, non_gray_pages, page_sizes
from nmanga.web.paths import BadPathError, check_name, resolve_within


@pytest.mark.parametrize("name", ["", ".", "..", "../x", "a/b", "a\\b", "con", "bad:name", "trailing.", " leading"])
def test_check_name_rejects_unsafe_components(name: str):
    with pytest.raises(BadPathError):
        check_name(name)


def test_check_name_keeps_a_normal_page():
    assert check_name("p01.png") == "p01.png"


def test_resolve_within_blocks_escape(tmp_path: Path):
    page = tmp_path / "p01.png"
    page.write_bytes(b"")

    assert resolve_within(tmp_path, "p01.png") == page.resolve()
    with pytest.raises(BadPathError):
        resolve_within(tmp_path, "../p01.png")


def test_dir_usage_counts_nested_files(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.bin").write_bytes(b"x" * 10)
    (tmp_path / "two.bin").write_bytes(b"y" * 5)

    assert dir_usage(tmp_path) == 15
    assert dir_usage(tmp_path / "missing") == 0


def _request(headers: list[tuple[bytes, bytes]] | None = None) -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 5000),
        "server": ("testserver", 80),
        "scheme": "http",
        "root_path": "",
    }
    return Request(scope)


def test_client_ip_uses_forwarded_header_only_when_trusted():
    request = _request([(b"x-forwarded-for", b"203.0.113.7, 10.0.0.1")])

    assert client_ip(request, trust_proxy=True) == "203.0.113.7"
    assert client_ip(request, trust_proxy=False) == "127.0.0.1"


def _workspace(db: Db, data: Path, user_id: str, name: str) -> str:
    ws_id = db.create_workspace(user_id, name)
    upload = data / "workspaces" / ws_id / "upload"
    upload.mkdir(parents=True)
    (upload / "p01.png").write_bytes(b"x")
    return ws_id


def test_cleanup_expired_removes_only_idle_workspaces(tmp_path: Path):
    data = tmp_path / "data"
    db = Db(data / "web.sqlite3")
    user = db.user_by_key(db.add_user("tester"))
    assert user is not None

    old = _workspace(db, data, str(user["id"]), "old")
    fresh = _workspace(db, data, str(user["id"]), "fresh")
    db.run("UPDATE workspaces SET updated = ? WHERE id = ?", time.time() - 100_000, old)

    assert cleanup_expired(db, data, ttl_seconds=3600) == [old]
    assert db.get_workspace(old) is None
    assert db.get_workspace(fresh) is not None
    assert not (data / "workspaces" / old).exists()
    assert (data / "workspaces" / fresh).exists()


def test_cleanup_expired_is_disabled_at_zero(tmp_path: Path):
    data = tmp_path / "data"
    db = Db(data / "web.sqlite3")
    user = db.user_by_key(db.add_user("tester"))
    assert user is not None
    ws_id = _workspace(db, data, str(user["id"]), "old")
    db.run("UPDATE workspaces SET updated = ? WHERE id = ?", time.time() - 100_000, ws_id)

    assert cleanup_expired(db, data, ttl_seconds=0) == []
    assert db.get_workspace(ws_id) is not None


def _page(path: Path, mode: str = "RGB") -> None:
    import gambaran

    color = (10, 20, 30) if mode == "RGB" else 128
    save_image(gambaran.new(mode, (32, 48), color), path, "png")


def test_page_sizes_and_non_gray(tmp_path: Path):
    _page(tmp_path / "gray.png", "L")
    _page(tmp_path / "color.png", "RGB")

    rows = page_sizes(tmp_path)
    assert [(row["name"], row["width"], row["height"]) for row in rows] == [
        ("color.png", 32, 48),
        ("gray.png", 32, 48),
    ]
    assert non_gray_pages(tmp_path) == ["color.png"]


def test_broken_pages_flags_undecodable(tmp_path: Path):
    _page(tmp_path / "good.png")
    (tmp_path / "bad.png").write_bytes(b"not a png")

    assert broken_pages(tmp_path) == ["bad.png"]


def test_color_pages_empty_folder_skips_the_model(tmp_path: Path):
    assert color_pages(tmp_path, tmp_path / "missing.mclrpack") == []
