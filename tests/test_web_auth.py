# Tests for the Web UI client address handling.

from __future__ import annotations

import pytest


def _request(headers: list[tuple[bytes, bytes]] | None = None):
    from starlette.requests import Request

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
    pytest.importorskip("fastapi")
    from nmanga.web.auth import client_ip

    request = _request([(b"x-forwarded-for", b"203.0.113.7, 10.0.0.1")])

    assert client_ip(request, trust_proxy=True) == "203.0.113.7"
    assert client_ip(request, trust_proxy=False) == "127.0.0.1"
