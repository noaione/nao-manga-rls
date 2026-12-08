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

# Per-user keys: the browser sends a cookie, scripts send a Bearer token.

from __future__ import annotations

import sqlite3
import time
from collections import defaultdict, deque
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

__all__ = ("COOKIE", "CSRF_HEADER", "LoginLimiter", "client_ip", "get_user")

COOKIE = "nmanga_key"
CSRF_HEADER = "x-nmanga"
"""A header a cross-site form cannot set; the page adds it to every request."""
FAILURES_PER_MINUTE = 10


class LoginLimiter:
    """A tiny in-memory throttle for failed logins, keyed by client address."""

    def __init__(self, limit: int = FAILURES_PER_MINUTE) -> None:
        self._limit = limit
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allowed(self, address: str) -> bool:
        """Whether another attempt from this address may be made."""

        now = time.monotonic()
        with self._lock:
            fails = self._fails[address]
            while fails and now - fails[0] > 60:
                fails.popleft()
            return len(fails) < self._limit

    def note_failure(self, address: str) -> None:
        """Record one failed attempt."""

        with self._lock:
            self._fails[address].append(time.monotonic())


def client_ip(request: Request, *, trust_proxy: bool = False) -> str:
    """
    The address a request really came from.

    :param request: The incoming request
    :param trust_proxy: Whether to read the first X-Forwarded-For hop
    :return: The address, or "unknown"
    """

    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def get_user(request: Request) -> sqlite3.Row:
    """
    Resolve the user a request comes from.

    :raises HTTPException: 401 when the request has no valid key
    """

    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    key = token.strip() if scheme.lower() == "bearer" else request.cookies.get(COOKIE, "")
    db: Any = request.app.state.db
    row = db.user_by_key(key) if 0 < len(key) <= 200 else None
    if row is None:
        raise HTTPException(401, "not logged in")
    return row


User = Annotated[sqlite3.Row, Depends(get_user)]
