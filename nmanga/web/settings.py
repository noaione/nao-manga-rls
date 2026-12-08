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

# The server's limits and proxy settings, set from `nmanga web serve`.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ("WebSettings",)


@dataclass(frozen=True, slots=True)
class WebSettings:
    """What the server allows; zero means unlimited where noted."""

    max_storage_bytes: int = 20 * 1_000_000_000
    """Storage per user; 0 disables the check."""

    max_workspaces: int = 25
    """Workspaces per user; 0 disables the check."""

    ttl_seconds: float = 48 * 60 * 60
    """Idle time before a workspace is deleted; 0 disables the sweep."""

    trust_proxy: bool = False
    """Read X-Forwarded-For/-Proto; only behind a reverse proxy."""

    secure_cookies: bool = False
    """Only send the login cookie over HTTPS."""

    color_model: Path | None = None
    """A goresan `.mclrpack`; enables the Color report."""

    color_fast: bool = True
    """Use the model's fast algorithm."""

    color_threads: int = 4
    """Pages to classify at once."""
