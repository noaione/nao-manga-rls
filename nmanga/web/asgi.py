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

# App factory for `uvicorn --reload`, which needs an import string instead of an app object.

from __future__ import annotations

import json
import os
from pathlib import Path

__all__ = ("RUNTIME_ENV", "create", "runtime_payload")

RUNTIME_ENV = "NMGA_WEB_RUNTIME"
"""Where the CLI writes the arguments for the next app build."""


def runtime_payload(
    data_dir: Path,
    *,
    secure_cookies: bool,
    trust_proxy: bool,
    max_storage_gb: float,
    max_workspaces: int,
    ttl_hours: float,
    color_model: Path | None,
    color_fast: bool,
    color_threads: int,
) -> dict[str, object]:
    """The `create_app` keyword arguments, as JSON-compatible values."""

    return {
        "data_dir": str(data_dir),
        "secure_cookies": secure_cookies,
        "trust_proxy": trust_proxy,
        "max_storage_gb": max_storage_gb,
        "max_workspaces": max_workspaces,
        "ttl_hours": ttl_hours,
        "color_model": str(color_model) if color_model is not None else None,
        "color_fast": color_fast,
        "color_threads": color_threads,
    }


def create():
    """Build the app from the runtime file the CLI pointed at."""

    from .app import create_app

    raw = os.environ.get(RUNTIME_ENV)
    if not raw:
        raise RuntimeError(f"{RUNTIME_ENV} is not set; start the server with `nmanga web serve --reload`")
    payload = json.loads(Path(raw).read_text(encoding="utf-8"))
    payload["data_dir"] = Path(payload["data_dir"])
    model = payload.get("color_model")
    payload["color_model"] = Path(model) if model else None
    return create_app(**payload)
