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

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ("WebSettings", "load_settings", "save_settings", "settings_payload")

SETTINGS_FILE = "settings.json"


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


def settings_payload(settings: WebSettings) -> dict[str, Any]:
    """The editable settings, in the units the page uses."""

    return {
        "max_storage_gb": settings.max_storage_bytes / 1_000_000_000,
        "max_workspaces": settings.max_workspaces,
        "ttl_hours": settings.ttl_seconds / 3600,
        "color_model": str(settings.color_model) if settings.color_model is not None else None,
        "color_fast": settings.color_fast,
        "color_threads": settings.color_threads,
        "trust_proxy": settings.trust_proxy,
        "secure_cookies": settings.secure_cookies,
    }


def load_settings(data_dir: Path, base: WebSettings) -> WebSettings:
    """Read the persisted settings, falling back to the CLI seed."""

    path = data_dir / SETTINGS_FILE
    if not path.is_file():
        return base
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base
    if not isinstance(payload, dict):
        return base
    return _apply(base, payload)


def save_settings(data_dir: Path, settings: WebSettings) -> None:
    """Persist the editable settings; proxy and cookie flags stay on the CLI."""

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / SETTINGS_FILE).write_text(
        json.dumps(settings_payload(settings), indent=2) + "\n",
        encoding="utf-8",
    )


def _apply(base: WebSettings, payload: dict[str, Any]) -> WebSettings:
    def number(name: str, default: float, *, minimum: float = 0.0) -> float:
        value = payload.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        return max(minimum, float(value))

    color_model: Path | None = None
    raw_model = payload.get("color_model")
    if isinstance(raw_model, str) and raw_model.strip():
        candidate = Path(raw_model).expanduser()
        if candidate.suffix.lower() == ".mclrpack" and candidate.is_file():
            color_model = candidate.resolve()

    fast = payload.get("color_fast", base.color_fast)
    return WebSettings(
        max_storage_bytes=int(number("max_storage_gb", base.max_storage_bytes / 1_000_000_000) * 1_000_000_000),
        max_workspaces=int(number("max_workspaces", float(base.max_workspaces))),
        ttl_seconds=number("ttl_hours", base.ttl_seconds / 3600) * 3600,
        trust_proxy=base.trust_proxy,
        secure_cookies=base.secure_cookies,
        color_model=color_model,
        color_fast=fast if isinstance(fast, bool) else base.color_fast,
        color_threads=int(number("color_threads", float(base.color_threads), minimum=1)),
    )
