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

# The Web UI's run queue: one child process at a time, its JSON lines saved next to the run.

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .db import Db
from .volumes import resolve_volumes

__all__ = ("RunManager",)


def _append(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)


class RunManager:
    """Queue runs, execute them in a child process, and keep their event log."""

    def __init__(self, data_dir: Path, db: Db, settings: Callable[[], Any] | None = None) -> None:
        self.data_dir = data_dir
        self.db = db
        self._settings = settings
        self.workspaces = data_dir / "workspaces"
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._cancelled: set[str] = set()
        self._task: asyncio.Task[None] | None = None

    def enqueue(self, run_id: str) -> None:
        """Queue a run created by the API."""

        self._queue.put_nowait(run_id)

    async def start(self) -> None:
        """Start the consumer loop."""

        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Stop the loop and the running child process."""

        if self._task is not None:
            self._task.cancel()
            self._task = None
        for proc in list(self._procs.values()):
            proc.terminate()
        self._procs.clear()

    async def cancel(self, run_id: str) -> bool:
        """Cancel a queued or running run."""

        row = self.db.get_run(run_id)
        if row is None:
            return False
        workspace = self.db.get_workspace(str(row["workspace_id"]))
        if workspace is not None:
            cancel_file = self.workspaces / str(workspace["id"]) / "runs" / run_id / "cancel"
            await asyncio.to_thread(cancel_file.write_text, "1", "utf-8")
        self._cancelled.add(run_id)
        proc = self._procs.get(run_id)
        if proc is not None:
            proc.terminate()
        self.db.update_run(run_id, state="cancelled")
        return True

    async def _loop(self) -> None:
        while True:
            run_id = await self._queue.get()
            try:
                await self._execute(run_id)
            except Exception:
                self.db.update_run(run_id, state="failed", error="run manager error")
            finally:
                self._queue.task_done()

    async def _execute(self, run_id: str) -> None:
        row = self.db.get_run(run_id)
        if row is None:
            return
        workspace = self.db.get_workspace(str(row["workspace_id"]))
        if workspace is None:
            return

        workspace_dir = self.workspaces / str(workspace["id"])
        run_dir = workspace_dir / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        events = run_dir / "events.jsonl"
        await asyncio.to_thread(events.write_text, "", "utf-8")

        config = self.db.get_input(str(workspace["id"]))
        if config["mode"] == "local" and config["output"]:
            out_dir = Path(str(config["output"]))
        else:
            out_dir = workspace_dir / "output"
        job: dict[str, Any] = {
            "upload": str(workspace_dir / "upload"),
            "work": str(run_dir / "work"),
            "out": str(out_dir),
            "cancel_file": str(run_dir / "cancel"),
            "graph": json.loads(str(row["actions"])),
            "steps": str(workspace_dir / "steps"),
            "until": row["until"] if "until" in row.keys() else None,
            "volumes": [
                {"name": name, "path": str(folder)}
                for name, folder in resolve_volumes(self.db, workspace, self.data_dir)
            ],
        }
        current = self._settings() if self._settings is not None else None
        if current is not None:
            job["color_model"] = str(current.color_model) if current.color_model else None
            job["color_fast"] = bool(current.color_fast)
            job["color_threads"] = int(current.color_threads)
        job_file = run_dir / "job.json"
        await asyncio.to_thread(job_file.write_text, json.dumps(job), "utf-8")

        self.db.update_run(run_id, state="running")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-m",
            "nmanga.web.worker",
            str(job_file),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        self._procs[run_id] = proc
        last_error: str | None = None
        if proc.stdout is None:
            self._procs.pop(run_id, None)
            self.db.update_run(run_id, state="failed", error="worker has no output")
            return
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace")
            await asyncio.to_thread(_append, events, line)
            if '"type": "error"' in line:
                last_error = line.strip()
        code = await proc.wait()
        self._procs.pop(run_id, None)

        if run_id in self._cancelled or (run_dir / "cancel").exists():
            self.db.update_run(run_id, state="cancelled")
        elif code == 0:
            self.db.update_run(run_id, state="done")
        else:
            message = last_error or f"worker exited with {code}"
            self.db.update_run(run_id, state="failed", error=message[:2000])
        self.db.touch_workspace(str(workspace["id"]))
