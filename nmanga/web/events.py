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

# Bridges the orchestrator's rich terminal to JSON lines the Web UI can stream.

from __future__ import annotations

import json
from dataclasses import dataclass
from threading import Lock
from typing import Any, TextIO

__all__ = ("EventSink", "JsonTerminal")


class EventSink:
    """Write one JSON object per line, flush immediately, and never interleave threads."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = Lock()

    def emit(self, event: str, **data: Any) -> None:
        """Emit one event."""

        payload = json.dumps({"type": event, **data}, ensure_ascii=False)
        with self._lock:
            self._stream.write(payload + "\n")
            self._stream.flush()


@dataclass
class _Task:
    description: str
    total: float | None
    completed: float = 0


class _JsonProgress:
    """The subset of rich's Progress the actions use, reported as events."""

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink
        self._tasks: dict[int, _Task] = {}
        self._next = 0

    def add_task(
        self,
        description: str,
        start: bool = True,
        total: float | None = 100,
        completed: int = 0,
        visible: bool = True,
        finished_text: str | None = None,
        failure_text: str | None = None,
        **fields: Any,
    ) -> int:
        """Register a task and return its id."""

        task_id = self._next
        self._next += 1
        self._tasks[task_id] = _Task(description=description, total=total, completed=float(completed))
        self._report(task_id)
        return task_id

    def update(
        self,
        task: int,
        total: float | None = None,
        completed: float | None = None,
        advance: float | None = None,
        description: str | None = None,
        visible: bool | None = None,
        refresh: bool = False,
        run_state: Any | None = None,
        **fields: Any,
    ) -> None:
        """Update a task."""

        entry = self._tasks.get(task)
        if entry is None:
            return
        if total is not None:
            entry.total = total
        if description is not None:
            entry.description = description
        if completed is not None:
            entry.completed = float(completed)
        elif advance is not None:
            entry.completed += float(advance)
        self._report(task)

    def advance(self, task: int) -> None:
        """Advance a task by one."""

        self.update(task, advance=1)

    def finish_all(self) -> None:
        """Mark every open task complete."""

        for task_id, entry in self._tasks.items():
            if entry.total is not None:
                entry.completed = entry.total
            self._report(task_id)

    def _report(self, task_id: int) -> None:
        entry = self._tasks[task_id]
        self._sink.emit(
            "progress",
            task=task_id,
            description=entry.description,
            total=entry.total,
            completed=entry.completed,
        )


class JsonTerminal:
    """A ConsoleInterface that turns log calls and progress into events."""

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink
        self._progress: _JsonProgress | None = None

    def _log(self, level: str, message: Any) -> None:
        self._sink.emit("log", level=level, message=str(message))

    def info(self, *args: Any, **kwargs: Any) -> None:
        self._log("info", " ".join(str(arg) for arg in args))

    def warning(self, *args: Any, **kwargs: Any) -> None:
        self._log("warning", " ".join(str(arg) for arg in args))

    def error(self, *args: Any, **kwargs: Any) -> None:
        self._log("error", " ".join(str(arg) for arg in args))

    def success(self, *args: Any, **kwargs: Any) -> None:
        self._log("success", " ".join(str(arg) for arg in args))

    def log(self, *args: Any, **kwargs: Any) -> None:
        self._log("log", " ".join(str(arg) for arg in args))

    def debug(self, *args: Any, **kwargs: Any) -> None:
        self._log("debug", " ".join(str(arg) for arg in args))

    def enter(self) -> None:
        pass

    def set_space(self, space: int) -> None:
        pass

    def make_progress(self) -> _JsonProgress:
        if self._progress is None:
            self._progress = _JsonProgress(self._sink)
        return self._progress

    def make_task(
        self,
        progress: _JsonProgress,
        description: str,
        total: int | None = None,
        *,
        finished_text: str | None = None,
        failure_text: str | None = None,
    ) -> int:
        return progress.add_task(description, total=total)

    def new_task(
        self,
        description: str,
        total: int | None = None,
        *,
        finished_text: str | None = None,
        failure_text: str | None = None,
    ) -> int:
        return self.make_progress().add_task(description, total=total)

    def update_progress(
        self,
        task_id: int,
        total: float | None = None,
        completed: float | None = None,
        advance: float | None = None,
        description: str | None = None,
        visible: bool | None = None,
        refresh: bool = False,
        run_state: Any | None = None,
        **fields: Any,
    ) -> None:
        self.make_progress().update(
            task_id,
            total=total,
            completed=completed,
            advance=advance,
            description=description,
        )

    def stop_progress(self, progress: _JsonProgress, text: str | None = None, *, skip_total: bool = False) -> None:
        progress.finish_all()
        if text is not None:
            self.info(text)

    def stop_current_progress(self, text: str | None = None, *, skip_total: bool = False) -> None:
        if self._progress is not None:
            self.stop_progress(self._progress, text, skip_total=skip_total)
