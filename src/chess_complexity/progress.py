"""Lightweight phase progress callbacks; elapsed rates are phase-specific."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

ProgressCallback = Callable[[dict[str, Any]], None]


class PhaseProgress:
    def __init__(self, callback: ProgressCallback | None, phase: str, total: int | None = None):
        self.callback, self.phase, self.total = callback, phase, total
        self.started = time.monotonic()
        self.last = self.started
        self.update(0, force=True)

    def update(self, completed: int, *, force: bool = False, **details: Any) -> None:
        if self.callback is None:
            return
        now = time.monotonic()
        if not force and completed != self.total and now - self.last < 10:
            return
        self.last = now
        elapsed = now - self.started
        rate = completed / elapsed if elapsed > 0 and completed else None
        self.callback({
            "phase": self.phase, "completed": completed, "total": self.total,
            "phase_elapsed_seconds": elapsed, "units_per_second": rate,
            "phase_eta_seconds": ((self.total - completed) / rate
                                  if rate and self.total is not None else None),
            **details,
        })
