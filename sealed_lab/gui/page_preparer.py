"""Prepares the slow pages of the sets you use, in the background (sealed_lab/prepare.py): of a set that was just calculated, and of the set
chosen in the window once it has been on screen for a while.  It makes way for everything else: a calculation, or a page you open that is
being worked out."""
from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from .workers import TaskController, is_closing

log = logging.getLogger(__name__)

AFTER_CALC_MS = 3_000
AFTER_CHOICE_MS = 20_000          # passing through the set list prepares nothing
AFTER_PAUSE_MS = 10_000
SLOW_PAGE_MS = 1_500              # a page that only reads its saved result is done by then and stops nothing


class PagePreparer(QObject):
    statusChanged = Signal(str)      # "" = nothing is running

    def __init__(self, api: Any, parent: QObject | None = None):
        super().__init__(parent)
        self.api = api
        self.enabled = getattr(api, "prepare_pages", None) is not None and getattr(api, "pages_prepared", None) is not None
        self.calculated: list[str] = []       # just calculated: first
        self.chosen = ""
        self.calculating = False
        self._done: set[str] = set()          # finished (or failed) this session: not tried again until the set is calculated again
        self._busy_pages: set[object] = set()
        self._set = ""
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._start)
        self.task = TaskController(self)
        self.task.progress.connect(lambda _f, what: self._set and self.statusChanged.emit(f"Preparing {self._set}'s pages in the background: {what}"))
        self.task.result.connect(lambda _r: self._done.add(self._set))
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._on_ended)

    # ------------------------------------------------------------------ what to prepare
    def set_calculated(self, code: str) -> None:
        code = code.upper()
        self._done.discard(code)
        self.calculated = [c for c in self.calculated if c != code] + [code]
        self._later(AFTER_CALC_MS)

    def set_chosen(self, code: str) -> None:
        code = (code or "").upper()
        if code != self.chosen:
            self.chosen = code
            self._later(AFTER_CHOICE_MS)

    def _later(self, ms: int) -> None:
        if self.enabled and not self.task.running:
            self.timer.start(ms)

    # ------------------------------------------------------------------ making way
    def set_calculating(self, on: bool) -> None:
        self.calculating = on
        if on:
            self.timer.stop()
            self.task.cancel()
        else:
            self._later(AFTER_CALC_MS)

    def follow(self, task: TaskController) -> None:
        """A page's own work: while it runs nothing is prepared (the two would work out the same thing)."""
        def started() -> None:
            self._busy_pages.add(task)
            self.timer.stop()
            QTimer.singleShot(SLOW_PAGE_MS, self, lambda: self.task.cancel() if task in self._busy_pages else None)

        def ended() -> None:
            self._busy_pages.discard(task)
            if not self.calculating and not self._busy_pages:
                self._later(AFTER_PAUSE_MS)

        task.started.connect(started)
        task.ended.connect(ended)

    # ------------------------------------------------------------------ running
    def _start(self) -> None:
        if not self.enabled or self.task.running or self.calculating or self._busy_pages or is_closing():
            return
        sc = next((c for c in [*self.calculated, self.chosen] if c and c not in self._done), "")
        if not sc:
            return
        api = self.api
        self._set = sc

        def job(progress, cancel):
            if not api.pages_prepared(sc):
                api.prepare_pages(sc, progress=progress, cancel=cancel)

        self.task.run(job, label=f"prepare pages {sc}")

    def _on_error(self, _tb: str) -> None:                 # (recorded in the error log; the pages work themselves out when opened)
        self._done.add(self._set)

    def _on_ended(self) -> None:
        self.calculated = [c for c in self.calculated if c not in self._done]
        self._set = ""
        self.statusChanged.emit("")
        if not self.calculating and not self._busy_pages:
            self._later(AFTER_PAUSE_MS)
