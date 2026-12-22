"""Python's clean-up of reference cycles, kept on the window's thread.

Python runs its garbage collector in whichever thread happens to allocate, a background task's included.  When the garbage holds parts of
the window (a replaced page, a deck's evaluator), they are then destroyed outside the window's thread, which Qt does not allow: the app can
close without a word (seen as an access violation "Garbage-collecting" in a page's task, 2026-12-22).  So the automatic collector is off in
the app's own process, and a timer of the window's thread collects by the same counters.  Helper processes keep Python's default.
"""
from __future__ import annotations

import gc
import time

from PySide6.QtCore import QObject, QTimer

TICK_MS = 500
FULL_SHARE = 0.01          # a full collection may take at most this share of the time


class Collector(QObject):
    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.limits = gc.get_threshold()
        self._next_full = 0.0
        gc.disable()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.timer.start(TICK_MS)

    def step(self) -> int:
        """Collect what is due; returns the generation collected, -1 for none.  Only ever called on the window's thread."""
        if gc.isenabled():                       # (a library switched it back on)
            gc.disable()
        n, limit = gc.get_count(), self.limits
        if n[0] <= limit[0]:
            return -1
        gen = 0
        if n[1] > limit[1]:
            gen = 1
            if n[2] > limit[2] and time.monotonic() >= self._next_full:
                gen = 2
        t = time.monotonic()
        gc.collect(gen)
        if gen == 2:
            now = time.monotonic()
            self._next_full = now + (now - t) / FULL_SHARE
        return gen


_collector: Collector | None = None


def install(app: QObject) -> Collector:
    """Once per process, from the window's thread, after the QApplication exists."""
    global _collector
    if _collector is None:
        _collector = Collector()
        _collector.setParent(app)
    return _collector
