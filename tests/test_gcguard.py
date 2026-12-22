"""Reference cycles with window parts in them are only ever freed on the window's thread (sealed_lab/gui/gcguard.py)."""
import gc
import os
import threading
import time
import weakref

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from sealed_lab.gui import gcguard  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_a_background_task_never_destroys_window_parts(app):
    gcguard.install(app)
    main, collected, died = threading.current_thread(), [], []

    def on_gc(phase, _info):
        if phase == "stop":
            collected.append(threading.current_thread() is main)
    gc.callbacks.append(on_gc)
    stop = threading.Event()

    def work():                                      # builds up data: Python would run its collector here
        keep = []
        while not stop.is_set():
            keep.append([[i] for i in range(800)])
            if len(keep) > 400:
                keep.clear()
            time.sleep(0.001)
    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        t, made = time.time(), 0
        while time.time() - t < 20 and len(died) < 20:
            w = QWidget()
            w.me = w                                 # a cycle: nothing but the collector frees it
            lay = QVBoxLayout(w)
            for i in range(4):
                lay.addWidget(QPushButton(str(i)))
            weakref.finalize(w, lambda: died.append(threading.current_thread() is main))
            del w, lay
            made += 1
            app.processEvents()
            time.sleep(0.005)
    finally:
        stop.set()
        th.join()
        gc.callbacks.remove(on_gc)
    assert len(died) >= 20 and all(died) and collected and all(collected)


def test_it_goes_by_pythons_own_counters_and_limits_full_collections(app, monkeypatch):
    c = gcguard.install(app)
    assert gcguard.install(app) is c and not gc.isenabled() and c.timer.isActive() and c.timer.thread() is app.thread()
    ran, count = [], [0, 0, 0]
    monkeypatch.setattr(gcguard.gc, "collect", lambda gen: ran.append(gen) or time.sleep(0.02 if gen == 2 else 0))
    monkeypatch.setattr(gcguard.gc, "get_count", lambda: tuple(count))
    monkeypatch.setattr(c, "limits", (700, 10, 10))
    monkeypatch.setattr(c, "_next_full", 0.0)
    assert c.step() == -1 and ran == []
    count[:] = [701, 10, 99]
    assert c.step() == 0
    count[:] = [701, 11, 10]
    assert c.step() == 1
    count[:] = [701, 11, 11]
    assert c.step() == 2 and c.step() == 1           # a full one took 20 ms: the next one waits about 2 s
    assert ran == [0, 1, 2, 1] and 1.0 < c._next_full - time.monotonic() < 60
    gc.enable()                                      # a library switched it back on
    c.step()
    assert not gc.isenabled()


def test_the_app_installs_it(monkeypatch, app):
    from sealed_lab.gui import app as A

    seen = []
    monkeypatch.setattr(gcguard, "install", lambda a: seen.append("guard"))
    monkeypatch.setattr(A, "apply_theme", lambda a: None)
    monkeypatch.setattr(A, "MainWindow", lambda: seen.append("window") or type("W", (), dict(show=lambda self: None))())
    monkeypatch.setattr(A, "_set_windows_app_id", lambda: None)
    monkeypatch.setattr(A.QApplication, "exec", lambda *a: 0)
    assert A.main(["sealed_lab"]) == 0 and seen == ["guard", "window"]
