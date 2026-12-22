"""The Report tab while its data arrives: a failing section says so and is recorded, a slow report says it is loading, a cancelled one stays
cancelled, and the Drafting sections never hold the report back."""
from __future__ import annotations

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QProgressBar  # noqa: E402

from sealed_lab.gui import fake_api, workers  # noqa: E402
from sealed_lab.gui.report_tab import SECTION_FAILED, ReportTab  # noqa: E402


def text_of(w) -> str:
    return " ".join(lab.text() for lab in w.findChildren(QLabel))


def until(cond, what: str, timeout: float = 20.0) -> None:
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < timeout, f"timed out: {what}"
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture()
def rt(home, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    app = QApplication.instance() or QApplication([])
    fake_api.reset()
    tab = ReportTab(fake_api)
    tab.refresh_sets(fake_api.list_sets())
    tab.select_set("TST")
    yield tab
    tab.wait(3000)
    tab.close()
    app.processEvents()


def boom(*_a, **_k):
    raise KeyError("a real bug")


def test_a_failing_section_says_so_and_is_recorded(rt, monkeypatch):
    for name in ("pool_luck", "archetype_wins", "mulligan_summary", "splash_economics", "draft_sleepers", "color_commitment", "draft_rank_picks"):
        monkeypatch.setattr(fake_api, name, boom)
    rt.show()
    until(lambda: rt.current is not None and rt.settled(), "report")
    for key in ("pool_luck", "archetype_wins", "mulligans", "splash_economics"):
        assert SECTION_FAILED in text_of(rt._secs[key]) and "replay" not in text_of(rt._secs[key]).lower(), key
    rt.set_mode("draft")
    until(rt.settled, "draft sections")
    for key in ("draft_sleepers", "commitment", "draft_ranks"):
        assert SECTION_FAILED in text_of(rt._secs[key]), key
    logged = workers.error_log_path().read_text(encoding="utf-8")
    assert "report section pool_luck TST" in logged and "report section draft_sleepers TST" in logged and "a real bug" in logged


def test_the_report_does_not_wait_for_the_draft_sections(rt, monkeypatch):
    release = threading.Event()
    real = fake_api.draft_sleepers
    monkeypatch.setattr(fake_api, "draft_sleepers", lambda *a, **k: (release.wait(20), real(*a, **k))[1])
    rt.set_mode("draft")
    rt.show()
    try:
        until(lambda: "draft_sleepers" in rt._secs, "the page")
        assert not rt.task.running and rt.draft_task.running and rt.current is not None
        assert "Working this out" in text_of(rt._secs["draft_sleepers"]) and rt._secs["draft_sleepers"].findChildren(QProgressBar)
    finally:
        release.set()
    until(rt.settled, "draft sections")
    assert "Expected from pick position" in text_of(rt._secs["draft_sleepers"]) and not rt._secs["draft_sleepers"].findChildren(QProgressBar)


def test_a_slow_report_says_it_is_loading_and_a_cancelled_one_stays_cancelled(rt, monkeypatch):
    from sealed_lab.types import Cancelled

    calls = []
    real = fake_api.set_report

    def slow(sc, fm, refresh=False, progress=None, cancel=None):
        calls.append(sc)
        if len(calls) > 1:
            return real(sc, fm, refresh=refresh, progress=progress, cancel=cancel)
        assert cancel.wait(20)
        raise Cancelled("Cancelled")
    monkeypatch.setattr(fake_api, "set_report", slow)
    assert "Choose a set" in rt.message.text()
    rt.show()
    until(lambda: "Loading the TST report" in rt.message.text(), "the loading line")
    rt.strip.cancelRequested.emit()
    until(lambda: not rt.task.running, "cancel")
    until(lambda t=time.monotonic(): time.monotonic() - t > 0.3, "a moment")
    assert len(calls) == 1 and "cancelled" in rt.message.text().lower()
    rt.hide()
    rt.show()                                                 # opened again: it loads
    until(lambda: rt.current is not None and rt.settled(), "report")
    assert not rt.message.isVisible()


def test_another_set_stops_the_draft_work_of_the_first(rt, monkeypatch):
    asked, release = [], threading.Event()

    def ds(sc, refresh=False):
        asked.append(("value", sc))
        if len(asked) == 1:
            release.wait(20)
        return dict(available=False, reason=f"value of {sc}")
    monkeypatch.setattr(fake_api, "draft_sleepers", ds)
    monkeypatch.setattr(fake_api, "color_commitment", lambda sc, refresh=False: (asked.append(("colors", sc)), dict(available=False, reason="none"))[1])
    import dataclasses

    other = "OTH"                                             # the fake backend answers for any code
    rt.refresh_sets(list(rt.statuses.values()) + [dataclasses.replace(rt.statuses["TST"], set_code=other)])
    rt.set_mode("draft")
    rt.show()
    try:
        until(lambda: asked == [("value", "TST")], "the first set")
        rt.select_set(other)
        until(lambda: rt.current is not None and rt.current["set_code"] == other, "the other set's report, meanwhile")
    finally:
        release.set()
    until(rt.settled, "draft sections")
    assert asked == [("value", "TST"), ("value", other), ("colors", other)] and "value of" in text_of(rt._secs["draft_sleepers"])
