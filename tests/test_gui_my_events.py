"""My events tab: offscreen Qt + the fake backend."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ["SEALED_LAB_FAKE_API"] = "1"
os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
_CFG = tempfile.mkdtemp(prefix="sealed_lab_me_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api, workers  # noqa: E402
from sealed_lab.gui.my_events_tab import (  # noqa: E402
    EMPTY_DETAILED_OFF,
    EMPTY_NO_EVENTS,
    EMPTY_NO_LOG,
    PICK_COLUMNS,
    MyEventsTab,
)
from sealed_lab.gui.widgets import apply_theme  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def wait_until(pred, timeout: float = 15.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture()
def tab(qapp, monkeypatch):
    monkeypatch.setattr(workers, "_closing", False)
    monkeypatch.setattr(fake_api, "my_events_mode", "ok")
    t = MyEventsTab(fake_api)
    t.resize(1000, 700)
    t.show()
    wait_until(lambda: t.events and not t.task.running, what="first refresh on show")
    yield t
    t.wait(3000)
    t.close()
    QApplication.processEvents()


def rows(t) -> list[list[str]]:
    return [[t.table.item(r, c).text() for c in range(t.table.columnCount())] for r in range(t.table.rowCount())]


def test_rows_columns_and_record_text(tab):
    assert [tab.table.horizontalHeaderItem(c).text() for c in range(6)] == ["Date", "Event", "Format", "Record", "Model score", "Cards"]
    r = rows(tab)
    assert [x[1] for x in r] == ["Premier Draft \u2014 TST", "Traditional Draft \u2014 TST", "Sealed \u2014 TST"]
    assert [x[2] for x in r] == ["Draft Bo1", "Draft Bo3", "Sealed Bo1"]
    assert [x[3] for x in r] == ["In progress", "2\u20131 (in progress)", "7\u20132"]
    assert [x[4] for x in r] == ["\u2014", "61", "74"] and [x[5] for x in r] == ["42", "42", "84"]
    assert r[2][0] == "2026-10-24 11:03"
    assert "3 events in your journal" in tab.info_label.text() and "Nov 05, 2026 20:20" in tab.info_label.text()


def test_filter(tab):
    tab.filter_combo.setCurrentIndex(1)                       # Sealed
    assert [x[2] for x in rows(tab)] == ["Sealed Bo1"]
    tab.filter_combo.setCurrentIndex(2)                       # Draft
    assert [x[2] for x in rows(tab)] == ["Draft Bo1", "Draft Bo3"]
    tab.filter_combo.setCurrentIndex(0)
    assert tab.table.rowCount() == 3


def test_details_and_view_switch(tab):
    tab.table.selectRow(0)                                    # unfinished Premier Draft
    assert tab.deck_list.count() == 25 and tab.deck_list.item(24).text() == "8 Island"
    assert tab.rest_list.count() > 0 and "Deck (" in tab.deck_title.text()
    assert not tab.view_bar.isHidden() and tab.stack.currentIndex() == 0
    tab.table.selectRow(2)                                    # Sealed: no Deck | Picks switch
    assert tab.view_bar.isHidden() and tab.stack.currentIndex() == 0
    assert "Sealed" in tab.detail_head.text() and "7\u20132" in tab.detail_badge.text() and tab.detail_badge.tone() == "good"


def test_pick_review_table(tab):
    tab.table.selectRow(0)
    tab.view_picks_btn.click()
    wait_until(lambda: tab.picks_table.rowCount() == 42 and not tab.review_task.running, what="review")
    assert [tab.picks_table.horizontalHeaderItem(c).text() for c in range(6)] == PICK_COLUMNS
    assert tab.picks_label.isHidden() and not tab.picks_table.isHidden()
    assert tab.picks_values_label.text() == "Values from: Sealed Bo1 (no draft model)"
    assert "tested in simulated drafts only" in tab.picks_note_label.text()
    cells = [[tab.picks_table.item(r, c).text() for c in range(6)] for r in range(42)]
    assert cells[0][0] == "P1p1" and cells[41][0] == "P3p14"
    assert any("known" in c[4] for c in cells) and any(" of " in c[4] and "known" not in c[4] for c in cells)
    rows_ = fake_api.my_event_review("c3")["rows"]
    miss = [r for r, row in enumerate(rows_) if row["value_diff_pp"] is not None and row["value_diff_pp"] <= -2.0]
    ok = [r for r, row in enumerate(rows_) if row["value_diff_pp"] is not None and row["value_diff_pp"] > -2.0]
    assert miss and ok
    assert tab.picks_table.item(miss[0], 1).foreground().color() != tab.picks_table.item(ok[0], 1).foreground().color()


def test_pick_review_empty_state_and_latest_request_wins(tab):
    tab.table.selectRow(1)                                    # the Traditional Draft: its picks are gone from the log
    tab.view_picks_btn.click()
    wait_until(lambda: not tab.picks_label.isHidden() and "no longer in Arena's log" in tab.picks_label.text(), what="reason")
    assert tab.picks_table.isHidden() and tab.picks_table.rowCount() == 0
    tab.table.selectRow(0)                                    # change events while a worker is busy: the last wish ends up shown
    tab.table.selectRow(1)
    tab.table.selectRow(0)
    wait_until(lambda: tab.picks_table.rowCount() == 42 and not tab.review_task.running, what="latest request")
    tab.table.selectRow(2)                                    # Sealed: back on the deck view
    assert tab.stack.currentIndex() == 0


def test_open_in_builder_payload(tab):
    got = []
    tab.openInBuilderRequested.connect(lambda sc, fmt, text: got.append((sc, fmt, text)))
    tab.table.selectRow(1)
    assert tab.builder_btn.isEnabled()
    tab.builder_btn.click()
    assert len(got) == 1
    sc, fmt, text = got[0]
    assert (sc, fmt) == ("TST", "dbo3") and text.startswith("Deck\n") and "1 " in text      # the event's own format
    assert text == tab.shown[1]["builder_text"]


def test_refresh_button_runs_again(tab):
    calls = []
    orig = fake_api.refresh_my_events
    tab.api = type("A", (), {"refresh_my_events": staticmethod(lambda: calls.append(1) or orig()), "my_events": staticmethod(fake_api.my_events)})
    tab.refresh_btn.click()
    wait_until(lambda: calls and not tab.task.running, what="refresh")
    assert len(calls) == 1 and tab.refresh_btn.isEnabled() and tab.table.rowCount() == 3


@pytest.mark.parametrize("mode,text", [("not_found", EMPTY_NO_LOG), ("detailed_off", EMPTY_DETAILED_OFF), ("empty", EMPTY_NO_EVENTS)])
def test_empty_states(qapp, monkeypatch, mode, text):
    monkeypatch.setattr(workers, "_closing", False)
    monkeypatch.setattr(fake_api, "my_events_mode", mode)
    t = MyEventsTab(fake_api)
    t.show()
    wait_until(lambda: t._info and not t.task.running, what="refresh")
    assert t.empty_label.isVisibleTo(t) and t.empty_label.text() == text and t.table.rowCount() == 0
    assert not t.builder_btn.isEnabled()
    assert "Detailed Logs (Plugin Support)" in EMPTY_DETAILED_OFF and "Options > Account" in EMPTY_DETAILED_OFF
    t.wait(3000)
    t.close()


def test_fake_review_follows_the_sets_draft_formats(monkeypatch):
    from sealed_lab.gui import fake_api
    assert fake_api.my_event_review("c3")["values_from"] == "Sealed Bo1 (no draft model)"
    monkeypatch.setitem(fake_api._models["TST"], "formats", ["bo3", "bo1", "dbo3", "dbo1"])
    rev = fake_api.my_event_review("c3")
    assert rev["values_from"] == "Draft Bo1" and {r["values_from"] for r in rev["rows"]} == {"Draft Bo1"}
