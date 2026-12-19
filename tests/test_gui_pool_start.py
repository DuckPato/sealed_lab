"""Deck Builder start page (UI polish step 6): open the latest pool from Arena, recent pools, paste as the second choice."""
from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api, widgets as W, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402


@pytest.fixture
def app():
    a = QApplication.instance() or QApplication([])
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.001"
    return a


def _wait_until(pred, timeout: float = 15.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture
def win(app, tmp_path):
    old_dd, old_mode = fake_api.fake_data_dir, fake_api.my_events_mode
    dd = tmp_path / "17lands"
    dd.mkdir()
    fake_api.fake_data_dir = str(dd)
    fake_api.reset()
    W.new_settings().clear()
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.show()
    _wait_until(lambda: w.sets_tab.set_table.rowCount() >= 2 and not w.sets_tab.busy, what="initial sets")
    yield w
    try:
        for t in (w.sets_tab, w.pool_tab, w.report_tab, w.deck_search_tab, w.draft_assistant_tab, w.my_events_tab):
            t.wait(3000)
        w.pool_tab.recent_task.wait(3000)
        w.close()
        w.deleteLater()
        QApplication.processEvents()
    finally:
        workers.set_closing(False)
        fake_api.fake_data_dir, fake_api.my_events_mode = old_dd, old_mode


def _open_builder(w):
    w.tabs.setCurrentWidget(w.pool_tab)
    _wait_until(lambda: not w.pool_tab.recent_task.running and w.pool_tab.recent_list.count() > 0, what="recent pools")


def test_start_page_lists_recent_pools_of_the_mode_and_opens_the_latest(win):
    pt = win.pool_tab
    _open_builder(win)
    assert pt.start_page.isVisibleTo(pt) and pt.paste_title.text() == "Or paste a pool"
    # Sealed mode: only the Sealed event; the main button is the blue one while nothing is pasted
    assert pt.recent_list.count() == 1 and "7–2" in pt.recent_list.item(0).text() and "TST" in pt.recent_list.item(0).toolTip()
    assert pt.latest_btn.isEnabled() and pt.latest_btn.objectName() == "primary" and pt.build_btn.objectName() != "primary"
    assert "Sealed" in pt.latest_note.text()
    pt.latest_btn.click()
    _wait_until(lambda: bool(pt.text.toPlainText().strip()), what="pool loaded")
    assert win.tabs.currentWidget() is pt and pt.set_code == "TST"
    assert pt.build_btn.objectName() == "primary" and pt.latest_btn.objectName() != "primary"
    # the Live pick shortcut left the Deck Builder; the results strip keeps one main action and a More menu
    assert [a.text() for a in pt.more_menu.actions()] == ["Score only", "Import MTGO deck…", "Pool trainer"]
    assert [a.text() for a in pt.strip_more_menu.actions()] == ["Copy pool", "Import from Arena", "Pool trainer"]
    assert not pt.strip_import_btn.isVisibleTo(pt)


def test_draft_mode_lists_drafts_newest_first(win):
    pt = win.pool_tab
    win.set_mode("draft")                         # the window's Sealed | Draft switch
    _open_builder(win)
    texts = [pt.recent_list.item(i).text() for i in range(pt.recent_list.count())]
    assert len(texts) == 2 and "Nov 05, 2026" in texts[0] and "Nov 01, 2026" in texts[1]
    assert pt.latest_btn.text() == "Open my latest draft from Arena"


def test_no_events_disables_the_main_button_with_a_reason(win):
    fake_api.my_events_mode = "empty"
    pt = win.pool_tab
    win.tabs.setCurrentWidget(pt)
    pt.load_recent()
    _wait_until(lambda: not pt.recent_task.running, what="recent pools read")
    QApplication.processEvents()
    assert not pt.latest_btn.isEnabled() and "No Sealed pool from Arena yet" in pt.latest_note.text()
    assert not pt.recent_list.isVisibleTo(pt)
