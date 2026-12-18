"""A set whose Sealed Bo1 games were all a themed event left out (config.THEMED_SEALED): draft + Bo3 only.  Every page that offers a Sealed
format copes: Bo1 is hidden or explained, nothing crashes, nothing offers an empty Bo1.  Offscreen Qt + the fake backend (`add_no_bo1_set`)."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_nb_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.widgets import apply_theme, new_settings  # noqa: E402

CODE = "SOS"
REASON = "Factionalized Sealed"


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
def win(qapp, tmp_path):
    fake_api.reset()
    fake_api.add_no_bo1_set(CODE)
    new_settings().clear()
    new_settings().setValue("report/set", CODE)
    new_settings().setValue("formatexplorer/set", CODE)
    new_settings().setValue("decksearch/set", CODE)
    old = fake_api.fake_data_dir
    fake_api.fake_data_dir = str(tmp_path)
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.resize(1500, 900)
    w.show()
    wait_until(lambda: w.sets_tab.set_table.rowCount() >= 2 and not w.sets_tab.busy, what="set list")
    yield w
    w.report_tab.task.wait(3000)
    w.format_explorer_tab.pair_page.wait(3000)
    w.format_explorer_tab.compare_page.wait(3000)
    w.deck_search_tab.wait(3000)
    w.pool_tab.wait(3000)
    w.sets_tab.wait(3000)
    w.close()
    QApplication.processEvents()
    fake_api.fake_data_dir = old


def _select(win, code):
    from PySide6.QtCore import Qt

    t = win.sets_tab.set_table
    for r in range(t.rowCount()):
        it = t.item(r, 0)
        if it is not None and (it.data(Qt.ItemDataRole.UserRole) or it.text()) == code:
            t.selectRow(r)
            return
    raise AssertionError(code)


def test_the_sets_tab_says_what_was_left_out_and_has_no_bo1_row(win):
    _select(win, CODE)
    p = win.sets_tab.panel
    wait_until(lambda: p.data_box.isVisibleTo(p) and "Reading the set" not in p.data_label.text(), what="data box")
    assert p.left_box.isVisibleTo(p)
    assert p.left_label.text() == ("Left out: 42,403 Sealed Best of 1 games of Factionalized Sealed (Apr 21 - May 15, 2026): "
                                   "themed pools, not regular Sealed.")
    assert "Bo1 Sealed" not in p.data_label.text() and "Bo3 Traditional Sealed" in p.data_label.text()
    _select(win, "TST")                                         # a set with nothing left out has no such box
    wait_until(lambda: p.code == "TST" and p.data_box.isVisibleTo(p), what="TST")
    assert not p.left_box.isVisibleTo(p) and "Bo1 Sealed" in p.data_label.text()


def test_the_report_tab_offers_only_bo3_and_explains_bo1(win):
    t = win.report_tab
    win.tabs.setCurrentWidget(t)
    wait_until(lambda: t.set_code() == CODE and t.current is not None and not t.task.running, what="report loaded")
    assert t.fmt() == "bo3" and not t.fmt_bo1.isEnabled() and t.fmt_bo3.isEnabled() and t.fmt_bo3.isChecked()
    assert REASON in t.fmt_bo1.toolTip() and "left out" in t.fmt_bo1.toolTip()
    assert t.current["fmt"] == "bo3"
    t.set_combo.setCurrentIndex(t.set_combo.findData("TST"))       # another set: its Bo1 is back, with its normal tip
    t._apply_set()
    assert t.fmt_bo1.isEnabled() and REASON not in t.fmt_bo1.toolTip()
    t.set_combo.setCurrentIndex(t.set_combo.findData("ALL"))       # "All sets" with the set among them: the lessons view loads
    t._apply_set()
    wait_until(lambda: not t.task.running, what="all sets")


def test_the_deck_builder_and_trainer_use_bo3(win):
    pt = win.pool_tab
    win.tabs.setCurrentWidget(pt)
    pt.set_combo.setCurrentIndex(pt.set_combo.findData(CODE))
    pt._on_set_chosen(0)
    pt._update_formats()
    QApplication.processEvents()
    assert pt.set_code == CODE
    assert not pt.fmt_bo1.isEnabled() and pt.fmt_bo3.isEnabled() and pt.fmt() == "bo3"
    assert REASON in pt.fmt_note.text() and pt.fmt_note.isVisibleTo(pt) and REASON in pt.fmt_bo1.toolTip()
    assert pt.start_trainer(CODE)
    wait_until(lambda: pt.trainer_state is not None and not pt.task.running, what="trainer pool")
    assert pt.trainer_state["sample"]["fmt"] == "bo3"
    pt.trainer_exit_btn.click()


def test_deck_search_has_no_bo1_events(win):
    t = win.deck_search_tab
    win.show_deck_search_tab()
    t.set_combo.setCurrentIndex(t.set_combo.findData(CODE))
    wait_until(lambda: t.set_code() == CODE and t._meta_ok() and not t.task.running, what="deck search meta")
    assert set(t._format_boxes) == {"PremierDraft", "TradDraft", "TradSealed"}        # no Sealed (Bo1) event box


def test_format_explorer_hides_bo1_and_the_comparison_explains_it(win):
    tab = win.format_explorer_tab
    win.tabs.setCurrentWidget(tab)
    tab.show_pair_cards()
    p = tab.pair_page
    wait_until(lambda: p.set_code() == CODE and p.data is not None and not p.task.running, what="cards by color pair")
    assert p.fmt_combo.findData("bo1") < 0 and p.fmt_combo.findData("bo3") >= 0 and p.fmt_combo.findData("draft") >= 0
    assert REASON in p.fmt_combo.toolTip()
    assert p.fmt() in ("bo3", "draft") and p.data.get("available", True)
    p.set_mode("sealed")                                          # the window's Sealed switch picks Bo3
    wait_until(lambda: p.fmt() == "bo3" and p.data is not None and p.data.get("fmt") == "bo3" and not p.task.running, what="bo3 cards")
    # Sealed vs Draft: starts on Bo3, Bo1 stays choosable and says why it has nothing
    tab.page_buttons["compare"].click()
    c = tab.compare_page
    c.sync()
    wait_until(lambda: tab.current_page() == "compare" and c.data is not None and not c.task.running, what="comparison")
    assert c.pair() == "bo3" and c.data["available"]
    ix = c.pair_combo.findData("bo1")
    c.pair_combo.setCurrentIndex(ix)
    c.sync()
    wait_until(lambda: c.data is not None and c.data.get("pair") == "bo1" and not c.task.running, what="bo1 comparison")
    assert c.data["available"] is False and REASON in c.data["reason"] and REASON in c.message.text()
    assert REASON in c.pair_combo.toolTip()
    # switching back to a normal set restores Bo1
    p.set_combo.setCurrentIndex(p.set_combo.findData("TST"))
    p._on_choice()
    assert p.fmt_combo.findData("bo1") >= 0 and REASON not in p.fmt_combo.toolTip()


def test_the_other_tabs_open_on_the_set_without_trouble(win):
    for tab in (win.draft_assistant_tab, win.my_events_tab, win.report_tab, win.sets_tab):
        win.tabs.setCurrentWidget(tab)
        QApplication.processEvents()
    st = fake_api.set_status(CODE)
    assert st.formats == ["bo3"] and "bo1" in st.no_sealed and st.left_out
    with pytest.raises(ValueError):
        fake_api.set_report(CODE, "bo1")
    assert fake_api.format_compare(CODE, "bo1")["available"] is False
