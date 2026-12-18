"""Limited Lab shell (phase 1): the name, the Sealed | Draft switch, the tab order, the Deck Builder / Report following the mode,
the Deck Search event presets.  Offscreen Qt + the fake backend."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_ll_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from sealed_lab.gui import fake_api, helptext as H, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.report_tab import SECTION_MODES, Section, section_mode, sections_for_mode  # noqa: E402
from sealed_lab.gui.widgets import apply_theme, new_settings  # noqa: E402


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


def idle(win: MainWindow) -> bool:
    pt = win.pool_tab
    return not (win.sets_tab.busy or pt.task.running or pt.import_task.running or pt.check_task.running or win.datasets.dl_task.running)


@pytest.fixture()
def make_win(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "_closing", False)        # a main window closed by an earlier GUI test stops all new background jobs
    old = fake_api.fake_data_dir
    d = tmp_path / "17lands"
    d.mkdir()
    fake_api.fake_data_dir = str(d)
    made: list[MainWindow] = []

    def make(clear_settings: bool = True) -> MainWindow:
        fake_api.reset()
        if clear_settings:
            new_settings().clear()
        w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
        w.pool_tab.detector.timer.setInterval(5)
        w.show()
        wait_until(lambda: w.sets_tab.set_table.rowCount() == 2 and idle(w), what="initial set list")
        made.append(w)
        return w

    yield make
    for w in made:
        w.sets_tab.wait(3000)
        w.pool_tab.wait(3000)
        w.close()
    QApplication.processEvents()
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.fake_data_dir = old


def select_set(win: MainWindow, code: str) -> None:
    t = win.sets_tab.set_table
    for r in range(t.rowCount()):
        it = t.item(r, 0)
        if it is not None and (it.data(Qt.ItemDataRole.UserRole) or it.text()) == code:
            t.selectRow(r)
            return
    raise AssertionError(code)


def enable_draft_models(win: MainWindow, code: str = "TST") -> None:
    select_set(win, code)
    cb = win.sets_tab.panel.draft_cb
    wait_until(lambda: win.sets_tab.panel.draft_box.isVisibleTo(win.sets_tab.panel) and idle(win), what="draft option")
    cb.setChecked(True)
    wait_until(lambda: fake_api.get_option(code, "draft_formats") is True and idle(win), what="option saved")
    win.sets_tab.row_action_buttons(code)["update"].click()
    wait_until(lambda: idle(win) and "dbo1" in fake_api.set_status(code).formats, what="calculate with draft models")
    wait_until(lambda: "dbo1" in win.pool_tab.statuses[code].formats, what="pool tab status")


def paste(win: MainWindow) -> None:
    pt = win.pool_tab
    wait_until(lambda: "TST" in pt.statuses, what="set known")
    text = fake_api.sample_pool_text()
    pt.text.setPlainText(text)
    wait_until(lambda: pt.set_code == "TST" and pt.detector.idle() and not pt.check_task.running
               and pt._check_snapshot == ("TST", text), what="pool detected")


def visible_formats(pt) -> list[str]:
    return [f for f, row in pt.fmt_rows.items() if row.isVisibleTo(pt)]


# --------------------------------------------------------------------------- name, tabs, switch

def test_title_and_tab_order(make_win):
    win = make_win()
    assert win.windowTitle() == "Limited Lab"
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == [
        "Sets", "Report", "Deck Builder", "Draft Assistant", "Format Discovery", "My Events"]
    assert win.tabs.widget(1) is win.report_tab and win.tabs.widget(2) is win.pool_tab
    assert win.tabs.widget(3) is win.draft_assistant_tab and win.tabs.widget(4) is win.format_explorer_tab
    assert win.tabs.widget(5) is win.my_events_tab


def test_my_events_open_in_builder_follows_the_event_kind(make_win, monkeypatch):
    win = make_win()
    calls = []
    monkeypatch.setattr(win, "show_in_builder", lambda sc, fmt, text: calls.append((sc, fmt, text)))
    win.set_mode("sealed")
    text = "Deck\n1 X"
    win.open_event_in_builder("TST", "dbo3", text)
    assert win.mode() == "draft" and calls[-1] == ("TST", "bo3", text)      # the Sealed twin; Draft mode picks the draft model
    win.open_event_in_builder("TST", "bo1", text)
    assert win.mode() == "sealed" and calls[-1] == ("TST", "bo1", text)


def test_the_error_box_uses_the_display_name(make_win):
    win = make_win()
    win.show_error("something broke")
    assert win._dialogs[-1].windowTitle() == "Limited Lab"
    win._dialogs[-1].close()


def test_switch_is_top_left_of_the_tabs_and_defaults_to_sealed(make_win):
    win = make_win()
    sw = win.tabs.cornerWidget(Qt.Corner.TopLeftCorner)
    assert sw is win.mode_switch and sw.objectName() == "modeSwitch"
    assert win.tabs.cornerWidget(Qt.Corner.TopRightCorner) is win.credit
    assert win.mode() == "sealed" and sw.buttons["sealed"].isChecked() and not sw.buttons["draft"].isChecked()
    assert [sw.buttons[k].text() for k in ("sealed", "draft")] == ["Sealed", "Draft"]
    assert win.pool_tab.mode() == "sealed" and win.report_tab.mode() == "sealed"


def test_the_credit_shortens_before_a_tab_is_hidden(make_win):
    """The tabs come first: where they do not fit beside the long 17Lands credit, the credit takes its short wording (0.2.14's check on
    Linux, whose letters are wider, found "My Events" behind a scroll arrow at 1280 px)."""
    win = make_win()
    win.show()
    bar, credit = win.tabs.tabBar(), win.credit
    tabs = win.mode_switch.sizeHint().width() + bar.sizeHint().width()
    full, short = credit._text_width(credit._full), credit._text_width(credit._compact)
    assert short < full
    edge = win.width() - win.tabs.width()
    for width, wording in ((tabs + full + 20, credit._full), (tabs + full - 20, credit._compact), (tabs + short + 10, credit._compact),
                           (tabs + full + 20, credit._full)):
        if width + edge < win.minimumSizeHint().width():
            continue
        win.resize(width + edge, 800)
        QApplication.processEvents()
        assert credit.text() == wording, width
        assert bar.tabRect(bar.count() - 1).right() <= bar.width(), width


def test_switch_follows_clicks_emits_and_persists(make_win):
    win = make_win()
    seen: list[str] = []
    win.modeChanged.connect(seen.append)
    win.mode_switch.buttons["draft"].click()
    assert win.mode() == "draft" and seen == ["draft"]
    assert win.pool_tab.mode() == "draft" and win.report_tab.mode() == "draft"
    assert str(new_settings().value("mode")) == "draft"
    win.set_mode("sealed")
    assert seen == ["draft", "sealed"] and win.mode_switch.buttons["sealed"].isChecked()
    win.set_mode("sealed")
    assert seen == ["draft", "sealed"]                                          # no change, no signal
    win.set_mode("draft")
    win.close()
    workers.set_closing(False)
    win2 = make_win(clear_settings=False)                                       # a new window reads the saved mode
    assert win2.mode() == "draft" and win2.mode_switch.buttons["draft"].isChecked()
    assert win2.pool_tab.mode() == "draft" and win2.report_tab.mode() == "draft"


def test_sets_and_deck_search_do_not_follow_the_mode(make_win):
    win = make_win()
    sets_text = win.sets_tab.panel.draft_cb.text()
    t = win.deck_search_tab
    before = (t.mode, [b.isChecked() for b in t._format_boxes.values()])
    win.set_mode("draft")
    assert not hasattr(win.sets_tab, "set_mode") 
    assert win.sets_tab.panel.draft_cb.text() == sets_text
    assert (t.mode, [b.isChecked() for b in t._format_boxes.values()]) == before


# --------------------------------------------------------------------------- Deck Builder

def test_deck_builder_shows_only_the_sealed_formats_in_sealed_mode(make_win):
    win = make_win()
    pt = win.pool_tab
    paste(win)
    assert visible_formats(pt) == ["bo1", "bo3"] and not pt.draft_note.isVisibleTo(pt)
    enable_draft_models(win)
    assert visible_formats(pt) == ["bo1", "bo3"]                                # draft models exist, Sealed mode: still only Sealed
    assert pt.fmt() in ("bo1", "bo3")


def test_deck_builder_shows_only_the_draft_formats_in_draft_mode(make_win):
    win = make_win()
    pt = win.pool_tab
    paste(win)
    enable_draft_models(win)
    text = pt.text.toPlainText()
    win.set_mode("draft")
    assert visible_formats(pt) == ["dbo1", "dbo3"] and pt.fmt() in ("dbo1", "dbo3") and not pt.draft_note.isVisibleTo(pt)
    assert pt.fmt_labels["dbo1"].text().startswith("Draft (Bo1)") and pt.fmt_labels["dbo3"].text().startswith("Draft (Bo3)")
    assert pt.text.toPlainText() == text and pt.set_code == "TST"               # the pasted pool stays
    pt.fmt_dbo1.click()
    win.set_mode("sealed")
    assert visible_formats(pt) == ["bo1", "bo3"] and pt.fmt() == "bo1"          # the same queue in the other mode
    assert pt.text.toPlainText() == text
    win.set_mode("draft")
    assert pt.fmt() == "dbo1"


def test_draft_mode_without_draft_models_builds_with_the_sealed_model_and_says_so(make_win):
    win = make_win()
    pt = win.pool_tab
    paste(win)
    win.set_mode("draft")
    assert "dbo1" not in pt.statuses["TST"].formats
    assert pt.draft_note.isVisibleTo(pt) and pt.draft_note.text() == H.DRAFT_FALLBACK_NOTE
    assert pt.draft_note.text() == ("No draft models for this set yet: built with the Sealed model. "
                                    "Turn on \"Also build draft models\" in Sets and calculate.")
    assert visible_formats(pt) == ["bo1", "bo3"]                                # the Sealed model of the same queues
    pt.fmt_bo1.click()
    pt.build_btn.click()
    wait_until(lambda: pt.task.running or pt.result is not None, what="build start")
    wait_until(lambda: idle(win), what="build")
    assert pt.result.fmt == "bo1"
    assert pt.strip_draft_note.isVisibleTo(pt.pool_strip) or pt.strip_draft_note.isVisibleTo(pt)   # the collapsed result strip says it too
    win.set_mode("sealed")
    assert not pt.draft_note.isVisibleTo(pt) and not pt.strip_draft_note.isVisibleTo(pt)


def test_an_imported_draft_pool_switches_to_draft_mode(make_win):
    win = make_win()
    pt = win.pool_tab
    enable_draft_models(win)
    wait_until(lambda: "TST" in pt.statuses, what="set known")
    fake_api.arena_log_mode = "draft"
    try:
        pt.import_action.trigger()
        wait_until(lambda: idle(win) and win.mode() == "draft" and pt.set_code == "TST" and pt.fmt() == "dbo1", what="import")
    finally:
        fake_api.arena_log_mode = "ok"
    assert pt.fmt() in ("dbo1", "dbo3") and visible_formats(pt) == ["dbo1", "dbo3"]


# --------------------------------------------------------------------------- Report

def report_keys(rt) -> list[str]:
    return list(rt._secs)


def nav_keys(rt) -> list[str]:
    return [str(rt.nav.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(rt.nav.count())]


def report_loaded(win: MainWindow):
    rt = win.report_tab
    win.tabs.setCurrentWidget(rt)
    wait_until(lambda: rt.current is not None and not rt.task.running and rt._loaded_key == (rt.set_code(), rt.fmt()), what="report")
    return rt


def test_section_modes_table():
    assert section_mode("draft_sleepers") == "draft" and section_mode("notes") == "both"
    for k in ("summary", "glance", "pairs", "cards", "archetypes", "shape", "mulligans", "evolution", "compare", "pool", "cross_intro"):
        assert section_mode(k) == "sealed"
    assert set(SECTION_MODES.values()) <= {"sealed", "draft", "both"}
    parts = [Section("A", key="summary"), QLabel("intro"), Section("D", key="draft_sleepers"), Section("N", key="notes")]
    assert [getattr(w, "key", "") for w in sections_for_mode(parts, "sealed")] == ["summary", "", "notes"]
    assert [w.key for w in sections_for_mode(parts, "draft")] == ["draft_sleepers", "notes"]


def test_report_sections_follow_the_mode(make_win):
    win = make_win()
    rt = report_loaded(win)
    sealed = report_keys(rt)
    assert "summary" in sealed and "pairs" in sealed and "notes" in sealed and "draft_sleepers" not in sealed
    assert nav_keys(rt) == sealed
    win.set_mode("draft")
    wait_until(lambda: "draft_sleepers" in rt._secs, what="draft section")
    draft = report_keys(rt)
    assert draft[-1] == "notes" and set(draft[:-1]) == {"draft_sleepers", "commitment", "draft_ranks"} and nav_keys(rt) == draft
    assert not rt.findChildren(QLabel, "noDraftLine")
    assert rt.fmt() in ("bo1", "bo3") and rt.fmt_bo1.isEnabled()               # the Report's own Bo1 / Bo3 stays
    assert all(not a.isVisible() for a in (rt.cheat_action, rt.dossier_action, rt.export_action)) and rt.refresh_action.isVisible()   # Sealed-only actions in More
    win.set_mode("sealed")
    assert report_keys(rt) == sealed and "draft_sleepers" not in rt._secs
    assert all(a.isVisible() for a in (rt.cheat_action, rt.dossier_action, rt.export_action))


def test_report_draft_mode_with_no_draft_section_shows_a_muted_line(make_win, monkeypatch):
    win = make_win()
    for name in ("draft_sleepers", "color_commitment", "draft_rank_picks"):     # (an api with no Drafting sections)
        monkeypatch.setattr(fake_api, name, None)
    rt = report_loaded(win)
    win.set_mode("draft")
    assert report_keys(rt) == ["notes"]
    lab = rt.findChildren(QLabel, "noDraftLine")
    assert len(lab) == 1 and lab[0].text() == "No Draft sections for this set yet."


def test_report_of_a_provisional_set_in_both_modes(make_win):
    win = make_win()
    fake_api.add_pick_only_set("PRV", calculated=True)
    win.sets_tab.refresh()
    wait_until(lambda: win.sets_tab.set_table.rowCount() == 3 and idle(win), what="set list")
    wait_until(lambda: "PRV" in win.report_tab.statuses, what="report statuses")
    rt = win.report_tab
    win.tabs.setCurrentWidget(rt)
    rt.select_set("PRV")
    wait_until(lambda: rt.message.isVisible(), what="unavailable message")
    assert report_keys(rt) == []                                                # Sealed mode: the banner only
    win.set_mode("draft")
    wait_until(lambda: "draft_sleepers" in rt._secs, what="draft section")
    assert not rt.message.isVisible() and report_keys(rt) == ["draft_sleepers", "provisional_draft"]
    win.set_mode("sealed")
    assert rt.message.isVisible() and report_keys(rt) == []


# --------------------------------------------------------------------------- Deck Search presets

def search_ready(win: MainWindow):
    t = win.deck_search_tab
    win.show_deck_search_tab()
    wait_until(lambda: t.set_combo.count() >= 1 and t._meta_ok() and not t.task.running and bool(t._format_boxes), what="names loaded")
    return t


def ticked(t) -> set[str]:
    return {e for e, b in t._format_boxes.items() if b.isChecked()}


def test_deck_search_event_presets(make_win):
    win = make_win()
    t = search_ready(win)
    assert [b.text() for b in t.preset_btns.values()] == ["All", "Sealed", "Draft"]
    every = set(t._format_boxes)
    assert every == {"PremierDraft", "TradDraft", "Sealed", "TradSealed"} and ticked(t) == every
    t.preset_btns["sealed"].click()
    assert ticked(t) == {"Sealed", "TradSealed"} and t.selected_events() is not None
    t.preset_btns["draft"].click()
    assert ticked(t) == {"PremierDraft", "TradDraft"}
    t.preset_btns["all"].click()
    assert ticked(t) == every and t.selected_events() is None


def test_deck_search_presets_refresh_once_like_a_tick(make_win, monkeypatch):
    win = make_win()
    t = search_ready(win)
    n: list[int] = []
    orig = t._rebuild_chips
    monkeypatch.setattr(t, "_rebuild_chips", lambda *a: (n.append(1), orig(*a))[1])
    t.preset_btns["draft"].click()
    assert len(n) == 1                                                          # once, not once per box
