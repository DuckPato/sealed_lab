"""Tests for Task Z1 (shared look): set symbols & full names, idle progress hiding, More menus, spacing tokens, and My Events result badges."""
from __future__ import annotations

import types
import threading
import json
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtCore import QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from sealed_lab.gui import clipcheck, fake_api, widgets as W, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.ingest import setinfo  # noqa: E402
from sealed_lab.types import SetStatus  # noqa: E402

_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" fill="#000000"/></svg>'


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setenv("SEALED_LAB_NO_DATASET_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_NO_UPDATE_CHECK", "1")
    a = QApplication.instance() or QApplication([])
    W.apply_theme(a, "light")
    yield a
    W.apply_theme(a, "light")


def _wait_until(pred, timeout: float = 10.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def _make_win(tmp_path, monkeypatch):
    old_dd = fake_api.fake_data_dir
    dd = tmp_path / "17lands"
    dd.mkdir(exist_ok=True)
    fake_api.fake_data_dir = str(dd)
    fake_api.reset()
    W.new_settings().clear()
    win = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    win.show()
    _wait_until(lambda: win.sets_tab.set_table.rowCount() >= 2 and not win.sets_tab.busy, what="initial sets")
    return win, old_dd


def _close_win(win: MainWindow, old_dd: str, monkeypatch) -> None:
    try:
        win.sets_tab.wait(3000)
        win.pool_tab.wait(3000)
        win.report_tab.wait(3000)
        win.deck_search_tab.wait(3000)
        win.draft_assistant_tab.wait(3000)
        win.my_events_tab.wait(3000)
        win.close()
        win.deleteLater()
        QApplication.processEvents()
    finally:
        workers.set_closing(False)
        fake_api.fake_data_dir = old_dd


# --------------------------------------------------------------------------- 1. Set symbols, metadata cache & names

def test_setinfo_single_request_caches_meta_and_svgs_in_app_home(tmp_path, monkeypatch):
    """One Scryfall all-sets request caches full name + icon URL in APP_HOME; SVGs cache under APP_HOME/set_icons."""
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    meta_calls = []
    svg_calls = []

    def fake_fetch_all():
        meta_calls.append(1)
        dates = {"TST": "2026-01-01", "HOB": "2026-06-01"}
        meta = {
            "TST": {"released_at": "2026-01-01", "name": "Test Set", "icon_svg_uri": "https://svgs.scryfall.io/sets/tst.svg"},
            "HOB": {"released_at": "2026-06-01", "name": "The Hobbit", "icon_svg_uri": "https://svgs.scryfall.io/sets/hob.svg"},
        }
        return dates, meta

    def fake_svg(url: str) -> bytes:
        svg_calls.append(url)
        return _SVG

    monkeypatch.setattr(setinfo, "_fetch_all", fake_fetch_all)
    monkeypatch.setattr(setinfo, "_fetch_svg", fake_svg)

    got = setinfo.set_metadata(["TST", "HOB"], fetch=True)
    assert len(meta_calls) == 1
    assert got["HOB"]["name"] == "The Hobbit" and got["TST"]["name"] == "Test Set"
    assert (tmp_path / "scryfall_sets.json").exists()

    # Second call reads from disk cache without hitting Scryfall again.
    got2 = setinfo.set_metadata(["HOB"], fetch=True)
    assert len(meta_calls) == 1 and got2["HOB"]["name"] == "The Hobbit"

    # SVG is fetched once and cached under APP_HOME/set_icons/<CODE>.svg.
    b1 = setinfo.set_icon_svg("HOB", got["HOB"]["icon_svg_uri"], fetch=True)
    b2 = setinfo.set_icon_svg("HOB", got["HOB"]["icon_svg_uri"], fetch=True)
    assert b1 == _SVG and b2 == _SVG and len(svg_calls) == 1
    assert (tmp_path / "set_icons" / "HOB.svg").exists()

    # Offline / fetch=False returns cached file without calling network; uncached set returns None.
    assert setinfo.set_icon_svg("HOB", got["HOB"]["icon_svg_uri"], fetch=False) == _SVG
    assert setinfo.set_icon_svg("TST", got["TST"]["icon_svg_uri"], fetch=False) is None
    assert len(svg_calls) == 1


def test_reading_set_names_never_waits_for_a_download(tmp_path, monkeypatch):
    """The GUI thread reads with fetch=False: it must not wait for the lock a slow download on another thread holds."""
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(10)
        return {"NEW": "2026-01-01"}, {"NEW": {"name": "New Set", "released_at": "2026-01-01", "icon_svg_uri": ""}}

    monkeypatch.setattr(setinfo, "_fetch_all", slow)
    t = threading.Thread(target=lambda: setinfo.set_metadata(["NEW"], fetch=True), daemon=True)
    t.start()
    assert started.wait(5)
    t0 = time.monotonic()
    assert setinfo.set_metadata(None, fetch=False) == {} and setinfo.release_dates(["NEW"], fetch=False) == {}
    assert time.monotonic() - t0 < 2
    release.set()
    t.join(5)
    assert setinfo.set_metadata(None, fetch=False)["NEW"]["name"] == "New Set"


def test_a_new_set_missing_from_an_older_list_is_fetched(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    (tmp_path / "scryfall_sets.json").write_text(json.dumps(dict(
        fetched_at=0, sets={"OLD": "2020-01-01"}, meta={"OLD": {"name": "Old Set", "released_at": "2020-01-01", "icon_svg_uri": ""}})), encoding="utf-8")
    calls = []

    def fetch_all():
        calls.append(1)
        return {"OLD": "2020-01-01", "NEW": "2026-01-01"}, {c: {"name": n, "released_at": "", "icon_svg_uri": ""} for c, n in (("OLD", "Old Set"), ("NEW", "New Set"))}

    monkeypatch.setattr(setinfo, "_fetch_all", fetch_all)
    api = types.SimpleNamespace(set_metadata=setinfo.set_metadata, set_icon_svg=setinfo.set_icon_svg)
    store = W.SetInfoStore(api)
    store.ensure_codes(["NEW", "OLD"])
    _wait_until(lambda: store.name("NEW") == "New Set", what="the new set's name")
    assert calls == [1] and store.label("NEW") == "New Set  NEW"


def test_symbols_come_from_scryfall_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    asked = []
    monkeypatch.setattr(setinfo, "_fetch_svg", lambda u: asked.append(u) or _SVG)
    for bad in ("https://example.com/x.svg", "http://svgs.scryfall.io/x.svg", "https://scryfall.io.example.com/x.svg", "file:///c:/x.svg"):
        assert setinfo.set_icon_svg("TST", bad, fetch=True) is None
    assert asked == []


def test_offline_badge_fixed_box_zero_jump_and_svg_tinting(app):
    """Offline/unknown set renders a plain rounded badge with the exact same pixel box as an SVG; no geometry jump on SVG arrival."""
    store = W.SetInfoStore.for_api(fake_api)
    store.set_meta_local({"TST": {"name": "Test Set"}, "ZZZ": {"name": ""}})
    store.set_svg_local("TST", None)

    badge = W.SetBadge(fake_api, heading=True)
    badge.set_code("TST")
    badge.show()
    QApplication.processEvents()
    before_icon_sz = badge.icon_label.size()
    before_pm_sz = badge.icon_label.pixmap().deviceIndependentSize().toSize()
    assert before_icon_sz == before_pm_sz

    # SVG arrives asynchronously -> exact same box size (zero layout jump)
    store.set_svg_local("TST", _SVG)
    QApplication.processEvents()
    after_icon_sz = badge.icon_label.size()
    after_pm_sz = badge.icon_label.pixmap().deviceIndependentSize().toSize()
    assert after_icon_sz == before_icon_sz and after_pm_sz == before_pm_sz

    # Offline unknown set shows code without crashing
    off = W.SetBadge(fake_api)
    off.set_code("ZZZ")
    assert off.text() == "ZZZ" and off.code_label.text() == "ZZZ" and not off.name_label.isVisible()

    # Tinted SVG adapts cleanly to both dark ink (Day) and light ink (Night)
    pm_dark_ink = W.render_set_pixmap("TST", _SVG, QColor("#18181b"))
    pm_light_ink = W.render_set_pixmap("TST", _SVG, QColor("#f4f4f5"))
    img_d, img_l = pm_dark_ink.toImage(), pm_light_ink.toImage()
    c_d = img_d.pixelColor(img_d.width() // 2, img_d.height() // 2)
    c_l = img_l.pixelColor(img_l.width() // 2, img_l.height() // 2)
    assert c_d.alpha() > 200 and c_l.alpha() > 200
    assert c_d.red() < 40 and c_l.red() > 230

    store.set_svg_local("TST", None)
    badge.close()
    off.close()


def test_set_combo_keeps_code_visible_and_preserves_newest_first(app):
    """SetCombo shows full name + code, preserves newest-first order, and elides only the name when narrow."""
    store = W.SetInfoStore.for_api(fake_api)
    store.set_meta_local({
        "AFR": {"name": "Adventures in the Forgotten Realms"},
        "HOB": {"name": "The Hobbit"},
    })
    combo = W.SetCombo(fake_api)
    combo.set_codes(["HOB", "AFR"])
    assert [combo.itemData(i) for i in range(combo.count())] == ["HOB", "AFR"]
    assert combo.itemText(0) == "The Hobbit  HOB"
    assert combo.itemText(1) == "Adventures in the Forgotten Realms  AFR"
    assert not combo.itemIcon(0).isNull() and combo.iconSize() == QSize(W.SET_ICON_W, W.SET_ICON_H)

    # Even when squeezed narrow, tooltip holds the full text (clipcheck clean)
    combo.setCurrentIndex(1)
    combo.setFixedWidth(130)
    combo.show()
    QApplication.processEvents()
    assert combo.is_elided()
    assert "Adventures in the Forgotten Realms  AFR" in combo.toolTip()
    assert clipcheck.audit(combo) == []
    combo.close()


# --------------------------------------------------------------------------- 2. Progress bars hidden when idle (zero jump)

def test_busy_strip_hidden_when_idle_and_constant_height(app):
    strip = W.BusyStrip()
    strip.show()
    QApplication.processEvents()
    h_idle = strip.height()
    assert not strip.bar.isVisibleTo(strip)
    assert not strip.cancel_btn.isVisibleTo(strip)
    assert strip.label.text() == ""

    strip.begin("Working…")
    QApplication.processEvents()
    assert strip.bar.isVisibleTo(strip)
    assert strip.cancel_btn.isVisibleTo(strip) and strip.cancel_btn.isEnabled()
    assert strip.height() == h_idle

    strip.update_progress(0.45, "Step 2")
    QApplication.processEvents()
    assert strip.bar.value() == 450 and strip.label.text() == "Step 2"
    assert strip.height() == h_idle

    strip.end("Ready")
    QApplication.processEvents()
    assert not strip.bar.isVisibleTo(strip)
    assert not strip.cancel_btn.isVisibleTo(strip)
    assert strip.label.text() == ""                                  # "Ready" / "Idle" suppressed
    assert strip.height() == h_idle
    strip.close()


def test_sets_tab_idle_progress_bar_hidden_and_no_jump(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint

    win, old_dd = _make_win(tmp_path, monkeypatch)
    try:
        st = win.sets_tab
        assert not st.progress.isVisibleTo(st)
        assert not st.cancel_btn.isVisibleTo(st)
        assert not st.calc_box.isVisibleTo(st)
        top_table_y = st.set_table.mapTo(st, QPoint(0, 0)).y()
        top_panel_y = st.panel.mapTo(st, QPoint(0, 0)).y()

        monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.08")
        st.enqueue("NEO")
        _wait_until(lambda: st.running == "NEO", what="running")
        QApplication.processEvents()
        assert st.progress.isVisibleTo(st)
        assert st.cancel_btn.isVisibleTo(st) and st.cancel_btn.isEnabled()
        assert st.set_table.mapTo(st, QPoint(0, 0)).y() == top_table_y
        assert st.panel.mapTo(st, QPoint(0, 0)).y() == top_panel_y

        st.cancel_running()
        _wait_until(lambda: not st.running and not st.busy, what="cancelled")
        QApplication.processEvents()
        assert not st.progress.isVisibleTo(st)
        assert not st.cancel_btn.isVisibleTo(st)
        assert not st.calc_box.isVisibleTo(st)
        assert st.set_table.mapTo(st, QPoint(0, 0)).y() == top_table_y
    finally:
        _close_win(win, old_dd, monkeypatch)


# --------------------------------------------------------------------------- 3. One main blue button per page & "More" menus

def test_one_primary_button_per_tab_and_more_menus_keep_tooltips(app, tmp_path, monkeypatch):
    win, old_dd = _make_win(tmp_path, monkeypatch)
    try:
        # Check every top-level tab has at most one visible primary blue button
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            QApplication.processEvents()
            page = win.tabs.widget(i)
            primaries = [b for b in page.findChildren(QPushButton, "primary") if b.isVisibleTo(page)]
            assert len(primaries) <= 1, f"{win.tabs.tabText(i)} has {len(primaries)} visible primary buttons"

        # Report tab: 1 "More" button holding the 4 rare actions with tooltips preserved
        rt = win.report_tab
        assert rt.more_btn.text() == "More" and rt.more_btn.menu() is rt.more_menu
        assert rt.more_menu.toolTipsVisible()
        r_acts = rt.more_menu.actions()
        assert [a.text() for a in r_acts] == ["Recalculate report", "Cheat sheet\u2026", "Archetype dossier\u2026", "Export…"]
        assert all(a.toolTip().strip() for a in r_acts)
        assert rt.more_btn.focusPolicy() != Qt.FocusPolicy.NoFocus

        # Deck Builder: "Open my latest pool from Arena" is the main button while nothing is pasted, "Build best decks" once a pool is;
        # "Import from Arena log" beside Build + "More" with the rest, with tooltips preserved
        pt = win.pool_tab
        assert pt.latest_btn.objectName() == "primary" and pt.build_btn.objectName() != "primary"
        assert pt.build_btn.text() == "Build best decks"
        assert pt.more_btn.text() == "More" and pt.more_btn.menu() is pt.more_menu
        assert pt.more_menu.toolTipsVisible()
        p_acts = pt.more_menu.actions()
        assert [a.text() for a in p_acts] == ["Score only", "Import MTGO deck…", "Pool trainer"]
        assert all(a.toolTip().strip() for a in p_acts)
        assert pt.more_btn.focusPolicy() != Qt.FocusPolicy.NoFocus
        assert pt.import_btn.isVisibleTo(pt) and pt.import_btn.text() == "Import from Arena log" and pt.import_btn.toolTip()
        assert pt.import_btn.isEnabled() == pt.import_action.isEnabled()

        # Shared SetCombo in the window corner, Deck Builder's ambiguous-paste chooser, and Deck Search's set filter
        for combo in (win.set_combo, pt.set_combo, win.deck_search_tab.set_combo):
            assert isinstance(combo, W.SetCombo)
    finally:
        _close_win(win, old_dd, monkeypatch)


# --------------------------------------------------------------------------- 4. My Events result badges

def test_result_badge_tones_and_text_always_kept(app):
    # Green: trophy or wins > losses
    assert W.result_badge_tone(7, 2, completed=True, fmt="bo1") == "good"
    assert W.result_badge_tone(7, 0, completed=False, fmt="dbo1") == "good"
    assert W.result_badge_tone(3, 0, completed=True, fmt="dbo3") == "good"
    assert W.result_badge_tone(4, 0, completed=True, fmt="bo3") == "good"
    assert W.result_badge_tone(5, 3, completed=True, fmt="bo1") == "good"
    # Red: losses > wins
    assert W.result_badge_tone(2, 3, completed=True, fmt="bo1") == "bad"
    assert W.result_badge_tone(0, 3, completed=True, fmt="dbo1") == "bad"
    # Grey: even or unfinished (non-trophy)
    assert W.result_badge_tone(3, 3, completed=True, fmt="bo1") == "neutral"
    assert W.result_badge_tone(2, 1, completed=False, fmt="bo1") == "neutral"
    assert W.result_badge_tone(None, None, completed=False, fmt="bo1") == "neutral"

    # My Events table attaches RESULT_TONE_ROLE while preserving the record text ("7–2", etc.)
    from sealed_lab.gui.my_events_tab import MyEventsTab

    fake_api.reset()
    tab = MyEventsTab(fake_api)
    tab.show()
    _wait_until(lambda: not tab.task.running and tab.table.rowCount() == 3, what="my events loaded")
    try:
        recs = [(tab.table.item(r, 3).text(), tab.table.item(r, 3).data(W.RESULT_TONE_ROLE)) for r in range(3)]
        assert recs[0] == ("In progress", "neutral")
        assert recs[1] == ("2\u20131 (in progress)", "neutral")
        assert recs[2] == ("7\u20132", "good")
        # Also confirm a completed losing event renders red while keeping record text
        tab.events.append(dict(tab.events[2], key="loss1", wins=1, losses=3, completed=True))
        tab._fill_table()
        assert tab.table.item(3, 3).text() == "1\u20133"
        assert tab.table.item(3, 3).data(W.RESULT_TONE_ROLE) == "bad"
    finally:
        tab.wait(3000)
        tab.close()


# --------------------------------------------------------------------------- 5. Shared layout tokens across tabs

def test_shared_page_margins_and_spacing(app, tmp_path, monkeypatch):
    win, old_dd = _make_win(tmp_path, monkeypatch)
    try:
        for tab in (win.sets_tab, win.report_tab, win.pool_tab, win.draft_assistant_tab, win.deck_search_tab, win.my_events_tab):
            m = tab.layout().contentsMargins()
            assert (m.left(), m.top(), m.right(), m.bottom()) == (W.UI_PAGE_MARGIN,) * 4
            assert tab.layout().spacing() == W.UI_SECTION_GAP
    finally:
        _close_win(win, old_dd, monkeypatch)
