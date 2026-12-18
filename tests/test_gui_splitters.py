"""Resizable panels: every splitter moves by a real mouse drag, keeps its panes visible, remembers its position between windows,
and goes back to its default on a double click.  Offscreen Qt + the fake backend; settings go to a scratch .ini file."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_split_cfg_")
os.environ["SEALED_LAB_SETTINGS"] = os.path.join(_CFG, "settings.ini")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.widgets import CardPreview, apply_theme, new_settings  # noqa: E402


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


def settle(n: int = 4) -> None:
    for _ in range(n):
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture()
def windows(qapp, tmp_path):
    """build(w, h) -> a shown MainWindow on the fake backend; all are closed afterwards."""
    fake_api.reset()
    new_settings().clear()
    old = fake_api.fake_data_dir
    fake_api.fake_data_dir = str(tmp_path)
    made: list[MainWindow] = []

    def build(w: int = 1400, h: int = 900) -> MainWindow:
        win = MainWindow(fake_api, auto_refresh=True, auto_check=False)
        win.resize(w, h)
        win.show()
        made.append(win)
        wait_until(lambda: win.sets_tab.set_table.rowCount() == 2 and not win.sets_tab.busy, what="set list")
        return win

    yield build
    for win in made:
        win.sets_tab.wait(3000)
        win.pool_tab.wait(3000)
        win.deck_search_tab.wait(3000)
        win.close()
    QApplication.processEvents()
    fake_api.fake_data_dir = old


# --------------------------------------------------------------------------- mouse helpers

def _mouse(handle, kind, gpos: QPoint, button, buttons) -> None:
    """A mouse event at the global position `gpos` (fixed on the screen while the handle moves under it)."""
    ev = QMouseEvent(kind, QPointF(handle.mapFromGlobal(gpos)), QPointF(gpos), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(handle, ev)


def drag(split, dx: int, idx: int = 1) -> int:
    """Press the splitter's handle `idx`, move the mouse `dx` px along the splitter's axis (in steps), release.  Returns how far the
    handle really moved."""
    handle = split.handle(idx)
    horiz = split.orientation() == Qt.Orientation.Horizontal
    before = handle.pos().x() if horiz else handle.pos().y()
    start = handle.mapToGlobal(handle.rect().center())
    L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    _mouse(handle, QEvent.Type.MouseButtonPress, start, L, L)
    steps = 6
    for i in range(1, steps + 1):
        d = round(dx * i / steps)
        _mouse(handle, QEvent.Type.MouseMove, start + (QPoint(d, 0) if horiz else QPoint(0, d)), N, L)
        QApplication.processEvents()
    end = start + (QPoint(dx, 0) if horiz else QPoint(0, dx))
    _mouse(handle, QEvent.Type.MouseButtonRelease, end, L, N)
    settle()
    return (handle.pos().x() if horiz else handle.pos().y()) - before


def double_click(split, idx: int = 1) -> None:
    handle = split.handle(idx)
    c = handle.mapToGlobal(handle.rect().center())
    L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    _mouse(handle, QEvent.Type.MouseButtonPress, c, L, L)
    _mouse(handle, QEvent.Type.MouseButtonRelease, c, L, N)
    _mouse(handle, QEvent.Type.MouseButtonDblClick, c, L, L)
    _mouse(handle, QEvent.Type.MouseButtonRelease, c, L, N)
    settle()


def shown_sizes(split) -> list[int]:
    return [sz for i, sz in enumerate(split.sizes()) if not split.widget(i).isHidden()]


def expected_default(split) -> list[int]:
    """The sizes a reset must give: those the code set, scaled to the splitter's size now (fixed panes keep their pixels)."""
    d, fixed = split._default_sizes, split._fixed_sizes
    idx = [i for i in range(split.count()) if not split.widget(i).isHidden()]
    total = (split.width() if split.orientation() == Qt.Orientation.Horizontal else split.height()) - split.handleWidth() * (len(idx) - 1)
    free = [i for i in idx if i not in fixed]
    left = total - sum(fixed[i] for i in idx if i in fixed)
    w = sum(d[i] for i in free)
    return [fixed[i] if i in fixed else int(left * d[i] / w) for i in idx]


def all_visible_in(split) -> bool:
    """Every shown pane has room and lies inside the splitter."""
    r = split.rect()
    for i in range(split.count()):
        w = split.widget(i)
        if w.isHidden():
            continue
        g = w.geometry()
        if g.width() <= 0 or g.height() <= 0 or not r.adjusted(-1, -1, 1, 1).contains(g):
            return False
    return True


# --------------------------------------------------------------------------- the splitters

def _tab(win, tab):
    win.tabs.setCurrentWidget(tab)
    settle()


def prep_pairs(win):
    _tab(win, win.format_explorer_tab)
    win.format_explorer_tab.show_pair_cards()
    p = win.format_explorer_tab.pair_page
    wait_until(lambda: p.data is not None and not p.task.running, what="pair cards")
    return p.body_split


def prep_report(win):
    _tab(win, win.report_tab)
    rt = win.report_tab
    wait_until(lambda: rt.current is not None and not rt.task.running, what="report")
    return rt.main_split


def prep_live_h(win):
    win.open_live_pick()
    settle()
    return win.draft_assistant_tab.live_panel.split


def _show_missing(win):
    win.open_live_pick()
    lp = win.draft_assistant_tab.live_panel
    cards = [{"name": f"Card {i}", "colors": "WUBRG"[i % 5], "rarity": "common", "value_pp": 1.0 - i * 0.2, "card_id": i}
             for i in range(5)]
    lp._populate_missing({"cards": cards}, 1, True)
    settle(8)
    return lp


def prep_live_v(win):
    return _show_missing(win).vsplit


def prep_colors_v(win):
    da = win.draft_assistant_tab
    win.open_live_pick()
    da.set_combo.setCurrentIndex(da.set_combo.findData("TST"))     # the one set with a model
    da._apply_set()
    settle()
    lp = da.live_panel
    c0, c1, c2 = (fake_api._CARDS[i]["name"] for i in (0, 1, 2))
    lp.manual_pack_edit.setPlainText(f"{c0}\n{c2}")
    lp.manual_picked_edit.setPlainText(f"{c0}\n{c1}\n{c2}")
    lp.rank_manual_pack()
    wait_until(lambda: lp.last_result is not None and not lp.rank_task.running, what="ranking")
    da.tabs.setCurrentWidget(da.colors_panel)
    settle()
    wait_until(lambda: da.colors_panel.color_table.rowCount() >= 5, what="colors")
    return da.colors_panel.colors_split


def _my_events(win):
    _tab(win, win.my_events_tab)
    wait_until(lambda: win.my_events_tab.events and not win.my_events_tab.task.running, what="events")
    return win.my_events_tab


def prep_me_v(win):
    return _my_events(win).split


def prep_me_h(win):
    return _my_events(win).deck_split


def prep_me_h2(win):
    return _my_events(win).detail_split


def prep_decksearch(win):
    win.tabs.setCurrentWidget(win.format_explorer_tab)
    win.show_deck_search_tab()
    t = win.deck_search_tab
    wait_until(lambda: t.set_combo.count() >= 1 and not t.task.running, what="names")
    t.card_edit.setText("Dawn Knight")
    t.search_btn.click()
    wait_until(lambda: t.searched is not None and not t.task.running, what="search")
    settle()
    return t.body


def prep_pool_left(win):
    _tab(win, win.pool_tab)
    return win.pool_tab.left


def prep_sets_v(win):
    _tab(win, win.sets_tab)
    win.sets_tab.log_action.setChecked(True)
    settle(8)
    return win.sets_tab.vsplit


CASES = {
    "pairs": (prep_pairs, "formatexplorer/pairs"),
    "report": (prep_report, "report/nav"),
    "live_h": (prep_live_h, "livepick/h"),
    "live_v": (prep_live_v, "livepick/v"),
    "colors_v": (prep_colors_v, "draft/colors_v"),
    "me_v": (prep_me_v, "myevents/v"),
    "me_h": (prep_me_h, "myevents/h"),
    "me_h2": (prep_me_h2, "myevents/h2"),
    "decksearch": (prep_decksearch, "decksearch/h"),
    "pool_left": (prep_pool_left, "pool/left_v4"),
    "sets_v": (prep_sets_v, "sets/v"),
}
NAMES = list(CASES)
CUSTOM_RESET = {"live_v", "sets_v"}          # their reset goes to the box's natural height, not to scaled sizes
SIGN = {"report": 1}                  # which way has room from the default: the nav list starts near its minimum, so it is widened first


def _pair(case: str, win):
    split = CASES[case][0](win)
    return split


@pytest.mark.parametrize("case", NAMES)
def test_handle_moves_both_ways_and_nothing_collapses(windows, case):
    win = windows()
    split = _pair(case, win)
    assert split.handle(1).isVisible() and split.handle(1).toolTip() == "Drag to resize; double-click to reset"
    assert 8 <= split.handleWidth() <= 12
    assert all(sz > 0 for sz in shown_sizes(split))
    sg = SIGN.get(case, -1)
    first = drag(split, 90 * sg)
    assert abs(first) >= 60 and first * sg > 0, f"{case}: moved {first}"
    second = drag(split, -90 * sg)
    assert abs(second) >= 60 and second * sg < 0, f"{case}: moved back {second}"
    assert all(sz > 0 for sz in shown_sizes(split)) and all_visible_in(split)
    drag(split, -1500 * sg)                       # far past the other limit: stops at the pane's limit, nothing collapses
    assert all(sz > 0 for sz in shown_sizes(split)) and all_visible_in(split)


@pytest.mark.parametrize("case", NAMES)
def test_position_is_remembered_by_a_new_window(windows, case):
    win = windows()
    split = _pair(case, win)
    drag(split, 90 * SIGN.get(case, -1))
    after = shown_sizes(split)
    key = CASES[case][1]
    assert new_settings().value(f"split/{key}") is not None
    win.close()
    QApplication.processEvents()
    win2 = windows()
    split2 = CASES[case][0](win2)
    got = shown_sizes(split2)
    assert len(got) == len(after)
    assert all(abs(a - b) <= 4 for a, b in zip(got, after)), f"{case}: {got} vs {after}"


@pytest.mark.parametrize("case", NAMES)
def test_double_click_resets_to_the_default(windows, case):
    win = windows()
    split = _pair(case, win)
    default = shown_sizes(split) if case in CUSTOM_RESET else expected_default(split)
    drag(split, 90 * SIGN.get(case, -1))
    assert any(abs(a - b) > 20 for a, b in zip(shown_sizes(split), default))
    double_click(split)
    got = shown_sizes(split)
    assert all(abs(a - b) <= 8 for a, b in zip(got, default)), f"{case}: {got} vs {default}"
    saved = new_settings().value(f"split/{CASES[case][1]}")
    win.close()                                    # the reset position is what a new window gets
    QApplication.processEvents()
    win2 = windows()
    got2 = shown_sizes(CASES[case][0](win2))
    assert all(abs(a - b) <= 12 for a, b in zip(got2, default)), f"{case}: {got2} vs {default}"
    assert saved is not None


@pytest.mark.parametrize("case", NAMES)
def test_state_saved_in_a_big_window_keeps_every_pane_in_a_small_one(windows, case):
    win = windows(1800, 1000)
    split = _pair(case, win)
    drag(split, 140 * -SIGN.get(case, -1))
    drag(split, 140 * -SIGN.get(case, -1))
    win.close()
    QApplication.processEvents()
    small = windows(1050, 700)
    split2 = CASES[case][0](small)
    assert all(sz > 0 for sz in shown_sizes(split2)), f"{case}: {split2.sizes()}"
    assert all_visible_in(split2), f"{case}: {split2.sizes()} in {split2.size()}"
    for i in range(split2.count()):
        w = split2.widget(i)
        if not w.isHidden():
            horiz = split2.orientation() == Qt.Orientation.Horizontal
            assert (w.width() if horiz else w.height()) >= (w.minimumWidth() if horiz else w.minimumHeight())


def test_hidden_missing_box_and_hidden_report_nav_show_no_handle(windows, qapp):
    win = windows()
    lp = win.draft_assistant_tab.live_panel
    win.open_live_pick()
    settle()
    assert lp.missing_box.isHidden() and not lp.vsplit.handle(1).isVisible()
    assert lp.vsplit.sizes()[0] == 0 and lp.vsplit.sizes()[1] > 300
    lp = _show_missing(win)
    assert lp.missing_box.isVisible() and lp.vsplit.handle(1).isVisible()
    top, bottom = lp.vsplit.sizes()
    assert 80 < top < 330 and bottom > top                            # a sensible size when it comes back
    drag(lp.vsplit, 60)
    grown = lp.vsplit.sizes()[0]
    lp._hide_missing()
    settle()
    assert not lp.vsplit.handle(1).isVisible() and lp.vsplit.sizes()[0] == 0
    lp._populate_missing({"cards": [{"name": "Card A", "colors": "W", "rarity": "common", "value_pp": 1.0, "card_id": 1}]}, 1, True)
    settle(8)
    assert abs(lp.vsplit.sizes()[0] - grown) <= 4                     # the height the user chose comes back with it
    rt = win.report_tab
    rt.nav.clear()
    rt.nav.setVisible(False)
    settle()
    assert not rt.main_split.handle(1).isVisible() and rt.nav.isHidden()


def test_card_image_of_the_pair_panel_grows_with_the_panel(windows):
    win = windows()
    p = win.format_explorer_tab.pair_page
    split = prep_pairs(win)
    p.min_games.setValue(30)
    it = max(p.chart.points, key=lambda i: i.info["row"]["n"])
    p._show_card(it.info)
    settle()
    panel = p.panel_scroll
    assert 220 <= panel.width() <= 330 and p.panel_scroll.minimumWidth() == 220
    w0 = panel.width()
    img0 = p.panel_image.pixmap().width() / p.panel_image.pixmap().devicePixelRatio()
    assert 200 <= img0 <= 230                                         # about what it was before (220)
    drag(split, -150)
    settle()
    assert panel.width() >= w0 + 100
    img1 = p.panel_image.pixmap().width() / p.panel_image.pixmap().devicePixelRatio()
    assert img0 + 20 <= img1 <= 488
    assert img1 * 680 / 488 <= 0.62 * panel.height()                  # the card's numbers under it stay in view
    assert split.sizes()[0] >= 300                                    # the chart keeps its minimum
    drag(split, 600)                                                  # as narrow as allowed
    assert panel.width() >= 220 and p.panel_scroll.maximumWidth() >= panel.width()
    win.resize(1700, 900)
    settle(8)
    assert split.sizes()[1] <= max(220, p.width() // 2) and panel.width() <= p.width() // 2 + 1
    assert split.sizes()[0] > split.sizes()[1]                        # extra window width went to the chart (the panel kept its size)


def test_extra_window_width_goes_to_the_chart_and_to_the_report_body(windows):
    win = windows(1200, 800)
    sp = prep_pairs(win)
    before = sp.sizes()
    win.resize(1600, 800)
    settle(8)
    after = sp.sizes()
    assert after[1] == before[1] and after[0] > before[0] + 300
    sr = prep_report(win)
    b, a = sr.sizes()[0], None
    win.resize(1900, 800)
    settle(8)
    assert sr.sizes()[0] == b and sr.sizes()[1] > 300


def test_report_nav_limits(windows):
    win = windows()
    sp = prep_report(win)
    assert sp.sizes()[0] == 176 or abs(sp.sizes()[0] - 176) <= 2
    drag(sp, -600)
    assert win.report_tab.nav.width() >= 120
    drag(sp, 900)
    assert win.report_tab.nav.width() <= 400
    assert win.report_tab.scroll.width() >= win.report_tab.scroll.minimumWidth()


def test_pool_preview_can_be_squeezed_but_defaults_are_unchanged(windows):
    win = windows()
    left = prep_pool_left(win)
    pt = win.pool_tab
    assert pt.preview.art.height() >= 160
    default = left.sizes()
    assert abs(default[0] - 490) <= 6 and abs(default[1] - 300) <= 6
    drag(left, 260)
    h = pt.preview.art.height()
    assert 150 <= h < pt.preview.art.READABLE_H and pt.preview.art.minimumHeight() == 160
    assert pt.preview.isVisible()
    # other users of the card keep the readable minimum
    other = CardPreview(win.draft_assistant_tab.live_panel.grid.store)
    assert other.art.minimumHeight() == other.art.READABLE_H == 340


def test_my_events_view_switch_still_works_and_stays_in_the_split(windows):
    win = windows()
    t = _my_events(win)
    assert t.stack.currentIndex() == 0 and t.deck_split.isVisible()
    drag(t.detail_split, -80)
    t.view_picks_btn.click()
    wait_until(lambda: t.picks_table.isVisibleTo(t), what="the pick review")      # (loaded off the GUI thread)
    settle()
    assert t.stack.currentIndex() == 1 and t.picks_table.isVisibleTo(t) and not t.deck_split.isVisibleTo(t)
    assert t.detail_split.sizes()[0] > 300 and t.detail_split.sizes()[1] >= 170
    t.view_deck_btn.click()
    settle()
    assert t.stack.currentIndex() == 0 and t.deck_split.isVisible() and all(sz >= 150 for sz in t.deck_split.sizes())


def test_sets_box_keeps_its_height_without_log_and_gives_the_log_room(windows):
    win = windows()
    st = win.sets_tab
    _tab(win, st)
    assert not st.calc_box.isVisibleTo(st) and not st.vsplit.handle(1).isEnabled()
    st.advanced_action.setChecked(True)
    settle(8)
    h0 = st.calc_box.height()
    assert not st.vsplit.handle(1).isEnabled() and st.calc_box.minimumHeight() == st.calc_box.maximumHeight() == h0
    win.resize(1400, 1100)
    settle(8)
    assert st.calc_box.height() == h0                                 # spare height went to the sets
    win.resize(1400, 900)
    settle(8)
    st.log_action.setChecked(True)
    settle(8)
    assert st.vsplit.handle(1).isEnabled() and st.log.maximumHeight() > 14 * st.log.fontMetrics().lineSpacing() + 10
    base = st.calc_box.height()
    assert base > h0
    drag(st.vsplit, -150)
    assert st.calc_box.height() >= base + 100 and st.log.height() > 14 * st.log.fontMetrics().lineSpacing() + 10 - 1 or st.log.height() > 150
    st.log_action.setChecked(False)
    settle(8)
    assert st.calc_box.height() == h0 and not st.vsplit.handle(1).isEnabled()
    st.log_action.setChecked(True)
    settle(8)
    assert st.calc_box.height() >= base + 100                         # the height the user chose comes back with the log
    st.log_action.setChecked(False)
    st.advanced_action.setChecked(False)
    settle(8)
    assert not st.calc_box.isVisibleTo(st)


def test_dark_theme_handles_paint(windows, qapp):
    apply_theme(qapp, "dark")
    try:
        win = windows()
        split = prep_pairs(win)
        img = split.handle(1).grab().toImage()
        assert img.width() == split.handleWidth()
        colors = {img.pixelColor(x, y).name() for x in range(img.width()) for y in range(img.height())}
        assert len(colors) >= 3                                       # background, the line and the grip dots
    finally:
        apply_theme(qapp, "light")


def test_sets_box_follows_its_content(windows):
    """The bottom drawer grows when a long queue wraps or Advanced opens, and with Log open a queue takes room from the log."""
    win = windows()
    st = win.sets_tab
    _tab(win, st)
    win.resize(1100, 900)
    settle(8)
    box = st.calc_box
    st.advanced_action.setChecked(True)
    settle(8)
    h_adv = box.height()
    assert h_adv >= box.heightForWidth(box.width()) > 0
    many = [f"S{i:02d}" for i in range(40)]
    st.queue_strip.setVisible(True)
    st.queue_strip.set_items(("TRK", 10), many)
    st._fit_calc()
    settle(8)
    assert box.height() > h_adv and box.height() >= box.heightForWidth(box.width())
    st.queue_strip.set_items(None, [])
    st.queue_strip.setVisible(False)
    st._fit_calc()
    settle(8)
    assert box.height() == h_adv
    st.log_action.setChecked(True)
    settle(8)
    st.queue_strip.setVisible(True)
    st.queue_strip.set_items(("TRK", 10), many)
    st._fit_calc()
    settle(8)
    assert st.log.height() >= st.log.minimumHeight() and st.log.geometry().bottom() <= box.height()
    st.queue_strip.set_items(None, [])
    st.queue_strip.setVisible(False)
    st.log_action.setChecked(False)
    st.advanced_action.setChecked(False)
    settle(8)
    assert not box.isVisibleTo(st)
