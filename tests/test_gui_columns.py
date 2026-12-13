"""Resizable table columns: every border of every table moves by a real mouse drag like a splitter (the neighbours give way), the
defaults fit the contents once per fill, the user's widths survive refills and sorting and are remembered between runs, and a
reset / double click work from the header.  Offscreen Qt + the fake backend; settings go to a scratch .ini file."""
from __future__ import annotations

import json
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_cols_cfg_")
os.environ["SEALED_LAB_SETTINGS"] = os.path.join(_CFG, "settings.ini")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QAbstractItemView, QApplication, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem  # noqa: E402

from sealed_lab.gui import fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.widgets import ColumnSizer, apply_theme, new_settings, resizable_columns  # noqa: E402

LABELS = ["Name", "Alpha", "Beta", "Gamma", "Delta"]


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


@pytest.fixture(autouse=True)
def _clean_settings(qapp):
    new_settings().clear()
    yield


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


# --------------------------------------------------------------------------- a plain table
def fill(t: QTableWidget, n: int = 12, long_col: int | None = None) -> None:
    t.setRowCount(n)
    for r in range(n):
        for c in range(t.columnCount()):
            text = f"row {r} col {c}" if c != long_col else f"a rather long text for row {r} in column {c} " * 2
            t.setItem(r, c, QTableWidgetItem(text))
    settle()


@pytest.fixture()
def made(qapp):
    """make(key, width, cols, flex, **kw) -> (table, sizer): a shown table with a ColumnSizer; all closed afterwards."""
    tables: list = []

    def make(key: str = "t", width: int = 760, cols: int = 5, flex=1, rows: int = 12, sorting: bool = False, **kw):
        t = QTableWidget(0, cols)
        t.setHorizontalHeaderLabels(LABELS[:cols] if cols <= len(LABELS) else [f"C{i}" for i in range(cols)])
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        if sorting:
            t.setSortingEnabled(True)
        sz = resizable_columns(t, key, flex=flex, **kw)
        t.resize(width, 300)
        t.show()
        tables.append(t)
        settle()
        if rows:
            fill(t, rows)
        return t, sz

    yield make
    for t in tables:
        t.close()
        t.deleteLater()
    QApplication.processEvents()


def widths(t) -> list[int]:
    h = t.horizontalHeader() if hasattr(t, "horizontalHeader") else t.header()
    return [h.sectionSize(i) for i in range(h.count()) if not h.isSectionHidden(i)]


def hdr_of(t):
    return t.horizontalHeader() if hasattr(t, "horizontalHeader") else t.header()


# --------------------------------------------------------------------------- mouse helpers (on the header's viewport)
def _mouse(vp, kind, pos: QPoint, button, buttons) -> None:
    ev = QMouseEvent(kind, QPointF(pos), QPointF(vp.mapToGlobal(pos)), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(vp, ev)


def border_pos(h, c: int) -> QPoint:
    """A point on the grip of the border on the right of section c."""
    return QPoint(h.sectionViewportPosition(c) + h.sectionSize(c) - 1, max(h.height() // 2, 1))


def drag_border(t, c: int, dx: int, steps: int = 6) -> None:
    """Press the border on the right of column c, move the mouse dx px (in steps), release."""
    h = hdr_of(t)
    vp = h.viewport()
    start = border_pos(h, c)
    L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    _mouse(vp, QEvent.Type.MouseButtonPress, start, L, L)
    for i in range(1, steps + 1):
        _mouse(vp, QEvent.Type.MouseMove, start + QPoint(round(dx * i / steps), 0), N, L)
        QApplication.processEvents()
    _mouse(vp, QEvent.Type.MouseButtonRelease, start + QPoint(dx, 0), L, N)
    settle(2)


def double_click_border(t, c: int) -> None:
    h = hdr_of(t)
    vp = h.viewport()
    p = border_pos(h, c)
    L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    _mouse(vp, QEvent.Type.MouseButtonPress, p, L, L)
    _mouse(vp, QEvent.Type.MouseButtonRelease, p, L, N)
    _mouse(vp, QEvent.Type.MouseButtonDblClick, p, L, L)
    _mouse(vp, QEvent.Type.MouseButtonRelease, p, L, N)
    settle(2)


def click_section(t, c: int) -> None:
    h = hdr_of(t)
    p = QPoint(h.sectionViewportPosition(c) + h.sectionSize(c) // 2, max(h.height() // 2, 1))
    L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    _mouse(h.viewport(), QEvent.Type.MouseButtonPress, p, L, L)
    _mouse(h.viewport(), QEvent.Type.MouseButtonRelease, p, L, N)
    settle(2)


# --------------------------------------------------------------------------- defaults
def test_defaults_fit_contents_and_flex_takes_the_rest(made):
    t, sz = made(flex=1)
    h = t.horizontalHeader()
    w = widths(t)
    assert sum(w) == t.viewport().width()                                  # the columns exactly fill the viewport
    for c in (0, 2, 3, 4):
        assert w[c] >= max(t.sizeHintForColumn(c), h.sectionSizeHint(c))   # fit to the contents and the header text
    assert w[1] > max(w[0], w[2])                                          # the flex column got the slack
    assert all(h.sectionResizeMode(i) == h.ResizeMode.Interactive for i in range(h.count()))
    assert not h.stretchLastSection()


def test_flex_group_shares_the_room_equally(made):
    t, _ = made(flex=(1, 2))
    w = widths(t)
    assert abs(w[1] - w[2]) <= 1 and sum(w) == t.viewport().width()


def test_refit_happens_once_per_fill(made):
    t, sz = made(rows=0)
    n0 = sz.refit_count
    fill(t, 80)                                                            # 400 setItem calls = 400 dataChanged
    assert sz.refit_count == n0 + 1
    t.setRowCount(0)
    settle()
    assert sz.refit_count == n0 + 2


# --------------------------------------------------------------------------- dragging
def test_real_drag_moves_a_border_like_a_splitter(made):
    t, _ = made(flex=1)
    before, total = widths(t), sum(widths(t))
    drag_border(t, 0, +40)
    w = widths(t)
    assert w[0] == before[0] + 40 and w[1] == before[1] - 40 and w[2:] == before[2:]
    assert sum(w) == total
    drag_border(t, 0, -25)
    w2 = widths(t)
    assert w2[0] == w[0] - 25 and w2[1] == w[1] + 25 and sum(w2) == total
    drag_border(t, 2, +15)                                                 # a border between two fitted columns
    w3 = widths(t)
    assert w3[2] == w2[2] + 15 and w3[3] == w2[3] - 15 and sum(w3) == total


def test_both_borders_of_the_flex_column_move(made):
    t, _ = made(flex=1)
    before = widths(t)
    drag_border(t, 1, +30)                                                 # its right border: the next column gives way
    w = widths(t)
    assert w[1] == before[1] + 30 and w[2] == before[2] - 30
    drag_border(t, 0, +20)                                                 # its left border (the right one of column 0)
    w2 = widths(t)
    assert w2[0] == w[0] + 20 and w2[1] == w[1] - 20
    assert sum(w2) == sum(before)


def test_drag_cascades_through_the_columns_at_minimum_and_stops(made):
    t, sz = made(flex=1)
    total = sum(widths(t))
    drag_border(t, 0, +5000)
    w = widths(t)
    assert w[1:] == [sz.min_w] * 4                                         # every column on the right is at its minimum
    assert w[0] == total - 4 * sz.min_w and sum(w) == total
    drag_border(t, 0, -border_pos(t.horizontalHeader(), 0).x())             # mirror (the pointer stays inside the header): the left column goes down to its minimum
    w = widths(t)
    assert w[0] == sz.min_w and sum(w) == total


def test_last_column_border_trades_with_the_flex_column(made):
    t, _ = made(flex=1)
    before = widths(t)
    drag_border(t, 4, +20)
    w = widths(t)
    assert w[4] == before[4] + 20 and w[1] == before[1] - 20 and sum(w) == sum(before)
    drag_border(t, 4, -20)
    assert widths(t) == before


def test_overflowing_table_is_draggable_and_never_jumps(made):
    t, sz = made(width=240, flex=1, rows=0)
    fill(t, 12, long_col=3)
    w = widths(t)
    assert sum(w) > t.viewport().width()                                   # scrolls sideways
    drag_border(t, 0, 0)                                                   # a press and release on a border moves nothing
    assert widths(t) == w
    drag_border(t, 2, +25)
    w2 = widths(t)
    assert w2[2] > w[2] and sum(w2) == sum(w)
    assert widths(t)[0] == w[0]


def test_a_drag_does_not_sort_but_a_click_does(made):
    t, _ = made(sorting=True)
    h = t.horizontalHeader()
    t.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    clicks: list[int] = []
    h.sectionClicked.connect(clicks.append)
    order = (h.sortIndicatorSection(), h.sortIndicatorOrder())
    drag_border(t, 2, +20)
    assert clicks == [] and (h.sortIndicatorSection(), h.sortIndicatorOrder()) == order
    click_section(t, 3)
    assert clicks == [3] and h.sortIndicatorSection() == 3


def test_sorting_keeps_the_widths(made):
    t, _ = made(sorting=True)
    w = widths(t)
    click_section(t, 2)
    click_section(t, 2)
    t.sortByColumn(3, Qt.SortOrder.DescendingOrder)
    settle()
    assert widths(t) == w
    drag_border(t, 0, +30)
    w2 = widths(t)
    click_section(t, 4)
    settle()
    assert widths(t) == w2


# --------------------------------------------------------------------------- the user's widths are kept
def test_user_widths_survive_refills_and_set_changes(made):
    t, sz = made(flex=1)
    drag_border(t, 2, +35)
    w = widths(t)
    fixed = (0, 2, 3, 4)                                                   # (the flex column follows the viewport, which a scroll bar narrows)

    def same() -> bool:
        return [widths(t)[i] for i in fixed] == [w[i] for i in fixed] and sum(widths(t)) == t.viewport().width()

    fill(t, 30, long_col=3)                                                # much longer contents
    assert same()
    t.setRowCount(0)
    settle()
    assert same()
    t.clear()
    t.setHorizontalHeaderLabels(LABELS)
    settle()
    assert same()


def test_viewport_resize_changes_only_the_flex_column(made):
    t, _ = made(flex=1)
    drag_border(t, 3, +20)
    w = widths(t)
    t.resize(t.width() + 90, t.height())
    settle()
    w2 = widths(t)
    assert w2[1] == w[1] + 90 and [w2[i] for i in (0, 2, 3, 4)] == [w[i] for i in (0, 2, 3, 4)]
    t.resize(200, t.height())                                              # far narrower: the flex column bottoms out, then it scrolls
    settle()
    w3 = widths(t)
    assert w3[1] == 36 and [w3[i] for i in (0, 2, 3, 4)] == [w[i] for i in (0, 2, 3, 4)]


def test_widths_are_saved_debounced_and_restored_in_a_new_instance(made):
    t, sz = made("saved", flex=1)
    drag_border(t, 0, +33)
    drag_border(t, 3, +12)
    sz.flush()
    raw = new_settings().value("cols/saved")
    data = json.loads(raw)
    assert data["names"] == LABELS and data["widths"] == widths(t)
    w = widths(t)
    t2, sz2 = made("saved", flex=1, rows=0)                                # a new instance with the same key
    w2 = widths(t2)
    assert [w2[i] for i in (0, 2, 3, 4)] == [w[i] for i in (0, 2, 3, 4)] and sum(w2) == t2.viewport().width()
    fill(t2, 20, long_col=2)
    assert [widths(t2)[i] for i in (0, 2, 3, 4)] == [w[i] for i in (0, 2, 3, 4)]


def test_saving_is_debounced(made):
    t, sz = made("deb", flex=1)
    drag_border(t, 0, +10)
    assert sz._save_timer.isActive()                                       # not written at once
    assert new_settings().value("cols/deb") is None
    wait_until(lambda: new_settings().value("cols/deb") is not None, what="the debounced save")


@pytest.mark.parametrize("bad", [
    "not json at all", "[]", "{}", '{"names": 3, "widths": 4}', '{"names": ["Name"], "widths": [50]}',
    json.dumps({"names": LABELS, "widths": [-5, 100, 100, 100, 100]}),
    json.dumps({"names": LABELS, "widths": ["a", "b", "c", "d", "e"]}),
    json.dumps({"names": LABELS, "widths": [10 ** 9] * 5}),
    json.dumps({"names": LABELS, "widths": [50, 50, 50]}),
    json.dumps({"names": LABELS, "widths": [True] * 5}),
    json.dumps({"names": ["x", "y", "z", "w", "v"], "widths": [50] * 5}),          # other column names
    "", "123", "\u0000\u0001",
])
def test_corrupt_or_foreign_saved_values_are_ignored(made, bad):
    new_settings().setValue("cols/bad", bad)
    t, sz = made("bad", flex=1)
    assert not sz._user and sum(widths(t)) == t.viewport().width()
    drag_border(t, 0, +10)                                                 # and it still works
    sz.flush()
    assert json.loads(new_settings().value("cols/bad"))["names"] == LABELS


def test_saved_state_with_other_columns_is_ignored_not_applied(made):
    t, sz = made("cols", cols=5, flex=1)
    drag_border(t, 0, +30)
    sz.flush()
    t2, sz2 = made("cols", cols=4, flex=1)                                 # same key, one column fewer
    assert not sz2._user and sum(widths(t2)) == t2.viewport().width()
    assert new_settings().value("cols/cols") is not None                   # (and the stored state is left alone)


def test_reset_from_the_header_menu_returns_to_the_defaults(made):
    t, sz = made("rst", flex=1)
    default = widths(t)
    drag_border(t, 0, +30)
    sz.flush()
    assert widths(t) != default and new_settings().value("cols/rst") is not None
    menu = sz.menu()
    assert [a.text() for a in menu.actions()] == ["Reset column widths"]
    menu.actions()[0].trigger()
    settle()
    assert widths(t) == default and new_settings().value("cols/rst") is None and not sz._user
    t2, _ = made("rst", flex=1, rows=0)                                    # a new instance starts from the defaults
    assert not t2._col_sizer._user
    assert t.horizontalHeader().contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu


def test_double_click_on_a_border_fits_the_column_on_its_left(made):
    t, _ = made(flex=1)
    h = t.horizontalHeader()
    fit = max(t.sizeHintForColumn(2), h.sectionSizeHint(2))
    default = widths(t)
    drag_border(t, 2, +60)                                                 # too wide
    wide = widths(t)
    assert wide[2] == default[2] + 60
    double_click_border(t, 2)
    w = widths(t)
    assert w[2] == fit and sum(w) == sum(default)
    assert w[3] == wide[3] + (wide[2] - fit)                               # the neighbour took the room back
    drag_border(t, 2, -(w[2] - 36 - 5))                                    # narrower than the contents ...
    double_click_border(t, 2)                                              # ... fitted wider: the neighbour gives way
    assert widths(t)[2] == fit and sum(widths(t)) == sum(default)


def test_hidden_columns_are_skipped(made):
    t, sz = made("hid", flex=1)
    t.setColumnHidden(2, True)
    settle()
    sz.refit_now()
    vis = [0, 1, 3, 4]
    h = t.horizontalHeader()
    assert sum(h.sectionSize(c) for c in vis) == t.viewport().width()
    before = {c: h.sectionSize(c) for c in vis}
    drag_border(t, 1, +20)                                                 # the next visible column (3) gives way, not the hidden one
    assert h.sectionSize(1) == before[1] + 20 and h.sectionSize(3) == before[3] - 20
    sz.flush()
    assert json.loads(new_settings().value("cols/hid"))["names"] == ["Name", "Alpha", "Gamma", "Delta"]
    t.setColumnHidden(2, False)                                            # another visible set: the saved one does not apply
    settle()
    sz.refit_now()
    assert not sz._user and sum(widths(t)) == t.viewport().width()


def test_reconfigure_switches_to_the_state_of_another_key(made):
    t, sz = made("one", flex=1)
    drag_border(t, 0, +30)
    sz.flush()
    w = widths(t)
    sz.reconfigure("two", flex=2)
    assert not sz._user and widths(t) != w
    sz.reconfigure("one", flex=1)
    assert sz._user and widths(t)[0] == w[0]


def test_header_tooltips_stay(made):
    t, sz = made("tip", flex=1, rows=0)
    t.horizontalHeaderItem(2).setToolTip("Beta tip")
    fill(t, 5)
    drag_border(t, 2, +10)
    assert t.horizontalHeaderItem(2).toolTip() == "Beta tip"


def test_tree_widget_works_too(qapp):
    tree = QTreeWidget()
    tree.setColumnCount(4)
    tree.setHeaderLabels(["File", "Status", "Size", "Note"])
    sz = resizable_columns(tree, "tree", flex=3)
    tree.resize(700, 300)
    tree.show()
    for i in range(10):
        tree.addTopLevelItem(QTreeWidgetItem([f"file {i}", "new", f"{i} MB", "a note"]))
    settle()
    w = widths(tree)
    assert sum(w) == tree.viewport().width()
    drag_border(tree, 0, +25)
    w2 = widths(tree)
    assert w2[0] == w[0] + 25 and sum(w2) == sum(w) and w2[1] <= w[1]           # (column 1 is nearly at its minimum: the next one helps)
    drag_border(tree, 0, -10)
    assert widths(tree)[0] == w2[0] - 10 and widths(tree)[1] == w2[1] + 10 and sum(widths(tree)) == sum(w)
    sz.flush()
    assert json.loads(new_settings().value("cols/tree"))["names"] == ["File", "Status", "Size", "Note"]
    tree.close()


# --------------------------------------------------------------------------- every table of the app
EXPECTED_KEYS = [
    "datasets_files", "deck_cards", "deck_search_decks", "draft_assistant_colors", "draft_assistant_picks", "draft_pool",
    "format_pair_specialists", "format_panel", "format_sealed_vs_draft", "live_pick_missing", "live_pick_score", "my_events_list",
    "my_events_picks", "provisional_draft", "report_cards", "set_panel_files", "sets_list",
]


def _views_of(win) -> dict[str, QAbstractItemView]:
    out: dict[str, QAbstractItemView] = {}
    for v in win.findChildren(QAbstractItemView):
        sz = getattr(v, "_col_sizer", None)
        if isinstance(sz, ColumnSizer):
            out[sz.key] = v
    return out


_KEEP: list = []


def _extra_views(win) -> dict[str, QAbstractItemView]:
    """Tables that exist only once a page is opened or that are built by their own code."""
    from sealed_lab.gui.deck_view import CardTable
    from sealed_lab.gui.provisional_draft_panel import ProvisionalDraftPanel

    out: dict[str, QAbstractItemView] = {}
    ct = CardTable()
    out["deck_cards"] = ct
    fake_api.add_pick_only_set("PRV", calculated=False)
    panel = ProvisionalDraftPanel(fake_api.draft_provisional_insights("PRV"))
    out["provisional_draft"] = panel.table
    _KEEP.extend([ct, panel])                                              # (their tables must outlive this call)
    rt = win.report_tab
    win.tabs.setCurrentWidget(rt)
    try:
        wait_until(lambda: rt.explorer is not None and not rt.task.running, timeout=8, what="report")
    except AssertionError:
        pass
    if rt.explorer is not None and isinstance(getattr(rt.explorer.table, "_col_sizer", None), ColumnSizer):
        out["report_cards"] = rt.explorer.table
    return out


def _build_window(tmp_path):
    fake_api.reset()
    fake_api.fake_data_dir = str(tmp_path)
    win = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    win.resize(1400, 900)
    win.show()
    wait_until(lambda: win.sets_tab.set_table.rowCount() == 2 and not win.sets_tab.busy, what="set list")
    settle(6)
    return win


def _close(win) -> None:
    win.sets_tab.wait(3000)
    win.pool_tab.wait(3000)
    win.deck_search_tab.wait(3000)
    win.close()
    QApplication.processEvents()


@pytest.fixture(scope="module")
def every_table(qapp, tmp_path_factory):
    """Phase 1: build the app, drag one border of every table, let the debounced saves land.  Phase 2: a brand new window (and new
    tables) - what its sizers restored.  Returns {key: record}."""
    new_settings().clear()
    old = fake_api.fake_data_dir
    rec: dict[str, dict] = {}
    tmp = tmp_path_factory.mktemp("cols_app")
    win = _build_window(tmp)
    views = _views_of(win)
    views.update({k: v for k, v in _extra_views(win).items() if not k.startswith("_")})
    for key, v in views.items():
        sz: ColumnSizer = v._col_sizer
        h = hdr_of(v)
        vis = [c for c in range(h.count()) if not h.isSectionHidden(c)]
        before = [h.sectionSize(c) for c in vis]
        r = {"names": [sz._name(c) for c in vis], "before": before, "moved": None}
        for i in range(len(vis) - 1):
            c, n = vis[i], vis[i + 1]
            if h.sectionSize(c) >= sz.min_w + 12:
                a0, b0, tot = h.sectionSize(c), h.sectionSize(n), sum(before)
                drag_border(v, c, -8)
                r["moved"] = (i, h.sectionSize(c) - a0, h.sectionSize(n) - b0, sum(h.sectionSize(x) for x in vis) - tot)
                break
        sz.flush()
        r["after"] = [h.sectionSize(c) for c in vis]
        r["flex"] = [i for i, c in enumerate(vis) if c in sz._flex]
        r["raw"] = new_settings().value(f"cols/{sz.key}")
        rec[key] = r
    for v in list(views.values()):
        pass
    _close(win)
    win2 = _build_window(tmp)
    views2 = _views_of(win2)
    views2.update({k: v for k, v in _extra_views(win2).items() if not k.startswith("_")})
    for key, v in views2.items():
        if key in rec:
            h = hdr_of(v)
            rec[key]["restored"] = [h.sectionSize(c) for c in range(h.count()) if not h.isSectionHidden(c)]
            rec[key]["restored_names"] = [v._col_sizer._name(c) for c in range(h.count()) if not h.isSectionHidden(c)]
    _close(win2)
    fake_api.fake_data_dir = old
    return rec


def test_every_expected_table_has_a_column_sizer(every_table):
    assert set(EXPECTED_KEYS) <= set(every_table), sorted(set(EXPECTED_KEYS) - set(every_table))


@pytest.mark.parametrize("key", EXPECTED_KEYS)
def test_every_table_border_moves_and_the_widths_come_back(every_table, key):
    r = every_table.get(key)
    assert r is not None, f"no table with key {key}"
    assert r["moved"] is not None, "no border could be moved"
    i, d_left, d_right, d_total = r["moved"]
    assert d_left == -8 and d_right == +8 and d_total == 0                  # the border follows the mouse, the total stays
    assert r["raw"] is not None and json.loads(r["raw"])["names"] == r["names"]      # saved under the column names
    assert r.get("restored_names") == r["names"]
    flex = set(r["flex"])
    for k, (a, b) in enumerate(zip(r["after"], r.get("restored", []))):
        if k not in flex:
            assert a == b, f"column {k} ({r['names'][k]}) came back {b}, was {a}"
    assert i >= 0


def test_column_sets_with_changing_columns_use_their_own_state(qapp, tmp_path):
    """Deck Search's views, Format Explorer's comparison table and the provisional panel's hidden columns each keep their own widths."""
    from sealed_lab.gui.deck_search_tab import COLUMNS_DECKS, COLUMNS_REBUILDS, COLUMNS_SB, COLUMNS_SIMILAR, DeckSearchTab

    win = _build_window(tmp_path)
    try:
        tab = win.deck_search_tab
        keys = []
        for cols in (COLUMNS_DECKS, COLUMNS_SIMILAR, COLUMNS_REBUILDS, COLUMNS_SB, COLUMNS_DECKS):
            tab._configure_tree(cols)
            settle()
            keys.append(tab.tree._col_sizer.key)
        assert keys == ["deck_search_decks", "deck_search_similar", "deck_search_rebuilds", "deck_search_sideboard", "deck_search_decks"]
        tab._configure_tree(COLUMNS_DECKS)
        settle()
        drag_border(tab.tree, 0, -6)
        tab.tree._col_sizer.flush()
        w = widths(tab.tree)
        tab._configure_tree(COLUMNS_REBUILDS)
        settle()
        tab._configure_tree(COLUMNS_DECKS)
        settle()
        assert widths(tab.tree)[0] == w[0]                                  # back on the Decks columns: its widths again
        sizer = tab.tree._col_sizer
        sizer.hdr.resizeSection(3, 36)
        sizer._user = False
        tab.tree.resize(300, 300)                                            # too narrow for every column:
        sizer.refit_now()
        assert widths(tab.tree)[3] >= sizer._measure(3) > 36                 # "Colors" stays readable (a scroll bar shows the rest)
        cmp_sizer = win.format_explorer_tab.pair_page.cmp_table._col_sizer
        assert cmp_sizer.key.startswith("format_compare_")
        assert DeckSearchTab is not None
    finally:
        _close(win)
