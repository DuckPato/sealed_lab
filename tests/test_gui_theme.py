"""Day / night theme: the switch in the window, the saved choice, and the colors that widgets keep from the look they were filled in."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtGui import QBrush, QColor, QPalette  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem  # noqa: E402

from sealed_lab.gui import fake_api, widgets as W  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    monkeypatch.delenv("SEALED_LAB_THEME", raising=False)
    a = QApplication.instance() or QApplication([])
    W.apply_theme(a, "light")
    yield a
    W.apply_theme(a, "light")


def test_saved_choice_is_used_and_bad_values_fall_back(app):
    assert W.saved_theme() == "auto"
    W.new_settings().setValue(W.KEY_THEME, "dark")
    W.apply_theme(app)
    assert W.theme_mode() == "dark" and W.is_dark()
    W.new_settings().setValue(W.KEY_THEME, "purple")
    assert W.saved_theme() == "auto"
    W.apply_theme(app, "light")
    assert not W.is_dark()


def test_kept_colors_follow_the_look_and_come_back(app):
    good, acc = W.semantic()["good"], W.semantic()["accent"]
    muted = app.palette().color(QPalette.ColorRole.PlaceholderText)
    lab = QLabel(f"<span style='color:{good.name()}'>+1.2</span> <a href='x'>link</a>")
    box = QLabel("x")
    box.setStyleSheet(f"background: rgba({acc.red()},{acc.green()},{acc.blue()},90); border: 1px solid {acc.name()};")
    own = QLabel("y")
    pal = own.palette()
    pal.setColor(QPalette.ColorRole.WindowText, good)
    own.setPalette(pal)
    table = QTableWidget(1, 2)
    for c, col in enumerate((good, muted)):
        it = QTableWidgetItem("v")
        it.setForeground(QBrush(col))
        table.setItem(0, c, it)
    tree = QTreeWidget()
    top, child = QTreeWidgetItem(["a"]), QTreeWidgetItem(["b"])
    top.addChild(child)
    tree.addTopLevelItem(top)
    child.setForeground(0, QBrush(good))
    before = (lab.text(), box.styleSheet())

    W.apply_theme(app, "dark")
    g2, a2 = W.semantic()["good"], W.semantic()["accent"]
    assert g2 != good
    assert g2.name() in lab.text() and good.name() not in lab.text()
    assert a2.name() in box.styleSheet() and f"rgba({a2.red()},{a2.green()},{a2.blue()},90)" in box.styleSheet()
    assert own.palette().color(QPalette.ColorRole.WindowText) == g2
    assert table.item(0, 0).foreground().color() == g2
    assert table.item(0, 1).foreground().color() == app.palette().color(QPalette.ColorRole.PlaceholderText)
    assert child.foreground(0).color() == g2

    W.apply_theme(app, "light")
    assert (lab.text(), box.styleSheet()) == before
    assert table.item(0, 1).foreground().color() == muted and child.foreground(0).color() == good


def test_numbers_that_only_look_like_a_color_are_left_alone(app):
    good = W.semantic()["good"]
    lab = QLabel(f"{good.red()},{good.green()},{good.blue()} games")
    W.apply_theme(app, "dark")
    assert lab.text() == f"{good.red()},{good.green()},{good.blue()} games"


def test_window_switch_changes_and_remembers_the_look(app):
    from sealed_lab.gui.app import MainWindow

    win = MainWindow(fake_api, auto_refresh=False)
    try:
        b = win.theme_btn
        assert b.text() == "" and b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly and not b.icon().isNull()
        assert "dark" in b.toolTip() and win.theme_actions["light"].isChecked()
        w = b.sizeHint().width()
        b.click()
        assert W.is_dark() and W.saved_theme() == "dark" and "light" in b.toolTip().split(".")[0] and win.theme_actions["dark"].isChecked()
        assert b.sizeHint().width() == w                                            # nothing moves when the look changes
        win.theme_actions["auto"].trigger()
        assert W.saved_theme() == "auto" and W.theme_mode() == "auto"
        win.theme_actions["light"].trigger()
        assert not W.is_dark() and "dark" in b.toolTip().split(".")[0]
        assert "QLabel#modeBadge" in QApplication.instance().styleSheet()           # the sheet is back after the quick clear
    finally:
        win.close()
        win.deleteLater()
        QApplication.processEvents()


_SIMPLE_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" fill="#000000"/></svg>'


def _sample_opaque_rgb(pm):
    img = pm.toImage()
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() > 200:
                return c.red(), c.green(), c.blue()
    return None


def test_set_symbols_badges_and_result_pills_recolor_with_theme(app):
    from PySide6.QtCore import QSize

    store = W.SetInfoStore.for_api(fake_api)
    store.set_meta_local({"TST": {"name": "Test Set"}, "OFF": {"name": ""}})
    store.set_svg_local("TST", _SIMPLE_SVG)

    combo = W.SetCombo(fake_api)
    combo.set_codes(["TST", "OFF"])
    badge_svg = W.SetBadge(fake_api, heading=True)
    badge_svg.set_code("TST")
    badge_off = W.SetBadge(fake_api)
    badge_off.set_code("OFF")
    good_pill = W.ResultBadge("7\u20132", "good")
    bad_pill = W.ResultBadge("1\u20133", "bad")
    neutral_pill = W.ResultBadge("3\u20133", "neutral")

    try:
        W.apply_theme(app, "light")
        light_svg_rgb = _sample_opaque_rgb(badge_svg.icon_label.pixmap())
        light_off_rgb = _sample_opaque_rgb(badge_off.icon_label.pixmap())
        light_combo_rgb = _sample_opaque_rgb(combo.itemIcon(0).pixmap(QSize(W.SET_ICON_W, W.SET_ICON_H)))
        light_good_css = good_pill.styleSheet()
        light_bad_css = bad_pill.styleSheet()
        light_neutral_css = neutral_pill.styleSheet()
        light_del_good = W.result_badge_colors("good", app.palette())

        assert light_svg_rgb is not None and light_off_rgb is not None and light_combo_rgb is not None
        # Light theme: dark ink on SVG symbol
        assert max(light_svg_rgb) < 90 and max(light_combo_rgb) < 90

        W.apply_theme(app, "dark")
        dark_svg_rgb = _sample_opaque_rgb(badge_svg.icon_label.pixmap())
        dark_off_rgb = _sample_opaque_rgb(badge_off.icon_label.pixmap())
        dark_combo_rgb = _sample_opaque_rgb(combo.itemIcon(0).pixmap(QSize(W.SET_ICON_W, W.SET_ICON_H)))
        dark_good_css = good_pill.styleSheet()
        dark_bad_css = bad_pill.styleSheet()
        dark_neutral_css = neutral_pill.styleSheet()
        dark_del_good = W.result_badge_colors("good", app.palette())

        assert dark_svg_rgb is not None and dark_off_rgb is not None and dark_combo_rgb is not None
        # Dark theme: light ink on SVG symbol, clearly visible against dark background
        assert min(dark_svg_rgb) > 180 and min(dark_combo_rgb) > 180
        assert dark_svg_rgb != light_svg_rgb
        assert dark_off_rgb != light_off_rgb
        assert dark_combo_rgb != light_combo_rgb
        assert dark_good_css != light_good_css
        assert dark_bad_css != light_bad_css
        assert dark_neutral_css != light_neutral_css
        assert dark_del_good != light_del_good

        W.apply_theme(app, "light")
        assert _sample_opaque_rgb(badge_svg.icon_label.pixmap()) == light_svg_rgb
        assert good_pill.styleSheet() == light_good_css
    finally:
        store.set_svg_local("TST", None)
        for w in (combo, badge_svg, badge_off, good_pill, bad_pill, neutral_pill):
            w.deleteLater()
        QApplication.processEvents()


def test_links_of_the_written_summary_follow_the_look(app, tmp_path, monkeypatch):
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.written_tab import SummaryPanel

    panel = SummaryPanel(fake_api)
    try:
        W.apply_theme(app, "light")
        panel.load("TST")
        seen = []
        for mode in ("light", "dark", "light"):
            W.apply_theme(app, mode)
            QApplication.processEvents()
            accent = W.semantic()["accent"].name()
            seen.append(accent)
            assert accent in panel.view.toHtml(), mode
        assert seen[0] != seen[1] and seen[0] == seen[2]
    finally:
        panel.deleteLater()


def test_result_cells_are_striped_only_when_the_table_is(app):
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    W.apply_theme(app, "dark")
    t = QTableWidget(2, 1)
    try:
        t.setItemDelegate(W.ResultBadgeDelegate(t))
        for r in range(2):
            it = QTableWidgetItem("3-3")
            it.setData(W.RESULT_TONE_ROLE, "neutral")
            t.setItem(r, 0, it)
        t.resize(300, 200)
        t.show()

        def corner(row: int) -> str:
            rect = t.visualItemRect(t.item(row, 0))
            return t.viewport().grab().toImage().pixelColor(rect.left() + 2, rect.top() + 2).name()

        assert corner(0) == corner(1)
        t.setAlternatingRowColors(True)
        assert corner(0) != corner(1)
    finally:
        t.deleteLater()
        W.apply_theme(app, "light")


def test_number_boxes_keep_their_colors_after_a_switch(app):
    from PySide6.QtGui import QPalette

    W.apply_theme(app, "light")
    m = W.MetricCard("Score")
    try:
        m.set("2", "less reliable", role="bad", sub_role="warn")
        plain = W.MetricCard("Score")
        plain.set("54", "percentile")
        for mode in ("light", "dark", "light"):
            W.apply_theme(app, mode)
            sem, pal = W.semantic(), app.palette()
            assert m.value.palette().color(QPalette.ColorRole.WindowText).name() == sem["bad"].name(), mode
            assert m.sub.palette().color(QPalette.ColorRole.PlaceholderText).name() == sem["warn"].name(), mode
            assert plain.value.palette().color(QPalette.ColorRole.WindowText) == pal.color(QPalette.ColorRole.WindowText), mode
            assert plain.sub.palette().color(QPalette.ColorRole.PlaceholderText) == pal.color(QPalette.ColorRole.PlaceholderText), mode
        plain.deleteLater()
    finally:
        m.deleteLater()


def test_deck_details_group_rows_follow_the_look(app, tmp_path, monkeypatch):
    """The rows "Creatures (18)" have a background of their own: they stayed white in the night look."""
    from sealed_lab.gui.deck_view import DeckView

    calls = []
    v = DeckView.__new__(DeckView)
    monkeypatch.setattr(DeckView, "set_deck", lambda self, *a, **k: calls.append((a, k)))
    v._last_args = tuple(range(9))
    DeckView._on_theme_changed(v)
    assert calls and calls[0][0] == (0, 1, 2)
    v._last_args = None
    DeckView._on_theme_changed(v)
    assert len(calls) == 1


def test_sets_tab_panel_and_top_strip_switched_to_night_matches_opened_in_night(app, tmp_path, monkeypatch):
    """Z2 theme parity: opening in Day and switching to Night produces the same colors/pixels as opening directly in Night."""
    import time
    from sealed_lab.gui import datasets_ui, workers
    from sealed_lab.gui.app import MainWindow

    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setenv("SEALED_LAB_NO_DATASET_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(datasets_ui, "ask", lambda *a, **k: False)
    old_dd = fake_api.fake_data_dir
    dd = tmp_path / "17lands"
    dd.mkdir()
    fake_api.fake_data_dir = str(dd)

    def wait_for(pred, timeout=10.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            QApplication.processEvents()
            if pred():
                QApplication.processEvents()
                return
            time.sleep(0.005)
        raise AssertionError("timeout")

    def make_populated(start_theme: str) -> MainWindow:
        W.apply_theme(app, start_theme)
        fake_api.reset()
        W.new_settings().clear()
        w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
        w.resize(1280, 800)
        w.show()
        wait_for(lambda: w.sets_tab.set_table.rowCount() >= 2 and not w.sets_tab.busy)
        w.sets_tab._select_code("TST")
        wait_for(lambda: "TST" in w.sets_tab.overviews and not w.sets_tab.busy)
        w.sets_tab.panel.tech_details.set_expanded(True)
        items = [
            fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 12_000_000),
            fake_api.make_dataset_item("NEO", "game", "Sealed", "new", 8_000_000),
        ]
        w.datasets.show_items(items)
        w.datasets.details_btn.setChecked(True)
        w.sets_tab.set_remote_items(items)
        w.sets_tab.folder_label.setText("17lands_data")
        w.sets_tab.header.set_status("Folder checked 12:00: nothing new")
        QApplication.processEvents()
        return w

    w_switched = make_populated("light")
    try:
        # Capture Light colors first to confirm they actually change on switch
        light_hdr = w_switched.sets_tab.panel.header.text()
        light_model = w_switched.sets_tab.panel.model_label.text()
        light_folder_fg = w_switched.sets_tab.folder_label.palette().color(w_switched.sets_tab.folder_label.foregroundRole()).name()

        w_switched.set_theme("dark")
        w_switched.sets_tab.folder_label.setText("17lands_data")
        QApplication.processEvents()

        sw_hdr = w_switched.sets_tab.panel.header.text()
        sw_model = w_switched.sets_tab.panel.model_label.text()
        sw_data = w_switched.sets_tab.panel.data_label.text()
        sw_folder_fg = w_switched.sets_tab.folder_label.palette().color(w_switched.sets_tab.folder_label.foregroundRole()).name()
        sw_img = w_switched.centralWidget().grab().toImage()

        assert sw_hdr != light_hdr and sw_model != light_model and sw_folder_fg != light_folder_fg
    finally:
        w_switched.sets_tab.wait(3000)
        w_switched.close()
        w_switched.deleteLater()
        QApplication.processEvents()
        workers.set_closing(False)

    w_opened = make_populated("dark")
    try:
        op_hdr = w_opened.sets_tab.panel.header.text()
        op_model = w_opened.sets_tab.panel.model_label.text()
        op_data = w_opened.sets_tab.panel.data_label.text()
        op_folder_fg = w_opened.sets_tab.folder_label.palette().color(w_opened.sets_tab.folder_label.foregroundRole()).name()
        op_img = w_opened.centralWidget().grab().toImage()

        assert sw_hdr == op_hdr
        assert sw_model == op_model
        assert sw_data == op_data
        assert sw_folder_fg == op_folder_fg
        # Pixel-level parity across the entire central area (top strip + tabs + Sets list + Set panel + Technical details)
        assert sw_img == op_img
    finally:
        w_opened.sets_tab.wait(3000)
        w_opened.close()
        w_opened.deleteLater()
        QApplication.processEvents()
        workers.set_closing(False)
        fake_api.fake_data_dir = old_dd
