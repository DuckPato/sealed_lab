"""Format Explorer tab ("Cards by color pair" and Deck Search pages): offscreen Qt + the fake backend."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_fx_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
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


@pytest.fixture()
def win(qapp, tmp_path):
    fake_api.reset()
    new_settings().clear()
    old = fake_api.fake_data_dir
    fake_api.fake_data_dir = str(tmp_path)
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.resize(1500, 900)
    w.show()
    w.tabs.setCurrentWidget(w.format_explorer_tab)
    p = w.format_explorer_tab.pair_page
    wait_until(lambda: p.set_combo.count() >= 1 and p.data is not None and not p.task.running, what="pair cards loaded")
    yield w
    p.wait(3000)
    w.deck_search_tab.wait(3000)
    w.sets_tab.wait(3000)
    w.close()
    QApplication.processEvents()
    fake_api.fake_data_dir = old


def page(win):
    return win.format_explorer_tab.pair_page


def shown_keys(p) -> set:
    return {r["key"] for r in p.shown}


def test_tab_is_where_deck_search_was_and_pages_switch(win):
    t = win.format_explorer_tab
    assert win.tabs.tabText(4) == "Format Explorer" and win.tabs.widget(4) is t
    assert t.pair_page is page(win) and t.deck_search is win.deck_search_tab
    assert t.current_page() == "pairs" and t.stack.currentWidget() is t.pair_page
    assert t.page_buttons["pairs"].text() == "Cards by color pair" and t.page_buttons["pairs"].isChecked()
    t.page_buttons["decks"].click()
    assert t.current_page() == "decks" and win.deck_search_tab.isVisible() and t.page_buttons["decks"].isChecked()
    t.show_pair_cards()
    assert t.stack.currentWidget() is t.pair_page and t.page_buttons["pairs"].isChecked()
    win.tabs.setCurrentWidget(win.sets_tab)
    win.show_deck_search_tab()
    assert win.tabs.currentWidget() is t and t.current_page() == "decks"


def test_chart_fills_with_points_and_follows_the_mode(win):
    p = page(win)
    assert win.mode() == "sealed" and p.fmt() == "bo1" and p.min_games.value() == 100
    assert p.chart.points and len(p.chart.points) == len(p.shown)
    assert p.stack.currentWidget() is p.chart and not p.thin_banner.isVisible()
    assert all(it.w >= 22 and it.w <= 48 for it in p.chart.points)
    assert f"{len(p.shown)} shown" in p.summary.text() and "card size = games" in p.summary.text() and p.pair() in p.summary.text()
    # bigger cards are drawn below smaller ones
    big = max(p.chart.points, key=lambda it: it.w)
    small = min(p.chart.points, key=lambda it: it.w)
    assert big.zValue() < small.zValue()
    win.set_mode("draft")
    wait_until(lambda: p.fmt() == "draft" and p.data is not None and p.data["fmt"] == "draft" and not p.task.running, what="draft data")
    assert p.min_games.value() == 350 and p.chart.points
    win.set_mode("sealed")
    wait_until(lambda: p.fmt() == "bo1" and p.data["fmt"] == "bo1", what="bo1 data")


def test_pairs_without_data_are_disabled_and_switching_pair_changes_points(win):
    p = page(win)
    assert not p.pair_buttons["RG"].isEnabled() and p.pair_buttons["WU"].isEnabled()
    assert list(p.pair_buttons) == ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG"]
    p.min_games.setValue(30)
    first = p.pair()
    k1 = shown_keys(p)
    other = next(k for k in ("WU", "WB", "WR", "UB", "UR") if k != first)
    p.pair_buttons[other].click()
    assert p.pair() == other and not p.pair_buttons[first].isChecked()
    k2 = shown_keys(p)
    assert k2 and k1 != k2 and all(key[1] == other for key in k2)
    assert other in p.summary.text()


def test_rarity_and_min_games_filters_reduce_the_count(win):
    p = page(win)
    p.min_games.setValue(30)
    n_all = len(p.shown)
    p.rarity_buttons["mythic"].setChecked(True)
    n_m = len(p.shown)
    assert 0 < n_m < n_all and all(r["card"]["rarity"] == "mythic" for r in p.shown)
    p.rarity_buttons["rare"].setChecked(True)
    assert n_m < len(p.shown) < n_all
    for b in p.rarity_buttons.values():
        b.setChecked(False)
    assert len(p.shown) == n_all
    p.min_games.setValue(400)
    assert len(p.shown) < n_all and all(r["row"]["n"] >= 400 or r["row"]["splash"] for r in p.shown)


def test_splash_checkbox_hides_splash_rows(win):
    p = page(win)
    p.min_games.setValue(30)
    p.splash_min.setValue(30)
    for k in ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG"):
        if p.pair_buttons[k].isEnabled():
            p.pair_buttons[k].click()
            if p.splash_count:
                break
    assert p.splash_box.isChecked() and p.splash_count > 0
    with_splash = len(p.shown)
    p.splash_box.setChecked(False)
    assert p.splash_count == 0
    assert len(p.shown) < with_splash and not any(r["row"]["splash"] for r in p.shown)
    assert not p.splash_min.isEnabled()
    p.splash_box.setChecked(True)
    assert len(p.shown) == with_splash
    p.splash_min.setValue(3000)
    assert p.splash_count == 0


def test_zone_counts_add_up_in_the_legend(win):
    p = page(win)
    assert sum(p.zone_counts.values()) == len(p.shown)
    for label in ("pair specialist", "good everywhere", "best here, below average", "better elsewhere", "splashes"):
        assert label in p.legend.text()


def test_hover_and_click_fill_the_side_panel(win):
    p = page(win)
    p.min_games.setValue(30)
    c = p.chart
    it = max(c.points, key=lambda i: i.info["row"]["n"])
    pos = c.mapFromScene(it.pos())
    QTest.mouseMove(c.viewport(), pos)
    wait_until(lambda: c._hover is it, what="hover")
    assert it.zValue() > 5000
    card, row = it.info["card"], it.info["row"]
    assert p.panel_name.text() == card["name"]
    assert f"{row['n']:,} games" in p.panel_here.text() and p.pair() in p.panel_here.text() and "Skill-adjusted" in p.panel_here.text()
    assert "Across its pairs" in p.panel_all.text() and "decks win" in p.panel_pair_line.text()
    assert "How specialized" in p.panel_all.text()
    assert p.panel_table.rowCount() == len(card["rows"]) and p.find_btn.isEnabled()
    effs = [float(p.panel_table.item(i, 2).text().replace("\u2212", "-")) for i in range(p.panel_table.rowCount())]
    assert effs == sorted(effs, reverse=True)
    # a click pins it: leaving the card keeps it in the panel
    QTest.mouseClick(c.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
    assert p._pinned == it.info["key"] and it.pinned
    c.set_hover(None)
    assert p.panel_name.text() == card["name"]
    # a click on empty space unpins
    QTest.mouseClick(c.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(3, 3))
    assert p._pinned is None and not it.pinned
    assert it.zValue() < 5000


def test_the_table_shows_the_win_rate_vs_the_pairs_decks(win):
    p = page(win)
    p.min_games.setValue(30)
    it = max(p.chart.points, key=lambda i: i.info["row"]["n"])
    p.chart.clicked.emit(it.info)
    deck_wr = {d["key"]: d["wr"] for d in p.data["pairs"]}
    t = p.panel_table
    assert t.horizontalHeaderItem(2).text() == "vs decks"
    for i in range(t.rowCount()):
        pair = t.item(i, 0).text().split()[0]
        r = next(r for r in it.info["card"]["rows"] if r["pair"] == pair and r["splash"] == t.item(i, 0).text().endswith("splash"))
        assert float(t.item(i, 2).text().replace("−", "-")) == pytest.approx(r["wr"] - deck_wr[pair], abs=0.051)
        assert "Skill-adjusted effect" in t.item(i, 2).toolTip()


def test_a_pinned_card_stays_pinned_when_the_pair_changes(win):
    p = page(win)
    p.min_games.setValue(30)
    p.pair_buttons["WU"].click()
    # a card with points in at least two pairs, and a pair where it has no point
    pts = {it.info["key"][0]: it for it in p.chart.points}
    card = next(c for c in p.data["cards"] if c["card_id"] in pts and len({r["pair"] for r in c["rows"] if r["x"] is not None}) >= 2)
    other = next(r["pair"] for r in card["rows"] if r["pair"] != "WU" and r["x"] is not None and r["n"] >= 30)
    p.chart.clicked.emit(pts[card["card_id"]].info)
    p.pair_buttons[other].click()
    assert p._pinned == (card["card_id"], other)
    assert any(it.pinned and it.info["key"] == (card["card_id"], other) for it in p.chart.points)
    assert p.panel_name.text() == card["name"] and f"In {other}" in p.panel_here.text()
    p.chart.set_hover(None)
    assert p.panel_name.text() == card["name"]
    # a pair where it has no point: still in the panel, no point pinned, and pinned again on the way back
    missing = next((k for k, b in p.pair_buttons.items() if b.isEnabled() and k not in {r["pair"] for r in card["rows"]}), None)
    if missing is not None:
        p.pair_buttons[missing].click()
        assert p._pinned is None and p.panel_name.text() == card["name"] and "no games" in p.panel_here.text()
        p.chart.set_hover(None)
        assert p.panel_name.text() == card["name"]
    p.pair_buttons["WU"].click()
    assert p._pinned == (card["card_id"], "WU")
    # a click on empty space lets it go for good
    p.chart.clicked.emit(None)
    p.pair_buttons[other].click()
    assert p._pinned is None


def test_ctrl_click_compares_cards_across_pairs(win):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    p = page(win)
    p.min_games.setValue(30)
    p.pair_buttons["WU"].click()
    assert p.cmp_hint.isVisibleTo(p) and not p.cmp_box.isVisibleTo(p)
    pts = list(p.chart.points)[:5]
    # a real Ctrl+click on the first card
    first = pts[0]
    pos = p.chart.mapFromScene(first.scenePos())
    QTest.mouseClick(p.chart.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, QPoint(pos.x(), pos.y()))
    assert p._compare == [first.info["key"][0]] and p._pinned is None
    for it in pts[1:]:
        p.chart.compareToggled.emit(it.info)
    assert len(p._compare) == 4 and "Up to 4" in p.cmp_hint.text()           # the fifth is refused
    assert p.cmp_box.isVisibleTo(p) and p.cmp_table.columnCount() == 5
    marked = sorted(it.compare for it in p.chart.points if it.compare is not None)
    assert marked == [0, 1, 2, 3]
    names = p.cmp_names.text()
    assert all(c["name"].replace("&", "&amp;")[:10] in names for c in p.compared())
    assert p.cmp_table.item(p.cmp_table.rowCount() - 1, 0).text() == "Spec."
    # kept across pairs
    other = next(k for k, b in p.pair_buttons.items() if b.isEnabled() and k != "WU")
    p.pair_buttons[other].click()
    assert len(p._compare) == 4 and p.cmp_box.isVisibleTo(p)
    # Ctrl+click again takes one out; Clear empties
    p.chart.compareToggled.emit(next(it.info for it in p.chart.points if it.compare == 0) if any(it.compare == 0 for it in p.chart.points)
                                else dict(key=(p._compare[0], other)))
    assert len(p._compare) == 3
    p.cmp_clear.click()
    assert p._compare == [] and not p.cmp_box.isVisibleTo(p) and all(it.compare is None for it in p.chart.points)


def test_find_decks_with_this_card_opens_deck_search_for_the_pair(win):
    p = page(win)
    p.min_games.setValue(30)
    p.pair_buttons["WU"].click()
    it = max(p.chart.points, key=lambda i: i.info["row"]["n"])
    p.chart.clicked.emit(it.info)
    assert p.find_btn.isEnabled()
    p.find_btn.click()
    ds = win.deck_search_tab
    assert win.format_explorer_tab.current_page() == "decks"
    assert ds.card_edit.text() == it.info["card"]["name"]
    assert ds.color_pick.values() == ["W", "U"] and ds.color_pick.mode() == "exact"
    wait_until(lambda: ds.searched is not None and not ds.task.running and ds._pending is None, what="the search")
    assert ds.searched[1] == it.info["card"]["name"]
    assert [e for e, b in ds._format_boxes.items() if b.isChecked()] == ["Sealed"]        # the page's format (Sealed Bo1)


def test_thin_banner_for_the_thin_format(win):
    p = page(win)
    p.fmt_combo.setCurrentIndex(p.fmt_combo.findData("bo3"))
    p._on_format_chosen()
    wait_until(lambda: p.data is not None and p.data["fmt"] == "bo3" and not p.task.running, what="bo3 data")
    assert p.thin_banner.isVisibleTo(p) and "Too few games" in p.thin_banner.text()
    p.fmt_combo.setCurrentIndex(p.fmt_combo.findData("draft"))
    p._on_format_chosen()
    wait_until(lambda: p.data is not None and p.data["fmt"] == "draft", what="draft data")
    assert not p.thin_banner.isVisibleTo(p)


def test_unavailable_reason_and_errors_are_shown(win, monkeypatch):
    p = page(win)
    monkeypatch.setattr(fake_api, "pair_cards", lambda sc, fmt, refresh=False: dict(available=False, reason="No game data for TST.", set_code=sc,
                                                                                  fmt=fmt, note="", pairs=[], cards=[], thin=False))
    p.cache.clear()
    p.fmt_combo.setCurrentIndex(p.fmt_combo.findData("draft"))
    p._on_format_chosen()
    wait_until(lambda: p.stack.currentWidget() is p.message and "No game data" in p.message.text(), what="reason")
    assert not p.chart.isVisibleTo(p) and p.message.text() == "No game data for TST."

    def boom(sc, fmt, refresh=False):
        raise fake_api.SetBusy("TST is being recalculated: wait")
    monkeypatch.setattr(fake_api, "pair_cards", boom)
    p.fmt_combo.setCurrentIndex(p.fmt_combo.findData("bo1"))
    p._on_format_chosen()
    wait_until(lambda: "recalculated" in p.message.text(), what="busy message")
    assert p.stack.currentWidget() is p.message


def test_calculating_set_shows_a_message_and_comes_back(win):
    p = page(win)
    win.sets_tab.calcSetChanged.emit("TST")
    assert p.stack.currentWidget() is p.message and "recalculated" in p.message.text()
    win.sets_tab.calcSetChanged.emit("")
    wait_until(lambda: p.stack.currentWidget() is p.chart and p.chart.points, what="chart back")


def test_how_to_read_is_collapsible_and_has_the_note(win):
    p = page(win)
    assert not p.how_label.isVisibleTo(p)
    p.how_box.toggle.click()
    assert p.how_label.isVisibleTo(p)
    txt = p.how_label.text()
    assert "Pair specialist".lower() in txt.lower() and "play or draw" in txt and p.data["note"][:30] in txt


def test_set_list_follows_sets_changed_newest_first(win):
    from sealed_lab.types import SetStatus

    def st(code):
        return SetStatus(code, [], True, True, False, ["bo1"], {"bo1": 1000}, "2026-11-01T00:00:00")

    win.sets_tab.release = {"AFR": "2021-07-23", "TDM": "2025-04-11", "BLB": "2024-08-02"}
    win.sets_tab.set_statuses([st("AFR"), st("BLB"), st("TDM")])
    p = page(win)
    assert [p.set_combo.itemData(i) for i in range(p.set_combo.count())] == ["TDM", "BLB", "AFR"]


def test_window_narrow_still_shrinks_with_the_explorer(win):
    win.resize(1050, 700)
    QApplication.processEvents()
    assert win.minimumSizeHint().width() <= 1050


def test_changing_format_while_loading_loads_the_new_choice(win, monkeypatch):
    p = page(win)
    real = fake_api.pair_cards

    def slow(set_code, fmt="draft", refresh=False):
        time.sleep(0.4)
        return real(set_code, fmt, refresh)

    monkeypatch.setattr(fake_api, "pair_cards", slow)
    p.cache.clear()
    def pick(fmt):                                                  # as the user does: choose, then `activated`
        ix = p.fmt_combo.findData(fmt)
        p.fmt_combo.setCurrentIndex(ix)
        p.fmt_combo.activated.emit(ix)

    pick("draft")
    wait_until(lambda: p.task.running, what="draft loading")
    pick("bo3")                                                     # picked while draft is still loading
    wait_until(lambda: p.data is not None and p.data.get("fmt") == "bo3" and not p.task.running, timeout=10, what="bo3 shown")
    assert p.thin_banner.isVisible()


def test_deck_shape_box_shows_the_pairs_rules_and_card_roles(win, monkeypatch):
    from sealed_lab import role_rules as RR

    p = page(win)
    assert not p.shape_box.isVisibleTo(p)                       # the fake set is not in the study
    sc = p.data["set_code"]
    means = {k: 1.0 for k, _ in __import__("sealed_lab.gui.format_explorer", fromlist=["x"]).SHAPE_MEANS}
    rule = dict(role="removal", lo=5, hi=9, open=True, share=0.4, gap=2.3, ci=[1.0, 3.6], gap_strength=1.2,
                ci_strength=[0.2, 2.2], beyond_strength=True)
    weak = dict(rule, role="trick", lo=0, hi=0, open=False, gap=1.1, beyond_strength=False)
    grp = dict(decks=5000, decks_6plus=600, mean_all=means, mean_6plus=means, rules=[rule, weak])
    card = p.data["cards"][0]
    fake = {"sets": {sc: {"source": "games", "groups": {"WU": grp, "all": dict(grp, rules=[rule])},
                          "cards": {card["name"]: ["removal", "flyer"]}}}}
    monkeypatch.setattr(RR, "_load", lambda: fake)

    def choose(fmt):
        ix = p.fmt_combo.findData(fmt)
        p.fmt_combo.setCurrentIndex(ix)
        p.fmt_combo.activated.emit(ix)
        wait_until(lambda: p.data is not None and p.data.get("fmt") == fmt and not p.task.running, what=fmt + " loaded")

    p.min_games.setValue(30)
    choose("bo1")
    p.pair_buttons["WU"].click()
    assert p.shape_box.isVisibleTo(p) and "come from Draft" in p.shape_box.toggle.text()      # Sealed: the rules are Draft's
    choose("draft")
    p.min_games.setValue(30)
    p.pair_buttons["WU"].click()
    assert p.shape_box.isVisibleTo(p) and "2 rules held up for WU" in p.shape_box.toggle.text()
    assert not p.shape_label.isVisibleTo(p)
    p.shape_box.toggle.click()
    txt = p.shape_label.text()
    assert "5+ removal spells" in txt and "beyond card strength" in txt and "0 combat tricks" in txt and "stronger cards" in txt
    assert "Average WU deck" in txt and "All " + sc in txt
    # a pair the study has no entry for hides the box
    other = next(k for k, b in p.pair_buttons.items() if b.isEnabled() and k != "WU")
    p.pair_buttons[other].click()
    assert not p.shape_box.isVisibleTo(p)
    # the card panel lists the roles
    p.pair_buttons["WU"].click()
    info = next(it.info for it in p.chart.points if it.info["card"]["name"] == card["name"])
    p.chart.clicked.emit(info)
    assert p.panel_roles.text() == "Roles: removal, flyer" and p.panel_roles.isVisibleTo(p)


def test_the_extra_sealed_format_is_offered_only_for_a_set_with_those_games(win):
    import dataclasses

    p = win.format_explorer_tab.pair_page
    sc = p.set_code()
    assert p.fmt_combo.findData("bo1x") < 0                      # the fake sets have none: Draft, Bo1, Bo3 only
    p.statuses[sc] = dataclasses.replace(p.statuses[sc], n_extra_games=500)
    p._sync_extra_format(sc)
    ix = p.fmt_combo.findData("bo1x")
    assert ix >= 0 and p.fmt_combo.itemText(ix) == "Arena Direct / Qualifier Sealed"
    p.fmt_combo.setCurrentIndex(ix)
    assert p.fmt() == "bo1x"
    p.statuses[sc] = dataclasses.replace(p.statuses[sc], n_extra_games=0)
    p._sync_extra_format(sc)                                     # the set changed to one without them: back to Sealed Bo1
    assert p.fmt_combo.findData("bo1x") < 0 and p.fmt() == "bo1"


# ------------------------------------------------------------------------------------------------------ Sealed vs Draft page

def _open_compare(win, pair="bo1"):
    tab = win.format_explorer_tab
    c = tab.compare_page
    c.cache.clear()
    c.data = None
    ix = c.pair_combo.findData(pair)
    c.pair_combo.setCurrentIndex(ix)
    tab.page_buttons["compare"].click()
    c.sync()
    wait_until(lambda: tab.current_page() == "compare" and c.data is not None and not c.task.running, what="comparison loaded")
    return tab, c


def _num(text: str) -> float:
    return float(text.replace("−", "-"))


def test_sealed_vs_draft_page_has_the_headline_columns_and_note(win):
    tab, c = _open_compare(win, "bo1")
    assert list(tab.page_buttons) == ["pairs", "decks", "compare"] and tab.page_buttons["compare"].text() == "Sealed vs Draft"
    assert c.set_code() == tab.pair_page.set_code()
    assert [c.table.horizontalHeaderItem(i).text() for i in range(7)] == [
        "Card", "Sealed", "Draft", "Difference seen", "Likely difference", "Certainty", "Games (Sealed / Draft)"]
    assert c.headline.isVisibleTo(c) and c.headline.text().startswith("Small real differences exist")
    assert c.table.rowCount() == c.n_shown > 5
    assert "hundreds of cards are compared at once" in c.note.text()
    assert c.pair_combo.count() == 2


def test_sealed_vs_draft_default_sort_is_the_size_of_the_likely_difference_and_clear_rows_are_marked(win):
    tab, c = _open_compare(win, "bo1")
    sizes = [abs(_num(c.table.item(i, 4).text())) for i in range(c.table.rowCount())]
    assert sizes == sorted(sizes, reverse=True)
    assert c.table.item(0, 5).text().endswith("clear") and c.table.item(0, 5).font().bold()
    assert c.data["rows"][0]["name"] == c.table.item(0, 0).text()
    c.table.sortByColumn(5, Qt.SortOrder.AscendingOrder)                         # every column sorts
    certs = [float(c.table.item(i, 5).text().split("%")[0]) for i in range(c.table.rowCount())]
    assert certs == sorted(certs)
    c.search.setText("zzzz-no-card")
    assert c.table.rowCount() == 0


def test_sealed_vs_draft_bo3_is_only_luck_and_says_so(win):
    tab, c = _open_compare(win, "bo3")
    assert c.headline.text().startswith("With this much data, the differences between Sealed and Draft are no bigger than luck")
    assert all(c.table.item(i, 5).text() == "50%" for i in range(c.table.rowCount()))

