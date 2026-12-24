"""GUI of the provisional model (a set with 17Lands pick files only): offscreen Qt + the fake backend."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_prov_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab import provisional as prov  # noqa: E402
from sealed_lab.gui import fake_api, workers  # noqa: E402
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


def idle(win: MainWindow) -> bool:
    pt = win.pool_tab
    return not (win.sets_tab.busy or pt.task.running or pt.import_task.running or pt.check_task.running or win.datasets.dl_task.running)


@pytest.fixture()
def data_dir(tmp_path):
    old = fake_api.fake_data_dir
    d = tmp_path / "17lands"
    d.mkdir()
    fake_api.fake_data_dir = str(d)
    yield d
    fake_api.fake_data_dir = old


@pytest.fixture()
def make_win(qapp, data_dir, monkeypatch):
    monkeypatch.setattr(workers, "_closing", False)        # a main window closed by an earlier GUI test stops all new background jobs
    made = []

    def make(calculated: bool) -> MainWindow:
        fake_api.reset()
        fake_api.add_pick_only_set("PRV", calculated=calculated)
        new_settings().clear()
        w = MainWindow(fake_api, auto_refresh=True)
        w.sets_tab.rescan_timer.setInterval(30)
        w.show()
        wait_until(lambda: w.sets_tab.set_table.rowCount() == 3 and idle(w), what="initial set list")
        made.append(w)
        return w

    yield make
    for w in made:
        w.sets_tab.wait(3000)
        w.pool_tab.wait(3000)
        w.close()
    QApplication.processEvents()
    monkeypatch.setattr(workers, "_closing", False)


def select_set(win: MainWindow, code: str) -> None:
    from PySide6.QtCore import Qt

    t = win.sets_tab.set_table
    for r in range(t.rowCount()):
        it = t.item(r, 0)
        if it is not None and str(it.data(Qt.ItemDataRole.UserRole) or it.text()) == code:
            t.selectRow(r)
            return
    raise AssertionError(code)


def row_state(win: MainWindow, code: str) -> str:
    return win.sets_tab.row_state_text(code)


# --------------------------------------------------------------------------- Sets tab
def test_calculate_is_enabled_for_a_pick_only_set_and_says_provisional(make_win):
    from PySide6.QtCore import Qt

    win = make_win(calculated=False)
    st = win.sets_tab
    select_set(win, "PRV")
    upd_btn = st.row_action_buttons("PRV").get("update")
    assert upd_btn is not None and upd_btn.isEnabled()
    assert "Provisional model from pick data (no game data yet)" in upd_btn.toolTip()
    assert "cannot be calculated" not in upd_btn.toolTip()
    assert "Provisional" in row_state(win, "PRV")
    assert list(win.pool_tab.statuses) == ["TST"]                    # no model yet: not in the Deck builder's list
    upd_btn.click()
    wait_until(lambda: idle(win) and fake_api.set_status("PRV").has_model, what="the provisional calculation")
    assert fake_api.set_status("PRV").provisional
    wait_until(lambda: "Provisional (pick data)" in row_state(win, "PRV"), what="row state")
    assert st.row_action_buttons("PRV") == {}
    assert list(win.pool_tab.statuses) == ["PRV", "TST"] or sorted(win.pool_tab.statuses) == ["PRV", "TST"]
    t = win.sets_tab.set_table
    r = [i for i in range(t.rowCount()) if str(t.item(i, 0).data(Qt.ItemDataRole.UserRole) or "") == "PRV"][0]
    assert "built from 17Lands pick data only" in t.item(r, 0).toolTip()


def test_a_pick_file_other_than_premier_draft_cannot_be_calculated(make_win):
    win = make_win(calculated=False)
    with fake_api._lock:
        fake_api._files["PRV"] = [fake_api._fi("/data/draft_data_public.PRV.TradDraft.csv.gz", "draft", "PRV", "TradDraft", "draft", 3.4)]
    win.sets_tab.refresh()
    wait_until(lambda: idle(win), what="refresh")
    select_set(win, "PRV")
    assert win.sets_tab.row_action_buttons("PRV") == {}
    assert not win.sets_tab.recalc_action.isEnabled()
    assert "no 17Lands game data file" in win.sets_tab.recalc_action.toolTip()


def test_panel_of_a_provisional_set_says_so(make_win):
    win = make_win(calculated=True)
    select_set(win, "PRV")
    wait_until(lambda: "Provisional model" in win.sets_tab.panel.model_label.text(), what="the panel's model section")
    assert "pick data only" in win.sets_tab.panel.model_label.text()


def test_draft_option_of_a_provisional_set_is_disabled_and_says_why(make_win):
    win = make_win(calculated=True)
    fake_api.set_option("PRV", "draft_formats", True)
    select_set(win, "PRV")
    sp = win.sets_tab.panel
    wait_until(lambda: sp.draft_box.isVisibleTo(sp) and idle(win), what="draft box")
    assert not sp.draft_cb.isEnabled()
    assert "Needs game data: this set has pick data only." in sp.draft_label.text()
    assert not fake_api.set_status("PRV").stale                          # and the option never leaves it pending
    assert fake_api.get_option("PRV", "draft_formats") is True


def test_game_file_makes_the_provisional_set_pending(make_win, data_dir):
    win = make_win(calculated=True)
    assert "Provisional (pick data)" in row_state(win, "PRV")
    fake_api.add_files([str(_write(data_dir / "PRV", "game_data_public.PRV.Sealed.csv.gz"))])
    win.sets_tab.refresh()
    wait_until(lambda: idle(win) and "Update available" in row_state(win, "PRV"), what="update available state")
    st = fake_api.set_status("PRV")
    assert st.stale and st.provisional and "game_data_public.PRV.Sealed" in st.pending[0]
    select_set(win, "PRV")
    upd_btn = win.sets_tab.row_action_buttons("PRV").get("update")
    assert upd_btn is not None and upd_btn.isEnabled()
    upd_btn.click()
    wait_until(lambda: idle(win) and not fake_api.set_status("PRV").provisional, what="the normal calculation")
    assert "Ready" in row_state(win, "PRV")


def _write(folder: Path, name: str, size: int = 2048) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(b"x" * size)
    return p


# --------------------------------------------------------------------------- Deck builder
def test_deck_builder_banner_for_a_provisional_set_only(make_win):
    win = make_win(calculated=True)
    pt = win.pool_tab
    assert not pt.prov_banner.isVisibleTo(pt)                                     # no set chosen
    pt._set_current("PRV", "chosen")
    QApplication.processEvents()
    assert pt.prov_banner.isVisibleTo(pt)
    text = pt.prov_label.text()
    assert "Provisional model built from 17Lands pick data only (no game results yet)" in text
    assert "win rates read high" in text and "replaced automatically when game data arrives" in text
    pt._set_current("TST", "chosen")
    QApplication.processEvents()
    assert not pt.prov_banner.isVisibleTo(pt)
    assert pt.start_trainer("PRV") is False and "TST" in pt.statuses      # the trainer needs real pools


def test_deck_builder_builds_for_a_provisional_set(make_win):
    win = make_win(calculated=True)
    pt = win.pool_tab
    pt.text.setPlainText(fake_api.sample_pool_text())
    pt.show_input()
    wait_until(lambda: pt.detector.idle() and pt.set_combo.isVisibleTo(pt), what="the set chooser")      # the cards fit both sets
    pt.set_combo.setCurrentIndex(pt.set_combo.findData("PRV"))
    pt._on_set_chosen()
    wait_until(lambda: pt.build_btn.isEnabled(), what="build button")
    pt.build_btn.click()
    wait_until(lambda: idle(win) and pt.result is not None, what="the build")
    assert pt.prov_banner.isVisibleTo(pt)


# --------------------------------------------------------------------------- Report and Deck search
def test_report_tab_says_not_available_for_a_provisional_set(make_win, monkeypatch):
    win = make_win(calculated=True)
    real = fake_api.set_report

    def guarded(code, *a, **k):
        if code == "PRV":
            pytest.fail("a provisional set has no report to compute")
        return real(code, *a, **k)

    monkeypatch.setattr(fake_api, "set_report", guarded)
    rt = win.report_tab
    win.tabs.setCurrentWidget(rt)
    rt.select_set("PRV")
    wait_until(lambda: rt.message.isVisible(), what="the message")
    assert rt.message.text() == prov.UNAVAILABLE
    assert "Not available yet: this set has only pick data. The Deck builder works with a provisional model." in rt.message.text()
    assert not rt.refresh_action.isEnabled()
    rt.select_set("TST")                                                             # a normal set still loads its report
    wait_until(lambda: not rt.message.isVisible() and rt.current is not None, what="the normal report")


# --------------------------------------------------------------------------- Deck search of a pick-file set
def _open_deck_search(win: MainWindow):
    dt = win.deck_search_tab
    assert dt.set_combo.findData("PRV") >= 0                                         # the set list includes it
    win.show_deck_search_tab()
    dt.set_combo.setCurrentIndex(dt.set_combo.findData("PRV"))
    dt._apply_set()
    wait_until(lambda: dt._meta_ok() and not dt.task.running, what="names of the pick-deck set")
    return dt


def _settled(dt) -> bool:
    return not dt.task.running and dt._pending is None and not dt.debounce.isActive()


def _search(dt, card: str = "") -> None:
    dt.card_edit.setText(card)
    dt.search_btn.click()
    wait_until(lambda: _settled(dt) and dt.searched is not None, what="search")


def test_deck_search_of_a_provisional_set_shows_the_banner_and_finds_decks(make_win):
    fake_api._FAKE_SCORED.clear()
    win = make_win(calculated=True)
    dt = _open_deck_search(win)
    assert not dt.pick_banner.isHidden() and dt.pick_banner.text() == prov.DECKS_BANNER
    assert "Rebuilds, sideboarding and similar Sealed pools are unavailable" in dt.pick_banner.text()
    assert list(dt._format_boxes) == ["PremierDraft"] and dt._format_boxes["PremierDraft"].text().startswith("Premier Draft (Bo1)")
    assert dt.search_btn.isEnabled() and dt.add_pool_btn.text() == "Pool only (drafted)"
    _search(dt)
    assert dt.results and all(r["drafted_pool"] and r["event"] == "PremierDraft" for r in dt.results)
    assert dt.body.isVisible() and "rest of the drafted pool" in dt.summary.text()
    # filters: card, colors, rank
    _search(dt, "Dawn Knight")
    assert dt.results and dt.searched[1] == "Dawn Knight"
    dt.card_edit.setText("")
    dt.color_pick.boxes["U"].setChecked(True)
    dt.color_pick.boxes["R"].setChecked(True)
    wait_until(lambda: _settled(dt) and dt.results and all(r["colors"].split("+")[0] == "UR" for r in dt.results), what="color filter")
    dt.rank_pick.boxes["Mythic"].setChecked(True)
    wait_until(lambda: _settled(dt) and dt.results and all(r["rank"] == "Mythic" for r in dt.results), what="rank filter")
    dt.reset_filters()
    wait_until(lambda: _settled(dt) and dt.results, what="reset")
    # Model score sort: scored once (not before), then every row has a number
    assert not fake_api.has_deck_model_scores("PRV")
    dt.sort_combo.setCurrentIndex(dt.sort_combo.findData("model"))
    dt._on_sort_chosen(0)
    wait_until(lambda: _settled(dt) and dt.results and all(r["model_score"] is not None for r in dt.results), what="model sort")
    sc = [r["model_score"] for r in dt.results]
    assert sc == sorted(sc, reverse=True) and fake_api.has_deck_model_scores("PRV")
    # the selected deck shows its drafted pool as the sideboard, and opens in the builder as Bo1
    got: list[tuple] = []
    dt.openInBuilderRequested.connect(lambda s, f, t: got.append((s, f)))
    dt.tree.setCurrentItem(dt.tree.topLevelItem(0))
    wait_until(lambda: dt._selected() is not None and dt._side_drafted, what="selected deck")
    dt.open_in_builder()
    assert got == [("PRV", "bo1")]
    fake_api._FAKE_SCORED.clear()


def test_unavailable_views_of_a_provisional_set_say_so_and_do_not_search(make_win, monkeypatch):
    win = make_win(calculated=True)
    dt = _open_deck_search(win)
    for fn in ("search_similar_pools", "search_rebuilds", "search_sideboarding"):
        monkeypatch.setattr(fake_api, fn, lambda *a, **k: pytest.fail("no game-by-game search on a pick-data set"))
    for mode in ("rebuilds", "sideboard", "similar"):
        dt.mode_buttons[mode].click()
        wait_until(lambda: dt.message.isVisible(), what=f"{mode} note")
        assert dt.message.text() == prov.DECKS_UNSUPPORTED[mode] and dt.body.isHidden()
        dt.search_btn.click()
        QApplication.processEvents()
        assert dt.message.text() == prov.DECKS_UNSUPPORTED[mode] and not dt.task.running
    dt.mode_buttons["decks"].click()
    _search(dt)
    assert dt.results and dt.body.isVisible()


def test_a_normal_set_has_no_banner_and_the_pool_button_keeps_its_wording(make_win):
    win = make_win(calculated=True)
    dt = win.deck_search_tab
    win.show_deck_search_tab()
    dt.set_combo.setCurrentIndex(dt.set_combo.findData("TST"))
    dt._apply_set()
    wait_until(lambda: dt._meta_ok() and not dt.task.running, what="names")
    assert dt.pick_banner.isHidden() and dt.add_pool_btn.text() == "Pool only (Sealed)"
    assert len(dt._format_boxes) == 4


def test_a_set_chosen_in_deck_search_stays_when_the_list_of_sets_is_refreshed(make_win):
    """The window looks for new files each time it is opened again; that refresh used to put Deck Search back on the shared set."""
    win = make_win(calculated=True)
    dt = win.deck_search_tab
    win.show_deck_search_tab()
    shared = win.set_code()
    other = next(c for c in dt.statuses if c != shared)
    dt.set_combo.setCurrentIndex(dt.set_combo.findData(other))
    dt._apply_set()
    wait_until(lambda: dt._meta_ok() and not dt.task.running, what="names")
    dt.card_edit.setText("some words")
    win.sets_tab.setsChanged.emit(win.sets_tab.statuses)
    assert dt.set_code() == other and win.set_code() == shared and dt.card_edit.text() == "some words"
    win.set_set(other)                                                      # a real change of the shared set is still followed
    win.set_set(shared)
    assert dt.set_code() == shared




# --------------------------------------------------------------------------- Format Explorer
def test_format_explorer_shows_a_pick_set_from_its_pick_files(make_win):
    win = make_win(calculated=True)
    wait_until(lambda: fake_api.set_status("PRV").has_model and idle(win), what="the provisional model")
    win.tabs.setCurrentWidget(win.format_explorer_tab)
    win.format_explorer_tab.show_pair_cards()
    p = win.format_explorer_tab.pair_page
    wait_until(lambda: "PRV" in p.statuses, what="PRV listed")
    win.set_shared_choice(set_code="PRV", mode="draft")
    wait_until(lambda: p.data is not None and p.data.get("set_code") == "PRV" and not p.task.running, what="PRV data")
    assert p.fmt() == "draft" and p.data["source"] == "picks" and p.chart.points
    assert p.source_banner.isVisible() and "pick files" in p.source_banner.text()
    assert "in deck win rate" in p.summary.text() and p.panel_table.horizontalHeaderItem(1).text() == "In deck"
    win.set_shared_choice(set_code="TST", mode="sealed")                # back to a set with game data: the banner goes
    wait_until(lambda: p.data is not None and p.data.get("set_code") == "TST" and not p.task.running, what="TST data")
    assert not p.source_banner.isVisible() and "in hand win rate" in p.summary.text()


def test_format_explorer_leaves_out_a_pick_set_without_a_model(make_win):
    win = make_win(calculated=False)
    win.tabs.setCurrentWidget(win.format_explorer_tab)
    win.format_explorer_tab.show_pair_cards()
    p = win.format_explorer_tab.pair_page
    wait_until(lambda: bool(p.statuses), what="sets listed")
    assert "PRV" not in p.statuses
