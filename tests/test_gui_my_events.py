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

from sealed_lab.gui import clipcheck, fake_api, workers  # noqa: E402
from sealed_lab.gui.my_events_tab import (  # noqa: E402
    EMPTY_DETAILED_OFF,
    EMPTY_NO_EVENTS,
    EMPTY_NO_LOG,
    PICK_COLUMNS,
    MyEventsTab,
    event_color_pair,
    event_short_name,
    summarize_events,
)
from sealed_lab.gui.widgets import RESULT_TONE_ROLE, apply_theme  # noqa: E402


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
    t.resize(1240, 720)
    t.show()
    wait_until(lambda: t.events and not t.task.running, what="first refresh on show")
    yield t
    t.wait(3000)
    t.close()
    QApplication.processEvents()


def rows(t) -> list[list[str]]:
    return [[t.table.item(r, c).text() for c in range(t.table.columnCount())] for r in range(t.table.rowCount())]


def test_rows_columns_and_record_text(tab):
    assert [tab.table.horizontalHeaderItem(c).text() for c in range(tab.table.columnCount())] == [
        "Set", "Event", "Date", "Record",
    ]
    r = rows(tab)
    assert [x[0] for x in r] == ["TST", "TST", "TST"]
    # Set symbol icon present on every row; event names do NOT repeat " — TST"
    assert all(not tab.table.item(i, 0).icon().isNull() for i in range(3))
    assert [x[1] for x in r] == ["Premier Draft", "Traditional Draft", "Sealed"]
    assert all("—" not in x[1] for x in r)
    assert [x[2] for x in r] == ["Nov 05, 2026", "Nov 01, 2026", "Oct 24, 2026"]
    assert [x[3] for x in r] == ["In progress", "2\u20131 (in progress)", "7\u20132"]
    assert [tab.table.item(i, 3).data(RESULT_TONE_ROLE) for i in range(3)] == ["neutral", "neutral", "good"]
    assert "3 events in your journal" in tab.info_label.text() and "Nov 05, 2026 20:20" in tab.info_label.text()


def test_filter(tab):
    tab.filter_combo.setCurrentIndex(1)                       # Sealed
    assert [x[1] for x in rows(tab)] == ["Sealed"]
    assert tab.tile_events.value.text() == "1"
    assert tab.tile_record.value.text() == "7\u20132"
    assert tab.tile_best_pair.value.text() == "\u2014"        # < 3 events -> em-dash
    tab.filter_combo.setCurrentIndex(2)                       # Draft
    assert [x[1] for x in rows(tab)] == ["Premier Draft", "Traditional Draft"]
    assert tab.tile_events.value.text() == "2"
    assert tab.tile_record.value.text() == "2\u20131"
    tab.filter_combo.setCurrentIndex(0)
    assert tab.table.rowCount() == 3
    assert tab.tile_events.value.text() == "3"


def test_details_card_pictures_text_toggle_and_view_switch(tab):
    tab.table.selectRow(0)                                    # unfinished Premier Draft
    # Card pictures shown by default, in the Deck Builder's columns (by mana value, creatures on top); view only
    from sealed_lab.gui.deckbuilder import ReadOnlyPile

    assert not tab.show_text_btn.isChecked()
    assert tab.deck_mode_stack.currentWidget() is tab.deck_cards_view
    assert tab.rest_mode_stack.currentWidget() is tab.rest_cards_view
    view = tab.deck_cards_view
    assert isinstance(view.pile, ReadOnlyPile) and not view.pile.acceptDrops() and not view.pile.free
    assert view.pile.opts["group"] == "cmc" and view.pile.opts["split"]
    # the basic lands are one line above the columns (as the Deck Builder's land strip), every other card is in the pile
    assert "9 Plains" in view.basics_label.text() and "8 Island" in view.basics_label.text()
    assert len(view.pile.ids) == 40 - 9 - 8
    heads = [lab for _row, cols in view.pile.columns() for lab, _ids in cols]
    assert heads and all(lab for lab in heads)                   # sorted columns, each with its mana value
    assert view.pile.columns() == view.pile._sorted_columns()
    # Text list is still available behind "Show as text"
    tab.show_text_btn.click()
    assert tab.show_text_btn.isChecked()
    assert tab.deck_mode_stack.currentWidget() is tab.deck_list
    assert tab.rest_mode_stack.currentWidget() is tab.rest_list
    assert tab.deck_list.count() == 25 and tab.deck_list.item(24).text() == "8 Island"
    assert tab.rest_list.count() > 0 and "Deck (" in tab.deck_title.text()
    tab.show_text_btn.click()
    assert tab.deck_mode_stack.currentWidget() is tab.deck_cards_view
    # Clear "Pick by pick" button on draft events, hidden on Sealed
    assert not tab.view_bar.isHidden() and tab.stack.currentIndex() == 0
    assert tab.view_picks_btn.text() == "Pick by pick"
    tab.table.selectRow(2)                                    # Sealed: no Deck | Pick by pick switch
    assert tab.view_bar.isHidden() and tab.stack.currentIndex() == 0
    assert "Sealed" in tab.detail_head.text() and "7\u20132" in tab.detail_badge.text() and tab.detail_badge.tone() == "good"
    assert "Model score 74" in tab.detail_meta.text()


def test_pick_review_table(tab):
    tab.table.selectRow(0)
    tab.view_picks_btn.click()
    wait_until(lambda: tab.picks_table.rowCount() == 42 and not tab.review_task.running, what="review")
    assert [tab.picks_table.horizontalHeaderItem(c).text() for c in range(6)] == PICK_COLUMNS
    assert tab.picks_label.isHidden() and not tab.picks_table.isHidden()
    assert tab.show_text_btn.isHidden()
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


def test_summary_colors_best_pair_and_set_filter(tab):
    # Base 3 fake events: 9-3 (75.0% -> green), 3 WU events -> best color pair is WU
    assert tab.summary_bar.isVisibleTo(tab)
    assert tab.tile_events.value.text() == "3"
    assert tab.tile_record.value.text() == "9\u20133"
    assert tab.tile_winrate.value.text() == "75.0%" and tab.tile_winrate.role() == "good"
    assert tab.tile_best_pair.value.text() == "WU"

    # Add losing BR events in another set (HOB) and filter by set
    br_deck = [dict(name="Swamp", n=9), dict(name="Mountain", n=8)]
    hob_ev1 = dict(tab.events[2], key="h1", set="HOB", label="Sealed \u2014 HOB", wins=1, losses=3, completed=True, main_cards=br_deck)
    hob_ev2 = dict(tab.events[2], key="h2", set="HOB", label="Sealed \u2014 HOB", wins=1, losses=3, completed=True, main_cards=br_deck)
    tab.events = [hob_ev1, hob_ev2] + list(tab.events)
    tab._rebuild_set_filter()
    tab._fill_table()

    # Select HOB set -> 2 events, 2-6 (25.0% -> red), best color pair = "—" (< 3 events)
    idx_hob = tab.set_filter_combo.findData("HOB")
    assert idx_hob > 0
    tab.set_filter_combo.setCurrentIndex(idx_hob)
    assert tab.table.rowCount() == 2
    assert tab.tile_events.value.text() == "2"
    assert tab.tile_record.value.text() == "2\u20136"
    assert tab.tile_winrate.value.text() == "25.0%" and tab.tile_winrate.role() == "bad"
    assert tab.tile_best_pair.value.text() == "\u2014"

    # Add one even (3-3) event in a third set (EQS) -> 50.0% -> muted (grey)
    eq_ev = dict(tab.events[-1], key="e1", set="EQS", label="Sealed \u2014 EQS", wins=3, losses=3, completed=True, main_cards=br_deck)
    tab.events.append(eq_ev)
    tab._rebuild_set_filter()
    tab.set_filter_combo.setCurrentIndex(tab.set_filter_combo.findData("EQS"))
    assert tab.tile_winrate.value.text() == "50.0%" and tab.tile_winrate.role() == "muted"


def test_summarize_events_best_color_pair_rules():
    def _ev(key: str, colors: str, wins: int, losses: int) -> dict:
        return dict(key=key, set="TST", kind="draft", fmt="dbo1", wins=wins, losses=losses, completed=True, colors=colors)

    # Fewer than 3 events in every pair -> None
    s_few = summarize_events([_ev("1", "WU", 7, 1), _ev("2", "WU", 7, 2), _ev("3", "BR", 6, 3)])
    assert s_few["best_pair"] is None
    assert s_few["win_rate_tone"] == "good"

    # 3+ events in BR (15 wins) beats 3+ events in WU (12 wins)
    s_many = summarize_events([
        _ev("1", "WU", 4, 3), _ev("2", "WU", 4, 3), _ev("3", "WU", 4, 3),
        _ev("4", "BR", 5, 3), _ev("5", "BR", 5, 3), _ev("6", "BR", 5, 3),
    ])
    assert s_many["best_pair"]["pair"] == "BR" and s_many["best_pair"]["wins"] == 15

    # Unknown records -> grey/neutral
    s_unk = summarize_events([dict(key="u1", set="TST", kind="draft", fmt="dbo1", wins=None, losses=None, completed=False)])
    assert s_unk["win_rate"] is None and s_unk["win_rate_tone"] == "neutral"

    # Helper sanity
    assert event_short_name({"label": "Premier Draft \u2014 TRK", "set": "TRK"}) == "Premier Draft"
    assert event_color_pair({"main_cards": [{"name": "Mountain", "n": 9}, {"name": "Forest", "n": 8}]}) == "RG"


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


def test_no_clipping_day_and_night(qapp, tab):
    for theme in ("light", "dark"):
        apply_theme(qapp, theme)
        tab._on_theme_changed()
        QApplication.processEvents()
        findings = clipcheck.audit(tab)
        assert not findings, f"clipping in {theme}: {clipcheck.format_findings(findings)}"
    # Also verify "Show as text" and "Pick by pick" views have zero clipping
    tab.show_text_btn.click()
    QApplication.processEvents()
    assert not clipcheck.audit(tab)
    tab.show_text_btn.click()
    tab.table.selectRow(0)
    tab.view_picks_btn.click()
    wait_until(lambda: tab.picks_table.rowCount() == 42 and not tab.review_task.running, what="review for clipcheck")
    assert not clipcheck.audit(tab)
    apply_theme(qapp, "light")


@pytest.mark.parametrize("mode,text", [("not_found", EMPTY_NO_LOG), ("detailed_off", EMPTY_DETAILED_OFF), ("empty", EMPTY_NO_EVENTS)])
def test_empty_states(qapp, monkeypatch, mode, text):
    monkeypatch.setattr(workers, "_closing", False)
    monkeypatch.setattr(fake_api, "my_events_mode", mode)
    t = MyEventsTab(fake_api)
    t.show()
    wait_until(lambda: t._info and not t.task.running, what="refresh")
    assert t.empty_label.isVisibleTo(t) and t.empty_label.text() == text and t.table.rowCount() == 0
    assert not t.summary_bar.isVisibleTo(t)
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


def test_your_stats_page_follows_the_shown_events(tab):
    """My Events > Your stats: color pairs (donut + table), colors and splashes, results by event; the filters apply."""
    assert not tab.stats_btn.isChecked() and tab.right_stack.currentWidget() is tab.details_w
    tab.stats_btn.setChecked(True)
    assert tab.right_stack.currentWidget() is tab.stats_page
    s = tab.stats_page.stats
    assert s["n_events"] == 3 and s["pairs"][0]["key"] == "WU" and s["pairs"][0]["events"] == 3
    assert s["pairs"][0]["wins"] == 9 and s["pairs"][0]["losses"] == 3 and abs(s["pairs"][0]["share"] - 1.0) < 1e-9
    assert tab.stats_page.pairs_table.rowCount() == 1 and tab.stats_page.pairs_table.item(0, 4).text() == "75%"
    assert sum(r["events"] for r in s["by_event"]) == 3
    assert {c: n for c, n, _sh in s["colors"]}["W"] == 3
    # a filter narrows the stats
    br_deck = [dict(name="Swamp", n=9), dict(name="Mountain", n=8)]
    tab.events = [dict(tab.events[2], key="h1", set="HOB", label="Sealed \u2014 HOB", wins=1, losses=3, completed=True,
                       main_cards=br_deck, colors="BR+G")] + list(tab.events)
    tab._rebuild_set_filter()
    tab.set_filter_combo.setCurrentIndex(tab.set_filter_combo.findData("HOB"))
    s = tab.stats_page.stats
    assert s["n_events"] == 1 and [r["key"] for r in s["pairs"]] == ["BR"] and s["n_splash"] == 1
    assert "HOB" in tab.stats_page.intro.text()
    # clicking an event in the list goes back to it
    tab.table.clicked.emit(tab.table.model().index(0, 1))
    assert not tab.stats_btn.isChecked() and tab.right_stack.currentWidget() is tab.details_w


def test_drafting_stats_other_bucket_and_rates():
    from sealed_lab.gui.my_stats import OTHER, drafting_stats

    evs = [dict(label="Premier Draft", wins=7, losses=1, fmt="dbo1", colors="WU"),
           dict(label="Premier Draft", wins=2, losses=3, fmt="dbo1", colors="WUB"),
           dict(label="Traditional Draft", wins=3, losses=0, fmt="dbo3", colors="G"),
           dict(label="Premier Draft", wins=None, losses=None, fmt="dbo1", colors="")]
    s = drafting_stats(evs, lambda ev: {"WU": "WU", "WUB": "WU+B"}.get(ev["colors"], ""))
    assert [r["key"] for r in s["pairs"]] == ["WU", OTHER]                          # Other always last; a splash keeps its pair
    wu = s["pairs"][0]
    assert wu["events"] == 2 and wu["trophies"] == 1 and wu["win_rate"] == 9 / 13 and s["n_splash"] == 1
    pd = next(r for r in s["by_event"] if r["key"] == "Premier Draft")
    assert pd["events"] == 3 and pd["with_record"] == 2 and pd["avg_wins"] == 4.5 and pd["trophies"] == 1
    td = next(r for r in s["by_event"] if r["key"] == "Traditional Draft")
    assert td["trophies"] == 1                                                      # 3 match wins in Bo3 draft is a trophy
    assert s["n_with_colors"] == 2 and dict((c, n) for c, n, _ in s["colors"])["U"] == 2
    assert drafting_stats([], lambda ev: "")["pairs"] == []


def test_a_splash_needs_a_basic_land_of_its_color():
    from sealed_lab.gui.my_events_tab import event_splash

    info = {1: dict(name="Gold Bear", colors="WR", is_land=False), 2: dict(name="Red Bolt", colors="R", is_land=False),
            3: dict(name="Gray Ogre", colors="", is_land=False)}
    deck = [dict(name="Gold Bear", n=1), dict(name="Gray Ogre", n=1), dict(name="Plains", n=8), dict(name="Swamp", n=8)]
    assert event_splash(dict(main_cards=deck), "WB", info) == ""                     # no Mountain: not a splash
    deck2 = deck + [dict(name="Red Bolt", n=1), dict(name="Mountain", n=1)]
    assert event_splash(dict(main_cards=deck2), "WB", info) == "R"
    assert event_splash(dict(colors="WB+R"), "WB", None) == "R" and event_splash(dict(main_cards=deck2), "", info) == ""


def test_a_journal_problem_is_shown_on_the_tab(tab, monkeypatch):
    assert tab.journal_box.isHidden()
    real = fake_api.refresh_my_events

    def damaged(*a, **k):
        return dict(real(*a, **k), journal_note="The my-events journal was damaged. 40 events were restored from the backup of 2026-12-20.")
    monkeypatch.setattr(fake_api, "refresh_my_events", damaged, raising=False)
    tab.refresh()
    wait_until(lambda: not tab.task.running, what="refresh")
    assert tab.journal_box.isVisible() and "restored from the backup" in tab.journal_box.label.text()
    monkeypatch.setattr(fake_api, "refresh_my_events", real)
    tab.refresh()
    wait_until(lambda: not tab.task.running, what="refresh")
    assert tab.journal_box.isHidden()
