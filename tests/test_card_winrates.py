"""Plain win rates per card (sealed_lab/card_winrates.py) and Live pick's pictures that show them."""
from __future__ import annotations

import os
import time

import polars as pl
import pytest

from sealed_lab import card_winrates as CW

GAMES = pl.DataFrame(dict(
    game_key=[1, 2, 3, 4, 5, 6],
    event=["PremierDraft"] * 5 + ["TradDraft"],
    main_colors=["GR", "RG", "RG", "UR", "URG", "RG"],
    splash_colors=["", None, "U", "", "", ""],
    won=[True, False, True, True, False, False],
))
HANDS = pl.DataFrame(dict(
    game_key=[1, 1, 2, 3, 4, 5, 6, 1],
    card_id=[7, 8, 7, 7, 7, 8, 7, 0],
    opening=[1, 0, 1, 0, 0, 1, 1, 3],
    drawn=[1, 0, 0, 1, 1, 0, 0, 2],
), schema_overrides=dict(opening=pl.Int8, drawn=pl.Int8))
CARDS = pl.DataFrame(dict(card_id=[0, 7, 8], name=["Mountain", "Riker", "Badge"], is_basic=[True, False, False], rarity=["c"] * 3, colors=["", "R", ""]))


def test_counts_every_drawn_copy_and_splits_by_deck_colors(monkeypatch):
    monkeypatch.setattr(CW, "MIN_ROW_GAMES", 1)
    r = CW.compute(GAMES, HANDS, CARDS, "bo1", "TST")
    # Riker: 2 copies in a won RG game, 1 in a lost RG game, 1 in a won RG+ game, 1 in a won UR game
    c = r["cards"]["7"]
    assert (c["n"], c["wr"]) == (5, 80.0)
    assert {x["key"]: (x["n"], x["wr"]) for x in c["rows"]} == {"RG": (3, 66.67), "RG+": (1, 100.0), "UR": (1, 100.0)}
    assert r["cards"]["8"] == dict(n=1, wr=0.0, rows=[dict(key="URG", n=1, wr=0.0)])      # never drawn in game 1: not counted there
    assert "0" not in r["cards"]                                                          # basic lands are left out
    assert r["games"] == 5 and r["deck_wr"] == 60.0 and r["card_wr"] == pytest.approx(66.67)
    assert r["colors"]["RG"] == dict(games=2, wr=50.0) and r["colors"]["RG+"] == dict(games=1, wr=100.0)
    assert CW.compute(GAMES, HANDS, CARDS, "bo3", "TST")["cards"]["7"]["n"] == 1          # Best of 3: Traditional Draft only


def test_no_games_of_the_queue_says_so():
    r = CW.compute(GAMES.filter(pl.col("event") == "PremierDraft"), HANDS, CARDS, "bo3", "TST")
    assert r["available"] is False and "Traditional Draft" in r["reason"]


def test_pick_file_runs_count_the_deck(monkeypatch):
    monkeypatch.setattr(CW, "MIN_ROW_GAMES", 1)
    runs = pl.DataFrame(dict(deck_key=[1, 2], main_colors=["RG", "WU"], splash_colors=["", "B"], wins=[7, 1], losses=[1, 3]))
    dc = pl.DataFrame(dict(deck_key=[1, 1, 2, 2], card_id=[7, 0, 7, 8], n=[2, 8, 1, 0]))
    r = CW.compute_runs(runs, dc, CARDS, "TST")
    assert r["measure"] == "in deck" and r["cards"]["7"]["n"] == 12 and r["cards"]["7"]["wr"] == pytest.approx(66.67)
    assert set(r["colors"]) == {"RG", "WU+"} and "8" not in r["cards"]


def test_ordering_pulls_cards_with_few_games_toward_the_average():
    lucky, solid = dict(n=10, wr=90.0), dict(n=9000, wr=62.0)
    assert CW.order_rate(lucky, 56.0) < CW.order_rate(solid, 56.0)
    assert CW.order_rate(None, 56.0) is None


# ---------------------------------------------------------------- the panel
@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.001")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    QApplication.instance() or QApplication([])
    workers._closing = False
    fake_api.reset()
    p = LivePickPanel(fake_api)
    p.refresh_sets(fake_api.list_sets())
    p.resize(1200, 900)
    p.show()
    yield p
    p.wait(2000)
    p.close()


def _rank(p, pack, picked=()):
    p.manual_pack_edit.setPlainText("\n".join(pack))
    p.manual_picked_edit.setPlainText("\n".join(picked))
    p.last_result = None
    p.rank_manual_pack()
    _settle(p)


def _settle(p):
    from PySide6.QtWidgets import QApplication

    t = time.monotonic()
    while time.monotonic() - t < 10 and (p.last_result is None or p.rank_task.running or p._pending_rank):
        QApplication.processEvents()
        time.sleep(0.003)
    QApplication.processEvents()


PACK = ["Dawn Knight", "Tide Ghoul", "Grave Golem", "Grave Elf", "Ember Hydra"]


def test_pictures_are_in_the_recommended_order_with_win_rates(panel):
    _rank(panel, PACK, ["Dawn Drake", "Dawn Ghoul", "Dawn Goblin", "Tide Goblin"])
    tiles = panel.grid.tiles
    assert panel.grid.names() == [c["name"] for c in panel.last_result["cards"]] and [t.badge for t in tiles] == ["1", "2", "3", "4", "5"]
    data = panel._winrates
    for t in tiles:
        rec = data["cards"][str(t.card["card_id"])]
        assert t.lines[0][0].startswith(f"All {rec['wr']:.1f}%") and t.lines[2][0].startswith("Score ")
        assert f"over {rec['n']:,} times drawn" in t.toolTip()
    white = next(t for t in tiles if t.card["name"] == "Dawn Knight")
    assert panel._my_colors() == "WU" and white.lines[1][0].startswith("WU ")                  # your own colors
    assert panel.details.text().startswith(f"<b>{tiles[0].card['name']}</b>") and tiles[0].active
    white.hovered.emit(white.card)                                                             # the mouse on a card: its chart
    assert "Dawn Knight" in panel.details.text() and [t for t in tiles if t.active] == [white]
    labels = panel.chart.line_labels()
    assert labels[0] == "All" and "WU" in labels and next(ln for ln in panel.chart.lines if ln["label"] == "WU")["bold"]


def test_win_rate_order(panel):
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("winrate"))
    assert "not tested" in panel.disclaimer_detail.text()
    _rank(panel, PACK)
    data = panel._winrates
    rates = [CW.order_rate(data["cards"].get(str(t.card["card_id"])), data["card_wr"]) for t in panel.grid.tiles]
    assert rates == sorted(rates, reverse=True) and [t.badge for t in panel.grid.tiles] == ["1", "2", "3", "4", "5"]
    assert all(t.lines[2][0].startswith("Value ") for t in panel.grid.tiles)                   # the score is not what it is ordered by


def test_without_win_rates_the_ranking_still_works(panel, monkeypatch):
    monkeypatch.setattr(panel.api, "card_winrates", lambda *_a, **_k: dict(available=False, reason="No games here."))
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("winrate"))
    _rank(panel, PACK)
    assert len(panel.grid.tiles) == 5 and panel.grid.tiles[0].lines[0][0].startswith("Score ")
    assert any("No win rates" in ln for ln in panel.warn_box.lines) and panel.chart is None and "No games here." in panel.chart_note.text()

    def boom(*_a, **_k):
        raise RuntimeError("x")
    monkeypatch.setattr(panel.api, "card_winrates", boom)
    _rank(panel, PACK[:3])
    assert len(panel.grid.tiles) == 3


def test_picture_sizes_change_and_are_remembered(panel):
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    _rank(panel, PACK)
    h = panel.grid.tiles[0].height()
    panel.grid.slider.setValue(220)
    assert panel.grid.tiles[0].card_w == 220 and panel.grid.tiles[0].height() > h
    panel.missing_grid.slider.setValue(150)
    again = LivePickPanel(panel.api)
    assert again.grid.card_w == 220 and again.missing_grid.card_w == 150 and again.grid.slider.value() == 220
    again.deleteLater()


def test_a_low_details_panel_leaves_the_picture_out(panel):
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QResizeEvent

    panel.eventFilter(panel._side, QResizeEvent(QSize(330, 300), QSize(330, 600)))
    assert panel.preview.isHidden()
    panel.eventFilter(panel._side, QResizeEvent(QSize(330, 600), QSize(330, 300)))
    assert not panel.preview.isHidden()
