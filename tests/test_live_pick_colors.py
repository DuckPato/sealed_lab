"""Live pick's default order: Score until your two colors are clear, then win rate in decks of those colors (docs/pair_score/RESULT_2.md)."""
from __future__ import annotations

import os

import pytest

from sealed_lab import live_pick as lp

PP = lp.PP_SCALE


def card(cid, name, colors, value, land=False, se=0.01, **kw):
    return dict(card_id=cid, name=name, colors=colors, mana_value=2.0, rarity="common", is_land=land, is_basic=False, produces="",
                beta=value / PP, se=se, exposure=5000.0, **kw)


ROWS = [card(1, "Black A", "B", 1.0), card(2, "Red A", "R", 1.0), card(3, "White A", "W", 0.0), card(4, "Gold BR", "BR", 0.5),
        card(10, "Good Score", "B", 0.8), card(11, "Good in BR", "R", 0.1), card(12, "Artifact", "", -0.5), card(13, "Off Bomb", "G", 6.0),
        card(14, "Dual BR", "", 1.5, land=True, produces_colors="BR"), card(15, "Never Drawn", "B", 0.4)]


def payload(**kw):
    row = lambda pair, wr, n, splash=False: dict(pair=pair, splash=splash, n=n, wr=wr)  # noqa: E731
    cards = [dict(card_id=10, rows=[row("BR", 53.0, 5000), row("WB", 60.0, 5000)]), dict(card_id=11, rows=[row("BR", 57.0, 5000)]),
             dict(card_id=12, rows=[row("BR", 62.0, 50)]), dict(card_id=13, rows=[row("BR", 65.0, 5000, splash=True)])]
    return dict(dict(available=True, source="games", pairs=[dict(key="BR", gih_wr=55.0), dict(key="WB", gih_wr=55.0)], cards=cards), **kw)


RATES = lp.pair_rates_from(payload())
PACK = ["Good Score", "Good in BR", "Artifact", "Off Bomb", "Dual BR", "Never Drawn"]
BR = ["Black A"] * 6 + ["Red A"] * 8


def rank(taken, pack=PACK, sort="colors", rates=RATES, **kw):
    return lp.rank_pack_from_rows("TST", ROWS, pack, taken, sort=sort, floor_pp=-2.0, pair_rates=rates, **kw)


def names(r):
    return [c["name"] for c in r["cards"]]


def test_colors_clear():
    n = lambda **k: [dict(colors=c, is_land=False) for c, m in k.items() for _ in range(m)]  # noqa: E731
    assert lp.colors_clear(n(B=5, R=7), ["B", "R"], 18)
    assert not lp.colors_clear(n(B=5, R=9), ["B", "R"], 13)                 # too early
    assert lp.colors_clear(n(B=5, R=7, W=2), ["B", "R"], 18)
    assert not lp.colors_clear(n(B=5, R=7, W=3), ["B", "R"], 18)            # White is a real third color
    assert not lp.colors_clear(n(B=3, R=12), ["B", "R"], 18)
    assert lp.colors_clear(n(BR=4), ["B", "R"], 14)                         # a card of two colors counts for both
    assert not lp.colors_clear(n(R=14), ["R"], 14)
    assert not lp.colors_clear([dict(colors="BR", is_land=True)] * 9, ["B", "R"], 14)


def test_rates_are_pulled_toward_the_average_and_leave_splashes_and_pick_files_out():
    assert RATES[(12, "BR")]["rate"] == pytest.approx((62 * 50 + 55 * 200) / 250)
    assert (13, "BR") not in RATES
    assert lp.pair_rates_from(payload(source="picks")) == {} == lp.pair_rates_from(payload(available=False)) == lp.pair_rates_from(None)


def test_clear_colors_put_the_better_win_rate_first():
    r = rank(BR)
    assert r["sort"] == "pair_rate"
    assert "Your colors are clear" in r["order_line"] and "Black-Red" in r["order_line"]
    assert names(r)[:3] == ["Good in BR", "Artifact", "Good Score"]           # 56.9, 56.4 (few games), 53.1
    assert set(names(r)[3:]) == {"Off Bomb", "Dual BR", "Never Drawn"}        # the rest by score
    score = names(rank(BR, sort="color_penalty", safest_first=False))
    assert names(r)[3:] == [n for n in score if n in names(r)[3:]]
    assert [c["rank"] for c in r["cards"]] == [1, 2, 3, 4, 5, 6]
    by = {c["name"]: c for c in r["cards"]}
    assert "56.9%" in by["Good in BR"]["order_note"] and "pulled toward" not in by["Good in BR"]["order_note"]
    assert "It won 62.0% of them" in by["Artifact"]["order_note"]
    assert "pair_rate" not in by["Off Bomb"] and by["Off Bomb"]["rank_value_pp"] == pytest.approx(2.0)      # the scores stay
    assert lp.close_calls(r) == []


@pytest.mark.parametrize("taken, rates", [(BR[:13], RATES), (["Black A"] * 6 + ["Red A"] * 5 + ["White A"] * 3, RATES), (BR, None), (BR, {}), ([], RATES)])
def test_otherwise_it_is_the_score_order(taken, rates):
    a, b = rank(taken, rates=rates), rank(taken, sort="color_penalty")
    assert a["sort"] == "color_penalty" and names(a) == names(b)
    assert not any("pair_rate" in c for c in a["cards"])
    assert bool(a["order_line"]) == (taken == BR)                             # clear colors without win rates: the line says why
    assert not rank(taken, rates=None, provisional=True)["order_line"]


def test_best_win_rate_in_my_colors_goes_by_the_two_best_colors_so_far():
    early = ["Black A", "Red A"]
    r = rank(early, sort="my_colors")
    assert r["sort"] == "pair_rate" and names(r)[:3] == ["Good in BR", "Artifact", "Good Score"]
    assert "Black-Red" in r["order_line"] and "can still change" in r["order_line"]
    assert rank(early)["sort"] == "color_penalty"                             # the recommended order waits until they are clear
    assert "Your colors are clear" in rank(BR, sort="my_colors")["order_line"]
    for taken in ([], ["Black A"]):
        a = rank(taken, sort="my_colors")
        assert a["sort"] == "color_penalty" and "two colors yet" in a["order_line"] and names(a) == names(rank(taken, sort="color_penalty"))
    assert "no win rates" in rank(early, sort="my_colors", rates=None, provisional=True)["order_line"]


def test_every_order_says_what_it_goes_by(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api
    from sealed_lab.gui.live_pick_panel import ORDERS, LivePickPanel

    app = QApplication.instance() or QApplication([])
    p = LivePickPanel(fake_api)
    try:
        assert p.sort_mode() == "colors" and p.sort_combo.currentText().startswith("Recommended")
        seen = set()
        for i, (word, name, _short, story, tested) in enumerate(ORDERS):
            p.sort_combo.setCurrentIndex(i)
            assert (p.sort_mode(), p.sort_combo.currentText()) == (word, name)
            seen.add(p.disclaimer_label.text())
            for tip in (p.sort_combo.toolTip(), p.order_help.toolTip(), p.sort_combo.itemData(i, Qt.ItemDataRole.ToolTipRole)):
                assert name in tip and story in tip
            assert tested.split(".")[0] in p.disclaimer_label.toolTip()
        assert len(seen) == len(ORDERS)
        q = LivePickPanel(fake_api)
        assert q.sort_mode() == ORDERS[-1][0]                                # remembered
        q.deleteLater()
    finally:
        p.deleteLater()
        app.processEvents()


def test_no_card_of_your_colors_in_the_pack():
    r = rank(BR, pack=["Off Bomb", "Dual BR"])
    assert r["sort"] == "color_penalty" and "by Score" in r["order_line"]


def test_the_review_uses_the_same_order():
    picks = [dict(pack=1, pick=i + 1, pack_cards=[n], picked=n) for i, n in enumerate(BR)] + [dict(pack=2, pick=1, pack_cards=PACK, picked="Good Score")]
    r = lp.pick_review_from_rows("TST", "bo1", picks, ROWS, floor_pp=-2.0, pair_rates=RATES)[-1]
    assert r["best_card"] == "Good in BR" and r["rank_in_pack"] == 3
    assert r["value_diff_pp"] == pytest.approx(0.7)                           # the scores' gap
    assert lp.pick_review_from_rows("TST", "bo1", picks, ROWS, floor_pp=-2.0)[-1]["best_card"] != "Good in BR"


def test_panel_shows_the_rate_it_orders_by(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import time

    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    app = QApplication.instance() or QApplication([])
    workers._closing = False
    p = LivePickPanel(fake_api)
    p.refresh_sets(fake_api.list_sets())
    p.set_combo.setCurrentIndex(p.set_combo.findData("TST"))
    info = [d for d in fake_api.card_info("TST").values() if not d["is_land"] and not d["is_basic"]]
    of = lambda c: [d["name"] for d in info if d["colors"] == c]  # noqa: E731
    a, b = of("W"), of("U")
    p.manual_pack_edit.setPlainText("\n".join([*a[:3], *b[:3], *of("R")[:2]]))
    p.manual_picked_edit.setPlainText("\n".join((a * 7)[:7] + (b * 7)[:7]))

    def run(f):
        before = p.last_result
        f()
        end = time.monotonic() + 15
        while (p.last_result is before or p.rank_task.running) and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    try:
        run(p.rank_manual_pack)
        assert p.last_result["sort"] == "pair_rate"
        assert "Your colors are clear" in p.close_call_label.text() and not p.close_call_label.isHidden()
        shown = [t.card for t in p.grid.tiles]
        rates = [c["pair_rate"]["rate"] for c in shown if c.get("pair_rate")]
        assert len(rates) >= 2 and rates == sorted(rates, reverse=True)
        first = p.grid.tiles[0]
        assert f"WU {rates[0]:.1f}%" in [t for t, _ in first.lines] and any(t.startswith("Score") for t, _ in first.lines)
        assert "Placed by its win rate in White-Blue decks" in first.toolTip() and "Placed by" in p.details.text()
        run(lambda: p.sort_combo.setCurrentIndex(p.sort_combo.findData("winrate")))
        assert p._ordered_by_rate() and "Your colors are clear" not in p.close_call_label.text()
    finally:
        p.wait(2000)
        p.deleteLater()
        app.processEvents()
