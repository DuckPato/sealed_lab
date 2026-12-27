"""Live pick's default order: card value minus a color penalty that grows with the picks made (docs/soft_color)."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pytest

from sealed_lab import live_pick as lp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

PP = lp.PP_SCALE


def card(cid, name, colors, value, land=False, **kw):
    return dict(card_id=cid, name=name, colors=colors, mana_value=2.0, rarity="common", is_land=land, is_basic=False, produces="",
                beta=None if value is None else value / PP, se=0.01, exposure=5000.0, **kw)


ROWS = [card(1, "White A", "W", 1.0), card(2, "Blue A", "U", 1.0), card(3, "Red Bomb", "R", 4.5), card(4, "Red Fine", "R", 2.0),
        card(5, "Gold WR", "WR", 2.5), card(6, "Rock", "", 0.5), card(7, "White B", "W", 0.2), card(8, "Blue B", "U", 0.1),
        card(9, "Green Weak", "G", -2.4), card(10, "Green Weaker", "G", -2.4), card(11, "Green Last", "G", -2.4),
        card(12, "Black Star", "B", 4.0), card(13, "Nameless", "W", None), card(14, "Dual WU", "", 1.5, land=True, produces_colors="WU")]


def rank(pack, taken, sort="color_penalty", **kw):
    return lp.rank_pack_from_rows("TST", ROWS, pack, taken, sort=sort, floor_pp=-2.0, **kw)


def names(r):
    return [c["name"] for c in r["cards"]]


def test_the_penalty_grows_to_full_after_14_picks():
    assert lp.color_penalty_pp(3, 40) == 0.0                       # in your colors, or colorless: never
    assert lp.color_penalty_pp(1, 0) == 0.0
    assert lp.color_penalty_pp(1, 7) == pytest.approx(2.0)
    assert lp.color_penalty_pp(1, 14) == lp.color_penalty_pp(1, 41) == pytest.approx(4.0)
    assert lp.color_penalty_pp(2, 14) == pytest.approx(2.0)


def test_off_color_cards_sink_as_the_draft_goes_on_but_a_bomb_still_wins():
    early = rank(["White B", "Red Fine"], ["White A", "Blue A"])
    assert names(early)[0] == "Red Fine"                                 # 2.0 - 4 * 2/14 = 1.43 beats 0.2
    late = rank(["White B", "Red Fine", "Red Bomb", "Gold WR"], ["White A", "Blue A"] * 7)
    assert names(late) == ["Gold WR", "Red Bomb", "White B", "Red Fine"]  # 2.5 - 2, 4.5 - 4, 0.2, 2.0 - 4 (ties: the better fit first)
    by = {c["name"]: c for c in late["cards"]}
    assert by["Red Fine"]["rank_value_pp"] == pytest.approx(-2.0) and by["Red Fine"]["value_pp"] == pytest.approx(2.0)
    assert "off-color after 14 picks -4.00" in by["Red Fine"]["rank_note"] and by["White B"]["penalty_pp"] == 0.0
    assert names(rank(["White B", "Red Bomb"], ["White A", "Blue A"] * 7, sort="color_fit"))[0] == "White B"     # the older order


def test_your_colors_are_where_the_value_is_not_where_the_symbols_are():
    taken = ["Green Weak", "Green Weaker", "Green Last", "White A", "Black Star"]
    assert rank(["Rock"], taken)["pool_summary"]["top_colors"] == ["W", "B"]
    assert "G" in rank(["Rock"], taken, sort="color_fit")["pool_summary"]["top_colors"]
    assert "Top colors by value: White / Black (WB)" == rank(["Rock"], taken)["pool_summary"]["label"]


def test_with_one_color_every_pair_with_it_is_open():
    r = rank(["Blue A", "Gold WR", "Red Fine"], ["White A", "White B", "White A"])
    fit = {c["name"]: c["color_fit"] for c in r["cards"]}
    assert fit == {"Blue A": "On-color", "Gold WR": "On-color", "Red Fine": "On-color"}
    assert r["pool_summary"]["pool_open"] and r["pool_summary"]["label"].startswith("First color: White")
    none = rank(["Red Fine", "White A"], [])
    assert names(none)[0] == "Red Fine" and none["pool_summary"]["top_colors"] == []


def test_cards_without_a_value_or_unknown_come_last_and_lands_keep_their_adjustment():
    r = rank(["Nameless", "No Such Card", "White B", "Dual WU"], ["White A", "Blue A"], land_shift_pp=-1.0)
    assert names(r)[0] == "Dual WU" and set(names(r)[-2:]) == {"Nameless", "No Such Card"}
    land = r["cards"][0]
    assert land["rank_value_pp"] == pytest.approx(0.5) and "land -1.00" in land["rank_note"]


def test_same_order_as_the_tested_arm():
    """The app's order and the arm of docs/soft_color put the same card first (its pure parts, on random packs)."""
    sim = pytest.importorskip("soft_color_sim")
    rng = random.Random(4)
    cols = ["W", "U", "B", "R", "G", "WU", "BR", "RG", "WB", "UG", "", "WUB"]
    rows = [card(i, f"Card {i:03d}", rng.choice(cols), rng.uniform(-3, 5)) for i in range(90)]
    by = {r["name"]: r for r in rows}
    arm = sim.ARMS["P4_N14_quality"]
    for _ in range(150):
        taken = rng.sample(sorted(by), rng.randint(0, 41))
        pack = rng.sample(sorted(by), rng.randint(1, 14))
        cards = [dict(colors=[c for c in lp.COLORS if c in by[x]["colors"]], is_land=False, pips={}, value=by[x]["beta"] * PP) for x in taken]
        top = sim.top_colors(cards, "quality", -2.0)

        def fit(x):
            return max(lp.classify_color_fit(by[x], dict(pool_open=False, top_colors=list(p)))[1] for p in sim.completions(top))
        want = max(pack, key=lambda x: (sim.score(arm, fit(x), by[x]["beta"] * PP, len(taken), -2.0), fit(x), [-ord(c) for c in x]))
        r = lp.rank_pack_from_rows("TST", rows, pack, taken, sort="color_penalty", floor_pp=-2.0)
        assert r["cards"][0]["name"] == want and set(r["pool_summary"]["top_colors"]) == set(top)


def test_review_follows_the_default_order():
    picks = [dict(pack=1, pick=1, pack_cards=["White A"], picked="White A"), dict(pack=1, pick=2, pack_cards=["Blue A"], picked="Blue A")]
    picks += [dict(pack=1, pick=k, pack_cards=["White B", "Blue B"], picked="White B") for k in range(3, 15)]
    picks.append(dict(pack=2, pick=1, pack_cards=["Red Fine", "White B"], picked="Red Fine"))
    r = lp.pick_review_from_rows("TST", "bo1", picks, ROWS, floor_pp=-2.0)[-1]
    assert r["best_card"] == "White B" and r["rank_in_pack"] == 2          # the red card has the higher value, but not here
    assert r["value_diff_pp"] == pytest.approx(-2.2) and r["picked_value_pp"] == pytest.approx(2.0) and r["best_value_pp"] == pytest.approx(0.2)


@pytest.mark.parametrize("stored, want", [({}, "colors"), ({"livepick/sort": "color_fit"}, "colors"),
                                          ({"livepick/sort": "value"}, "colors"), ({"livepick/order": "color_fit"}, "colors"), ({"livepick/order": "winrate"}, "winrate"),
                                          ({"livepick/sort": "value", "livepick/order": "color_penalty"}, "colors"),   # up to 1.2.1 that was the default
                                          ({"livepick/order": "value", "livepick/order2": "color_penalty"}, "colors"),            # Score only and Plain value left in 1.3
                                          ({"livepick/order2": "value"}, "colors"), ({"livepick/order2": "my_colors"}, "my_colors"),
                                          ({"livepick/order": "nonsense"}, "colors")])
def test_default_order_and_remembered_choice(tmp_path, monkeypatch, stored, want):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api
    from sealed_lab.gui.live_pick_panel import LivePickPanel
    from sealed_lab.gui.widgets import new_settings

    QApplication.instance() or QApplication([])
    s = new_settings()
    for k, v in stored.items():
        s.setValue(k, v)
    s.sync()
    p = LivePickPanel(fake_api)
    assert p.sort_mode() == want
    assert p.sort_combo.findData("color_fit") == -1                    # "Color fit first" left the box in 1.0: a stored choice gets Score
    p.sort_combo.setCurrentIndex(p.sort_combo.findData("winrate"))
    q = LivePickPanel(fake_api)
    assert q.sort_mode() == "winrate"
    p.deleteLater()
    q.deleteLater()
