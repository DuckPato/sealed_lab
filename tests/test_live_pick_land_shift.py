"""Live pick ranks nonbasic lands on the spells' scale (docs/land_rank_shift/RULE.md, audit 1129 finding 3)."""
from __future__ import annotations

import polars as pl

from sealed_lab import config, live_pick
from sealed_lab.live_pick import PP_SCALE, rank_pack_from_rows


def _row(cid, name, pp, land=False):
    return {"card_id": cid, "name": name, "beta": pp / PP_SCALE, "se": 0.1 / PP_SCALE, "exposure": 5000.0, "colors": "",
            "is_land": land, "is_basic": False, "produces": "", "oracle_text": "{T}: Add {C}." if land else "",
            "types": "Land" if land else "Artifact", "cost_groups": "-" if not land else None}


ROWS = [_row(1, "Utility Land", 0.5, land=True), _row(2, "Fine Spell", 0.0)]


def test_shift_ranks_land_below_a_spell_it_would_beat_raw():
    raw = rank_pack_from_rows("XXX", ROWS, [1, 2], [], sort="color_fit")
    assert [c["name"] for c in raw["cards"]] == ["Utility Land", "Fine Spell"]
    sh = rank_pack_from_rows("XXX", ROWS, [1, 2], [], sort="color_fit", land_shift_pp=-1.0)
    assert [c["name"] for c in sh["cards"]] == ["Fine Spell", "Utility Land"]
    land = sh["cards"][1]
    assert land["value_pp"] == 0.5 and land["rank_value_pp"] == -0.5     # shown value unchanged
    assert "Ranked as -0.50 pp" in land["rank_note"]
    assert "rank_note" not in sh["cards"][0]


def test_positive_shift_is_ignored():
    r = rank_pack_from_rows("XXX", ROWS, [1, 2], [], sort="value", land_shift_pp=+2.0)
    assert r["cards"][0]["name"] == "Utility Land" and "rank_value_pp" not in r["cards"][0]


def test_shift_is_median_weakest_spell(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    live_pick._LAND_SHIFT_CACHE.clear()
    m, c = config.model_dir("ZZZ"), config.corpus_dir("ZZZ")
    m.mkdir(parents=True, exist_ok=True)
    c.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"card_id": [1, 2, 3, 4], "is_land": [False, False, False, True], "is_basic": [False, False, False, False],
                  "beta_bo1": [-2 / PP_SCALE, -1 / PP_SCALE, 1 / PP_SCALE, -5 / PP_SCALE],
                  "beta_bo3": [-2 / PP_SCALE, -1 / PP_SCALE, 1 / PP_SCALE, -5 / PP_SCALE]}).write_parquet(m / "cards.parquet")
    pl.DataFrame({"deck_key": [10, 11, 12, 13], "fmt": ["bo1", "bo1", "bo1", "bo3"]}).write_parquet(c / "games.parquet")
    # weakest nonland per bo1 deck: -2, -1, -1 (the land's -5 is ignored) -> median -1
    pl.DataFrame({"deck_key": [10, 10, 11, 11, 12, 13], "card_id": [1, 3, 2, 4, 2, 1]}).write_parquet(c / "deck_cards.parquet")
    assert abs(live_pick.land_rank_shift_pp("ZZZ", "bo1") - (-1.0)) < 1e-9
    assert abs(live_pick.land_rank_shift_pp("ZZZ", "bo3") - (-2.0)) < 1e-9
    assert live_pick.land_rank_shift_pp("ZZZ", "bo9") == 0.0        # no such format: no shift


def test_rank_pack_applies_half_the_shift(monkeypatch):
    """docs/land_rank_sim/RULE.md: half the weakest spell's value passed, the full amount ranked good lands too low."""
    monkeypatch.setattr(live_pick, "_load_model_rows", lambda sc, fmt: ("XXX", ROWS, False, {}))
    monkeypatch.setattr(live_pick, "land_rank_shift_pp", lambda sc, fmt: -0.8)
    cards = live_pick.rank_pack("XXX", [1, 2], [], sort="color_fit")["cards"]
    assert [c["name"] for c in cards] == ["Utility Land", "Fine Spell"]       # 0.5 - 0.4 > 0; the full shift gives -0.3
    assert cards[0]["rank_value_pp"] == 0.1 and "0.40 pp lower" in cards[0]["rank_note"]
