"""Deck speed (`sealed_lab.deck_speed`): invented games with a known answer, the panel's numbers, the stamp, and the line in the side panel."""
from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace as N

import numpy as np
import polars as pl
import pytest

from sealed_lab import config, deck_speed as DS


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """24,000 Premier Draft first games: card 0 makes games 0.3 turns shorter per copy, card 1 0.3 longer; playing first is worth 8 points at the
    middle and 4 points less per extra turn."""
    rng = np.random.default_rng(5)
    n_ev, per = 4000, 6
    cards = rng.multinomial(23, [0.1, 0.1, *([0.1] * 8)], size=n_ev)
    slow = 0.3 * (cards[:, 1] - cards[:, 0])
    e = np.repeat(np.arange(n_ev), per)
    play = rng.random(len(e)) < 0.5
    turns = np.clip(np.round(9 + slow[e] + rng.normal(0, 2.5, len(e))), 1, None).astype(int)
    won = rng.random(len(e)) < 0.55 + (play - 0.5) * (0.08 - 0.04 * slow[e])
    cd = tmp_path / "corpus"
    cd.mkdir()
    pl.DataFrame(dict(draft_id=[f"d{i}" for i in e], event="PremierDraft", fmt="bo1", deck_key=e.astype(np.int64), game_number=np.ones(len(e), int), on_play=play, num_turns=turns,
                      won=won)).write_parquet(cd / "games.parquet")
    r, c = np.nonzero(cards)
    pl.DataFrame(dict(deck_key=r.astype(np.int64), card_id=c.astype(np.int32), n=cards[r, c].astype(np.int8))).write_parquet(cd / "deck_cards.parquet")
    pl.DataFrame(dict(card_id=np.arange(10, dtype=np.int32))).write_parquet(cd / "cards.parquet")
    monkeypatch.setattr(config, "corpus_dir", lambda s: cd)
    monkeypatch.setattr(config, "model_dir", lambda s: tmp_path / "model")
    monkeypatch.setattr(DS, "stamp", lambda s: "one")
    return tmp_path


def test_known_answer_is_found(world):
    assert DS.needs_compute("TST") and DS.ensure("TST") and not DS.needs_compute("TST")
    d = DS.read(world / "model", "TST")
    c = d["cards"]
    assert c[1] - c[0] == pytest.approx(0.6, abs=0.08) and np.abs(c[2:] - c[2:].mean()).max() < 0.08
    assert set(d["formats"]) == {"dbo1"}                                       # no Sealed games: nothing is said about Sealed
    fast, slow = (DS.of_deck(d, deck, "dbo1") for deck in ({0: 5, 2: 18}, {1: 5, 2: 18}))
    assert (fast["label"], slow["label"]) == ("Fast", "Slow") and fast["turns"] < fast["average"] < slow["turns"]
    p = d["formats"]["dbo1"]["first"]
    assert p["at_centre"] == pytest.approx(8.0, abs=3.0) and p["per_turn"] == pytest.approx(-4.0, abs=3.0)
    v, lo, hi = fast["first"]
    assert lo < v < hi and v > slow["first"][0]
    assert DS.of_deck(d, {0: 1}, "bo1") is None and DS.of_deck({}, {0: 1}, "dbo1") is None


def test_a_deck_beyond_the_measured_ones_is_held_at_the_edge(world):
    DS.ensure("TST")
    d = DS.read(world / "model", "TST")
    f = d["formats"]["dbo1"]
    assert DS.of_deck(d, {1: 40}, "dbo1")["turns"] == pytest.approx(f["turns"] + f["range"][1] - f["centre"])


def test_what_is_not_known_well_is_not_said():
    d = dict(cards=np.zeros(2), formats=dict(bo1=dict(turns=9.0, centre=0.0, thirds=[-1, 1], range=[-2, 2], first=dict(at_centre=8.0, per_turn=0.0, centre=0.0, var=[25.0, 0.0, 0.0]))))
    s = DS.of_deck(d, {0: 40}, "bo1")
    assert s["first"] is None and s["label"] == "Medium-speed"


def test_another_model_makes_the_file_stale_and_a_bundle_leaves_the_home_alone(world, monkeypatch):
    out = world / "bundle"
    assert DS.ensure("TST", write_dir=out) and (out / DS.FILE).exists() and not (world / "model").exists()
    assert set(json.loads((out / DS.FILE).read_text(encoding="utf-8"))) == {"stamp", "scale", "cards", "formats"}      # nothing about the players
    DS.ensure("TST")
    monkeypatch.setattr(DS, "stamp", lambda s: "two")
    assert DS.read(world / "model", "TST") == {} and DS.needs_compute("TST")


def test_the_line():
    from sealed_lab.gui.helptext import speed_line, speed_tip

    d = N(cards=[N(count=40)], speed=dict(label="Fast", turns=8.04, average=9.0, first=(10.6, 9.0, 12.2)))
    assert speed_line(d) == "<b>Fast deck:</b> games last about 8.0 turns (average 9.0). Playing first is worth about +11 points."
    assert "+9.0 to +12.2" in speed_tip(d) and "changes no score" in speed_tip(d)
    d.speed["first"] = None
    assert speed_line(d).endswith("(average 9.0).") and "95% range" not in speed_tip(d)
    d.cards = [N(count=39)]
    assert speed_line(d) == "" == speed_line(N(cards=[N(count=40)], speed=None))
