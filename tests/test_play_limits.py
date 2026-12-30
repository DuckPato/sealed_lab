"""Limits of the Deck Builder (sealed_lab/play_limits.py): no proposed deck or swap holds a card below its minimum, a locked card stays."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from sealed_lab import play_limits as PL
from sealed_lab import when_to_play
from sealed_lab.deck import builder, explain

BASICS = ("Plains", "Island", "Swamp", "Mountain", "Forest")


def curve(*steps):
    return [dict(lo=a, hi=b, n=100, played=p) for a, b, p in steps]


CLOAK = curve((2, 2, .16), (3, 3, .33), (4, 4, .60), (5, 5, .83), (6, 9, .97))


def data(name="Cloak", trait="kinds of land", label="different lands", c=CLOAK, **kw):
    return dict(rows=[dict(card_id=0, name=name, reasons=[dict(dict(kind="text", more=True, trait=trait, label=label, curve=c, played_few=.16, played_many=.97), **kw)])])


# ------------------------------------------------------------------------------------------ the minimum

def test_minimum_is_where_most_decks_start_to_play_the_card():
    assert PL.minimum(CLOAK) == 4
    assert PL.minimum(curve((0, 1, .1), (2, 2, .6), (3, 3, .45), (4, 9, .9))) == 4            # from there on every step
    assert PL.minimum(curve((0, 1, .4), (2, 9, .9))) is None                                  # two of five play it anyway
    assert PL.minimum(curve((0, 1, .1), (2, 9, .7))) is None                                  # never a card most decks want
    assert PL.minimum(curve((0, 9, .1))) is None


def test_only_a_reason_the_text_gives_makes_a_limit():
    assert [(r["min"], round(r["below"], 3)) for r in PL.find(data())] == [(4, .245)]
    assert PL.find(data(kind="enough")) == [] and PL.find(data(more=False)) == [] and PL.find(None) == []


def test_a_limit_goes_when_the_win_rates_contradict_it():
    assert len(PL.find(data())) == len(PL.find(data(below=[1.6, 1.2]))) == 1                 # no games, or too few to be sure
    assert len(PL.find(data(below=[-2.0, 0.3]))) == 1
    assert PL.find(data(below=[2.0, 0.5])) == [] and len(PL.options(data(below=[2.0, 0.5])["rows"][0])) == 1
    assert PL.wrong([1.56, 0.80]) == pytest.approx(0.89, abs=0.01)


def test_what_the_text_does_not_name_needs_the_wins_to_prove_it():
    unclear = [dict(inferred=True), dict(kind="none"), dict(kind="theme"), dict(kind="card", cards=["A"])]
    for kw in unclear:
        assert PL.find(data(**kw)) == [] == PL.find(data(below=[1.6, 0.8], **kw)) == PL.find(data(below=[-0.8, 0.8], **kw))
        assert [r["min"] for r in PL.find(data(below=[-3.0, 0.8], **kw))] == [4]
    assert PL.proven([0.0, 1.0]) == pytest.approx(0.5) and PL.proven(None) == 0.0
    r = data(kind="none", below=[-3.0, 0.8])["rows"][0]                                      # a named reason comes first, the surest of the others next
    other = dict(r["reasons"][0], trait="Elf", label="Elves", below=[-6.0, 0.8])
    assert [x["label"] for x in PL.find(dict(rows=[dict(r, hints=[other])]))] == ["Elves"]
    named = dict(other, kind="text", below=None)
    assert [x["label"] for x in PL.find(dict(rows=[dict(r, reasons=[r["reasons"][0], named])]))] == ["Elves"]
    assert [x["label"] for x in PL.find(dict(rows=[], others=[dict(card_id=0, name="Cloak", why="none", hints=[other])]))] == ["Elves"]


def test_what_a_person_should_look_at():
    note = lambda **kw: [r["note"] for r in PL.to_check(data(**kw)["rows"])]  # noqa: E731
    assert note() == note(below=[-2.0, 0.5]) == note(kind="card", cards=["A"]) == []          # the text says it and nothing speaks against it; partners have their own list
    assert note(below=[2.0, 0.8]) == ["named in the text; wins disagree"]
    assert note(inferred=True, below=[1.6, 0.8]) == ["only concluded from the text; wins disagree"]
    assert note(kind="none", below=[-3.0, 0.8]) == ["no reason seen in the text; wins agree"]
    assert note(kind="theme") == note(kind="none", below=[0.3, 0.8]) == ["no reason seen in the text; wins unclear"]


def test_copies_of_partner_cards_are_counted(cards):
    id_ = dict(zip(cards["name"], cards["card_id"]))
    lim = PL.limits(data("Lord", "partners", "Bear 0 or Bear 1", curve((0, 0, .1), (1, 3, .9)), kind="card", cards=["Bear 0", "Bear 1"], below=[-3.0, 0.8]), cards)
    deck = {id_["Lord"]: 1, id_["Elf 0"]: 22, id_["Forest"]: 17}
    assert lim.broken(deck) == [(id_["Lord"], 0, 1)] and lim.broken({**deck, id_["Elf 0"]: 21, id_["Bear 1"]: 1}) == []
    assert "1 or more copies of Bear 0 or Bear 1, and this one has none" in lim.text(id_["Lord"], 0)


def test_the_pop_up_says_the_builders_minimum():
    from sealed_lab.gui.hover_card import when_summary
    r = data(gain=None)["rows"][0]
    assert "The Deck Builder suggests it only with 4 or more." in when_summary(r)
    r["reasons"][0]["curve"] = curve((0, 1, .4), (2, 9, .9))
    assert "Deck Builder" not in when_summary(r)


# ------------------------------------------------------------------------------------------ counting

@pytest.fixture()
def cards():
    rows = [dict(name=n, types=t, oracle_text=x, is_land=land, is_basic=n in BASICS, is_creature="Creature" in t, power=2, mana_value=2.0, keywords="")
            for n, t, x, land in
            [("Lord", "Creature — Elf", "Other Elves you control get +1/+1.", False)] + [(f"Elf {i}", "Creature — Elf", "", False) for i in range(6)]
            + [(f"Bear {i}", "Creature — Bear", "", False) for i in range(6)] + [(b, "Basic Land", "", True) for b in BASICS] + [("Gate", "Land", "", True)]]
    return pl.DataFrame(rows).with_row_index("card_id")


def test_counts_as_the_page_does(cards):
    id_ = dict(zip(cards["name"], cards["card_id"]))
    lim = PL.limits(data("Lord", "Elf", "Elves", curve((0, 2, .1), (3, 9, .9))), cards)
    deck = {id_["Lord"]: 2, id_["Elf 0"]: 2, id_["Bear 0"]: 20, id_["Forest"]: 17}
    assert lim.count(0, deck) == 2 and lim.broken(deck) == [(id_["Lord"], 2, 3)]              # the other copy of itself does not count
    assert lim.broken(deck, exempt={id_["Lord"]: 1}) == []
    assert lim.count(0, {**deck, id_["Bear 0"]: 9}) == 4                                      # per 22 other cards
    assert "3 or more Elves, and this one has 2" in lim.text(id_["Lord"], 2)
    land = PL.limits(data("Bear 1"), cards)
    deck = {id_["Bear 1"]: 1, id_["Elf 0"]: 22, id_["Forest"]: 9, id_["Island"]: 7, id_["Gate"]: 1}
    assert land.count(0, deck) == 3 and land.broken(deck) == [(id_["Bear 1"], 3, 4)]
    assert land.broken({**deck, id_["Swamp"]: 1}) == []
    assert PL.limits(data("Not in the set"), cards) is None


# ------------------------------------------------------------------------------------------ the builder

@pytest.fixture(scope="module")
def pools(calc, model):
    ids = {n: i for i, n in enumerate(model.cards.sort("card_id")["name"].to_list())}
    held = json.loads((calc["synth"] / "heldout_pools.json").read_text(encoding="utf-8"))
    return [{ids[n]: c for n, c in h["pool"].items() if n not in BASICS} for h in held[:3]]


def counts(ev):
    out = {}
    for c in ev.cards:
        out[int(c.card_id)] = out.get(int(c.card_id), 0) + c.count
    return out


@pytest.fixture()
def limited(model, monkeypatch, pools):
    """The three best spells of the first pool's best deck ask for more different lands than it has."""
    first = counts(builder.build(model, pools[0], "bo3", n_decks=1, families=False).decks[0])
    land = np.asarray(model.card_arrays.is_land)
    beta = np.asarray(model._draws["bo3"]["beta"][0])
    want = sorted((c for c in first if not land[c]), key=lambda c: -beta[c])[:3]
    kinds = sum(1 for c in first if land[c])
    n = len(land)
    lim = PL.Limits(np.array(want), np.full(3, kinds + 6), np.ones(3, bool), np.zeros((3, n)), land,
                    [dict(name=str(c), label="different lands", min=kinds + 6) for c in want])
    monkeypatch.setattr(PL, "for_model", lambda m: lim)
    explain._CTXS.clear()
    yield lim, want, first
    explain._CTXS.clear()


def test_no_proposed_deck_breaks_a_limit(model, pools, limited):
    lim, want, first = limited
    assert len(lim.broken(first)) == 3
    for pool in pools:
        res = builder.build(model, pool, "bo3", n_decks=2, min_diff=5, families=False)
        for d in res.decks:
            assert lim.broken(counts(d)) == [] and sum(counts(d).values()) == 40
    best = builder.build(model, pools[0], "bo3", n_decks=1, families=False)
    assert any(w.startswith("Not suggested: ") for w in best.warnings)
    by_hand = builder.build(model, pools[0], "bo3", n_decks=1, families=False, excluded=set(want)).decks[0]
    assert best.decks[0].safe >= by_hand.safe - 0.02                                          # as good as leaving the cards out by hand


def test_families_and_the_users_own_deck(model, pools, limited):
    lim, _, first = limited
    res = builder.build(model, pools[0], "bo3", n_decks=3, families=True, n_jobs=1, start_decks=[first], draw_subset=(1, 2))
    assert res.decks and all(lim.broken(counts(d)) == [] for d in res.decks)


def test_a_locked_card_stays(model, pools, limited):
    lim, want, _ = limited
    d = counts(builder.build(model, pools[0], "bo3", n_decks=1, families=False, locked={want[0]: 1}).decks[0])
    assert d.get(want[0], 0) >= 1 and [c for c, _, _ in lim.broken(d)] == [want[0]]
    assert any("Most players leave it out" in w for w in model.evaluate(d, "bo3").warnings)   # and the deck says so


def test_swaps_never_bring_one_in(model, pools, limited):
    lim, want, _ = limited
    deck = counts(builder.build(model, pools[0], "bo3", n_decks=1, families=False).decks[0])
    sa = explain.swap_analysis(model, deck, pools[0], "bo3")
    assert not set(want) & ({s.in_id for s in sa.suggestions} | set(sa.side_best))


# ------------------------------------------------------------------------------------------ where they come from

def test_read_once_per_state_of_the_file(tmp_path, monkeypatch, cards):
    class M:
        set_code = "TST"
    m = M()
    m.cards = cards
    f = tmp_path / "when_to_play.json"
    monkeypatch.setattr(when_to_play, "cache_path", lambda sc: f)
    seen = []
    monkeypatch.setattr(when_to_play, "cached", lambda sc: seen.append(sc) or data("Bear 1"))
    assert PL.for_model(m) is None and not seen
    f.write_text("{}")
    assert len(PL.for_model(m)) == 1 and PL.for_model(m) is PL.for_model(m) and seen == ["TST"]


def test_worked_out_before_the_first_build(monkeypatch):
    said, done = [], []
    monkeypatch.setattr(when_to_play, "cached", lambda sc: done or None)
    monkeypatch.setattr(when_to_play, "when_to_play", lambda sc, cancel=None: done.append(sc))
    PL.ensure("TST", lambda f, m: said.append(m))
    PL.ensure("TST", lambda f, m: said.append(m))
    assert done == ["TST"] and len(said) == 1
