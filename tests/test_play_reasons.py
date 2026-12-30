"""The reasons a card is played or left out (sealed_lab/play_reasons.py), on invented cards and decks."""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sealed_lab import play_reasons as PR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _cards():
    rows = [("Captain of Machines", "Artifact Creature — Robot", "Artifact creatures you control get +1/+0.", "", 4)]
    rows += [(f"Machine {i}", "Artifact Creature — Robot", "", "", 2) for i in range(8)]
    rows += [(f"Soldier {i}", "Creature — Soldier", "", "", 2) for i in range(8)]
    rows += [("Many Worlds", "Sorcery", "This spell costs {X} less to cast, where X is the number of differently named lands you control.", "", 9),
             ("Breaker", "Sorcery", "Destroy target artifact.", "", 2), ("Drill Sergeant", "Creature — Human", "Target Soldier gets +1/+1 until end of turn.", "", 3)]
    rows += [(f"Trick {i}", "Instant", "Draw a card.", "", 3) for i in range(6)]
    rows += [(f"Land {i}", "Land", "", "", 0) for i in range(4)]
    return pl.DataFrame([dict(card_id=i, name=n, types=t, oracle_text=o, keywords=k, mana_value=float(m), is_land=t == "Land", is_basic=False,
                              is_creature="Creature" in t, power=2.0 if "Creature" in t else None) for i, (n, t, o, k, m) in enumerate(rows)])


def test_text_says_what_a_card_counts_on():
    c = _cards()
    tr = PR.read_traits(c, c.height)
    on = lambda name: {tr.names[j] for j in np.flatnonzero(tr.text[c["name"].to_list().index(name)])}
    assert "artifact creature" in on("Captain of Machines")
    assert on("Many Worlds") == {"kinds of land"}
    assert "Soldier" in on("Drill Sergeant")
    assert not on("Breaker") and not on("Machine 1")              # destroying artifacts is no reason to play artifacts


@pytest.mark.parametrize("real", [True, False])
def test_reason_is_found_only_when_there_is_one(real):
    c = _cards()
    tr = PR.read_traits(c, c.height)
    rng = np.random.default_rng(1)
    n, j = 6000, tr.names.index("artifact creature")
    X = rng.poisson(4, (n, len(tr.names))).astype(float)
    p = 1 / (1 + np.exp(-(X[:, j] - 4))) if real else np.full(n, 0.5)
    got = PR.reasons(X, (rng.random(n) < p).astype(float), rng.normal(size=n), rng.integers(0, 4, n), rng.integers(0, 2, n), tr, 0)
    if real:
        assert got[0]["trait"] == "artifact creature" and got[0]["kept"] and got[0]["kind"] == "text"
    assert len([r for r in got if r["kept"]]) == (1 if real else 0)


def test_unexplained_side_effects_are_marked():
    c = _cards()
    tr = PR.read_traits(c, c.height)
    assert PR.explain(tr, 0, tr.names.index("Soldier"), -1.0) == "none"
    i = c["name"].to_list().index("Trick 1")
    assert PR.explain(tr, i, tr.names.index("instant or sorcery"), -1.0) == "enough"


def _with(*extra):
    c = _cards()
    rows = [dict(card_id=c.height + i, name=n, types=t, oracle_text=o, keywords="", mana_value=3.0, is_land=False, is_basic=False, is_creature="Creature" in t,
                 power=2.0 if "Creature" in t else None) for i, (n, t, o) in enumerate(extra)]
    c = pl.concat([c, pl.DataFrame(rows, schema=c.schema)])
    return c, PR.read_traits(c, c.height)


def test_a_text_that_names_cards_is_counted_by_those_cards():
    c, tr = _with(("Seer", "Creature — Human", "{2}, {T}: Search your library for a card named Big Machine or Soldier 3, reveal it, put it into your hand, then shuffle."),
                  ("Big Machine", "Artifact Creature — Robot", ""), ("Smith", "Creature — Human", "Create a 1/1 Soldier creature token named Soldier 4."),
                  ("Copycat", "Creature — Human", "Search your library for a card named Copycat."))
    ids = dict(zip(c["name"], c["card_id"]))
    j = tr.names.index("named Big Machine / Soldier 3")
    assert tr.narrow[j] and set(np.flatnonzero(tr.member[:, j])) == {ids["Big Machine"], ids["Soldier 3"]}
    assert [tr.names[k] for k in np.flatnonzero(tr.text[ids["Seer"]])] == [tr.names[j]]        # and not Soldiers in general
    assert not tr.text[ids["Smith"]].any() and not tr.text[ids["Copycat"], tr.narrow].any()


def test_a_small_kind_counts_only_for_the_cards_that_ask_for_it():
    c, tr = _with(("Bounty", "Legendary Artifact — Spacecraft", "When Bounty enters, you may search your library for a Whale card."), ("Big Whale", "Creature — Whale", ""),
                  ("Old Whale", "Creature — Whale Scout", ""), ("Lone Yeti", "Creature — Yeti", "Yetis you control have menace."))
    ids = dict(zip(c["name"], c["card_id"]))
    j = tr.names.index("Whale")
    assert tr.narrow[j] and set(np.flatnonzero(tr.text[:, j])) == {ids["Bounty"]} and set(np.flatnonzero(tr.member[:, j])) == {ids["Big Whale"], ids["Old Whale"]}
    assert PR.explain(tr, ids["Bounty"], j, 1.0) == "text" and PR.explain(tr, ids["Big Whale"], j, 1.0) == PR.explain(tr, ids["Bounty"], j, -1.0) == "none"
    assert "Yeti" not in tr.names                                                             # nobody else is one
    rng = np.random.default_rng(1)
    X = rng.poisson(1, (6000, len(tr.names))).astype(float)
    y = (rng.random(6000) < np.where(X[:, j] > 0, .9, .2)).astype(float)
    got = lambda card: [r["trait"] for r in PR.reasons(X, y, rng.normal(size=6000), rng.integers(0, 4, 6000), rng.integers(0, 2, 6000), tr, ids[card])]
    assert got("Bounty")[0] == "Whale" and "Whale" not in got("Machine 1")


def test_a_small_kind_inside_a_larger_one_that_is_asked_for_is_not_used():
    c, tr = _with(("Sword Lady", "Creature — Human", "Whenever you cast an Equipment spell or a spell that targets a creature you control, draw a card."),
                  *[(f"Aid {i}", "Instant", "Target creature you control gets +2/+2.") for i in range(5)], *[(f"Axe {i}", "Artifact — Equipment", "Equipped creature gets +1/+0.") for i in range(3)],
                  ("Finder", "Creature — Human", "Search your library for an Equipment card."))
    ids = dict(zip(c["name"], c["card_id"]))
    on = lambda n: {tr.names[k] for k in np.flatnonzero(tr.text[ids[n]])}
    assert "helps your own creatures" in on("Sword Lady") and "equipment" not in on("Sword Lady") and "equipment" in on("Finder")


def test_gain_when_drawn_equals_an_ordinary_regression():
    import when_to_play_check as W

    rng = np.random.default_rng(2)
    decks, per = 300, 12
    F, nc = rng.normal(size=(decks, 3)), rng.integers(1, 3, decks).astype(float)
    d = np.repeat(np.arange(decks), per)
    s = rng.integers(0, 2, len(d))
    y = 2 * s + 3 * s * F[d, 1] + rng.normal(size=len(d))
    tab = lambda v, k: np.bincount(d[s == k], v[s == k], decks)
    one = np.ones(len(d))
    b, e = W.slopes_seen(F, nc, tab(one, 0), tab(y, 0)[:, None], tab(one, 1), tab(y, 1)[:, None], float(y.var()))
    for j in range(3):
        Z = np.column_stack([one, s, nc[d], F[d, j], s * F[d, j]])
        assert b[0, j] == pytest.approx(np.linalg.lstsq(Z, y, rcond=None)[0][4], abs=1e-6)
    assert np.all(e > 0)
