"""The deck-theme term of the draft formats (model/decktheme.py, themes.py; docs/deck_themes): which cards count on which kind of card is
read from the texts, the term is the same number wherever a deck is valued, and Sealed decks never use it."""
from __future__ import annotations

import json
import shutil

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from sealed_lab import themes
from sealed_lab.deck import builder, explain
from sealed_lab.model import decktheme, pipeline
from sealed_lab.model.artifact import SetModel

BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest"}


# ------------------------------------------------------------------------------------------------------ the texts

def _cards(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame([dict(card_id=i, name=n, types=t, oracle_text=o, is_creature="Creature" in t, is_land="Land" in t, is_basic=False, power=p,
                              toughness=p, keywords="") for i, (n, t, o, p) in enumerate(rows)],
                        schema_overrides=dict(power=pl.Int64, toughness=pl.Int64))


def test_a_lord_counts_on_its_kind_and_removal_does_not():
    drones = [(f"Drone {k}", "Artifact Creature - Borg Drone", "", 2) for k in range(5)]
    c = _cards([("Locutus, the One Who Speaks", "Legendary Artifact Creature - Borg", "Artifact creatures you control get +1/+1.", 3),
                ("Dismantle", "Instant", "Destroy target artifact creature.", None),
                ("Foundry", "Enchantment", "When this enchantment enters, create two 1/1 colorless Thopter artifact creature tokens with flying.", None),
                ("Scavenger", "Creature - Human", "Your opponents' artifact creatures enter tapped.", 2), *drones])
    th = themes.find(c)
    assert {(a, k) for a, k, _t in th["payoffs"] if k == "artifact creature"} == {(0, "artifact creature")}
    assert th["members"]["artifact creature"] == {0, 2, 4, 5, 6, 7, 8}          # the token maker supports it; the removal spell does not


def test_a_kind_with_too_few_cards_is_no_theme():
    c = _cards([("Elf King", "Creature - Elf", "Other Elves you control get +1/+1.", 2), ("Elf Scout", "Creature - Elf", "", 1),
                ("Bear", "Creature - Bear", "", 2)])
    assert not [k for _c, k, _t in themes.find(c)["payoffs"] if k == "Elf"]


# ------------------------------------------------------------------------------------------------------ the numbers

@pytest.fixture()
def links():
    rng = np.random.default_rng(3)
    sup = rng.random((4, 12)) < 0.5
    cards = np.array([0, 3, 3, 7])
    sup[np.arange(4), cards] = False
    return decktheme.Links(cards=cards, support=sup, mean=np.array([2.0, 5.5, 1.0, 3.0]), lo=np.zeros(4), hi=np.full(4, 9.0), games=np.full(4, 500.0),
                           classes=["artifact", "Elf", "flying", "Borg"], texts=["a", "b", "c", "d"])


def test_values_columns_and_quadratic_form_agree(links):
    rng = np.random.default_rng(4)
    D = rng.integers(0, 4, size=(30, 12)).astype(float)
    g = rng.normal(size=4)
    want = np.array([sum(g[j] * d[c] * (sum(d[k] for k in range(12) if links.support[j, k]) - links.mean[j]) / 5.0 for j, c in enumerate(links.cards)) for d in D])
    assert np.allclose([g @ links.values(d) for d in D], want)
    T = np.asarray(decktheme.columns(links, sp.csr_matrix(D), np.arange(12)).todense())
    assert T.shape == (30, 5) and np.allclose(T[:, 0], T[:, 1:].sum(1)) and np.allclose(T[:, 1:] @ g, want)
    Q, b = links.quadratic(g)
    assert np.allclose([0.5 * d @ Q @ d - b @ d for d in D], want) and np.allclose(np.diag(Q), 0)
    # one more / one fewer copy of a card
    for i in range(12):
        e = np.eye(12)[i]
        assert (g @ links.values(D[0] + e)) - (g @ links.values(D[0])) == pytest.approx((Q @ D[0] - b)[i])


def test_the_mean_and_deviation_columns_give_the_links_slopes(links):
    d = np.arange(12.0) % 3
    T = np.asarray(decktheme.columns(links, sp.csr_matrix(d[None, :]), np.arange(12)).todense())[0]
    coef = np.array([0.03, 0.01, -0.02, 0.0, 0.05])
    assert T @ coef == pytest.approx(links.values(d) @ decktheme.slopes(coef))
    assert decktheme.slopes(np.stack([coef, coef])).shape == (2, 4)


def test_links_survive_the_file(links, tmp_path):
    np.savez(tmp_path / "t.npz", **decktheme.arrays(links))
    with np.load(tmp_path / "t.npz", allow_pickle=False) as z:
        b = decktheme.from_arrays(z)
    assert np.array_equal(b.support, links.support) and b.classes == links.classes and b.texts == links.texts and np.array_equal(b.mean, links.mean)


def test_find_links_measures_the_usual_support_without_the_card_itself(monkeypatch):
    monkeypatch.setattr(themes, "find", lambda cards: dict(members={"Borg": {1, 2, 3}}, payoffs=[(1, "Borg", "x"), (4, "Borg", "y")]))
    cards = pl.DataFrame(dict(card_id=list(range(6))))
    nb = np.array([1, 2, 3, 4, 5])                                   # card 0 is a basic: no column
    N = sp.csr_matrix(np.array([[2, 1, 0, 0, 0], [1, 3, 2, 0, 0], [0, 1, 1, 1, 0]], dtype=float))
    ln = decktheme.find_links(cards, N, nb, np.array([300, 100, 400]))
    assert ln.cards.tolist() == [1]                                   # card 4's support never varies: left out
    assert ln.mean[0] == pytest.approx((300 * 1 + 100 * 5) / 400) and not ln.support[0, 1] and ln.support[0, [2, 3]].all()
    assert ln.lo[0] == 1 and ln.hi[0] == 5 and ln.games[0] == 400


def test_class_names_read_well():
    got = [explain.class_label(c) for c in ("Elf", "Dwarf", "Ally", "Human", "Borg", "instant or sorcery", "artifact creature")]
    assert got == ["other Elves", "other Dwarves", "other Allies", "other Humans", "other Borg", "other instants and sorceries", "other artifact creatures"]


# ------------------------------------------------------------------------------------------------------ end to end

@pytest.fixture(scope="module")
def themed(calc, tmp_path_factory):
    """`calc`'s home copied and recalculated with the draft formats and the theme term forced on; the synthetic cards have no such texts, so
    three links are planted: common creatures that count on fliers / on expensive spells / on noncreature spells."""
    home = tmp_path_factory.mktemp("theme_home") / "h"
    shutil.copytree(calc["home"], home)
    mp = pytest.MonkeyPatch()
    mp.setenv("SEALED_LAB_HOME", str(home))
    m0 = SetModel.load("TST")
    c = m0.cards.sort("card_id")
    spell = c.filter(~pl.col("is_land") & ~pl.col("is_basic")).sort("exposure_bo1", descending=True)
    pay = spell.filter(pl.col("is_creature"))["card_id"].to_list()[:3]
    mem = {"noncreature": set(spell.filter(~pl.col("is_creature"))["card_id"]), "power 4+": set(spell.filter(pl.col("mana_value") >= 4)["card_id"]),
           "Borg": set(spell["card_id"].to_list()[::2])}
    mp.setattr(themes, "find", lambda cards: dict(members=mem, payoffs=[(p, k, f"counts on {k}") for p, k in zip(pay, mem)]))
    meta = pipeline.calculate("TST", n_jobs=2, n_boot=4, draft_formats=True, draft_boot=3, themes="on", recency="off", attributes="off", synergy="off",
                              archcond="off", matchups="off", playdraw="off")
    held = json.loads((calc["synth"] / "heldout_pools.json").read_text(encoding="utf-8"))
    n2i = {n: i for i, n in enumerate(c["name"].to_list())}
    decks = [{n2i[n]: k for n, k in h["player_deck"].items()} for h in held[:6]]
    # every deck holds the three cards that count on others
    for d in decks:
        for p in pay:
            d[p] = d.get(p, 0) + 1
    pools = [{n2i[n]: k for n, k in h["pool"].items() if n not in BASICS} for h in held[:3]]
    yield dict(home=home, meta=meta, model=SetModel.load("TST"), decks=decks, pools=pools, pay=pay, mem=mem, calc=calc)
    mp.undo()


def test_calculation_tests_the_term_and_stores_it(themed):
    m, meta = themed["model"], themed["meta"]
    assert meta["themes"]["applied"] and set(meta["themes"]["gain"]) == {"dbo1", "dbo3"} and "themes" in meta["draft_formats"]["deployed_components"]
    assert m.theme is not None and len(m.theme) == 3 and set(m.theme.cards.tolist()) == set(themed["pay"])
    for f in ("dbo1", "dbo3"):
        assert m.has_theme(f) and m.theme_slopes(f, True).shape == (4, 3) and np.isfinite(m.theme_slopes(f, True)).all()
        assert (meta["draft_formats"]["deployed"].get(f) or {"components": ["themes"]})["components"][-1] == "themes"
    R = json.loads((themed["home"] / "sets" / "TST" / "model" / "report.json").read_text(encoding="utf-8"))
    assert R["themes"]["final"]["dbo1"]["n_links"] == 3 and R["validation_draft"]["dbo1"]["themes"]["halves"]["A"]
    html = (themed["home"] / "sets" / "TST" / "model" / "report.html").read_text(encoding="utf-8")
    assert "Cards that need the right deck" in html


def test_sealed_formats_never_use_it(themed):
    m = themed["model"]
    for f in ("bo1", "bo3"):
        assert not m.has_theme(f) and "theme" not in m._draws[f] and not m.theme_term(themed["decks"][0], f, True).any()
        assert "themes" not in m.evaluate(themed["decks"][0], f).breakdown


@pytest.mark.parametrize("fmt", ["dbo1", "dbo3"])
def test_every_way_of_valuing_a_deck_agrees(themed, fmt):
    m = themed["model"]
    ctx = builder.Ctx(m, fmt)
    seen = 0.0
    for d in themed["decks"]:
        L = m.logit(d, fmt, draws=True)
        assert ctx.logit(d) == pytest.approx(L[0], abs=1e-6) and np.allclose(ctx.logit_draws(d), L, atol=1e-6)
        assert builder.Ctx(m, fmt, 2).logit(d) == pytest.approx(L[2], abs=1e-6)
        ev = m.evaluate(d, fmt)
        assert sum(ev.breakdown.values()) == pytest.approx(L[0], abs=1e-6)
        seen = max(seen, abs(ev.breakdown["themes"]))
        x = explain.explain_deck(m, d, fmt)
        assert x.end_wr == pytest.approx(ev.game_wr, abs=1e-9)
        assert sum(s.d_logit for s in x.steps) == pytest.approx(L[0] - np.log(x.start_wr / (1 - x.start_wr)), abs=1e-6)
        step = [s for s in x.steps if s.label == "Deck themes"]
        assert len(step) == 1 and len(step[0].detail) == 3 and "usual" in step[0].detail[0][0]
    assert seen > 0


def test_moves_are_ranked_with_the_term(themed):
    m = themed["model"]
    ctx = builder.Ctx(m, "dbo1")
    d = themed["decks"][0]
    cf = ctx.copies_vector(d)
    base = float(m.theme_term(d, "dbo1")[0])
    for c in list(d)[:12]:
        up = dict(d)
        up[c] += 1
        assert ctx.partner_delta(np.array([c]), cf, +1)[0] == pytest.approx(float(m.theme_term(up, "dbo1")[0]) - base, abs=1e-9)
        down = {k: v - (k == c) for k, v in d.items() if v - (k == c) > 0}
        assert ctx.partner_delta(np.array([c]), cf, -1)[0] == pytest.approx(float(m.theme_term(down, "dbo1")[0]) - base, abs=1e-9)


def test_swaps_and_builder_use_it(themed):
    m = themed["model"]
    res = builder.build(m, themed["pools"][0], "dbo1", n_decks=1, families=False)
    deck = {c.card_id: c.count for c in res.decks[0].cards}
    assert sum(deck.values()) == 40
    sw = explain.swap_analysis(m, deck, themed["pools"][0], "dbo1")
    assert sw.deck_best
    for s in list(sw.deck_best.values())[:6]:
        nd = dict(deck)
        nd[s.out_id] -= 1
        nd = {k: v for k, v in nd.items() if v}
        nd[s.in_id] = nd.get(s.in_id, 0) + 1
        assert s.gain_pp == pytest.approx(100 * (m.q(nd, "dbo1") - m.q(deck, "dbo1")), abs=1e-6)


def test_a_missing_file_is_an_error_not_a_silent_change(themed, tmp_path, monkeypatch):
    home = tmp_path / "h"
    shutil.copytree(themed["home"] / "sets" / "TST" / "model", home / "sets" / "TST" / "model")
    (home / "sets" / "TST" / "model" / "themes.npz").unlink()
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    with pytest.raises(ValueError, match="deck-theme"):
        SetModel.load("TST")
