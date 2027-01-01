"""How well the cards of a drafted deck fit together (deck_fit.py, deck/fitview.py; docs/whole_deck): one number wherever a deck is valued,
Sealed decks never use it, and a planted habit of the players is found."""
from __future__ import annotations

import json
import shutil

import numpy as np
import polars as pl
import pytest

from sealed_lab import config, deck_fit
from sealed_lab.deck import builder, explain, fitview
from sealed_lab.model.artifact import SetModel
from sealed_lab.model import pipeline

BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest"}


def layer(model, seed=5) -> dict:
    """Made-up numbers of a sensible size over the model's cards, as `estimate` returns them."""
    c = model.cards.sort("card_id")
    land = (c["is_land"] | c["is_basic"]).to_numpy()
    K, rng = c.height, np.random.default_rng(seed)
    pair = rng.normal(0, 0.15, (K, K)) * ~land[:, None] * ~land[None, :]
    np.fill_diagonal(pair, 0.0)
    sp = rng.normal(0, 0.02, (1 + deck_fit.N_DRAWS, K)) * ~land
    return dict(pair=pair.astype(np.float32), usual=rng.normal(0, 0.05, K) * ~land, speed_d=sp.astype(np.float32), speed_w=rng.normal(0, 0.3, K) * ~land,
                speed_m=rng.normal(0, 0.3, K) * ~land, spell=~land, scale=np.r_[1.0, rng.normal(1, 0.15, deck_fit.N_DRAWS)], theme=np.array(0.8),
                names=np.array(c["name"].to_list(), dtype=str), card_ids=c["card_id"].to_numpy(), rate=np.full((K, 32), 0.6, np.float32), unit=np.array(2.0),
                slope=np.array([0.03, 0.005]), n_games=np.array(1000), group=np.array("strong"))


def store(d: dict) -> None:
    np.savez_compressed(deck_fit.path("TST"), stamp=np.array(deck_fit.stamp("TST")), **d)


@pytest.fixture(scope="module")
def fitted(calc, tmp_path_factory):
    """`calc`'s home copied, with draft formats, and a made-up layer stored beside the model."""
    home = tmp_path_factory.mktemp("fit_home") / "h"
    shutil.copytree(calc["home"], home)
    mp = pytest.MonkeyPatch()
    mp.setenv("SEALED_LAB_HOME", str(home))
    pipeline.calculate("TST", n_jobs=2, n_boot=4, draft_formats=True, draft_boot=3, recency="off", attributes="off", synergy="off", archcond="off", matchups="off",
                       playdraw="off")
    m = SetModel.load("TST")
    store(layer(m))
    held = json.loads((calc["synth"] / "heldout_pools.json").read_text(encoding="utf-8"))
    n2i = {n: i for i, n in enumerate(m.cards.sort("card_id")["name"].to_list())}
    yield dict(home=home, model=SetModel.load("TST"), decks=[{n2i[n]: k for n, k in h["player_deck"].items()} for h in held[:5]],
               pools=[{n2i[n]: k for n, k in h["pool"].items() if n not in BASICS} for h in held[:3]])
    mp.undo()


@pytest.mark.parametrize("fmt", ["dbo1", "dbo3"])
def test_every_way_of_valuing_a_deck_agrees(fitted, fmt):
    m = fitted["model"]
    ctx = builder.Ctx(m, fmt)
    ft = m.fit(fmt)
    for d in fitted["decks"]:
        L = m.logit(d, fmt, draws=True)
        assert ctx.logit(d) == pytest.approx(L[0], abs=1e-6) and np.allclose(ctx.logit_draws(d), L, atol=1e-6)
        ev = m.evaluate(d, fmt)
        assert sum(ev.breakdown.values()) == pytest.approx(L[0], abs=1e-6)
        assert ev.breakdown["fit"] + ev.breakdown["speed"] == pytest.approx(ft.term(m.copies(d)), abs=1e-9) != 0
        x = explain.explain_deck(m, d, fmt)
        assert x.end_wr == pytest.approx(ev.game_wr, abs=1e-9)
        assert sum(s.d_logit for s in x.steps) == pytest.approx(L[0] - np.log(x.start_wr / (1 - x.start_wr)), abs=1e-6)
        assert len([s for s in x.steps if s.label == "Cards that go together"]) == 1


def test_sealed_formats_never_use_it(fitted):
    m = fitted["model"]
    for f in ("bo1", "bo3"):
        ev = m.evaluate(fitted["decks"][0], f)
        assert m.fit(f) is None and builder.Ctx(m, f).fit is None and "fit" not in ev.breakdown and not m.fit_term(fitted["decks"][0], f, True).any()
        assert not [s for s in explain.explain_deck(m, fitted["decks"][0], f).steps if s.label == "Cards that go together"]


def test_moves_are_ranked_by_what_they_really_change(fitted):
    m = fitted["model"]
    ft, ctx = m.fit("dbo1"), builder.Ctx(m, "dbo1")
    assert ctx.has_partners
    cf = m.copies(fitted["decks"][0])
    for ids, sign in ((np.flatnonzero((cf > 0) & ft.spell), -1), (np.flatnonzero((cf == 0) & ft.spell), 1)):
        true = []
        for c in ids:
            x = cf.copy()
            x[c] += sign
            true.append(ft.term(x) - ft.term(cf))
        assert np.corrcoef(true, ft.delta(ids, cf, sign))[0, 1] > 0.9


def test_swaps_count_it(fitted):
    m = fitted["model"]
    res = builder.build(m, fitted["pools"][0], "dbo1", n_decks=1, families=False)
    deck = {c.card_id: c.count for c in res.decks[0].cards}
    assert sum(deck.values()) == 40
    best = explain.swap_analysis(m, deck, fitted["pools"][0], "dbo1").deck_best
    assert best
    for s in list(best.values())[:6]:
        nd = dict(deck)
        nd[s.out_id] -= 1
        nd = {k: v for k, v in nd.items() if v}
        nd[s.in_id] = nd.get(s.in_id, 0) + 1
        assert s.gain_pp == pytest.approx(100 * (m.q(nd, "dbo1") - m.q(deck, "dbo1")), abs=1e-6)


def test_a_file_of_another_model_or_none_changes_nothing(fitted, tmp_path, monkeypatch):
    d = fitted["decks"][0]
    with_it = fitted["model"].safe_logit(d, "dbo1")
    home = tmp_path / "h"
    shutil.copytree(fitted["home"] / "sets" / "TST" / "model", home / "sets" / "TST" / "model")
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    p, m = deck_fit.path("TST"), SetModel.load("TST")
    assert m.safe_logit(d, "dbo1") == pytest.approx(with_it, abs=1e-9) and deck_fit.ready("TST") and deck_fit.tag("TST")
    np.savez_compressed(p, stamp=np.array("another"), **layer(m))
    m = SetModel.load("TST")
    stale = m.safe_logit(d, "dbo1")
    p.unlink()
    m = SetModel.load("TST")
    assert m.fit("dbo1") is None and stale == m.safe_logit(d, "dbo1") != with_it and deck_fit.tag("TST") == ""
    p.write_bytes(b"no file of numbers")
    assert SetModel.load("TST").safe_logit(d, "dbo1") == stale
    assert not deck_fit.needs_compute("TST")                       # a ready-made set: its games are not here
    assert deck_fit.ensure("TST") is False


def test_a_set_with_few_drafts_says_so_once(fitted, tmp_path, monkeypatch):
    home = tmp_path / "h"
    shutil.copytree(fitted["home"], home)
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    deck_fit.path("TST").unlink()
    assert deck_fit.needs_compute("TST") and deck_fit.ensure("TST") and deck_fit.ready("TST") and not deck_fit.needs_compute("TST")
    m = SetModel.load("TST")
    assert m.fit("dbo1") is None
    v = fitview.view(m, fitted["decks"][0], fitted["pools"][0], "dbo1")
    assert v.status == "off" and "too few drafts" in v.message


def test_the_view_names_cards_and_real_decks(fitted):
    m = fitted["model"]
    for fmt, counted in (("dbo1", True), ("bo1", False)):
        v = fitview.view(m, fitted["decks"][0], fitted["pools"][0], fmt)
        assert v.status == "ok" and v.counted is counted and v.rows
        assert all((r.pp is not None) is counted and 0 < r.chance < 1 and set(r.good) | set(r.bad) <= set(fitted["decks"][0]) for r in v.rows.values())
        assert {c for c, r in v.rows.items() if r.in_deck} <= set(fitted["decks"][0])
    near = fitview.nearest(m, fitted["decks"][0], "bo1")
    assert near and all(n.shared >= fitview.MIN_SHARED and n.wins + n.losses > 0 and "Sealed" in n.event for n in near)
    assert [n.shared for n in near] == sorted((n.shared for n in near), reverse=True)


# ------------------------------------------------------------------------------------------ a planted habit

def test_estimate_finds_what_players_do(tmp_path, monkeypatch):
    """12,000 made-up drafts: players leave card 0 out unless card 1 is in the deck; a deck that breaks the habit loses more."""
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    rng, E, S = np.random.default_rng(7), 12_000, 40
    cd = config.corpus_dir("TST")
    cd.mkdir(parents=True)
    pool = rng.random((E, S)) < 0.6
    play = pool & (rng.random((E, S)) < 0.75)
    play[:, 0] = pool[:, 0] & (rng.random(E) < np.where(play[:, 1], 0.9, 0.3))
    good = play[:, 0] & play[:, 1]
    bad = play[:, 0] & ~play[:, 1]
    G = 6
    won = rng.random((E, G)) < (0.54 + 0.06 * good - 0.06 * bad)[:, None]
    ids = [f"d{i:05d}" for i in range(E)]
    ev = np.repeat(np.arange(E), G)
    n = len(ev)
    pl.DataFrame(dict(event=["PremierDraft"] * n, draft_id=[ids[i] for i in ev], deck_key=ev.astype(np.int64), draft_time=ev.astype(np.int64),
                      on_play=rng.random(n) < 0.5, main_colors=["W"] * n, splash_colors=[""] * n, won=won.ravel(), skill=rng.choice([0.5, 0.6], E)[ev],
                      n_games_bucket=np.full(n, 100), num_turns=np.full(n, 9) + rng.integers(-3, 4, n))).write_parquet(cd / "games.parquet")
    names = [f"Card {i}" for i in range(S)] + ["Plains"]
    pl.DataFrame(dict(card_id=np.arange(S + 1), name=names, colors=["W"] * S + [""], is_land=[False] * S + [True], is_basic=[False] * S + [True],
                      is_creature=[True] * S + [False], mana_value=[float(1 + i % 5) for i in range(S)] + [0.0], types=["Creature"] * S + ["Basic Land"],
                      oracle_text=[""] * (S + 1), keywords=[""] * (S + 1), power=[2] * S + [None], toughness=[2] * S + [None])).write_parquet(cd / "cards.parquet")
    a, b = np.nonzero(pool)
    pl.DataFrame(dict(draft_id=[ids[i] for i in a], card_id=b, n=np.ones(len(a), int))).write_parquet(cd / "pools.parquet")
    a, b = np.nonzero(play)
    pl.DataFrame(dict(deck_key=np.r_[a, np.arange(E)].astype(np.int64), card_id=np.r_[b, np.full(E, S)], n=np.r_[np.ones(len(a), int), 40 - play.sum(1)])
                 ).write_parquet(cd / "deck_cards.parquet")
    d = deck_fit.estimate("TST")
    assert d["pair"][0].argmax() == 1 and d["pair"][0, 1] > 5 * np.abs(np.delete(d["pair"][0], 1)).max() > 0
    slope, se = d["slope"]
    assert slope > 2 * se > 0 and 0 < d["rate"][0, 1] < 1 and not d["pair"][S].any()
    monkeypatch.setattr(deck_fit, "MIN_DRAFTS", E + 1)
    assert deck_fit.estimate("TST") is None
