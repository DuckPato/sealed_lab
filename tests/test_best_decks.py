"""The 0-100 score's second half: the best decks of other pools (`sealed_lab.best_decks`), and the card quality."""
from __future__ import annotations

import json

import numpy as np
import pytest

from sealed_lab import best_decks, config, deck_search
from sealed_lab.deck import builder
from sealed_lab.model.artifact import SetModel


def test_rank_is_smooth_and_goes_from_0_to_100():
    v = np.sort(np.random.default_rng(1).normal(0.6, 0.03, 60))
    assert best_decks.rank(v, 0.4) < 0.1 and best_decks.rank(v, 0.8) > 99.9
    assert abs(best_decks.rank(v, float(np.median(v))) - 50) < 6
    xs = np.linspace(0.5, 0.7, 50)
    r = [best_decks.rank(v, x) for x in xs]
    assert all(b > a for a, b in zip(r, r[1:]))                 # two decks with different win rates never share a score
    assert np.allclose(best_decks.rank_many(v, xs), r, atol=0.1)


def test_rank_of_equal_values_does_not_fail():
    assert best_decks.rank(np.array([0.5, 0.5, 0.5]), 0.5) == 50.0
    assert best_decks.rank(np.array([0.5]), 0.6) == 100.0


def test_card_quality_is_the_average_of_the_nonland_cards():
    beta, land = np.array([0.04, 0.0, -0.02]), np.array([False, True, False])
    assert best_decks.card_quality([0, 1, 2], [1, 17, 3], beta, land) == pytest.approx(24.75 * (0.04 - 0.06) / 4)
    assert best_decks.card_quality([1], [17], beta, land) == 0.0


def test_the_same_pools_are_picked_in_any_order():
    ids = [f"d{i}" for i in range(500)]
    assert best_decks.pick(ids, 40) == best_decks.pick(ids[::-1], 40)
    assert len(set(best_decks.pick(ids, 40))) == 40


def _deck(model, fmt):
    ids = [i for i in range(model.card_arrays.n) if not model.card_arrays.is_land[i]][:23]
    land = next(i for i, b in enumerate(model._is_basic) if b)
    return {**{i: 1 for i in ids}, land: 17}


def test_score_is_the_mean_of_the_two_shares(model):
    m = SetModel.load(model.set_code)
    fmt = m.formats[0]
    deck = _deck(m, fmt)
    m.field = {}
    old = m.evaluate(deck, fmt)
    assert old.vs_best is None and old.quality_rank is None
    assert old.score == pytest.approx(old.vs_players) == pytest.approx(m.percentile(old.game_wr, fmt))
    assert old.safe == pytest.approx(m.safe_logit(deck, fmt)) and old.safe < m.logit(deck, fmt)      # uncertain spells cost something
    m.field = {fmt: dict(best=np.linspace(old.safe - 0.05, old.safe + 0.45, 60), quality=np.linspace(-1, 1, 60),
                         players=np.linspace(old.safe - 0.9, old.safe + 0.1, 201), players_quality=np.linspace(-2, 0, 201))}
    new = m.evaluate(deck, fmt)
    assert new.game_wr == old.game_wr and new.vs_players == pytest.approx(90, abs=0.5)
    assert 5 < new.vs_best < 20
    assert new.score == pytest.approx((new.vs_players + new.vs_best) / 2)
    assert new.score_lo <= new.score <= new.score_hi
    assert 0 <= new.quality_rank <= 100 and new.quality_pp == pytest.approx(old.quality_pp)


def test_the_file_is_built_once_and_read_only_with_its_own_model(calc, monkeypatch, tmp_path):
    monkeypatch.setattr(best_decks, "N_POOLS", 24)
    monkeypatch.setattr(best_decks, "POOL_CARDS", (1, 500))
    assert best_decks.needs_compute("TST")
    assert best_decks.ensure("TST", n_jobs=1)
    path = config.model_dir("TST") / best_decks.FILE
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        assert d["formats"] and "\\\\" not in path.read_text(encoding="utf-8")
        assert not best_decks.needs_compute("TST")
        m = builder.load_model("TST")                             # the app's cached model notices the new file
        assert set(m.field) == set(d["formats"])
        before = path.stat().st_mtime_ns
        assert best_decks.ensure("TST") and path.stat().st_mtime_ns == before
        assert best_decks.ensure("TST", write_dir=tmp_path) and (tmp_path / best_decks.FILE).exists()
        fmt = next(iter(m.field))
        if fmt in ("bo1", "bo3"):                                 # Deck Search gives a deck the same score as the Deck Builder
            deck_search.clear_cache()
            ms = deck_search.model_scores("TST")
            row = ms.filter(ms["fmt"] == fmt).row(0, named=True)
            deck = best_decks._by_id(config.corpus_dir("TST") / "deck_cards.parquet", "deck_key", [row["deck_key"]])[row["deck_key"]]
            assert row["model_score"] == pytest.approx(m.evaluate(deck, fmt).score, abs=0.3)
        path.write_text(json.dumps(dict(d, stamp="another model")), encoding="utf-8")
        assert best_decks.read(config.model_dir("TST"), "TST") == {} and best_decks.needs_compute("TST")
        path.write_text("{broken", encoding="utf-8")
        assert best_decks.read(config.model_dir("TST"), "TST") == {}
    finally:
        path.unlink(missing_ok=True)
        deck_search.clear_cache()


def test_spells_count_at_the_low_end_and_lands_do_not(model):
    fmt = model.formats[0]
    c, se = model.caution(fmt), np.nan_to_num(model.card_se(fmt))
    land = np.asarray(model.card_arrays.is_land, bool)
    assert (c[land] == 0).all() and np.allclose(c[~land], 1.96 * se[~land]) and c.max() > 0
    deck = _deck(model, fmt)
    ids, _, w = model.deck_weights(deck, fmt)
    assert model.safe_logit(deck, fmt) == pytest.approx(model.logit(deck, fmt) - float(c[ids] @ w))
    ctx = builder.Ctx(model, fmt)
    assert ctx.logit(deck) == pytest.approx(model.safe_logit(deck, fmt), abs=1e-9)
    assert np.allclose(ctx.logit_draws(deck), model.safe_logit(deck, fmt, draws=True), atol=1e-9)


def test_drafted_decks_and_pick_file_models_keep_the_plain_estimate(model):
    m = SetModel.load(model.set_code)
    m.meta = dict(m.meta, provisional=True)
    assert m.caution(m.formats[0]) is None
    assert model.caution("dbo1") is None


def test_first_deck_note():
    from types import SimpleNamespace as N

    from sealed_lab.gui.helptext import first_deck_note

    assert first_deck_note([N(game_wr=0.62), N(game_wr=0.61)]) == "" == first_deck_note([N(game_wr=0.6)])
    assert first_deck_note([N(game_wr=0.60), N(game_wr=0.61), N(game_wr=0.59)]).startswith("#2 shows a higher win rate than #1, but it leans")
    assert first_deck_note([N(game_wr=0.60), N(game_wr=0.61), N(game_wr=0.62)]).startswith("#2 and #3 show")
