"""Sealed vs Draft (sealed_lab/format_compare.py): how each card does when in hand in Sealed games next to Draft games, the likely
real difference and the certainty.  Synthetic corpus tables only (the compare() tests write them to a throw-away home)."""
from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from sealed_lab import config, format_compare as FC

N_CARDS = 30
BASIC = 99


def _cards() -> pl.DataFrame:
    rows = [dict(card_id=i, name=f"Card {i}", rarity="common", colors="", is_basic=False) for i in range(1, N_CARDS + 1)]
    rows.append(dict(card_id=BASIC, name="Plains", rarity="common", colors="W", is_basic=True))
    return pl.DataFrame(rows)


def _side(rng, fmt: str, event: str, n_games: int, planted: dict[int, float], prefix: str):
    """Games and hands of one side: every card is in hand in about 40% of the games; `planted` = extra win chance when in hand."""
    n_events = n_games // 4
    gk = np.arange(n_games)
    skill = rng.normal(0, 1, n_games)
    in_hand = rng.random((n_games, N_CARDS)) < 0.4
    p = 0.5 + 0.03 * np.clip(skill, -2, 2) + sum(w * in_hand[:, c - 1] for c, w in planted.items())
    won = rng.random(n_games) < p
    games = pl.DataFrame(dict(
        game_key=[f"{prefix}{k}" for k in gk], draft_id=[f"{prefix}e{k % n_events}" for k in gk], fmt=fmt, event=event,
        main_colors=rng.choice(["WU", "BR", "G", "WUB"], n_games), on_play=rng.random(n_games) < 0.5,
        num_mulligans=np.zeros(n_games, dtype=int), opp_num_mulligans=np.zeros(n_games, dtype=int), won=won, skill=skill))
    gi, ci = np.nonzero(in_hand)
    hands = pl.DataFrame(dict(game_key=[f"{prefix}{k}" for k in gi], card_id=ci + 1, opening=np.ones(len(gi), dtype=int), drawn=np.zeros(len(gi), dtype=int)))
    hands = pl.concat([hands, pl.DataFrame(dict(game_key=[f"{prefix}0"], card_id=[BASIC], opening=[1], drawn=[0]))])
    return games, hands


def _corpus(seed: int, planted_sealed: dict[int, float] | None = None, sealed: bool = True, draft: bool = True, n: int = 6000):
    rng = np.random.default_rng(seed)
    parts = []
    if sealed:
        parts.append(_side(rng, "bo1", "Sealed", n, planted_sealed or {}, "s"))
    if draft:
        parts.append(_side(rng, "draft", "PremierDraft", n, {}, "d"))
    extra = _side(rng, "bo1x", "ArenaDirect_Sealed", 400, {1: 0.4}, "x")                # never used
    parts.append(extra)
    games = pl.concat([p[0] for p in parts], how="diagonal_relaxed")
    hands = pl.concat([p[1] for p in parts])
    return games, hands


def test_phi_is_the_normal_cdf():
    assert FC.phi(0.0) == 0.5
    assert FC.phi(1.959964) == pytest.approx(0.975, abs=1e-5)
    assert FC.phi(-1.0) == pytest.approx(1 - FC.phi(1.0))


def test_a_planted_card_is_clear_and_first_and_the_rest_are_not():
    games, hands = _corpus(1, {1: 0.15})
    d = FC.compute(games, hands, _cards(), "bo1", "TST")
    assert d["available"] and d["n_cards"] == N_CARDS and d["tau"] > 0
    top = d["rows"][0]
    assert top["card_id"] == 1 and top["certainty"] > 0.99 and top["clear"] and top["likely"] > 5 and top["sealed"] > top["draft"]
    assert d["n_clear"] == 1 and "1 card clearly differs" in d["headline"]
    rest = [r["certainty"] for r in d["rows"][1:]]
    assert float(np.median(rest)) < 0.9 and not any(r["clear"] for r in d["rows"][1:])
    mags = [(abs(r["likely"]), abs(r["diff"])) for r in d["rows"]]
    assert mags == sorted(mags, reverse=True)                                      # sorted by |likely|, then |diff|
    assert all(r["n_sealed"] >= FC.MIN_GAMES and r["n_draft"] >= FC.MIN_GAMES for r in d["rows"])
    assert all(r["card_id"] != BASIC for r in d["rows"])                           # basics are not cards here


def test_pure_noise_gives_no_clear_card_and_the_headline_says_so():
    games, hands = _corpus(2)
    d = FC.compute(games, hands, _cards(), "bo1", "TST")
    assert d["available"] and d["n_clear"] == 0
    assert d["n_raw95"] <= d["expected_raw95"] + 5                                  # luck alone: about 10% of the cards
    if d["tau"] == 0:
        assert d["headline"].startswith("With this much data, the differences between Sealed and Draft are no bigger than luck")
        assert f"{d['n_raw95']} cards look 95% different on their own" in d["headline"]


def test_zero_spread_gives_certainty_one_half_everywhere(monkeypatch):
    games, hands = _corpus(3, {1: 0.15})
    real_var = np.var
    # force tau2 = 0: make the variance of the differences tiny
    monkeypatch.setattr(FC.np, "var", lambda *a, **k: 0.0)
    d = FC.compute(games, hands, _cards(), "bo1", "TST")
    monkeypatch.setattr(FC.np, "var", real_var)
    assert d["tau"] == 0 and d["n_clear"] == 0
    assert all(r["certainty"] == 0.5 and r["likely"] == 0 and not r["clear"] for r in d["rows"])
    assert d["headline"].startswith("With this much data")


def test_raw_win_rate_and_value_are_reported():
    games, hands = _corpus(4, {1: 0.15})
    r = next(x for x in FC.compute(games, hands, _cards(), "bo1", "TST")["rows"] if x["card_id"] == 1)
    assert r["wr_sealed"] > r["wr_draft"] + 5 and r["n_sealed"] > 2000


def test_version_3_rows_carry_per_side_standard_errors_and_the_likely_sd():
    games, hands = _corpus(4, {1: 0.15})
    d = FC.compute(games, hands, _cards(), "bo1", "TST")
    assert FC.VERSION == 3 and d["version"] == 3
    for r in d["rows"]:
        assert r["sealed_se"] > 0 and r["draft_se"] > 0 and r["likely_sd"] > 0
        assert r["likely_sd"] <= math.hypot(r["sealed_se"], r["draft_se"]) + 0.01          # shrinking never widens
    top = d["rows"][0]
    assert top["certainty"] == pytest.approx(FC.phi(abs(top["likely"]) / top["likely_sd"]), abs=0.01)


def test_unavailable_when_a_side_has_no_games():
    for kw in (dict(sealed=False), dict(draft=False)):
        games, hands = _corpus(5, **kw)
        d = FC.compute(games, hands, _cards(), "bo1", "TST")
        assert d["available"] is False and d["rows"] == [] and "no" in d["reason"].lower() and d["headline"] == ""
    games, hands = _corpus(5)
    d = FC.compute(games, hands, _cards(), "bo3", "TST")                            # no Bo3 / TradDraft games at all
    assert d["available"] is False


def test_extra_sealed_games_are_not_used():
    games, hands = _corpus(6)
    with_x = FC.compute(games, hands, _cards(), "bo1", "TST")
    without_x = FC.compute(games.filter(pl.col("fmt") != "bo1x"), hands, _cards(), "bo1", "TST")
    assert with_x["rows"] == without_x["rows"]


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    games, hands = _corpus(7, {1: 0.15}, n=3000)
    cd = config.corpus_dir("TST")
    cd.mkdir(parents=True)
    games.write_parquet(cd / "games.parquet")
    hands.write_parquet(cd / "hands.parquet")
    _cards().write_parquet(cd / "cards.parquet")
    (cd / "manifest.json").write_text(json.dumps({"built_at": "2026-12-01T00:00:00+00:00"}), encoding="utf-8")
    return tmp_path


def test_compare_reads_the_corpus_and_caches_by_built_at(home):
    d = FC.compare("TST", "bo1")
    assert d["available"] and d["rows"][0]["card_id"] == 1
    p = FC.cache_path("TST", "bo1")
    assert p.exists() and p.name == "format_compare_bo1.json"
    stored = json.loads(p.read_text(encoding="utf-8"))
    stored["headline"] = "from the cache"
    p.write_text(json.dumps(stored), encoding="utf-8")
    assert FC.compare("TST", "bo1")["headline"] == "from the cache"                 # hit
    assert FC.compare("TST", "bo1", refresh=True)["headline"] != "from the cache"
    p.write_text(json.dumps(stored), encoding="utf-8")
    cd = config.corpus_dir("TST")
    (cd / "manifest.json").write_text(json.dumps({"built_at": "2026-12-02T00:00:00+00:00"}), encoding="utf-8")
    assert FC.compare("TST", "bo1")["headline"] != "from the cache"                 # the corpus was rebuilt: a miss


def test_a_set_without_game_tables_needs_game_data(home):
    d = FC.compare("PRV", "bo1")
    assert d["available"] is False and "needs game data" in d["reason"]
    with pytest.raises(ValueError):
        FC.compare("TST", "nope")


def test_it_ships_with_ready_made_sets():
    import fnmatch

    from sealed_lab import bundled

    assert any(fnmatch.fnmatch("format_compare_bo1.json", pat) for pat in bundled.CACHE_PATTERNS)
