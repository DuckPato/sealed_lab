"""sealed_lab.discovery: the Format Discovery bundle (docs/format_discovery/PLAN.md, contract in section 5)."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from sealed_lab import discovery as D

ARCH_KEYS = {"key", "label", "colors", "kind", "n_decks", "n_games", "share", "share_lo", "share_hi", "effect_pp", "lo_pp", "hi_pp",
             "badge", "raw_wr", "category", "trend"}
PROFILE_KEYS = {"structure", "cards", "winners", "how_it_wins", "variants"}
CARD_KEYS = {"name", "play_rate", "n_decks", "value_pp", "lo_pp", "hi_pp", "lift", "roles"}


# ---------------------------------------------------------------- pure helpers
def test_wilson_interval_holds_the_share_and_narrows_with_more_data():
    lo, hi = D.wilson(10, 100)
    assert lo < 0.10 < hi
    lo2, hi2 = D.wilson(100, 1000)
    assert hi2 - lo2 < hi - lo
    assert D.wilson(0, 50)[0] == 0.0 and D.wilson(50, 50)[1] == 1.0
    assert all(np.isnan(D.wilson(0, 0)))


def test_category_only_when_the_interval_excludes_the_average():
    assert D.category(0.12, 0.08, "strong", 2.0) == "popular_strong"
    assert D.category(0.05, 0.08, "likely", -1.5) == "niche_weak"
    assert D.category(0.12, 0.08, "weak", 3.0) == "unclear"
    assert D.category(0.12, 0.08, None, 3.0) == "unclear"


def test_trend_verdict():
    assert D.trend_verdict(1.0, 0.2, 1.8) == "rising"
    assert D.trend_verdict(-1.0, -1.8, -0.2) == "falling"
    assert D.trend_verdict(0.3, -0.5, 1.1) == "steady"
    assert D.trend_verdict(float("nan"), 0, 0) == "too_few"


def test_shrink_pulls_noise_to_zero_and_keeps_a_real_spread():
    rng = np.random.default_rng(0)
    se = np.full(400, 1.0)
    noise = rng.normal(0, 1.0, 400)                       # pure noise: tau^2 ~ 0
    m, s, tau2 = D.shrink(noise, se)
    assert tau2 < 0.2 and np.abs(m).max() < np.abs(noise).max() * 0.5
    real = rng.normal(0, 3.0, 400) + rng.normal(0, 1.0, 400)
    m2, s2, tau2b = D.shrink(real, se)
    assert 6 < tau2b < 12 and np.all(np.abs(m2) <= np.abs(real) + 1e-12) and np.all(s2 <= se)


def test_week_bins_merge_thin_weeks_and_number_from_zero():
    days = np.array([0, 1, 2, 8, 9, 15, 30, 31])
    games = np.array([400, 400, 400, 100, 100, 700, 50, 50])
    wk = D.week_bins(days.astype(float), games, min_games=600)
    assert wk.tolist()[:3] == [0, 0, 0]                    # week 0 has 1,200 games
    assert wk[3] == wk[4] == wk[5]                          # 200 games in week 1 join week 2 (700)
    assert wk[6] == wk[7] == wk[5]                          # the thin tail joins the last full week
    assert sorted(set(wk.tolist())) == list(range(len(set(wk.tolist()))))


# ---------------------------------------------------------------- the bundle on the synthetic set
@pytest.fixture(scope="module")
def disc(calc, tmp_path_factory):
    """`calc`'s home copied (never linked: the bundle writes cache files) and its Sealed Bo1 bundle."""
    home = tmp_path_factory.mktemp("disc_home") / "h"
    shutil.copytree(calc["home"], home)
    mp = pytest.MonkeyPatch()
    mp.setenv("SEALED_LAB_HOME", str(home))
    d = D.discovery("TST", "bo1", refresh=True)
    yield dict(home=home, d=d, mp=mp)
    mp.undo()


def test_bundle_follows_the_contract(disc):
    d = disc["d"]
    assert d["available"] and d["fmt"] == "bo1" and d["n_games"] > 0 and d["archetypes"]
    for a in d["archetypes"]:
        assert ARCH_KEYS <= set(a), ARCH_KEYS - set(a)
        assert a["share_lo"] <= a["share"] <= a["share_hi"]
        assert a["lo_pp"] <= a["effect_pp"] <= a["hi_pp"]
        assert a["category"] == D.category(a["share"], np.median([x["share"] for x in d["archetypes"]]), a["badge"], a["effect_pp"])
        assert a["trend"]["verdict"] in ("rising", "falling", "steady", "too_few")
        assert len(d["history"][a["key"]]) == len(d["weeks"])
        p = d["profiles"][a["key"]]
        assert PROFILE_KEYS <= set(p)
        assert {"core", "signature", "best", "avoid"} == set(p["cards"])
        for lst in p["cards"].values():
            for c in lst:
                assert CARD_KEYS <= set(c)
        assert [c["mv"] for c in p["structure"]["curve"]] == list(D.CURVE)
        assert {"Creatures", "Lands"} <= {r["name"] for r in p["structure"]["rows"]}
    assert sum(a["share"] for a in d["archetypes"]) <= 1.0 + 1e-9
    assert sum(w["n_games"] for w in d["weeks"]) == d["n_games"]
    assert any("Matchups" in n for n in d["notes"])


def test_bundle_is_cached_until_the_data_changes(disc):
    again = D.discovery("TST", "bo1")
    assert again["cached"] and again["stamp"] == disc["d"]["stamp"]
    assert D.cache_path("TST", "bo1").exists() and D.resid_path("TST", "bo1").exists()


def test_draft_without_a_draft_model_and_bad_formats(disc):
    d = D.discovery("TST", "draft")                           # `calc` builds no draft model: Draft works from the games
    assert d["available"] and d["fmt"] == "draft" and d["card_values"] == "pair"
    with pytest.raises(ValueError):
        D.discovery("TST", "sealed")


def test_a_format_without_a_model_works_from_the_games(disc, tmp_path, monkeypatch):
    """Most sets have no draft model (it is optional): the pages still work, card numbers are per-pair effects from the games, and
    card relations say how to get the pair estimates instead of making them up."""
    monkeypatch.setitem(D.MODEL_FMT, "bo1", "no_such_format")
    d = D.discovery("TST", "bo1", refresh=True, write_dir=tmp_path)
    assert d["available"] and d["card_values"] == "pair" and any("Also build draft models" in n for n in d["notes"])
    assert [a["effect_pp"] for a in d["archetypes"]] == [a["effect_pp"] for a in disc["d"]["archetypes"]]     # model-free numbers unchanged
    cards = [c for p in d["profiles"].values() for lst in p["cards"].values() for c in lst]
    assert cards and all(c["value_basis"] == "pair" for c in cards)
    for k, p in d["profiles"].items():
        for c in p["cards"]["core"] + p["cards"]["best"]:
            assert c["value_pp"] is not None and c["value_pp"] > 0
    r = D.card_relations("TST", "bo1", cards[0]["name"])
    assert r["pairs"] == [] and "Also build draft models" in r["pairs_note"] and r["n_decks"] > 0


def test_card_relations(disc):
    name = next(c["name"] for p in disc["d"]["profiles"].values() for c in p["cards"]["signature"] + p["cards"]["core"])
    r = D.card_relations("TST", "bo1", name)
    assert {"name", "roles", "n_decks", "n_games", "by_archetype", "played_with", "pairs", "pairs_note"} <= set(r)
    assert r["n_decks"] > 0 and r["pairs_note"]
    for p in r["pairs"]:
        assert p["lo_pp"] < p["delta_pp"] < p["hi_pp"] and p["n_games"] >= D.PAIR_MIN_GAMES     # never a zero-width interval
        assert abs(p["delta_pp"]) <= abs(p["raw_pp"]) + 1e-9                  # shrinkage only pulls toward zero
    for w in r["played_with"]:
        assert w["both_decks"] >= D.PLAYED_WITH_MIN and w["lift"] > 0
    with pytest.raises(ValueError):
        D.card_relations("TST", "bo1", "No Such Card")


def test_write_dir_writes_only_there_and_relations_rebuild_their_residuals(disc, tmp_path):
    """The release bundle tool's mode: the JSON goes to `write_dir`, nothing new in the home; card_relations makes its residuals."""
    before = sorted(p.name for p in D.cache_path("TST", "bo1").parent.iterdir())
    out = D.discovery("TST", "bo1", refresh=True, write_dir=tmp_path)
    assert out["available"] and (tmp_path / "discovery_bo1.json").exists()
    assert sorted(p.name for p in D.cache_path("TST", "bo1").parent.iterdir()) == before
    D.resid_path("TST", "bo1").unlink()
    name = next(c["name"] for p in out["profiles"].values() for c in p["cards"]["signature"] + p["cards"]["core"])
    assert D.card_relations("TST", "bo1", name)["n_decks"] > 0 and D.resid_path("TST", "bo1").exists()


def test_winners_differences_are_in_points(disc):
    """Play-rate differences are percentage points (the page shows them as they are): never beyond +-100."""
    rows = [r for p in disc["d"]["profiles"].values() if p["winners"] for r in p["winners"]["more"] + p["winners"]["fewer"]]
    assert rows and all(-100 <= r["lo"] <= r["diff"] <= r["hi"] <= 100 for r in rows)
