"""Pair specialists (sealed_lab/pair_specialists.py): synthetic pair_cards payloads only."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.stats import chi2

from sealed_lab import pair_cards as PC, pair_specialists as PS

PAIRS = ["WU", "WB", "WR", "UB"]


def _row(pair, eff, se=1.0, n=500, splash=False):
    return dict(pair=pair, splash=splash, n=n, wr=55.0, eff=eff, eff_raw=eff, se=se, x=None)


def _card(cid, name, colors, rows):
    return dict(card_id=cid, name=name, rarity="common", colors=colors, n_all=sum(r["n"] for r in rows), rows=rows)


def _payload(cards, available=True, **kw):
    if not available:
        return dict(available=False, set_code="TST", fmt="draft", reason=kw.get("reason", "nothing"), cards=[], pairs=[])
    return dict(available=True, set_code="TST", fmt="draft", signature="sig1", cards=cards, pairs=[])


def _noise_cards(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return [_card(100 + i, f"Noise {i}", "W", [_row(p, float(rng.normal(0, 1.0)), 1.0) for p in PAIRS]) for i in range(n)]


def _planted():
    return _card(1, "Specialist", "U", [_row("WU", 8.0, 0.5), _row("WB", 0.0, 0.5), _row("WR", 0.2, 0.5), _row("UB", -0.1, 0.5)])


def test_planted_card_is_clear_and_first_noise_is_not():
    d = PS.compute(_payload([_planted()] + _noise_cards()), "TST", "draft")
    assert d["available"] and d["rows"][0]["name"] == "Specialist" and d["rows"][0]["clear"]
    r = d["rows"][0]
    assert r["best_pair"] == "WU" and r["best_eff"] == 8.0 and r["gap"] == pytest.approx(8.0 - 0.0333, abs=0.1) and r["k"] == 4
    assert r["worst_pair"] == "UB" and r["worst_gap"] < 0
    assert not any(x["clear"] for x in d["rows"] if x["name"].startswith("Noise"))
    assert d["n_clear"] == 1 and d["n_cards"] == 41
    assert d["headline"].startswith("1 of 41 single-color and colorless cards clearly do better in some color pairs than in others")
    assert d["headline"].endswith("(Draft games).")
    assert "Certainty takes into account that many cards are tested at once" in d["note"]
    assert d["expected05"] == round(0.05 * 41)


def test_headline_when_nothing_is_clear():
    d = PS.compute(_payload(_noise_cards(60, seed=3)), "TST", "bo1")
    assert d["n_clear"] == 0
    assert d["headline"].startswith("With this much data, no single-color or colorless card clearly does better in one color pair")
    assert "(Sealed Best of 1 games)" in d["headline"]
    assert f"({d['n_raw05']} cards look different on their own, about the {d['expected05']} luck gives when 60 cards are tested)" in d["headline"]


def test_bh_q_values_match_a_hand_computation():
    p = np.array([0.04, 0.001, 0.30, 0.012])
    # sorted: .001 .012 .04 .30 -> raw q: .004, .024, .0533.., .30 -> monotone from the top: .004 .024 .0533 .30
    q = PS.bh_q_values(p)
    assert q == pytest.approx([0.16 / 3, 0.004, 0.30, 0.024])
    assert PS.bh_q_values(np.array([0.01, 0.011, 0.012])) == pytest.approx([0.012] * 3)        # the running minimum from the top
    assert PS.bh_q_values(np.array([0.9, 0.95]))[1] <= 1.0


def test_card_statistics_match_a_hand_computation():
    rows = [_row("WU", 3.0, 1.0), _row("WB", 1.0, 2.0), _row("WR", 0.0, 1.0)]
    d = PS.compute(_payload([_card(1, "A", "W", rows), _card(2, "B", "W", [_row("WU", 0, 1), _row("WB", 0.1, 1)])]), "TST", "draft")
    a = next(r for r in d["rows"] if r["name"] == "A")
    w = np.array([1.0, 0.25, 1.0])
    y = np.array([3.0, 1.0, 0.0])
    m = (w * y).sum() / w.sum()
    q = (w * (y - m) ** 2).sum()
    assert a["q_stat"] == pytest.approx(q, abs=1e-3) and a["p"] == pytest.approx(chi2.sf(q, 2))
    wo = w[1:]
    assert a["gap"] == pytest.approx(3.0 - (wo * y[1:]).sum() / wo.sum(), abs=0.01)
    assert a["se_gap"] == pytest.approx(math.sqrt(1.0 + 1.0 / wo.sum()), abs=0.01)
    assert a["certainty"] == pytest.approx(1 - a["q"]) and 0 <= a["certainty"] <= 1


def test_multicolor_splash_and_thin_rows_are_excluded():
    gold = _card(1, "Gold", "WU", [_row("WU", 8, 0.5), _row("WB", 0, 0.5)])
    splashy = _card(2, "Splash", "W", [_row("WU", 8, 0.5), _row("WB", 0, 0.5, splash=True), _row("WR", 0, 0.5, splash=True)])
    thin = _card(3, "Thin", "W", [_row("WU", 8, 0.5, n=PS.MIN_GAMES - 1), _row("WB", 0, 0.5), _row("WR", 0, 0.5)])
    ok = _card(4, "Ok", "", [_row("WU", 1, 1), _row("WB", 0, 1), _row("WR", 0, 1, n=PS.MIN_GAMES)])
    d = PS.compute(_payload([gold, splashy, thin, ok]), "TST", "draft")
    names = {r["name"]: r for r in d["rows"]}
    assert set(names) == {"Thin", "Ok"}                                  # Gold: 2 colors; Splash: one qualifying row left
    assert names["Thin"]["k"] == 2 and [p["pair"] for p in names["Thin"]["pairs"]] == ["WB", "WR"]
    assert names["Ok"]["k"] == 3 and names["Ok"]["colors"] == ""


def test_unavailable_passes_through_its_reason():
    d = PS.compute(_payload([], available=False, reason="Themed Sealed left out."), "TST", "bo1")
    assert d["available"] is False and d["reason"] == "Themed Sealed left out." and d["rows"] == [] and d["note"] == PS.NOTE
    d = PS.compute(_payload([_card(1, "Lonely", "W", [_row("WU", 1)])]), "TST", "bo1")
    assert d["available"] is False and "two or more" in d["reason"]


def test_cache_hit_and_miss(tmp_path, monkeypatch):
    calls = []
    sig = ["sig1"]

    def fake_pc(sc, fmt, *, refresh=False, write_dir=None):
        calls.append(refresh)
        out = _payload([_planted()] + _noise_cards(10))
        out["signature"] = sig[0]
        return out

    monkeypatch.setattr(PC, "pair_cards", fake_pc)
    a = PS.pair_specialists("TST", "draft", write_dir=tmp_path)
    f = tmp_path / "pair_specialists_draft.json"
    assert f.exists() and a["available"] and a["rows"][0]["name"] == "Specialist"
    stored = json.loads(f.read_text(encoding="utf-8"))
    stored["headline"] = "from the cache"
    f.write_text(json.dumps(stored), encoding="utf-8")
    assert PS.pair_specialists("TST", "draft", write_dir=tmp_path)["headline"] == "from the cache"          # hit
    assert PS.pair_specialists("TST", "draft", write_dir=tmp_path, refresh=True)["headline"] != "from the cache"
    f.write_text(json.dumps(stored), encoding="utf-8")
    sig[0] = "sig2"                                                                                        # pair_cards changed: miss
    assert PS.pair_specialists("TST", "draft", write_dir=tmp_path)["headline"] != "from the cache"
    with pytest.raises(ValueError):
        PS.pair_specialists("TST", "nope", write_dir=tmp_path)


def test_unavailable_is_passed_through_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, "pair_cards", lambda *a, **k: _payload([], available=False, reason="No Bo1 here."))
    d = PS.pair_specialists("TST", "bo1", write_dir=tmp_path)
    assert d["available"] is False and d["reason"] == "No Bo1 here." and not list(tmp_path.iterdir())


def test_a_cache_write_failure_is_not_fatal(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, "pair_cards", lambda *a, **k: _payload([_planted()] + _noise_cards(5)))
    blocker = tmp_path / "file"
    blocker.write_text("x")
    d = PS.pair_specialists("TST", "draft", write_dir=blocker / "sub")                    # a folder cannot be made under a file
    assert d["available"] and d["rows"]


def test_version_2_rows_carry_per_pair_win_rates_baselines_splash_thin_and_flags():
    rows = [dict(_row("WU", 8.0, 0.5, 600), wr=60.0), dict(_row("WB", 0.0, 0.5, 700), wr=52.0), dict(_row("WR", 0.2, 0.5, 800), wr=53.0),
            dict(_row("UB", -2.0, 0.5, 900), wr=50.0), _row("WG", 3.0, 0.5, 50), _row("RG", 1.0, 0.5, 900, splash=True)]
    c = _card(1, "Specialist", "U", rows)
    c["wr_all"] = 54.0
    pc = _payload([c] + _noise_cards())
    pc["pairs"] = [dict(key=k, games=g, wr=55.0, gih_wr=w) for k, g, w in
                   (("WU", 100, 50.0), ("WB", 100, 52.0), ("WR", 200, 53.0), ("UB", 100, 51.0), ("WG", 10, 40.0), ("RG", 10, 40.0))]
    d = PS.compute(pc, "TST", "draft")
    assert PS.VERSION == 2 and d["version"] == 2
    r = next(x for x in d["rows"] if x["name"] == "Specialist")
    assert r["wr_all"] == 54.0 and r["n_all"] == sum(x["n"] for x in rows)
    assert r["base_all"] == pytest.approx((100 * 50 + 100 * 52 + 200 * 53 + 100 * 51 + 10 * 40 + 10 * 40) / 520, abs=0.01)
    by = {(x["pair"], x["splash"]): x for x in r["lines"]}
    assert len(r["lines"]) == 6
    assert by[("WU", False)]["wr"] == 60.0 and by[("WU", False)]["base"] == 50.0 and by[("WU", False)]["eff_raw"] == 8.0
    assert by[("WU", False)]["best"] and not by[("WU", False)]["worst"] and by[("UB", False)]["worst"]
    assert not by[("WB", False)]["best"] and not by[("WB", False)]["worst"]
    assert by[("RG", True)]["splash"] and not by[("RG", True)]["thin"] and not by[("RG", True)]["best"]
    assert by[("WG", False)]["thin"] and by[("WG", False)]["n"] == 50 and not by[("WG", False)]["splash"]
    assert sum(x["best"] for x in r["lines"]) == 1 and sum(x["worst"] for x in r["lines"]) == 1
    assert r["k"] == 4 and len(r["pairs"]) == 4
