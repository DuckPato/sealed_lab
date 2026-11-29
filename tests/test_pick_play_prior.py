"""Unit tests for scripts/pick_play_prior_check.py (docs/pick_play_prior/RULE.md implementation checks)."""
from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import pick_play_prior_check as ppp  # noqa: E402
import play_prior_check as ppc  # noqa: E402
from sealed_lab import provisional as prov  # noqa: E402
from sealed_lab.model import pickprior  # noqa: E402


def _make_cards(rows: list[dict]) -> pl.DataFrame:
    recs = []
    for i, r in enumerate(rows):
        recs.append(dict(
            card_id=r.get("card_id", i),
            name=r["name"],
            front_name=r.get("front_name"),
            rarity=r.get("rarity", "common"),
            colors=r.get("colors", ""),
            is_land=r.get("is_land", False),
            is_basic=r.get("is_basic", False),
        ))
    return pl.DataFrame(recs, schema=dict(
        card_id=pl.Int64, name=pl.String, front_name=pl.String, rarity=pl.String,
        colors=pl.String, is_land=pl.Boolean, is_basic=pl.Boolean,
    ))


def _make_ctx_min(cards: pl.DataFrame) -> prov.Ctx:
    c = cards.sort("card_id")
    alias: dict[str, int] = {}
    for cid, nm, fn, ib in zip(c["card_id"].to_list(), c["name"].to_list(), c["front_name"].to_list(), c["is_basic"].to_list()):
        if ib:
            continue
        alias.setdefault(nm, int(cid))
        for a in (fn, nm.split(" // ")[0].strip() if " // " in nm else None):
            if a:
                alias.setdefault(a, int(cid))
    return prov.Ctx(cards=cards, ca=None, alias=alias, basic_ids={}, basic_names={"Plains", "Island", "Swamp", "Mountain", "Forest"})


def _make_space_min(cards: pl.DataFrame):
    c = cards.sort("card_id")
    nb_ids = c.filter(~pl.col("is_basic"))["card_id"].to_numpy().astype(np.int64)
    return SimpleNamespace(nb_ids=nb_ids, n_card=len(nb_ids), n_cards_total=c.height)


# ------------------------------------------------------------------------------------------------------ eligibility & counts
def test_play_counts_eligibility_pool_colors_colorless_and_lands():
    cards = _make_cards([
        dict(card_id=0, name="White Bear", rarity="common", colors="W"),
        dict(card_id=1, name="Blue Bird", rarity="common", colors="U"),
        dict(card_id=2, name="Gold Knight", rarity="uncommon", colors="WU"),
        dict(card_id=3, name="Colorless Relic", rarity="uncommon", colors=""),
        dict(card_id=4, name="Dual Land", rarity="common", colors="", is_land=True),
        dict(card_id=5, name="Plains", rarity="common", colors="", is_land=True, is_basic=True),
        dict(card_id=6, name="Split Front // Split Back", front_name="Split Front", rarity="rare", colors="R"),
    ])
    ctx = _make_ctx_min(cards)
    t0 = datetime(2026, 10, 1, 12, 0, 0)

    # Run 1 (WU): drafted White Bear (2 copies, played 1), Gold Knight (played), Colorless Relic (sideboard),
    #             Split Front (off-color splash played -> NOT eligible!), Dual Land (land -> excluded), Plains (basic -> excluded).
    # Run 2 (WR): drafted White Bear (sideboard), Gold Knight (off-color, NOT eligible), Colorless Relic (played),
    #             Split Front (in-color, played).
    # Run 3 (BG): drafted Colorless Relic (sideboard), White Bear (off-color).
    # Run 4 (WU, NOT in rb.runs -> dropped run, must be ignored).
    picks = pl.DataFrame([
        ("d1", t0, "White Bear"),
        ("d1", t0, "White Bear"),
        ("d1", t0, "Gold Knight"),
        ("d1", t0, "Colorless Relic"),
        ("d1", t0, "Split Front"),
        ("d1", t0, "Dual Land"),
        ("d1", t0, "Plains"),
        ("d2", t0 + timedelta(days=1), "White Bear"),
        ("d2", t0 + timedelta(days=1), "Gold Knight"),
        ("d2", t0 + timedelta(days=1), "Colorless Relic"),
        ("d2", t0 + timedelta(days=1), "Split Front"),
        ("d3", t0 + timedelta(days=2), "Colorless Relic"),
        ("d3", t0 + timedelta(days=2), "White Bear"),
        ("d4", t0 + timedelta(days=3), "White Bear"),
    ], schema=dict(draft_id=pl.String, draft_time=pl.Datetime("us"), pick=pl.String), orient="row")

    runs = pl.DataFrame([
        ("d1", t0, 0.55, 4, 3, 0, "WU"),
        ("d2", t0 + timedelta(days=1), 0.55, 3, 3, 1, "WR"),
        ("d3", t0 + timedelta(days=2), 0.55, 2, 3, 2, "BG"),
    ], schema=dict(draft_id=pl.String, draft_time=pl.Datetime("us"), skill=pl.Float64,
                   wins=pl.Int64, losses=pl.Int64, deck_idx=pl.Int64, main_colors=pl.String), orient="row")
    nonbasic = {
        "d1": {0: 1, 2: 1, 6: 1, 4: 1},     # White Bear played (1 of 2), Gold Knight played, Split splashed, Dual Land
        "d2": {3: 1, 6: 1},                 # Colorless Relic played, Split played
        "d3": {},                           # nothing of our test cards played
    }
    rb = prov.Rebuilt(runs=runs, decks=[], nonbasic=nonbasic, info=dict(window_days=12))

    cnt = ppp.play_counts_from_rebuilt(picks, ctx, rb, cards)
    by = {r["name"]: (r["k"], r["n"], r["rate"]) for r in cnt.iter_rows(named=True)}

    assert "Dual Land" not in by
    assert "Plains" not in by
    assert "Blue Bird" not in by                                # never drafted
    assert by["White Bear"] == (1, 2, pytest.approx(0.5))       # d1 (1 run despite 2 copies, played) + d2 (not played); d3 off-color, d4 dropped
    assert by["Gold Knight"] == (1, 1, pytest.approx(1.0))      # d1 only; d2 lacks U
    assert by["Colorless Relic"] == (1, 3, pytest.approx(1 / 3))  # eligible in all 3 runs that drafted it
    assert by["Split Front // Split Back"] == (1, 1, pytest.approx(1.0))  # d2 only; d1 splash excluded


def test_play_counts_respects_window_days():
    cards = _make_cards([dict(card_id=0, name="Alpha", rarity="common", colors="W")])
    ctx = _make_ctx_min(cards)
    t0 = datetime(2026, 10, 1, 0, 0, 0)
    picks = pl.DataFrame([
        ("d_in", t0, "Alpha"),
        ("d_out", t0 + timedelta(days=13), "Alpha"),
    ], schema=dict(draft_id=pl.String, draft_time=pl.Datetime("us"), pick=pl.String), orient="row")
    runs = pl.DataFrame([
        ("d_in", t0, 0.55, 3, 3, 0, "WU"),
    ], schema=dict(draft_id=pl.String, draft_time=pl.Datetime("us"), skill=pl.Float64,
                   wins=pl.Int64, losses=pl.Int64, deck_idx=pl.Int64, main_colors=pl.String), orient="row")
    rb = prov.Rebuilt(runs=runs, decks=[], nonbasic={"d_in": {0: 1}}, info=dict(window_days=12))
    cnt = ppp.play_counts_from_rebuilt(picks, ctx, rb, cards)
    assert cnt.height == 1
    assert (cnt["k"][0], cnt["n"][0]) == (1, 1)


# ------------------------------------------------------------------------------------------------------ logit & 30-run floor
def test_signal_logit_formula():
    k = np.array([0.0, 15.0, 30.0, 248.0])
    n = np.array([30.0, 30.0, 30.0, 248.0])
    z = ppc.signal_z(k, n)
    for ki, ni, zi in zip(k, n, z):
        p = (ki + 1.0) / (ni + 2.0)
        assert zi == pytest.approx(math.log(p / (1.0 - p)), abs=1e-12)
    assert z[1] == pytest.approx(0.0, abs=1e-12)   # 15/30 -> 16/32 = 0.5 -> logit 0
    assert z[0] < 0 < z[2] < z[3]


def test_thirty_run_floor_and_no_signal_cards_get_rarity_intercept():
    # 20 commons with n >= 30 and 2 commons with n = 29 (below floor)
    rows = [dict(card_id=i, name=f"C{i}", rarity="common", colors="W") for i in range(22)]
    cards = _make_cards(rows)
    space = _make_space_min(cards)
    exposure = np.full(22, 100.0)
    names = [f"C{i}" for i in range(22)]
    n = np.array([40.0] * 20 + [29.0, 10.0])
    k = np.array([float(i * 2) for i in range(20)] + [0.0, 10.0])
    z_raw = ppc.signal_z(k, n)
    beta_zero = 0.05 + 0.08 * z_raw

    for per_rar in (False, True):
        prior, info = ppp.map_play_signal(cards, space, exposure, beta_zero, names, k, n, per_rarity=per_rar)
        assert info["covered"] == 20
        # The two cards with n < 30 must NOT use their own k/n; both receive the exact same rarity intercept
        assert prior[20] == pytest.approx(prior[21], abs=1e-12)
        assert prior[20] != pytest.approx(prior[0], abs=1e-4)
        assert prior[20] != pytest.approx(prior[19], abs=1e-4)


# ------------------------------------------------------------------------------------------------------ PkP vs PkR & fallback
def _synthetic_set(counts_by_rar: dict[str, int], slopes_true: dict[str, float], intercepts_true: dict[str, float], seed: int = 42):
    rng = np.random.default_rng(seed)
    rar_full = {"C": "common", "U": "uncommon", "R": "rare", "M": "mythic"}
    rows, names, k_list, n_list, beta_list, expo_list = [], [], [], [], [], []
    cid = 0
    for r in ("C", "U", "R", "M"):
        m = counts_by_rar[r]
        rates = np.linspace(0.1, 0.9, m) if m > 1 else np.array([0.5])
        for j in range(m):
            nm = f"{r}_{j}"
            rows.append(dict(card_id=cid, name=nm, rarity=rar_full[r], colors="W"))
            names.append(nm)
            ni = 100.0
            ki = round(float(rates[j]) * ni)
            k_list.append(ki)
            n_list.append(ni)
            expo_list.append(float(rng.integers(200, 1000)))
            cid += 1
    cards = _make_cards(rows)
    space = _make_space_min(cards)
    k = np.array(k_list)
    n = np.array(n_list)
    z_raw = ppc.signal_z(k, n)
    z_std = (z_raw - z_raw.mean()) / z_raw.std()
    idx = 0
    for r in ("C", "U", "R", "M"):
        for _ in range(counts_by_rar[r]):
            beta_list.append(intercepts_true[r] + slopes_true[r] * z_std[idx])
            idx += 1
    return cards, space, np.array(expo_list), np.array(beta_list), names, k, n


def test_pkp_matches_pickprior_map_signal_to_betas_exactly():
    cards, space, expo, beta, names, k, n = _synthetic_set(
        {"C": 20, "U": 20, "R": 20, "M": 20},
        {"C": 0.04, "U": 0.03, "R": 0.02, "M": 0.01},
        {"C": -0.02, "U": 0.0, "R": 0.02, "M": 0.05},
    )
    prior_p, info_p = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=False)
    ref_prior, ref_info = pickprior.map_signal_to_betas(cards, space, expo, beta, ppc.signal_z(k, n), n, names, min_taken=ppp.MIN_RUNS)
    assert np.array_equal(prior_p, ref_prior)
    assert info_p["slope"] == ref_info["slope"]
    assert info_p["r2"] == ref_info["r2"]


def test_pkr_recovers_four_distinct_rarity_slopes():
    true_s = {"C": 0.08, "U": 0.05, "R": 0.02, "M": 0.005}
    true_i = {"C": -0.02, "U": 0.0, "R": 0.03, "M": 0.06}
    cards, space, expo, beta, names, k, n = _synthetic_set({"C": 25, "U": 25, "R": 20, "M": 16}, true_s, true_i)

    prior_r, info_r = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=True)
    assert info_r["own_rarities"] == ["C", "U", "R", "M"]
    assert info_r["fallback_rarities"] == []
    for r, s in true_s.items():
        assert info_r["slopes"][r] == pytest.approx(s, abs=1e-4)
    assert info_r["r2"] == pytest.approx(1.0, abs=1e-4)
    assert np.max(np.abs(prior_r - beta)) < 1e-6


def test_pkr_rarity_below_15_falls_back_to_common_slope():
    # Mythics have only 10 cards (< 15), while C/U/R have >= 15.
    # Give mythics a wildly negative own slope (-0.20); fallback MUST give M the common slope instead!
    true_s = {"C": 0.08, "U": 0.06, "R": 0.04, "M": -0.20}
    true_i = {"C": -0.02, "U": 0.0, "R": 0.03, "M": 0.10}
    cards, space, expo, beta, names, k, n = _synthetic_set({"C": 25, "U": 25, "R": 20, "M": 10}, true_s, true_i)

    prior_p, info_p = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=False)
    prior_r, info_r = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=True)

    assert info_r["own_rarities"] == ["C", "U", "R"]
    assert info_r["fallback_rarities"] == ["M"]
    assert info_r["slopes"]["M"] == pytest.approx(info_p["slope"], abs=1e-5)
    assert info_r["slopes"]["M"] > 0.0  # definitely NOT -0.20!
    assert info_r["slopes"]["C"] == pytest.approx(0.08, abs=1e-4)
    assert info_r["slopes"]["U"] == pytest.approx(0.06, abs=1e-4)
    assert info_r["slopes"]["R"] == pytest.approx(0.04, abs=1e-4)
    # Mythic predictions still reflect M's own higher intercept (~0.10) plus common_slope * z
    m_prior = prior_r[-10:]
    assert m_prior.mean() == pytest.approx(0.10, abs=0.02)
    assert m_prior[-1] > m_prior[0]  # positive common slope, not negative!


def test_pkr_all_rarities_below_15_equals_pkp():
    # 10 cards per rarity -> total 40 >= 15, but every rarity < 15 -> every rarity uses common slope -> PkR == PkP
    cards, space, expo, beta, names, k, n = _synthetic_set(
        {"C": 10, "U": 10, "R": 10, "M": 10},
        {"C": 0.05, "U": 0.04, "R": 0.03, "M": 0.02},
        {"C": -0.01, "U": 0.0, "R": 0.02, "M": 0.05},
    )
    prior_p, info_p = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=False)
    prior_r, info_r = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=True)
    assert info_r["own_rarities"] == []
    assert info_r["fallback_rarities"] == ["C", "U", "R", "M"]
    for r in ("C", "U", "R", "M"):
        assert info_r["slopes"][r] == pytest.approx(info_p["slope"], abs=1e-5)
    assert np.allclose(prior_r, prior_p, atol=1e-9)


def test_zero_mode_returns_exact_zeros():
    cards, space, expo, beta, names, k, n = _synthetic_set(
        {"C": 20, "U": 20, "R": 20, "M": 20},
        {"C": 0.05, "U": 0.04, "R": 0.03, "M": 0.02},
        {"C": -0.01, "U": 0.0, "R": 0.02, "M": 0.05},
    )
    for per_rar in (False, True):
        prior, info = ppp.map_play_signal(cards, space, expo, beta, names, k, n, per_rarity=per_rar, zero=True)
        assert np.array_equal(prior, np.zeros(space.n_card))
        assert info["zeroed"] is True


# ------------------------------------------------------------------------------------------------------ decision rule
def _sm(bo1_raw: str, bo1_fl: str, bo3_raw: str, bo3_fl: str) -> dict:
    def _v(lbl: str) -> dict:
        return dict(better=lbl == "pooled-better", worse=lbl == "pooled-worse", label=lbl)

    fmts = {
        "bo1": dict(n_sets=5, raw=dict(verdict=_v(bo1_raw)), se_floored=dict(verdict=_v(bo1_fl))),
        "bo3": dict(n_sets=5, raw=dict(verdict=_v(bo3_raw)), se_floored=dict(verdict=_v(bo3_fl))),
    }
    q_r = (bo1_raw == "pooled-better" or bo3_raw == "pooled-better") and not (bo1_raw == "pooled-worse" or bo3_raw == "pooled-worse")
    q_f = (bo1_fl == "pooled-better" or bo3_fl == "pooled-better") and not (bo1_fl == "pooled-worse" or bo3_fl == "pooled-worse")
    return dict(formats=fmts, passes_rule=bool(q_r and q_f))


def test_decision_rule_cases():
    neither = _sm("neither", "neither", "neither", "neither")
    better = _sm("pooled-better", "pooled-better", "neither", "neither")
    disagree = _sm("pooled-better", "neither", "neither", "pooled-better")
    worse = _sm("pooled-better", "pooled-better", "pooled-worse", "pooled-worse")

    assert ppp.decide({"PkP": neither, "PkR": neither}, neither)["chosen"] is None
    assert ppp.decide({"PkP": disagree, "PkR": neither}, neither)["chosen"] is None
    assert ppp.decide({"PkP": worse, "PkR": neither}, neither)["chosen"] is None
    assert ppp.decide({"PkP": better, "PkR": neither}, neither)["chosen"] == "PkP"
    assert ppp.decide({"PkP": neither, "PkR": better}, neither)["chosen"] == "PkR"
    # Both pass: PkR needs to beat PkP by the same bar, else PkP ships (fewer parameters)
    assert ppp.decide({"PkP": better, "PkR": better}, neither)["chosen"] == "PkP"
    assert ppp.decide({"PkP": better, "PkR": better}, better)["chosen"] == "PkR"
