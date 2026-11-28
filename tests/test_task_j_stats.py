"""Tests for Task J Group 2 — Statistics and wording fixes (items 7–13)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import (  # noqa: E402
    archetype_wins as AW,
    color_commitment as CC,
    config,
    dossier as DS_MOD,
    draft_provisional as DP,
    draft_stats as DSTATS,
    evidence_pack as EP,
    splash_economics as SE,
)
from sealed_lab.gui.color_commitment_panel import ColorCommitmentPanel  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Item 7: splash_economics per-fixer contrast (has_f - other_sp), exclude own beta, halves wording,
#         and explicit skipped-halves reason when a half has < 60 games.
# ---------------------------------------------------------------------------------------------

def _make_splash_fixture(n_decks: int = 240, *, general_splash_lift: float = 0.0, fixer_a_extra: float = 0.0, fixer_a_beta: float = 0.0):
    rng = np.random.default_rng(1234)
    cards = pl.DataFrame(
        dict(
            card_id=[0, 1, 2, 3, 4, 5, 6, 7],
            name=["Plains", "Island", "Swamp", "Good White", "Good Blue", "Splash Bomb", "Fixer A", "Fixer B"],
            is_land=[True, True, True, False, False, False, True, True],
            is_basic=[True, True, True, False, False, False, False, False],
            colors=["", "", "", "W", "U", "B", "", ""],
            pip_W=[0, 0, 0, 1, 0, 0, 0, 0],
            pip_U=[0, 0, 0, 0, 1, 0, 0, 0],
            pip_B=[0, 0, 0, 0, 0, 1, 0, 0],
            pip_R=[0, 0, 0, 0, 0, 0, 0, 0],
            pip_G=[0, 0, 0, 0, 0, 0, 0, 0],
            hybrid=[0, 0, 0, 0, 0, 0, 0, 0],
            oracle_text=[
                "{T}: Add {W}.",
                "{T}: Add {U}.",
                "{T}: Add {B}.",
                "Vanilla white creature.",
                "Vanilla blue creature.",
                "Black splash spell.",
                "{T}: Add {W} or {B}.",
                "{T}: Add {U} or {B}.",
            ],
            types=["Basic Land — Plains", "Basic Land — Island", "Basic Land — Swamp", "Creature", "Creature", "Creature", "Land", "Land"],
        )
    )
    beta_map = {3: 0.12, 4: -0.05, 5: 0.10, 6: fixer_a_beta, 7: 0.0}

    game_rows = []
    dc_rows = []
    for d in range(n_decks):
        did = f"ev_{d:04d}"
        dk = d + 1
        # Half no-splash, quarter splash with Fixer A, quarter splash with Fixer B
        is_sp = d >= n_decks // 2
        use_a = is_sp and (d % 2 == 0)
        use_b = is_sp and (d % 2 == 1)

        # Deck cards (40 cards total) with naturally varying non-splash deck quality
        n_good = int(rng.integers(4, 15))
        n_weak = 22 - n_good
        dc_rows.append((dk, 0, 8))
        dc_rows.append((dk, 1, 8))
        dc_rows.append((dk, 3, n_good))
        dc_rows.append((dk, 4, n_weak))
        if not is_sp:
            dc_rows.append((dk, 3, 1))
            dc_rows.append((dk, 4, 1))
        elif use_a:
            dc_rows.append((dk, 5, 1))
            dc_rows.append((dk, 6, 1))
        else:
            dc_rows.append((dk, 5, 1))
            dc_rows.append((dk, 7, 1))

        logit = 0.04 * (n_good - 9)
        if is_sp:
            logit += general_splash_lift
        if use_a:
            logit += fixer_a_extra
        p = 1.0 / (1.0 + math.exp(-logit))
        for g_i in range(4):
            game_rows.append(
                dict(
                    draft_id=did,
                    deck_key=dk,
                    main_colors="WU",
                    splash_colors="B" if is_sp else "",
                    won=bool(rng.random() < p),
                    on_play=bool(g_i % 2 == 0),
                    num_mulligans=0,
                    opp_num_mulligans=0,
                    opp_colors="BR",
                    skill=0.55,
                    event="Sealed",
                    game_number=1,
                    game_time=None,
                )
            )
    games = pl.DataFrame(game_rows)
    # Collapse duplicate (deck_key, card_id)
    deck_cards = (
        pl.DataFrame(dc_rows, schema=["deck_key", "card_id", "n"], orient="row")
        .group_by("deck_key", "card_id")
        .agg(pl.col("n").sum())
    )
    return cards, games, deck_cards, beta_map


def test_item7_fixer_contrast_ignores_general_splash_lift_and_excludes_own_beta():
    # Huge general splash lift (+1.2 logit), zero difference between Fixer A and Fixer B -> neither fixer should replicate!
    cards, games, deck_cards, beta_map = _make_splash_fixture(
        n_decks=320, general_splash_lift=1.2, fixer_a_extra=0.0, fixer_a_beta=0.8
    )
    res = SE.compute_from_tables(
        cards,
        games,
        deck_cards,
        beta_map,
        min_games=100,
        min_band_decks=10,
        min_fixer_decks=20,
        min_fixer_games=40,
        min_fixer_half_decks=8,
        min_fixer_half_games=15,
    )
    assert res["available"] is True
    assert res["overall_splash"]["effect_pp"] > 10.0  # general splash lift is huge
    assert res["fixer_cards"] == []                   # neither Fixer A nor Fixer B beats other splash decks!
    assert "split by event" in res["halves_note"].lower()
    assert "same players" in res["halves_note"].lower()

    # Now give Fixer A a strong true edge over Fixer B (+1.0 logit), EVEN WITH a huge beta on Fixer A
    # (which would have been absorbed into ns_quality if Fixer A's own beta weren't excluded!).
    cards2, games2, dc2, beta2 = _make_splash_fixture(
        n_decks=320, general_splash_lift=0.0, fixer_a_extra=1.0, fixer_a_beta=5.0
    )
    res2 = SE.compute_from_tables(
        cards2,
        games2,
        dc2,
        beta2,
        min_games=100,
        min_band_decks=10,
        min_fixer_decks=20,
        min_fixer_games=40,
        min_fixer_half_decks=8,
        min_fixer_half_games=15,
    )
    by_name = {f["name"]: f for f in res2["fixer_cards"]}
    assert "Fixer A" in by_name
    assert by_name["Fixer A"]["effect_pp"] > 5.0


def test_item7_halves_too_small_reports_explicit_skipped_reason():
    # Construct < 60 games in one half while still qualifying a candidate fixer under lowered thresholds
    cards, games, deck_cards, beta_map = _make_splash_fixture(n_decks=28, general_splash_lift=0.0, fixer_a_extra=0.5)
    # 28 decks * 4 games = 112 games total -> at least one half has < 60 games
    res = SE.compute_from_tables(
        cards,
        games,
        deck_cards,
        beta_map,
        min_games=50,
        min_band_decks=5,
        min_fixer_decks=2,
        min_fixer_games=4,
        min_fixer_half_decks=1,
        min_fixer_half_games=1,
    )
    assert res["available"] is True
    assert res["n_fixers_tested"] == 0
    assert res["fixer_halves_ran"] is False
    assert "fewer than 60 games" in res["fixer_halves_skipped_reason"]


# ---------------------------------------------------------------------------------------------
# Item 8: dossier._fit_arch_effects matches archetype_wins._regime_win_rates and _logit_ci
# ---------------------------------------------------------------------------------------------

def test_item8_dossier_wr_ci_matches_archetype_wins():
    rng = np.random.default_rng(77)
    n = 300
    arches = rng.choice(["WU", "BR", "RG"], size=n, p=[0.4, 0.35, 0.25])
    probs = np.where(arches == "WU", 0.62, np.where(arches == "BR", 0.48, 0.42))
    g = pl.DataFrame(
        dict(
            draft_id=[f"d{i // 3}" for i in range(n)],
            main_colors=arches.tolist(),
            splash_colors=["" for _ in range(n)],
            won=(rng.random(n) < probs).tolist(),
            on_play=[bool(i % 2) for i in range(n)],
            num_mulligans=[0 for _ in range(n)],
            opp_num_mulligans=[0 for _ in range(n)],
            opp_colors=["UB" for _ in range(n)],
            skill=rng.uniform(0.45, 0.65, size=n).tolist(),
            event=["Sealed" for _ in range(n)],
            game_number=[1 for _ in range(n)],
            game_time=[None for _ in range(n)],
        )
    )
    d_fit = DS_MOD._fit_arch_effects(g, arches, ["WU", "BR", "RG"])
    aw_fit = AW._regime_win_rates(g.with_columns(pl.Series("_arch", arches.tolist())), ["WU", "BR", "RG"], min_regime_games=1)

    for k in ("WU", "BR", "RG"):
        assert d_fit[k]["wr"] == pytest.approx(aw_fit[k]["wr"], abs=1e-9)
        assert d_fit[k]["wr_lo"] == pytest.approx(aw_fit[k]["lo"], abs=1e-9)
        assert d_fit[k]["wr_hi"] == pytest.approx(aw_fit[k]["hi"], abs=1e-9)
        assert 0.0 < d_fit[k]["wr_lo"] < d_fit[k]["wr"] < d_fit[k]["wr_hi"] < 1.0


# ---------------------------------------------------------------------------------------------
# Item 9: archetype_wins short-minus-long CI carries approximate independence label
# ---------------------------------------------------------------------------------------------

def test_item9_archetype_wins_labels_short_minus_long_approximate():
    rng = np.random.default_rng(9)
    n = 450
    turns = rng.choice([5, 6, 7, 11, 12, 13], size=n)
    df = pl.DataFrame(
        dict(
            gid=list(range(n)),
            draft_id=[f"d{i // 4}" for i in range(n)],
            game_number=[1] * n,
            game_time=[None] * n,
            on_play=[bool(i % 2) for i in range(n)],
            won=(rng.random(n) < 0.55).tolist(),
            num_turns=turns.tolist(),
            num_mulligans=[0] * n,
            opp_num_mulligans=[0] * n,
            main_colors=["WU" if i < 250 else "BR" for i in range(n)],
            opp_colors=["RG"] * n,
            skill=rng.uniform(0.45, 0.65, size=n).tolist(),
            turns_done=turns.tolist(),
        )
    )
    out = AW.compute_from_games(df, min_games=100, min_regime_games=20)
    assert "approximate" in out["short_minus_long_note"].lower()
    assert "independent" in out["short_minus_long_note"].lower()


# ---------------------------------------------------------------------------------------------
# Item 10: color_commitment observed wording + same-line caveat + skip early quality on provisional
# ---------------------------------------------------------------------------------------------

def test_item10_color_commitment_provisional_skips_early_quality_and_observed_wording():
    from PySide6.QtWidgets import QApplication, QLabel

    _app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(101)
    cards = pl.DataFrame(
        dict(
            card_id=list(range(10)),
            name=[f"Card {c}{k}" for c in ("W", "U", "B", "R", "G") for k in (1, 2)],
            mana_cost=[f"{{1}}{{{c}}}" for c in ("W", "U", "B", "R", "G") for _ in (1, 2)],
            colors=[c for c in ("W", "U", "B", "R", "G") for _ in (1, 2)],
            is_land=[False] * 10,
            is_basic=[False] * 10,
            beta_bo1=[0.08, -0.05] * 5,
        )
    )
    rows = []
    n_drafts = 120
    for d in range(n_drafts):
        did = f"dr_{d:03d}"
        early = d % 2 == 0
        # Give early-committing drafts higher win rate to trigger a non-neutral verdict
        wins = 5 if early else 2
        losses = 2 if early else 3
        tier = "1" if (d % 3 == 0) else "2"
        for pk in range(3):
            for pi in range(14):
                if early:
                    nm = f"Card W{tier}" if (pi % 2 == 0) else f"Card U{tier}"
                else:
                    cols = [f"Card W{tier}", f"Card U{tier}", f"Card B{tier}", f"Card R{tier}", f"Card G{tier}"]
                    nm = cols[(pk * 14 + pi) % 5]
                rows.append(
                    dict(
                        draft_id=did,
                        pack_number=pk,
                        pick_number=pi,
                        pick=nm,
                        event_match_wins=wins,
                        event_match_losses=losses,
                        user_game_win_rate_bucket=0.55 + float(rng.normal(0, 0.04)),
                        draft_time="2026-11-15 10:00:00",
                    )
                )
    picks = pl.DataFrame(rows)

    res_full = CC.compute_from_picks(picks, cards, min_contrast_drafts=40, provisional_model=False)
    res_prov = CC.compute_from_picks(picks, cards, min_contrast_drafts=40, provisional_model=True)

    assert res_full["contrast"]["quality_adjusted"] is True
    assert "full-game" in res_full["quality_adjustment_note"].lower()
    assert res_prov["contrast"]["quality_adjusted"] is False
    assert "skipped" in res_prov["quality_adjustment_note"].lower()
    assert "same drafts" in res_prov["quality_adjustment_note"].lower()
    assert res_prov["contrast"]["verdict"] == "higher win rate observed with early commitment"

    # GUI panel renders the new headline + "not a causal rule" on the SAME line, without "Verdict:"
    panel = ColorCommitmentPanel(res_prov)
    texts = [lbl.text() for lbl in panel.findChildren(QLabel)]
    headline_lines = [t for t in texts if "Higher win rate observed with early commitment" in t]
    assert headline_lines
    assert "not a causal rule" in headline_lines[0].lower()
    assert "Verdict:" not in headline_lines[0]
    panel.close()


# ---------------------------------------------------------------------------------------------
# Item 11: dossier section 4 heading + section 5 n_cards_tested sentence
# ---------------------------------------------------------------------------------------------

def test_item11_dossier_section4_heading_and_n_cards_tested():
    rng = np.random.default_rng(11)
    n_b = 80
    dids = np.array([f"e{i}" for i in range(n_b)])
    is_s = np.arange(n_b) < 40
    is_w = ~is_s
    metrics = dict(
        lands=np.full(n_b, 17.0),
        creatures=np.where(is_s, 15.0, 13.0),
        two_drops=np.full(n_b, 4.0),
        avg_mv=np.full(n_b, 3.1),
        splash=np.zeros(n_b),
    )
    import scipy.sparse as sp

    # 5 cards: 3 pass the 8%..96% frequency filter, 1 is 0%, 1 is 100%
    B = np.zeros((n_b, 5), dtype=float)
    B[:30, 0] = 1.0      # 37.5% -> tested
    B[10:40, 1] = 1.0    # 37.5% -> tested
    B[30:70, 2] = 1.0    # 50.0% -> tested
    B[:, 4] = 1.0        # 100%  -> excluded (>96%)
    wvl = DS_MOD.cluster_bootstrap_diff(
        dids, is_s, is_w, metrics, sp.csr_matrix(B), ["C0", "C1", "C2", "C3", "C4"], n_boot=60, seed=1
    )
    assert wvl["available"] is True
    assert wvl["n_cards_tested"] == 3

    html_cards = DS_MOD._render_cards(dict(code="WU", signature=[], core_cards=[], avoid_cards=[]))
    assert "4. Frequently played, clearly negative value" in html_cards
    assert "Overdrafted / avoid" not in html_cards

    html_wvl = DS_MOD._render_wvl(dict(win_vs_loss=wvl))
    assert "Tested <b>3</b> non-basic cards" in html_wvl


# ---------------------------------------------------------------------------------------------
# Item 12: evidence_pack uses "clear (Likely/Strong)", not "replicated", outside spectra
# ---------------------------------------------------------------------------------------------

def test_item12_evidence_pack_text_uses_clear_not_replicated_outside_spectra():
    pack = dict(
        set="TST",
        formats=["bo1"],
        facts={},
        noclear={},
        tables=dict(
            bo1=dict(
                spectra=[dict(code="WU", winner="Aggro", winner_cards=["Fast Two-Drop"])],
                cards=dict(
                    traps=[dict(name="Bad Card", group="W", play_rate_pct=42.0, value_pp=-2.5, badge="strong", fact_id=None)],
                    underrated=[],
                    overrated=[],
                    top_commons=[],
                    top_uncommons=[],
                ),
            ),
            draft_sleepers=dict(
                sleepers=[dict(name="Late Gem", rarity="common", ata=8.5, resid_pp=2.1, z=3.2)],
                overdrafted=[],
            ),
        ),
        card_context={},
    )
    txt = EP.format_text(pack)
    assert "Additional clear (Likely/Strong) cards (context only; no fact id):" in txt
    assert "Additional replicated clear cards" not in txt
    for line in txt.splitlines():
        if "replicated" in line.lower():
            assert "spectrum" in line.lower() or "spectra" in line.lower()


# ---------------------------------------------------------------------------------------------
# Item 13: draft_stats and draft_provisional share one core function and agree identically
# ---------------------------------------------------------------------------------------------

def test_item13_draft_stats_and_draft_provisional_agree_identically(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    from tests.test_draft_provisional import _register_pick_file, _synthetic_set_data, _write_model, _write_pick_csv

    cards, rows = _synthetic_set_data()
    # Add pick_number = 14 (15th pick in pack) to also verify tws_p10_14 agrees on pn >= 9
    rows.append(
        dict(
            draft_id="d000",
            draft_time="2026-11-16 10:10:00",
            pick_number=14,
            pick="Sleeper Common",
            pack=["Sleeper Common", "Kappa Common"],
        )
    )
    pick_path = _write_pick_csv(tmp_path / "raw" / "draft_data_public.UNI.PremierDraft.csv.gz", cards, rows)
    _register_pick_file("UNI", pick_path)
    _write_model("UNI", cards, is_provisional=False, with_draws=True)

    # Compare using identical eligibility thresholds (note draft_stats default min_takes=500, min_expo=2000;
    # here we test the shared core directly + end-to-end with matching thresholds)
    dp_res = DP.draft_provisional_insights("UNI", refresh=True, read_only=True, min_takes=20, min_exposure=1000.0)
    ds_agg = DSTATS.aggregate_pick_files([pick_path], pl.read_parquet(config.model_dir("UNI") / "cards.parquet"))
    cards_df = pl.read_parquet(config.model_dir("UNI") / "cards.parquet")
    fmt_vals = DSTATS._extract_model_values(cards_df, "bo1")
    halves = DSTATS.extract_draw_halves("UNI", cards_df, "bo1")
    ds_flags = DSTATS.compute_isotonic_flags(
        ds_agg["cards"], fmt_vals, halves, min_takes=20, min_expo=1000.0, min_resid_pp=DP.MIN_GAP_PP
    )

    dp_by_name = {c["name"]: c for c in dp_res["cards"]}
    ds_by_name = {c["name"]: c for c in ds_agg["cards"]}

    assert DP.MIN_GAP_PP == DSTATS.MIN_RESID_PP
    assert DP.MIN_TAKES == DSTATS.MIN_TAKES
    assert DP.MIN_EXPOSURE == DSTATS.MIN_EXPO

    dp_later = sorted(nm for nm, c in dp_by_name.items() if c["pick_flag"] == "later")
    ds_later = sorted(nm for nm, c in ds_flags.items() if c["pick_flag"] == "later")
    dp_earlier = sorted(nm for nm, c in dp_by_name.items() if c["pick_flag"] == "earlier")
    ds_earlier = sorted(nm for nm, c in ds_flags.items() if c["pick_flag"] == "earlier")
    assert dp_later == ds_later == ["Sleeper Common"]
    assert dp_earlier == ds_earlier == ["Overdrafted Common"]

    # tws_p10_14 matches identically even with pick_number == 14
    for nm in ds_by_name:
        assert dp_by_name[nm]["tws_p10_14"] == ds_by_name[nm]["tws_p10_14"]
