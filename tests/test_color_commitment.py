"""Tests for Task 2.4: Pip-weighted color commitment curve per set (`sealed_lab.color_commitment`),
its portable cache / bundling, and the reusable Qt panel + ReportTab integration."""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, color_commitment as CC, config
from sealed_lab.gui import fake_api
from sealed_lab.ingest import registry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bundle_sets  # noqa: E402


# ---------------------------------------------------------------------------------------------
# helpers for synthetic cards & PremierDraft pick data
# ---------------------------------------------------------------------------------------------

def _make_cards_df(*, with_mana_cost: bool = True, with_betas: bool = True) -> pl.DataFrame:
    """Synthetic card table with mono-color, bomb, hybrid, colorless, and land cards."""
    rows = []
    cid = 0
    for col in "WUBRG":
        # Regular filler (1 colored pip, neutral beta = 0.0)
        rows.append(dict(card_id=cid, name=f"Filler_{col}", colors=col, mana_cost=f"{{1}}{{{col}}}",
                         is_land=False, is_basic=False, beta_bo1=0.0))
        cid += 1
        # Double-pip solid card (2 colored pips, moderate beta)
        rows.append(dict(card_id=cid, name=f"Double_{col}", colors=col, mana_cost=f"{{1}}{{{col}}}{{{col}}}",
                         is_land=False, is_basic=False, beta_bo1=0.02))
        cid += 1
        # Early bomb (1 colored pip, huge beta -> +7.4 pp per copy)
        rows.append(dict(card_id=cid, name=f"Bomb_{col}", colors=col, mana_cost=f"{{2}}{{{col}}}",
                         is_land=False, is_basic=False, beta_bo1=0.30))
        cid += 1
    # Hybrid, colorless, nonbasic land, basic land
    rows.append(dict(card_id=cid, name="Hybrid_UR", colors="UR", mana_cost="{U/R}", is_land=False, is_basic=False, beta_bo1=0.01))
    cid += 1
    rows.append(dict(card_id=cid, name="Colorless_Relic", colors="", mana_cost="{3}", is_land=False, is_basic=False, beta_bo1=-0.02))
    cid += 1
    rows.append(dict(card_id=cid, name="Tap_Dual", colors="", mana_cost="", is_land=True, is_basic=False, beta_bo1=0.0))
    cid += 1
    rows.append(dict(card_id=cid, name="Plains", colors="", mana_cost="", is_land=True, is_basic=True, beta_bo1=0.0))

    df = pl.DataFrame(rows)
    if not with_mana_cost:
        df = df.drop("mana_cost")
    if not with_betas:
        df = df.drop("beta_bo1")
    return df


def _draft_rows(
    draft_id: str,
    picks_42: list[str],
    wins: int,
    losses: int,
    skill: float | None = 0.55,
    draft_time: str = "2026-10-01 12:00:00",
    picks_per_pack: int = 14,
) -> list[dict]:
    out = []
    for idx, nm in enumerate(picks_42):
        out.append(
            dict(
                draft_id=draft_id,
                draft_time=draft_time,
                event_match_wins=float(wins),
                event_match_losses=float(losses),
                pack_number=float(idx // picks_per_pack),
                pick_number=float(idx % picks_per_pack),
                pick=nm,
                user_game_win_rate_bucket=skill,
            )
        )
    return out


def _write_pick_csv_gz(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        df.write_csv(fh)


# ---------------------------------------------------------------------------------------------
# 1. Pip parsing
# ---------------------------------------------------------------------------------------------

def test_pip_parsing_mana_cost_and_fallbacks():
    assert CC.parse_mana_cost_pips("{2}{W}{W}") == (2.0, 0.0, 0.0, 0.0, 0.0)
    assert CC.parse_mana_cost_pips("{U/R}") == (0.0, 0.5, 0.0, 0.5, 0.0)
    assert CC.parse_mana_cost_pips("{1}{W/U}{B}") == (0.5, 0.5, 1.0, 0.0, 0.0)
    assert CC.parse_mana_cost_pips("{3}") == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert CC.parse_mana_cost_pips("{X}{C}{S}") == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert CC.parse_mana_cost_pips("") == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert CC.parse_mana_cost_pips(None) == (0.0, 0.0, 0.0, 0.0, 0.0)

    # Lands and basics always contribute 0 colored pips regardless of colors/mana_cost
    assert CC.card_pip_vector(dict(is_land=True, is_basic=False, colors="WU", mana_cost="{W}{U}")) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert CC.card_pip_vector(dict(is_land=True, is_basic=True, colors="W", mana_cost="")) == (0.0, 0.0, 0.0, 0.0, 0.0)

    # Pre-parsed cards.parquet pip_W..pip_G + hybrid
    assert CC.card_pip_vector(dict(is_land=False, pip_W=0, pip_U=1, pip_B=0, pip_R=1, pip_G=0, hybrid=True)) == (0.0, 0.5, 0.0, 0.5, 0.0)
    assert CC.card_pip_vector(dict(is_land=False, pip_W=2, pip_U=0, pip_B=0, pip_R=0, pip_G=1, hybrid=False)) == (2.0, 0.0, 0.0, 0.0, 1.0)

    # Fallback to 1.0 per color in `colors` when neither `mana_cost` nor `pip_*` is present
    assert CC.card_pip_vector(dict(is_land=False, colors="BG")) == (0.0, 0.0, 1.0, 0.0, 1.0)
    assert CC.card_pip_vector(dict(is_land=False, colors="")) == (0.0, 0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------
# 2. Exact C(1..42) and L(1..42) reconstruction on synthetic drafts
# ---------------------------------------------------------------------------------------------

def test_files_without_the_first_pick_use_the_picks_from_p1p2_on():
    """17Lands' TLA, TMT and ECL files: pick 1 of pack 1 is missing from every draft (ECL: from all but one)."""
    cards = _make_cards_df(with_mana_cost=True, with_betas=True)
    decks = [["Filler_R", "Filler_G"] * 21, ["Filler_W", "Filler_U"] * 21, ["Filler_B"] * 7 + ["Filler_W"] * 35]
    rows = [r for i in range(90) for r in _draft_rows(f"d{i}", decks[i % 3], wins=i % 8, losses=3)]
    whole = CC.compute_from_picks(pl.DataFrame(rows), cards)
    lacking = [r for r in rows if r["pack_number"] or r["pick_number"]]
    for extra in ([], _draft_rows("whole", decks[0], wins=3, losses=3)):
        res = CC.compute_from_picks(pl.DataFrame(lacking + extra), cards)
        assert res["available"] and res["n_drafts"] == 90 + bool(extra) and res["n_picks"] == 41 and res["first_pick"] == 2
        assert [(c["pick"], c["label"]) for c in res["curve"]][:: 40] == [(2, "P1p2"), (42, "P3p14")]
        assert [c["label"] for c in res["checkpoints"]] == [c["label"] for c in whole["checkpoints"]]
        assert res["curve"][12]["label"] == "P1p14" and res["curve"][13]["label"] == "P2p1"
        assert set(res["contrasts"]) == {"P1p8", "P1p14"}
    assert whole["first_pick"] == 1 and whole["n_picks"] == 42
    # one draft without its first pick among whole ones: that one is left out, as before
    some = CC.compute_from_picks(pl.DataFrame(rows[1:]), cards)
    assert some["first_pick"] == 1 and some["n_drafts"] == 89


def test_a_saved_summary_from_a_handful_of_drafts_is_made_again(tmp_path):
    import json

    p = tmp_path / "c.json"
    d = dict(version=CC.COMMITMENT_VERSION, signature="s", available=True, n_drafts=1, n_total_drafts=99_290)
    p.write_text(json.dumps(d), encoding="utf-8")
    assert CC._read_cache(p, "s") is None and CC._read_cache(p, None) is not None        # (a ready-made set has no files to make it from)
    p.write_text(json.dumps(d | dict(layout=1)), encoding="utf-8")
    assert CC._read_cache(p, "s") is not None
    p.write_text(json.dumps(d | dict(n_drafts=99_000)), encoding="utf-8")
    assert CC._read_cache(p, "s") is not None


def test_commitment_curve_exact_values_on_synthetic_drafts():
    cards = _make_cards_df(with_mana_cost=True, with_betas=True)

    # Draft A: starts with colorless relic (P1p1 -> C(1)=NaN), then 5 equal-pip colors (P1p2..P1p6 -> C(6)=2/5=0.40),
    # then 36 picks of W & U (1 pip each) so final top-2 is W & U (19 W, 19 U, 1 B, 1 R, 1 G => total 41, C(42)=38/41)
    picks_a = (
        ["Colorless_Relic", "Filler_W", "Filler_U", "Filler_B", "Filler_R", "Filler_G"]
        + ["Filler_W", "Filler_U"] * 18
    )
    assert len(picks_a) == 42

    # Draft B: strictly locked in R & G from pick 1 (all 42 picks R or G -> C(t)=1.0 and L(t)=1.0 for all t=1..42)
    picks_b = ["Filler_R", "Filler_G"] * 21
    assert len(picks_b) == 42

    # Draft C: picks 2 B cards first (P1p1..2), then pivots to 40 W & U cards -> C(2)=1.0, L(2)=0.0, L(42)=C(42)=40/42
    picks_c = ["Filler_B", "Filler_B"] + ["Filler_W", "Filler_U"] * 20
    assert len(picks_c) == 42

    rows = (
        _draft_rows("dA", picks_a, wins=3, losses=3)
        + _draft_rows("dB", picks_b, wins=4, losses=3)
        + _draft_rows("dC", picks_c, wins=5, losses=3)
    )
    picks = pl.DataFrame(rows)
    res = CC.compute_from_picks(picks, cards, min_contrast_drafts=100)

    assert res["available"] is True
    assert res["n_drafts"] == 3 and res["n_picks"] == 42 and res["picks_per_pack"] == 14
    assert res["observed_note"] == CC.OBSERVED_NOTE
    curve = res["curve"]
    assert len(curve) == 42

    # Pick 1: dA has 0 colored pips (NaN), dB has C=1,L=1, dC has C=1,L=0 -> n_valid=2, c_mean=1.0, l_mean=0.5
    p1 = curve[0]
    assert p1["pick"] == 1 and p1["label"] == "P1p1" and p1["n_valid"] == 2
    assert p1["c_mean"] == pytest.approx(1.0)
    assert p1["l_mean"] == pytest.approx(0.5)

    # Pick 6: dA has 1 pip in each of W,U,B,R,G -> C=2/5=0.40, L=2/5=0.40
    #         dB has 3 R, 3 G -> C=1.0, L=1.0
    #         dC has 2 B, 2 W, 2 U -> top2=4/6=2/3, final pair (W,U)=4/6=2/3
    p6 = curve[5]
    assert p6["n_valid"] == 3
    assert p6["c_mean"] == pytest.approx((0.4 + 1.0 + 2.0 / 3.0) / 3.0)
    assert p6["l_mean"] == pytest.approx((0.4 + 1.0 + 2.0 / 3.0) / 3.0)

    # Pick 42: L(42) == C(42) for every draft
    p42 = curve[41]
    assert p42["pick"] == 42 and p42["label"] == "P3p14"
    expected_final = (38.0 / 41.0 + 1.0 + 40.0 / 42.0) / 3.0
    assert p42["c_mean"] == pytest.approx(expected_final)
    assert p42["l_mean"] == pytest.approx(expected_final)

    # Pack-by-pack checkpoints
    cp_labels = [c["label"] for c in res["checkpoints"]]
    assert cp_labels == ["P1p5", "P1p8", "P1p14", "P2p7", "P2p14", "P3p14"]


# ---------------------------------------------------------------------------------------------
# 3. Confounder control: early bombs + pilot skill must NOT create spurious "commit early"
# ---------------------------------------------------------------------------------------------

def test_confounder_control_eliminates_spurious_early_bomb_and_skill_effect():
    """Players who open bombs in picks 1-8 and higher-skill players naturally commit early and win more,
    even though commitment itself has ZERO true effect on win rate. Adjusted regression must recover
    ~0 effect and verdict 'no clear difference'."""
    rng = np.random.default_rng(42)
    cards = _make_cards_df(with_mana_cost=True, with_betas=True)
    n_drafts = 600
    rows: list[dict] = []

    for i in range(n_drafts):
        skill = float(rng.choice([0.45, 0.50, 0.55, 0.60, 0.65]))
        # Opened early on-color bombs (strongly correlated with BOTH committing early AND winning!)
        opened_bombs = bool(rng.random() < (0.20 + 1.5 * (skill - 0.45)))
        if opened_bombs:
            # High commitment at P1p8: 6 W/U bombs + 2 W/U fillers -> C(8) = 1.00, high early quality
            early_8 = ["Bomb_W", "Bomb_U", "Bomb_W", "Bomb_U", "Bomb_W", "Bomb_U", "Filler_W", "Filler_U"]
            early_q = (6 * 0.30 * CC.BETA_TO_PP) / 8.0
        else:
            # Stayed open across 4-5 colors with fillers -> C(8) = 0.50, low early quality
            early_8 = ["Filler_W", "Filler_U", "Filler_B", "Filler_R", "Filler_G", "Filler_W", "Filler_U", "Filler_B"]
            early_q = 0.0
        # Also include some unconfounded variation so early_quality and commitment are not 100% collinear
        if rng.random() < 0.25:
            # Swap commitment without changing bomb count
            if opened_bombs:
                early_8 = ["Bomb_W", "Bomb_U", "Bomb_B", "Bomb_R", "Bomb_G", "Bomb_W", "Filler_B", "Filler_R"]
            else:
                early_8 = ["Filler_W", "Filler_U"] * 4

        rest_34 = ["Filler_W", "Filler_U"] * 17
        picks_42 = early_8 + rest_34

        # TRUE DGP: win prob depends ONLY on pilot skill and early_quality — ZERO direct effect of C(8)!
        logit = -0.15 + 3.0 * (skill - 0.55) + 0.12 * (early_q - 2.0)
        p_win = 1.0 / (1.0 + np.exp(-logit))
        n_games = 6
        wins = int(rng.binomial(n_games, p_win))
        losses = n_games - wins
        wk = i % 4
        dt = f"2026-10-{1 + wk * 7:02d} 12:00:00"
        rows.extend(_draft_rows(f"conf_{i:04d}", picks_42, wins, losses, skill=skill, draft_time=dt))

    res = CC.compute_from_picks(pl.DataFrame(rows), cards)
    con = res["contrast"]
    assert con["available"] is True
    assert con["quality_adjusted"] is True and con["skill_adjusted"] is True and con["week_adjusted"] is True
    # Raw difference is heavily confounded (> +6 pp!)
    assert con["raw_diff_pp"] > 6.0
    # Adjusted difference collapses near 0 and is NOT called "commit early"!
    assert abs(con["commit_early_minus_stay_open_pp"]) < 3.0
    assert con["verdict"] == "no clear difference"


# ---------------------------------------------------------------------------------------------
# 4. True "stay open" and "commit early" recovery with split-half replication
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "true_sign,expected_verdict",
    [
        (-1.0, "higher win rate observed with staying open"),
        (1.0, "higher win rate observed with early commitment"),
    ],
)
def test_recovers_true_stay_open_and_commit_early_with_split_half(true_sign: float, expected_verdict: str):
    rng = np.random.default_rng(123 if true_sign < 0 else 456)
    cards = _make_cards_df(with_mana_cost=True, with_betas=True)
    n_drafts = 480
    rows: list[dict] = []

    for i in range(n_drafts):
        skill = float(rng.choice([0.48, 0.54, 0.60]))
        mode = i % 3  # 0 = stayed open, 1 = middle, 2 = committed early
        if mode == 0:
            early_8 = ["Filler_W", "Filler_U", "Filler_B", "Filler_R", "Filler_G", "Filler_W", "Filler_B", "Filler_R"]
            c8 = 4.0 / 8.0
        elif mode == 1:
            early_8 = ["Filler_W", "Filler_U", "Filler_W", "Filler_U", "Filler_W", "Filler_U", "Filler_B", "Filler_R"]
            c8 = 6.0 / 8.0
        else:
            early_8 = ["Filler_W", "Filler_U"] * 4
            c8 = 1.0
        picks_42 = early_8 + ["Filler_W", "Filler_U"] * 17

        # True causal effect of +0.50 commitment = true_sign * 0.45 logit (~11 pp)
        logit = 0.05 + 2.0 * (skill - 0.54) + true_sign * 0.90 * (c8 - 0.75)
        p_win = 1.0 / (1.0 + np.exp(-logit))
        wins = int(rng.binomial(6, p_win))
        losses = 6 - wins
        rows.extend(_draft_rows(f"sig_{i:04d}", picks_42, wins, losses, skill=skill))

    res = CC.compute_from_picks(pl.DataFrame(rows), cards)
    con = res["contrast"]
    assert con["available"] is True
    assert con["verdict"] == expected_verdict
    assert con["replicated"] is True
    assert con["badge"] in ("likely", "strong")
    assert con["commit_early_minus_stay_open_pp"] * true_sign > 5.0
    assert con["slope_pp_per_10pct"] * true_sign > 0.8
    assert all(h is not None and h * true_sign > 0 for h in con["halves_pp"])


# ---------------------------------------------------------------------------------------------
# 5. Caching, invalidation, write_dir, read_only, bundled serving, missing pick file
# ---------------------------------------------------------------------------------------------

def test_cache_invalidation_readonly_write_dir_and_bundled_serving(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    sc = "SYN"

    # Missing PremierDraft pick file -> available=False with clear message
    miss = api.color_commitment(sc)
    assert miss["available"] is False
    assert "No PremierDraft pick file" in miss["reason"] and sc in miss["reason"]
    assert miss["observed_note"] == CC.OBSERVED_NOTE

    # Set up model dir with cards.parquet + meta.json and a registered PremierDraft pick file
    mdir = config.model_dir(sc)
    mdir.mkdir(parents=True, exist_ok=True)
    cards = _make_cards_df(with_mana_cost=True, with_betas=True)
    cards.write_parquet(mdir / "cards.parquet")
    (mdir / "meta.json").write_text(json.dumps({"set_code": sc, "built_at": "2026-11-01T00:00:00Z", "formats": ["bo1"]}), encoding="utf-8")

    rows = []
    for i in range(80):
        early = ["Filler_W", "Filler_U"] * 4 if i % 2 == 0 else ["Filler_W", "Filler_U", "Filler_B", "Filler_R", "Filler_G", "Filler_W", "Filler_B", "Filler_R"]
        rows.extend(_draft_rows(f"d_{i:03d}", early + ["Filler_W", "Filler_U"] * 17, wins=3, losses=3, skill=0.55))
    pfile = tmp_path / "data" / f"draft_data_public.{sc}.PremierDraft.csv.gz"
    _write_pick_csv_gz(pfile, pl.DataFrame(rows))
    reg_path = config.set_dir(sc) / "registry.json"
    reg_path.write_text(
        json.dumps(
            dict(
                version=1,
                files=[
                    dict(
                        path=str(pfile),
                        kind="draft",
                        set_code=sc,
                        event="PremierDraft",
                        fmt="draft",
                        size=pfile.stat().st_size,
                        fingerprint="fp_pick_001",
                        mtime=1.0,
                    )
                ],
            )
        ),
        encoding="utf-8",
    )

    # read_only=True must NOT write to disk
    ro = CC.color_commitment(sc, read_only=True)
    assert ro["available"] is True and ro["n_drafts"] == 80
    assert not CC.cache_path(sc).exists()

    # write_dir writes ONLY to write_dir, never to APP_HOME
    wdir = tmp_path / "exported_model"
    wd = CC.color_commitment(sc, write_dir=wdir)
    assert wd["available"] is True
    assert (wdir / CC.CACHE_FILENAME).exists()
    assert not CC.cache_path(sc).exists()

    # Normal API call computes and caches at sets/<SET>/model/color_commitment.json with ZERO absolute paths
    res1 = api.color_commitment(sc)
    assert res1["available"] is True and CC.cache_path(sc).exists()
    raw_json = CC.cache_path(sc).read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_json and "draft_data_public" not in raw_json

    # Cache hit on second call (even if pick file reading is monkeypatched to fail)
    monkeypatch.setattr(CC, "read_pick_columns", lambda p: (_ for _ in ()).throw(AssertionError("should use cache")))
    res2 = api.color_commitment(sc)
    assert res2["n_drafts"] == 80 and res2["signature"] == res1["signature"]
    monkeypatch.undo()
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))

    # Changing model built_at invalidates the cache
    (mdir / "meta.json").write_text(json.dumps({"set_code": sc, "built_at": "2026-11-02T00:00:00Z", "formats": ["bo1"]}), encoding="utf-8")
    res3 = api.color_commitment(sc)
    assert res3["signature"] != res1["signature"]

    # Bundled ready-made serving: remove pick file and registry -> still serves precomputed model/color_commitment.json
    pfile.unlink()
    reg_path.write_text(json.dumps(dict(version=1, files=[])), encoding="utf-8")
    bundled_res = api.color_commitment(sc)
    assert bundled_res["available"] is True and bundled_res["n_drafts"] == 80


# ---------------------------------------------------------------------------------------------
# 6. bundle_sets precomputation (never writes to APP_HOME)
# ---------------------------------------------------------------------------------------------

def test_bundle_sets_precomputes_color_commitment_without_writing_to_app_home(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    sc = "AAA"
    sd = owner / "sets" / sc
    for sub in ("model", "corpus", "cache"):
        (sd / sub).mkdir(parents=True, exist_ok=True)

    built_at = "2026-11-01T00:00:00+00:00"
    corpus_at = "2026-10-31T00:00:00+00:00"
    fp_g = "fp_game_0001"
    fp_d = "fp_draft_0001"

    cards = _make_cards_df(with_mana_cost=True, with_betas=True)
    cards.write_parquet(sd / "model" / "cards.parquet")
    np.savez(sd / "model" / "draws.npz", beta=np.zeros(cards.height))
    (sd / "model" / "meta.json").write_text(
        json.dumps(dict(set_code=sc, built_at=built_at, formats=["bo3"], built_corpus_at=corpus_at, source_files=[f"game:{fp_g}"])),
        encoding="utf-8",
    )
    for t in ("cards", "games", "decks", "deck_cards", "builds", "hands", "pools", "pool_audit"):
        if t == "cards":
            cards.write_parquet(sd / "corpus" / "cards.parquet")
        else:
            pl.DataFrame({"table": [t]}).write_parquet(sd / "corpus" / f"{t}.parquet")
    (sd / "corpus" / "manifest.json").write_text(
        json.dumps(dict(set=sc, built_at=corpus_at, files=[dict(path="g.csv.gz", fingerprint=fp_g, kind="game", event="TradSealed", fmt="bo3", rows=5)],
                        audit=dict(n_games_by_fmt=dict(bo3=5)), warnings=[])),
        encoding="utf-8",
    )
    (sd / "cache" / "report_bo3.json").write_text(json.dumps(dict(stamp=f"{built_at}|v7", set_code=sc, fmt="bo3")), encoding="utf-8")

    # Write PremierDraft pick CSV outside owner home and register it
    rows = []
    for i in range(65):
        early = ["Filler_W", "Filler_U"] * 4 if i % 2 == 0 else ["Filler_W", "Filler_U", "Filler_B", "Filler_R", "Filler_G", "Filler_W", "Filler_B", "Filler_R"]
        rows.extend(_draft_rows(f"b_{i:03d}", early + ["Filler_W", "Filler_U"] * 17, wins=4 if i % 2 == 0 else 2, losses=3, skill=0.55))
    pick_csv = tmp_path / f"draft_data_public.{sc}.PremierDraft.csv.gz"
    _write_pick_csv_gz(pick_csv, pl.DataFrame(rows))

    (sd / "registry.json").write_text(
        json.dumps(
            dict(
                version=1,
                files=[
                    dict(path=str(tmp_path / "g.csv.gz"), kind="game", set_code=sc, event="TradSealed", fmt="bo3", size=1, fingerprint=fp_g, mtime=1.0),
                    dict(path=str(pick_csv), kind="draft", set_code=sc, event="PremierDraft", fmt="draft", size=pick_csv.stat().st_size, fingerprint=fp_d, mtime=1.0),
                ],
            )
        ),
        encoding="utf-8",
    )
    (owner / "scryfall_sets.json").write_text(json.dumps(dict(fetched_at=time.time(), sets={sc: "2026-10-01"})), encoding="utf-8")

    # Skip heavy deck_search.model_scores on minimal corpus
    import sealed_lab.deck_search as ds
    import sealed_lab.play_rates as pr
    monkeypatch.setattr(ds, "model_scores", lambda *a, **k: None)
    monkeypatch.setattr(pr, "play_rates_df", lambda *a, **k: pl.DataFrame())
    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))

    out = tmp_path / "bundle_out"
    bundle_sets.build(out, [sc], 5, skip_written=True)

    # Precomputed inside bundle dest/cache, NEVER written to APP_HOME
    bundled_cc = out / sc / "cache" / CC.CACHE_FILENAME
    assert bundled_cc.is_file()
    assert not (sd / "cache" / CC.CACHE_FILENAME).exists()
    assert not (sd / "model" / CC.CACHE_FILENAME).exists()
    payload = json.loads(bundled_cc.read_text(encoding="utf-8"))
    assert payload["available"] is True and payload["n_drafts"] == 65
    assert bundle_sets.scan_folder(out) == []


# ---------------------------------------------------------------------------------------------
# 7. Offscreen Qt GUI tests: ColorCommitmentPanel + ReportTab
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def test_gui_color_commitment_panel_standalone_and_paint(qapp):
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QLabel
    from sealed_lab.gui.color_commitment_panel import ColorCommitmentPanel, CommitmentCurveChart

    # Available data
    data = fake_api.color_commitment("TST")
    panel = ColorCommitmentPanel(data)
    panel.resize(620, 420)
    assert panel.chart is not None and isinstance(panel.chart, CommitmentCurveChart)

    # Offscreen paint into QPixmap exercises QPainter code path completely without crash
    pix = QPixmap(panel.chart.size())
    panel.chart.render(pix)
    assert not pix.isNull() and pix.width() > 0

    joined = " ".join(w.text() for w in panel.findChildren(QLabel))
    assert "12,400 complete PremierDraft drafts" in joined
    assert "Commit early vs stay open" in joined
    assert CC.OBSERVED_NOTE in joined
    low = joined.lower()
    assert "p-value" not in low and "confidence interval" not in low

    # Unavailable data (ECL / NOPK): clear message, no chart
    for code in ("ECL", "NOPK"):
        unavail = fake_api.color_commitment(code)
        assert unavail["available"] is False
        panel.set_data(unavail)
        assert panel.chart is None
        u_text = " ".join(w.text() for w in panel.findChildren(QLabel))
        assert "No PremierDraft pick file" in u_text and code in u_text


def test_gui_report_tab_embeds_color_commitment_and_preserves_nav(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QLabel
    from sealed_lab.gui import workers
    from sealed_lab.gui.color_commitment_panel import ColorCommitmentPanel, CommitmentCurveChart
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.types import SetStatus

    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    tab = ReportTab(fake_api)
    errors: list[str] = []
    tab.errorOccurred.connect(lambda short, tb: errors.append(tb or short))
    try:
        statuses = [
            SetStatus(
                set_code=sc,
                files=[],
                has_corpus=True,
                has_model=True,
                stale=False,
                n_games={"bo1": 1000, "bo3": 2000},
                formats=["bo1", "bo3"],
                built_at="2026-11-27",
            )
            for sc in ("TST", "ECL", "NOPK")
        ]
        tab.refresh_sets(statuses)
        tab.show()
        tab.select_set("TST")
        tab.fmt_bo3.click()
        tab.load()

        def wait_loaded(sc: str, fmt: str):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 30.0:
                QApplication.processEvents()
                if tab._loaded_key == (sc, fmt) and tab.settled():
                    return
                time.sleep(0.01)
            raise AssertionError(f"timed out loading {sc} {fmt}; errors={errors[-1:]}")

        wait_loaded("TST", "bo3")
        # First 4 nav items MUST stay untouched
        nav_labels = [tab.nav.item(i).text() for i in range(tab.nav.count())]
        assert nav_labels[:4] == ["Set at a glance", "Summary", "Color pairs", "Cards"]
        tab.set_mode("draft")                       # (Limited Lab: the Drafting sections show in Draft mode; Sealed nav checked above)
        wait_loaded("TST", "bo3")
        assert "commitment" in tab._secs

        csec = tab._secs["commitment"]
        assert csec.findChildren(ColorCommitmentPanel) and csec.findChildren(CommitmentCurveChart)
        joined = " ".join(w.text() for w in csec.findChildren(QLabel))
        assert CC.OBSERVED_NOTE in joined
        assert "Commit early vs stay open" in joined
        assert "p-value" not in joined.lower() and "confidence interval" not in joined.lower()

        # Unavailable sets: ECL and NOPK show clear plain message and no chart
        for code in ("ECL", "NOPK"):
            assert code in tab.statuses
            tab.select_set(code)
            wait_loaded(code, "bo3")
            csec = tab._secs["commitment"]
            assert not csec.findChildren(CommitmentCurveChart)
            txt = " ".join(w.text() for w in csec.findChildren(QLabel))
            assert "No PremierDraft pick file" in txt and code in txt
    finally:
        tab.wait(3000)
        tab.close()
        QApplication.processEvents()
