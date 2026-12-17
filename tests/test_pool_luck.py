"""Tests for Task DD: "Pool luck" in the Sealed report (out-of-fold pool strength, caching, ready-made sets,
and offscreen ReportTab rendering / theme parity / clipping on invented TST data)."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from sealed_lab import api, bundled, config
from sealed_lab import pool_luck as pl_mod
from sealed_lab.gui import clipcheck, fake_api

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bundle_sets  # noqa: E402
import export_public  # noqa: E402


# ---------------------------------------------------------------------------------------------
# synthetic TST fixture builders
# ---------------------------------------------------------------------------------------------

def _make_tst_cards() -> pl.DataFrame:
    """Small invented TST card table: 5 basics, 1 nonbasic land, 1 colorless spell, and 3 spells per color."""
    rows: list[dict] = []
    cid = 0
    for c, nm in (("W", "Plains"), ("U", "Island"), ("B", "Swamp"), ("R", "Mountain"), ("G", "Forest")):
        rows.append(dict(card_id=cid, name=nm, colors=c, mana_value=0.0, is_land=True, is_basic=True,
                         types=f"Basic Land — {nm}", oracle_text="", produces=c,
                         pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False))
        cid += 1
    rows.append(dict(card_id=cid, name="TST Dual", colors="", mana_value=0.0, is_land=True, is_basic=False,
                     types="Land", oracle_text="", produces="WU",
                     pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False))
    cid += 1
    rows.append(dict(card_id=cid, name="TST Relic", colors="", mana_value=2.0, is_land=False, is_basic=False,
                     types="Artifact", oracle_text="", produces="",
                     pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False))
    cid += 1
    for c in "WUBRG":
        for tier in ("Bomb", "Mid", "Filler"):
            rows.append(dict(card_id=cid, name=f"TST {c} {tier}", colors=c, mana_value=3.0,
                             is_land=False, is_basic=False, types="Creature", oracle_text="", produces="",
                             pip_W=int(c == "W"), pip_U=int(c == "U"), pip_B=int(c == "B"),
                             pip_R=int(c == "R"), pip_G=int(c == "G"), hybrid=False))
            cid += 1
    # Multi-color and canary cards
    rows.append(dict(card_id=cid, name="TST WU Gold", colors="WU", mana_value=3.0, is_land=False, is_basic=False,
                     types="Creature", oracle_text="", produces="",
                     pip_W=1, pip_U=1, pip_B=0, pip_R=0, pip_G=0, hybrid=False))
    cid += 1
    rows.append(dict(card_id=cid, name="TST FourColor", colors="WUBG", mana_value=4.0, is_land=False, is_basic=False,
                     types="Creature", oracle_text="", produces="",
                     pip_W=1, pip_U=1, pip_B=1, pip_R=0, pip_G=1, hybrid=False))
    cid += 1
    rows.append(dict(card_id=cid, name="TST Canary", colors="W", mana_value=2.0, is_land=False, is_basic=False,
                     types="Creature", oracle_text="", produces="",
                     pip_W=1, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False))
    return pl.DataFrame(rows)


def _generate_tst_corpus(
    n_events: int = 2100,
    *,
    games_per_event: int = 2,
    signal: float = 0.25,
    skill_signal: float = 5.0,
    frac_100: float = 0.65,
    include_bo1x: bool = True,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build synthetic TST tables (cards, games, decks, deck_cards, pools) with realistic schema."""
    rng = np.random.default_rng(seed)
    cards = _make_tst_cards()
    id_by_name = {r["name"]: int(r["card_id"]) for r in cards.iter_rows(named=True)}

    bombs = [id_by_name[f"TST {c} Bomb"] for c in "WUBRG"]
    mids = [id_by_name[f"TST {c} Mid"] for c in "WUBRG"]
    fillers = [id_by_name[f"TST {c} Filler"] for c in "WUBRG"]
    relic = id_by_name["TST Relic"]
    dual = id_by_name["TST Dual"]
    basics = [id_by_name[nm] for nm in ("Plains", "Island", "Swamp", "Mountain", "Forest")]

    t0 = datetime(2026, 7, 1, 12, 0, 0)
    game_rows: list[dict] = []
    deck_rows: list[dict] = []
    dc_rows: list[dict] = []
    pool_rows: list[dict] = []
    color_names = "WUBRG"

    for ev_i in range(n_events):
        did = f"tst_ev_{ev_i:05d}"
        dk = ev_i + 1
        c1, c2 = int(rng.integers(0, 5)), int(rng.integers(0, 5))
        if c2 == c1:
            c2 = (c1 + 1) % 5
        main_colors = "".join(sorted((color_names[c1], color_names[c2]), key=color_names.index))

        # Pool quality: 0..6 bombs across the player's main colors, rest mids/fillers + colorless + lands (84 cards total)
        n_bombs_c1 = int(rng.integers(0, 5))
        n_bombs_c2 = int(rng.integers(0, 5))
        n_mids_c1 = 6
        n_mids_c2 = 6
        n_fill_c1 = 12 - n_bombs_c1
        n_fill_c2 = 12 - n_bombs_c2
        pool_map: dict[int, int] = {
            bombs[c1]: n_bombs_c1,
            bombs[c2]: n_bombs_c2,
            mids[c1]: n_mids_c1,
            mids[c2]: n_mids_c2,
            fillers[c1]: n_fill_c1,
            fillers[c2]: n_fill_c2,
            relic: 2,
            dual: 2,
        }
        # Fill other 3 colors so pool has >= 70 cards total (84 cards)
        for oc in range(5):
            if oc not in (c1, c2):
                pool_map[fillers[oc]] = 10
                pool_map[mids[oc]] = 4
        for cid, cnt in pool_map.items():
            if cnt > 0:
                pool_rows.append(dict(draft_id=did, card_id=cid, n=int(cnt)))

        # Build 40-card deck from best cards in c1, c2 (23 spells + 17 basics)
        deck_map: dict[int, int] = {basics[c1]: 9, basics[c2]: 8}
        left = 23
        for cid, cnt in (
            (bombs[c1], n_bombs_c1),
            (bombs[c2], n_bombs_c2),
            (mids[c1], n_mids_c1),
            (mids[c2], n_mids_c2),
            (relic, 2),
            (fillers[c1], n_fill_c1),
            (fillers[c2], n_fill_c2),
        ):
            take = min(cnt, left)
            if take > 0:
                deck_map[cid] = deck_map.get(cid, 0) + take
                left -= take
        for cid, cnt in deck_map.items():
            dc_rows.append(dict(deck_key=dk, card_id=cid, n=int(cnt)))
        deck_rows.append(dict(deck_key=dk, n_cards=40, n_lands=17))

        skill = float(np.clip(rng.normal(0.55, 0.06), 0.38, 0.72))
        bucket = 100 if rng.random() < frac_100 else 25
        n_bombs_played = deck_map.get(bombs[c1], 0) + deck_map.get(bombs[c2], 0)
        n_fill_played = deck_map.get(fillers[c1], 0) + deck_map.get(fillers[c2], 0)

        for g_i in range(games_per_event):
            on_play = bool(rng.random() < 0.5)
            logit = (
                0.05
                + skill_signal * (skill - 0.55)
                + signal * (n_bombs_played - 4.0)
                - 0.5 * signal * (n_fill_played - 5.0)
                + (0.12 if on_play else 0.0)
            )
            won = bool(rng.random() < expit(logit))
            game_rows.append(
                dict(
                    fmt="bo1",
                    event="Sealed",
                    draft_id=did,
                    deck_key=dk,
                    match_number=g_i + 1,
                    game_number=1,
                    game_time=t0 + timedelta(minutes=10 * ev_i + g_i),
                    main_colors=main_colors,
                    splash_colors="",
                    on_play=on_play,
                    num_mulligans=0,
                    opp_num_mulligans=0,
                    opp_colors="BG",
                    num_turns=8,
                    won=won,
                    skill=skill,
                    n_games_bucket=bucket,
                )
            )

    # Optionally add Arena Direct / Qualifier (`bo1x`) rows that must NEVER be mixed into `fmt="bo1"`
    if include_bo1x:
        for j in range(120):
            did = f"tst_bo1x_{j:04d}"
            dk = n_events + j + 10
            deck_rows.append(dict(deck_key=dk, n_cards=40, n_lands=17))
            dc_rows.append(dict(deck_key=dk, card_id=bombs[0], n=23))
            dc_rows.append(dict(deck_key=dk, card_id=basics[0], n=17))
            pool_rows.append(dict(draft_id=did, card_id=bombs[0], n=80))
            game_rows.append(
                dict(
                    fmt="bo1x",
                    event="ArenaDirect_Sealed",
                    draft_id=did,
                    deck_key=dk,
                    match_number=1,
                    game_number=1,
                    game_time=t0 + timedelta(days=2, minutes=j),
                    main_colors="W",
                    splash_colors="",
                    on_play=True,
                    num_mulligans=0,
                    opp_num_mulligans=0,
                    opp_colors="WU",
                    num_turns=7,
                    won=False,
                    skill=0.55,
                    n_games_bucket=100,
                )
            )

    return (
        cards,
        pl.DataFrame(game_rows),
        pl.DataFrame(deck_rows),
        pl.DataFrame(dc_rows),
        pl.DataFrame(pool_rows),
    )


def _write_tst_home(
    home: Path,
    sc: str,
    cards: pl.DataFrame,
    games: pl.DataFrame,
    decks: pl.DataFrame,
    dc: pl.DataFrame,
    pools: pl.DataFrame,
    *,
    corpus_at: str = "2026-12-16T10:00:00+00:00",
    with_model: bool = True,
) -> None:
    cd = home / "sets" / sc / "corpus"
    cd.mkdir(parents=True, exist_ok=True)
    cards.write_parquet(cd / "cards.parquet")
    games.write_parquet(cd / "games.parquet")
    decks.write_parquet(cd / "decks.parquet")
    dc.write_parquet(cd / "deck_cards.parquet")
    pools.write_parquet(cd / "pools.parquet")
    for extra in ("builds", "hands", "pool_audit"):
        pl.DataFrame({"x": [1]}).write_parquet(cd / f"{extra}.parquet")
    (cd / "manifest.json").write_text(
        json.dumps(dict(set=sc, built_at=corpus_at, files=[], audit=dict(n_games_by_fmt=dict(bo1=games.filter(pl.col("fmt") == "bo1").height)))),
        encoding="utf-8",
    )
    if with_model:
        md = home / "sets" / sc / "model"
        md.mkdir(parents=True, exist_ok=True)
        mcards = cards.with_columns(pl.lit(0.0).alias("beta_bo1"))
        mcards.write_parquet(md / "cards.parquet")
        (md / "meta.json").write_text(
            json.dumps(dict(set_code=sc, built_at="2026-12-16T11:00:00+00:00", built_corpus_at=corpus_at, formats=["bo1"], source_files=[])),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------------------------
# DD3 unit tests
# ---------------------------------------------------------------------------------------------

def test_score_pools_by_hand_best_three_colors_23_limit_copies_lands_and_colorless():
    """Verify score_pools_with_points by hand: best 3 colors, 23-card limit with copies, lands excluded, colorless counted."""
    # Cards:
    # 0: Land with huge +999 pts -> MUST be excluded!
    # 1: Colorless spell (+3.0), 2 copies -> counted in every triad
    # 2: W spell (+5.0), 4 copies
    # 3: U spell (+4.0), 10 copies
    # 4: B spell (+2.5), 10 copies
    # 5: R spell (+6.0), 1 copy
    # 6: G spell (+1.0), 10 copies
    # 7: WU gold spell (+4.5), 2 copies -> fits any triad containing W and U
    # 8: WUBG 4-color spell (+50.0), 2 copies -> NEVER fits any 3-color triad!
    # 9: W negative spell (-2.0), 5 copies
    cols = ["", "", "W", "U", "B", "R", "G", "WU", "WUBG", "W"]
    spell = np.array([False, True, True, True, True, True, True, True, True, True], dtype=bool)
    pts = np.array([999.0, 3.0, 5.0, 4.0, 2.5, 6.0, 1.0, 4.5, 50.0, -2.0], dtype=float)

    # Pool 0: rich pool (>23 playable spells in best 3 colors WUR vs WUB)
    # Triad WUB playable spells sorted desc:
    #   4x W(+5.0)=20.0, 2x WU(+4.5)=9.0, 10x U(+4.0)=40.0, 2x Colorless(+3.0)=6.0 -> 18 cards so far (75.0)
    #   next 5 copies of B(+2.5) -> 5 * 2.5 = 12.5 => total 23 cards = 87.5! (remaining 5 copies of B and 5x W(-2) dropped)
    # Triad WUR playable spells sorted desc:
    #   1x R(+6.0)=6.0, 4x W(+5.0)=20.0, 2x WU(+4.5)=9.0, 10x U(+4.0)=40.0, 2x Colorless(+3.0)=6.0 -> 19 cards (81.0)
    #   next 4 copies of W(-2.0) -> -8.0 => total 23 cards = 73.0 < 87.5!
    pool0 = np.array([15, 2, 4, 10, 10, 1, 10, 2, 2, 5], dtype=np.int32)

    # Pool 1: sparse pool (<23 playable spells total): 1 land(+999), 2 colorless(+3), 1 R(+6), 2 WUBG(+50, excluded), 3 W(-2)
    # Best 3-color triad containing R and W (e.g. WUR): 1x R(+6) + 2x Colorless(+3) + 3x W(-2) = 6 + 6 - 6 = 6.0.
    # Wait: triad without W (e.g. UBR) avoids W(-2)! 1x R(+6) + 2x Colorless(+3) = 12.0!
    pool1 = np.array([10, 2, 0, 0, 0, 1, 0, 0, 2, 3], dtype=np.int32)

    P = np.vstack([pool0, pool1])
    scores = pl_mod.score_pools_with_points(P, pts, cols, spell, top_n=23)

    # Cross-check against direct brute-force enumeration of all 10 triads
    expected = []
    for row in P:
        best = -1e18
        for tri in combinations("WUBRG", 3):
            tri_set = set(tri)
            cards_in_tri = []
            for j, cnt in enumerate(row):
                if cnt > 0 and spell[j] and set(cols[j]).issubset(tri_set):
                    cards_in_tri.extend([pts[j]] * int(cnt))
            cards_in_tri.sort(reverse=True)
            best = max(best, float(sum(cards_in_tri[:23])))
        expected.append(best)

    assert expected == pytest.approx([87.5, 12.0])
    assert scores[0] == pytest.approx(87.5)
    assert scores[1] == pytest.approx(12.0)


def test_out_of_fold_pool_never_sees_its_own_fold_outcomes(monkeypatch):
    """Perturbing outcomes in fold 0 (or adding a fold-0-only canary card with 100% wins)
    must produce bit-for-bit identical fold-0 card points and fold-0 pool scores."""
    cards, games, decks, dc, pools = _generate_tst_corpus(
        n_events=300, games_per_event=2, signal=0.2, frac_100=0.0, include_bo1x=False, seed=42
    )
    canary_id = int(cards.filter(pl.col("name") == "TST Canary")["card_id"][0])

    # Identify all fold-0 draft_ids
    ev_ids = games["draft_id"].unique().sort().to_list()
    fold0_ids = {d for d in ev_ids if pl_mod.event_fold(d) == 0}
    assert len(fold0_ids) >= 40

    # Add TST Canary ONLY into fold-0 decks/pools and flip ALL fold-0 outcomes to 100% wins
    f0_decks = set(games.filter(pl.col("draft_id").is_in(list(fold0_ids)))["deck_key"].to_list())
    dc_poison = pl.concat([
        dc,
        pl.DataFrame([dict(deck_key=dk, card_id=canary_id, n=1) for dk in sorted(f0_decks)], schema=dc.schema),
    ])
    pools_base = pl.concat([
        pools,
        pl.DataFrame([dict(draft_id=d, card_id=canary_id, n=2) for d in sorted(fold0_ids)], schema=pools.schema),
    ])
    games_poison = games.with_columns(
        pl.when(pl.col("draft_id").is_in(list(fold0_ids))).then(pl.lit(True)).otherwise(pl.col("won")).alias("won")
    )

    orig_score = pl_mod.score_pools_with_points

    def run_and_capture(g_df, dc_df, p_df):
        captured: list[tuple[np.ndarray, np.ndarray]] = []

        def spy(P_fold, pts_fold, cols, spell, top_n=pl_mod.POOL_TOP_N):
            out = orig_score(P_fold, pts_fold, cols, spell, top_n=top_n)
            captured.append((pts_fold.copy(), out.copy()))
            return out

        monkeypatch.setattr(pl_mod, "score_pools_with_points", spy)
        pl_mod.compute_from_tables(cards, g_df, dc_df, p_df, min_events=100, min_skill_100_events=1000)
        return captured

    cap_base = run_and_capture(games, dc, pools_base)
    cap_poison = run_and_capture(games_poison, dc_poison, pools_base)
    assert len(cap_base) == 5 and len(cap_poison) == 5

    # Fold 0 card points and fold 0 pool scores MUST be bit-for-bit identical!
    pts0_base, sc0_base = cap_base[0]
    pts0_poison, sc0_poison = cap_poison[0]
    assert np.array_equal(pts0_base, pts0_poison), "fold 0 card points leaked fold 0 outcomes!"
    assert np.array_equal(sc0_base, sc0_poison), "fold 0 pool scores leaked fold 0 outcomes!"
    # Canary only appeared in fold 0 -> fold 0's points for Canary MUST be exactly 0.0
    assert pts0_poison[canary_id] == 0.0
    # Meanwhile fold 1 DID train on fold 0's poisoned wins, so fold 1's Canary points are strictly positive
    assert cap_poison[1][0][canary_id] > 0.0


def test_cuts_fifths_min_events_zero_range_no_100_and_bo1x_excluded(tmp_path, monkeypatch):
    """Verify >=2,000 events cutoff, bo1x exclusion, cuts & fifths, range including 0, and skill-100 omission."""
    # 1) Under 2,000 events -> unavailable with exact DD1 sentence
    cards, games_s, decks_s, dc_s, pools_s = _generate_tst_corpus(
        n_events=300, games_per_event=2, include_bo1x=True, seed=11
    )
    res_few = pl_mod.compute_from_tables(cards, games_s.filter(pl.col("fmt") == "bo1"), dc_s, pools_s)
    assert res_few["available"] is False and res_few["too_few"] is True
    assert res_few["n_events"] == 300
    assert res_few["reason"] == "Not enough Sealed events in this format to compare pools."

    # 2) >= 2,000 events with strong signal, 100+ players, and extra bo1x games (must be excluded by pool_luck()!)
    cards, games, decks, dc, pools = _generate_tst_corpus(
        n_events=2100, games_per_event=2, signal=0.32, skill_signal=6.0, frac_100=0.65, include_bo1x=True, seed=2026
    )
    home = tmp_path / "home_bo1x"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    _write_tst_home(home, "TST", cards, games, decks, dc, pools)
    res = pl_mod.pool_luck("TST", "bo1", read_only=True)
    assert res["available"] is True and res["too_few"] is False
    assert res["n_events"] == 2100, "bo1x Arena Direct/Qualifier events must not be mixed into bo1"
    assert res["n_games"] == 4200
    assert len(res["pool_cuts"]) == 4 and res["pool_cuts"] == sorted(res["pool_cuts"])
    assert len(res["fifths"]) == 5 and len(res["by_fifth"]) == 5
    assert [r["label"] for r in res["fifths"]] == list(pl_mod.FIFTH_LABELS)
    assert sum(r["n_games"] for r in res["fifths"]) == res["n_pool_games"]
    assert res["fifths"][4]["wr_pct"] > res["fifths"][0]["wr_pct"] + 2.0

    est, se = res["pool_top_bottom"]
    assert res["pool_top_bottom_lo"] == pytest.approx(est - 1.96 * se)
    assert res["pool_top_bottom_hi"] == pytest.approx(est + 1.96 * se)
    assert res["pool_top_bottom_lo"] > 0.0

    # Skill 100+ comparison present (>= 1,000 events)
    assert res["fifths_100"] is not None
    assert res["fifths_100"]["events"] >= 1000
    s_est, s_se = res["fifths_100"]["skill"]
    assert s_est > 5.0 and s_se > 0.0

    # 3) No 100+ players -> fifths_100 omitted (None)
    games_no100 = games.filter(pl.col("fmt") == "bo1").with_columns(pl.lit(25).alias("n_games_bucket"))
    res_no100 = pl_mod.compute_from_tables(cards, games_no100, dc, pools)
    assert res_no100["available"] is True
    assert res_no100["fifths_100"] is None

    # 4) Null signal -> 95% range includes 0
    cards_z, games_z, decks_z, dc_z, pools_z = _generate_tst_corpus(
        n_events=300, games_per_event=2, signal=0.0, skill_signal=0.0, frac_100=0.0, include_bo1x=False, seed=7
    )
    res_z = pl_mod.compute_from_tables(
        cards_z, games_z, dc_z, pools_z, min_events=200, min_skill_100_events=1000
    )
    assert res_z["available"] is True
    assert res_z["pool_top_bottom_lo"] <= 0.0 <= res_z["pool_top_bottom_hi"]
    from sealed_lab.gui.report_tab import ReportTab
    assert ReportTab._pool_luck_headline(res_z) == "No clear difference between good and weak pools in these games."


def test_cache_version_stamp_read_only_write_dir_ready_made_and_bundle_sets(tmp_path, monkeypatch):
    """Verify disk cache round-trip, old version/stamp rebuild, read_only, write_dir, ready-made set fallback,
    zero local paths, and bundle_sets precomputation."""
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    sc = "TST"
    cards, games, decks, dc, pools = _generate_tst_corpus(
        n_events=2050, games_per_event=2, signal=0.25, frac_100=0.60, include_bo1x=False, seed=99
    )
    _write_tst_home(home, sc, cards, games, decks, dc, pools, corpus_at="2026-12-16T10:00:00+00:00")

    # 1) read_only=True computes and writes nothing
    r_ro = pl_mod.pool_luck(sc, "bo1", read_only=True)
    assert r_ro["available"] is True and r_ro["cached"] is False
    assert not pl_mod.cache_path(sc, "bo1").exists()

    # 2) write_dir writes only into write_dir, with zero local paths
    wdir = tmp_path / "out_cache"
    r_wd = pl_mod.pool_luck(sc, "bo1", write_dir=wdir)
    assert r_wd["available"] is True
    assert (wdir / "pool_luck_bo1.json").is_file()
    assert not pl_mod.cache_path(sc, "bo1").exists()
    assert export_public.scan(["pool_luck_bo1.json"], root=wdir) == []

    # 3) Normal API call caches and second call reads cache
    r1 = api.pool_luck(sc, "bo1")
    assert r1["available"] is True and r1["cached"] is False
    cp = pl_mod.cache_path(sc, "bo1")
    assert cp.is_file()
    r2 = api.pool_luck(sc, "bo1")
    assert r2["available"] is True and r2["cached"] is True
    assert r2["pool_top_bottom"] == r1["pool_top_bottom"]

    # 4) Old cache version or wrong corpus stamp rebuilds cleanly
    old_doc = json.loads(cp.read_text(encoding="utf-8"))
    old_doc["version"] = 0
    old_doc["pool_top_bottom"] = [99.0, 0.1]
    cp.write_text(json.dumps(old_doc), encoding="utf-8")
    r_rebuilt = api.pool_luck(sc, "bo1")
    assert r_rebuilt["cached"] is False
    assert r_rebuilt["pool_top_bottom"] == pytest.approx(r1["pool_top_bottom"])

    bad_stamp = json.loads(cp.read_text(encoding="utf-8"))
    bad_stamp["stamp"] = "stale|c1999-01-01|v1|bo1"
    cp.write_text(json.dumps(bad_stamp), encoding="utf-8")
    r_rebuilt2 = api.pool_luck(sc, "bo1")
    assert r_rebuilt2["cached"] is False
    assert r_rebuilt2["stamp"] == r1["stamp"]

    # 5) Ready-made set WITHOUT cache file: returns plain one-sentence response, NEVER an error
    home_rm = tmp_path / "home_ready_made"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home_rm))
    (home_rm / "sets" / sc).mkdir(parents=True, exist_ok=True)
    (home_rm / "sets" / sc / "bundled.json").write_text(json.dumps(dict(set_code=sc, formats=["bo1"])), encoding="utf-8")
    r_rm_miss = api.pool_luck(sc, "bo1")
    assert r_rm_miss["available"] is False and r_rm_miss["cached"] is False
    assert r_rm_miss["reason"] == "Pool luck data is not included in this ready-made set yet."

    # 6) Ready-made set WITH cache/pool_luck_bo1.json serves cached result with zero corpus
    bcache = config.cache_dir(sc)
    bcache.mkdir(parents=True, exist_ok=True)
    (bcache / "pool_luck_bo1.json").write_text((wdir / "pool_luck_bo1.json").read_text(encoding="utf-8"), encoding="utf-8")
    r_rm_ok = api.pool_luck(sc, "bo1")
    assert r_rm_ok["available"] is True and r_rm_ok["cached"] is True
    assert r_rm_ok["pool_top_bottom"] == pytest.approx(r1["pool_top_bottom"])

    # 7) bundled.CACHE_PATTERNS and bundle_sets precomputation
    assert "pool_luck_*.json" in bundled.CACHE_PATTERNS
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    cp.unlink()
    assert not cp.exists()
    (home / "scryfall_sets.json").write_text(json.dumps(dict(fetched_at=time.time(), sets={sc: "2026-11-01"})), encoding="utf-8")
    (home / "sets" / sc / "registry.json").write_text(json.dumps(dict(version=1, files=[])), encoding="utf-8")
    bout = tmp_path / "bundle_out"
    bundle_sets.build(bout, [sc], 5, skip_written=True)
    assert (bout / sc / "cache" / "pool_luck_bo1.json").is_file()
    assert not cp.exists(), "bundle_sets must not touch APP_HOME cache"


# ---------------------------------------------------------------------------------------------
# DD3 GUI tests: section order, wording, bars, forbidden items, theme switch, 1024x700 @ 1.0x & 1.25x
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    if os.path.isdir(r"C:\Windows\Fonts"):
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def _wait_report(qapp, tab, sc: str, fmt: str, timeout: float = 20.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if tab._loaded_key == (sc, fmt) and not tab.task.running:
            qapp.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out loading {sc} {fmt}")


def test_gui_pool_luck_section_order_wording_variants_and_forbidden_content(qapp, tmp_path, monkeypatch):
    """Verify ReportTab Pool luck placement before Splash economics, exact wording across variants,
    5 rows + bars, skill comparison presence/omission, and absence of forbidden claims."""
    from PySide6.QtWidgets import QLabel
    from sealed_lab.gui import workers
    from sealed_lab.gui.report_tab import ReportTab, WinRateBar

    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    tab = ReportTab(fake_api)
    try:
        tab.show()
        tab.refresh_sets(fake_api.list_sets())
        tab.select_set("TST")
        _wait_report(qapp, tab, "TST", "bo1")

        # Section key and exact order: directly before splash_economics in Sealed mode, absent in Draft mode
        keys = list(tab._secs.keys())
        assert "pool_luck" in keys and "splash_economics" in keys
        assert keys.index("pool_luck") + 1 == keys.index("splash_economics"), keys

        sec = tab._secs["pool_luck"]
        txt = " ".join(lab.text() for lab in sec.findChildren(QLabel))
        assert "Pool luck" in txt
        assert (
            "The best 20% of pools win about 5 points more than the worst 20%, "
            "with equally skilled players (likely between 4 and 6)."
        ) in txt
        for lbl in pl_mod.FIFTH_LABELS:
            assert lbl in txt
        assert len(sec.findChildren(WinRateBar)) == 5
        assert (
            "For comparison: among players with 100 or more games, "
            "the best 20% of players win about 17 points more than the weakest 20%."
        ) in txt
        assert (
            "A pool's strength is the value of its best 23 cards in its best three colors, "
            "measured on other players' games. A player's skill level includes these same games, "
            "so the skill number is probably a little too big."
        ) in txt
        assert "The rows are plain win rates of each fifth; the first line compares players of equal skill, so its number is smaller." in txt
        # Forbidden elements must never appear
        low = txt.lower()
        assert "2 to 3 times" not in low
        assert "break-even" not in low and "breakeven" not in low
        assert "splash cost" not in low

        # Draft mode hides Pool luck
        tab.set_mode("draft")
        assert "pool_luck" not in tab._secs
        tab.set_mode("sealed")
        assert "pool_luck" in tab._secs

        # Bo3 in fake_api omits fifths_100 -> skill comparison line MUST be omitted
        tab.fmt_bo3.click()
        _wait_report(qapp, tab, "TST", "bo3")
        txt_bo3 = " ".join(lab.text() for lab in tab._secs["pool_luck"].findChildren(QLabel))
        assert "For comparison:" not in txt_bo3
        assert "100 or more games" not in txt_bo3

        # Variant: range including 0 -> exact "No clear difference..." sentence
        orig_pl = fake_api.pool_luck

        def zero_range_pl(sc: str, fmt: str = "bo1", refresh: bool = False):
            d = orig_pl(sc, fmt, refresh=refresh)
            d["pool_top_bottom"] = [0.40, 0.90]
            d["pool_top_bottom_lo"] = 0.40 - 1.96 * 0.90
            d["pool_top_bottom_hi"] = 0.40 + 1.96 * 0.90
            return d

        monkeypatch.setattr(fake_api, "pool_luck", zero_range_pl)
        tab.fmt_bo1.click()
        tab.load(refresh=True)
        _wait_report(qapp, tab, "TST", "bo1")
        txt_zero = " ".join(lab.text() for lab in tab._secs["pool_luck"].findChildren(QLabel))
        assert "No clear difference between good and weak pools in these games." in txt_zero

        # Variant: unavailable (< 2,000 events) -> single plain sentence, no error
        def few_pl(sc: str, fmt: str = "bo1", refresh: bool = False):
            return dict(
                available=False,
                too_few=True,
                reason="Not enough Sealed events in this format to compare pools.",
                n_games=800,
                n_events=400,
            )

        monkeypatch.setattr(fake_api, "pool_luck", few_pl)
        tab.load(refresh=True)
        _wait_report(qapp, tab, "TST", "bo1")
        txt_few = " ".join(lab.text() for lab in tab._secs["pool_luck"].findChildren(QLabel))
        assert "Not enough Sealed events in this format to compare pools." in txt_few
        assert len(tab._secs["pool_luck"].findChildren(WinRateBar)) == 0
    finally:
        tab.wait(3000)
        tab.close()
        qapp.processEvents()


def test_gui_pool_luck_theme_switch_and_no_clipping_1024x700_1x_125x(qapp, tmp_path, monkeypatch):
    """At 1024x700 at 1.0x and 1.25x in Day and Night: 0 clipping in Pool luck and exact Day->Night visual parity."""
    from sealed_lab.gui import widgets as W, workers
    from sealed_lab.gui.report_tab import ReportTab

    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings_clip.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    orig_font = qapp.font()
    try:
        for scale in (1.0, 1.25):
            f = orig_font
            if scale != 1.0:
                f = W.sized_font(orig_font, 0)
                pt = orig_font.pointSizeF() if orig_font.pointSizeF() > 0 else 9.0
                f.setPointSizeF(pt * scale)
            qapp.setFont(f)
            W.apply_theme(qapp, "light")

            tab = ReportTab(fake_api)
            tab.resize(1024, 700)
            tab.show()
            tab.refresh_sets(fake_api.list_sets())
            tab.select_set("TST")
            _wait_report(qapp, tab, "TST", "bo1")
            sec = tab._secs["pool_luck"]
            tab.scroll.verticalScrollBar().setValue(sec.y())
            for _ in range(5):
                qapp.processEvents()
                time.sleep(0.01)

            assert clipcheck.audit(sec) == [], f"Clipping at {scale}x Day: {clipcheck.audit(sec)}"

            # Switch Day -> Night live
            W.apply_theme(qapp, "dark")
            for _ in range(5):
                qapp.processEvents()
                time.sleep(0.01)
            assert clipcheck.audit(sec) == [], f"Clipping at {scale}x Night: {clipcheck.audit(sec)}"

            if scale == 1.0:
                img_switched = sec.grab().toImage()
                tab2 = ReportTab(fake_api)
                tab2.resize(1024, 700)
                tab2.show()
                tab2.refresh_sets(fake_api.list_sets())
                tab2.select_set("TST")
                _wait_report(qapp, tab2, "TST", "bo1")
                sec2 = tab2._secs["pool_luck"]
                tab2.scroll.verticalScrollBar().setValue(sec2.y())
                for _ in range(5):
                    qapp.processEvents()
                    time.sleep(0.01)
                img_direct = sec2.grab().toImage()
                assert img_switched == img_direct, "Day->Night switch on Pool luck section diverged from opening in Night"
                tab2.wait(3000)
                tab2.close()

            tab.wait(3000)
            tab.close()
            qapp.processEvents()
    finally:
        qapp.setFont(orig_font)
        W.apply_theme(qapp, "light")
