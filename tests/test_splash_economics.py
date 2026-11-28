"""Tests for Task 1.5: Splash economics by fixer count (pure computation, confounder control, split-half gating,
caching / bundling / read_only, and offscreen ReportTab rendering)."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from sealed_lab import api, bundled, config
from sealed_lab import splash_economics as se
from sealed_lab.gui import fake_api

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bundle_sets  # noqa: E402
import export_public  # noqa: E402


# ---------------------------------------------------------------------------------------------
# synthetic fixture builders
# ---------------------------------------------------------------------------------------------

def _make_card_table() -> tuple[pl.DataFrame, dict[int, float]]:
    """Small card table covering basics, main spells, a splashed bomb, and several fixer / non-fixer cards."""
    rows = [
        # Basics (0..4)
        dict(card_id=0, name="Plains", colors="W", mana_value=0.0, is_land=True, is_basic=True,
             types="Basic Land — Plains", oracle_text="{T}: Add {W}.", produces="W",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=1, name="Island", colors="U", mana_value=0.0, is_land=True, is_basic=True,
             types="Basic Land — Island", oracle_text="{T}: Add {U}.", produces="U",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=2, name="Mountain", colors="R", mana_value=0.0, is_land=True, is_basic=True,
             types="Basic Land — Mountain", oracle_text="{T}: Add {R}.", produces="R",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        # Main WU spells: weak filler vs strong main-color staple (10..13)
        dict(card_id=10, name="Weak White", colors="W", mana_value=2.0, is_land=False, is_basic=False,
             types="Creature — Soldier", oracle_text="", produces="",
             pip_W=1, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=11, name="Strong White", colors="W", mana_value=3.0, is_land=False, is_basic=False,
             types="Creature — Angel", oracle_text="Flying", produces="",
             pip_W=1, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=12, name="Weak Blue", colors="U", mana_value=2.0, is_land=False, is_basic=False,
             types="Creature — Wizard", oracle_text="", produces="",
             pip_W=0, pip_U=1, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=13, name="Strong Blue", colors="U", mana_value=3.0, is_land=False, is_basic=False,
             types="Creature — Drake", oracle_text="Flying", produces="",
             pip_W=0, pip_U=1, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        # Splashed red bomb (20) — huge beta, MUST be excluded from non-splash deck quality!
        dict(card_id=20, name="Splashed Dragon", colors="R", mana_value=5.0, is_land=False, is_basic=False,
             types="Creature — Dragon", oracle_text="Flying, haste", produces="",
             pip_W=0, pip_U=0, pip_B=0, pip_R=1, pip_G=0, hybrid=False),
        # Fixers (30..34)
        dict(card_id=30, name="Consistent Dual", colors="", mana_value=0.0, is_land=True, is_basic=False,
             types="Land", oracle_text="This land enters tapped.\n{T}: Add {W} or {R}.", produces="WR",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=31, name="Fluky Prism", colors="", mana_value=2.0, is_land=False, is_basic=False,
             types="Artifact", oracle_text="{T}: Add one mana of any color.", produces="WUBRG",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=32, name="Terramorphic Wilds", colors="", mana_value=0.0, is_land=True, is_basic=False,
             types="Land", oracle_text="{T}, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.",
             produces="", pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=33, name="Blue Treasure Spell", colors="U", mana_value=2.0, is_land=False, is_basic=False,
             types="Sorcery", oracle_text="Create a Treasure token.", produces="",
             pip_W=0, pip_U=1, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=34, name="Offcolor Red Treasure", colors="R", mana_value=3.0, is_land=False, is_basic=False,
             types="Sorcery", oracle_text="Create a Treasure token.", produces="",
             pip_W=0, pip_U=0, pip_B=0, pip_R=1, pip_G=0, hybrid=False),
        # Non-splash-fixing non-basic lands (35..36)
        dict(card_id=35, name="Main Only Dual", colors="", mana_value=0.0, is_land=True, is_basic=False,
             types="Land", oracle_text="This land enters tapped.\n{T}: Add {W} or {U}.", produces="WU",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
        dict(card_id=36, name="Mono Red Utility Land", colors="", mana_value=0.0, is_land=True, is_basic=False,
             types="Land", oracle_text="{T}: Add {R}.", produces="R",
             pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False),
    ]
    cards = pl.DataFrame(rows)
    betas = {
        0: 0.0, 1: 0.0, 2: 0.0,
        10: -0.04, 11: +0.08, 12: -0.04, 13: +0.08,
        20: +0.60,   # splashed bomb: huge beta, must be excluded from ns_quality!
        30: 0.01, 31: 0.01, 32: 0.01, 33: 0.01, 34: 0.01, 35: 0.01, 36: 0.01,
    }
    return cards, betas


def _generate_synthetic_dataset(seed: int = 1234):
    """Generate a confounded synthetic dataset with known ground-truth fixer-band effects and split-half fixer effects.

    Confounding:
      - Higher-skill pilots AND higher non-splash-quality decks splash MORE (especially in 0-2 fixers) AND win more.
      - True band effects (in logits; 1 logit = 25 pp):
          0-2 fixers: -0.24 (~ -6 pp)
          3 fixers:    0.00 (~  0 pp)
          4+ fixers:  +0.24 (~ +6 pp)
    Fixer cards (for split-half test):
      - Consistent Dual (cid 30): +0.28 logit in BOTH half 0 and half 1 -> MUST replicate & appear.
      - Fluky Prism (cid 31): +0.55 logit in half 0, -0.25 logit in half 1 (net positive full sample, opposite halves)
        -> MUST be excluded by split-half gate!
    """
    rng = np.random.default_rng(seed)
    cards, betas = _make_card_table()
    t0 = datetime(2026, 7, 1, 12, 0, 0)

    game_rows: list[dict] = []
    dc_rows: list[dict] = []
    deck_key = 100

    # 2,400 events (4 games each = 9,600 games) for crisp cluster-robust SEs
    for ev_i in range(2400):
        did = f"ev_{ev_i:05d}"
        half = se.event_half(did)
        dk = deck_key
        deck_key += 1

        # Main pair: WU
        main_pair = "WU"
        # Pilot skill and non-splash quality
        skill = float(np.clip(rng.normal(0.55, 0.06), 0.40, 0.72))
        strong_deck = bool(rng.random() < 0.5)

        # Strong confounding: skilled pilots & strong non-splash decks are much more likely to splash (incl. 0-2 fixers!)
        p_splash = float(expit(-0.3 + 8.0 * (skill - 0.55) + (1.2 if strong_deck else -0.8)))
        is_splash = bool(rng.random() < p_splash)

        # Build a 40-card deck
        n_strong = 14 if strong_deck else 4
        n_weak = 22 - n_strong
        if not is_splash:
            # 23 spells + 17 basics
            dc_map = {11: n_strong // 2, 13: n_strong - n_strong // 2, 10: (n_weak + 1) // 2, 12: n_weak + 1 - (n_weak + 1) // 2, 0: 9, 1: 8}
            splash_str = ""
            true_splash_logit = 0.0
        else:
            splash_str = "R"
            # Assign fixer configuration across 0-2, 3, 4+ fixers + individual fixer cards
            r_choice = rng.random()
            if r_choice < 0.36:
                # 0-2 fixers (1 Terramorphic Wilds + Mountain)
                dc_map = {11: n_strong // 2, 13: n_strong - n_strong // 2, 10: n_weak // 2, 12: n_weak - n_weak // 2,
                          20: 1, 32: 1, 0: 8, 1: 7, 2: 1}
                true_splash_logit = -0.32
            elif r_choice < 0.68:
                # 3 fixers: half use Fluky Prism (1 Fluky Prism + 2 Blue Treasure), half use 3 Blue Treasure
                if rng.random() < 0.55:
                    dc_map = {11: n_strong // 2, 13: n_strong - n_strong // 2, 10: max(n_weak - 3, 0) // 2,
                              12: max(n_weak - 3, 0) - max(n_weak - 3, 0) // 2,
                              20: 1, 31: 1, 33: 2, 0: 8, 1: 8, 2: 1}
                    # Fluky Prism: strongly positive in half 0, negative in half 1!
                    true_splash_logit = 0.55 if half == 0 else -0.25
                else:
                    dc_map = {11: n_strong // 2, 13: n_strong - n_strong // 2, 10: max(n_weak - 3, 0) // 2,
                              12: max(n_weak - 3, 0) - max(n_weak - 3, 0) // 2,
                              20: 1, 33: 3, 0: 8, 1: 8, 2: 1}
                    true_splash_logit = 0.0
            else:
                # 4+ fixers: use Consistent Dual (2 Consistent Dual + 2 Terramorphic Wilds) -> +0.32 in BOTH halves!
                dc_map = {11: n_strong // 2, 13: n_strong - n_strong // 2, 10: n_weak // 2, 12: n_weak - n_weak // 2,
                          20: 1, 30: 2, 32: 2, 0: 6, 1: 6, 2: 1}
                true_splash_logit = 0.32

        # True non-splash quality (excluding cid 20 splashed bomb and basics 0..2)
        ns_q = sum(n * betas[cid] for cid, n in dc_map.items() if cid not in (0, 1, 2, 20))
        for cid, n in dc_map.items():
            if n > 0:
                dc_rows.append(dict(deck_key=dk, card_id=cid, n=int(n)))

        # 4 games per event
        for g_i in range(4):
            on_play = bool(rng.random() < 0.5)
            # True win probability strongly driven by skill + non-splash deck quality + true splash/fixer effect
            logit = (
                -0.15
                + 10.0 * (skill - 0.55)
                + 1.6 * ns_q
                + (0.15 if on_play else 0.0)
                + true_splash_logit
            )
            won = bool(rng.random() < expit(logit))
            game_rows.append(
                dict(
                    fmt="bo3",
                    event="TradSealed",
                    draft_id=did,
                    deck_key=dk,
                    match_number=(g_i // 2) + 1,
                    game_number=(g_i % 2) + 1,
                    game_time=t0 + timedelta(hours=ev_i),
                    main_colors=main_pair,
                    splash_colors=splash_str,
                    on_play=on_play,
                    num_mulligans=0,
                    opp_num_mulligans=0,
                    opp_colors="BG",
                    num_turns=9,
                    won=won,
                    skill=skill,
                )
            )

    return cards, pl.DataFrame(game_rows), pl.DataFrame(dc_rows), betas


# ---------------------------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------------------------

def test_fixer_classification_and_non_splash_quality_excludes_splashed_bomb():
    """Verify `mana_sources` fixer rules and that splashed bombs are excluded from non-splash deck quality."""
    cards, betas = _make_card_table()
    lookup = se._build_card_lookup(cards)

    # WU main deck splashing R, WITH a Mountain basic
    main_mask = se.color_mask("WU")
    splash_mask = se.color_mask("R")
    basic_with_r = se.color_mask("WUR")
    basic_no_r = se.color_mask("WU")

    assert se._card_fixes_splash(lookup[30], main_mask, splash_mask, basic_with_r) is True   # WR dual
    assert se._card_fixes_splash(lookup[31], main_mask, splash_mask, basic_no_r) is True     # any-color rock
    assert se._card_fixes_splash(lookup[32], main_mask, splash_mask, basic_with_r) is True   # fetch + Mountain
    assert se._card_fixes_splash(lookup[32], main_mask, splash_mask, basic_no_r) is False    # fetch WITHOUT Mountain
    assert se._card_fixes_splash(lookup[33], main_mask, splash_mask, basic_no_r) is True     # in-color Blue treasure
    assert se._card_fixes_splash(lookup[34], main_mask, splash_mask, basic_with_r) is False  # off-color Red treasure
    assert se._card_fixes_splash(lookup[35], main_mask, splash_mask, basic_with_r) is False  # WU main-only dual
    assert se._card_fixes_splash(lookup[36], main_mask, splash_mask, basic_with_r) is False  # mono-R utility land
    assert se._card_fixes_splash(lookup[2], main_mask, splash_mask, basic_with_r) is False   # basic Mountain

    # Check _deck_features excludes Splashed Dragon (beta=+0.60) and basics from ns_quality
    t0 = datetime(2026, 7, 1)
    games = pl.DataFrame([
        dict(draft_id="d1", deck_key=1, main_colors="WU", splash_colors="R"),
        dict(draft_id="d2", deck_key=2, main_colors="WU", splash_colors=""),
    ])
    dc = pl.DataFrame([
        # Deck 1: 1 Strong White (+0.08), 1 Splashed Dragon (+0.60, EXCLUDED), 1 Consistent Dual (+0.01), 1 Mountain (basic, EXCLUDED)
        dict(deck_key=1, card_id=11, n=1),
        dict(deck_key=1, card_id=20, n=1),
        dict(deck_key=1, card_id=30, n=1),
        dict(deck_key=1, card_id=2, n=1),
        # Deck 2: 1 Strong White (+0.08), 1 Plains (basic, EXCLUDED)
        dict(deck_key=2, card_id=11, n=1),
        dict(deck_key=2, card_id=0, n=1),
    ])
    ddf, fdecks, _ = se._deck_features(games, dc, lookup, betas)
    row1 = ddf.filter(pl.col("deck_key") == 1).row(0, named=True)
    row2 = ddf.filter(pl.col("deck_key") == 2).row(0, named=True)
    assert row1["is_splash"] is True and row1["n_fixers"] == 1 and row1["band"] == "0_2"
    assert row1["ns_quality"] == pytest.approx(0.08 + 0.01)   # Splashed Dragon (+0.60) MUST NOT be included!
    assert row2["is_splash"] is False and row2["n_fixers"] == 0 and row2["band"] == "no_splash"
    assert row2["ns_quality"] == pytest.approx(0.08)
    assert 30 in fdecks and 1 in fdecks[30]


def test_compute_from_tables_confounder_control_bands_and_split_half_gating():
    """Confounder control recovers negative 0-2 / positive 4+ fixer bands despite skill+quality confounding;
    split-half gating includes Consistent Dual (agreeing halves) and excludes Fluky Prism (disagreeing halves)."""
    cards, games, dc, betas = _generate_synthetic_dataset(seed=2026)
    res = se.compute_from_tables(cards, games, dc, betas)

    assert res["available"] is True and res["too_few"] is False
    assert res["note"] == se.OBSERVED_NOTE
    by_band = {b["key"]: b for b in res["bands"]}
    assert list(by_band.keys()) == ["0_2", "3", "4_plus"]

    b02, b3, b4 = by_band["0_2"], by_band["3"], by_band["4_plus"]
    assert not b02["hidden"] and not b3["hidden"] and not b4["hidden"]

    # Raw win rate of 0-2 fixers is inflated by skill + non-splash quality confounding (higher than no-splash raw WR!),
    # while matched effect_pp properly recovers the true negative effect!
    assert b02["raw_wr"] > res["no_splash_raw_wr"] - 0.015
    assert b02["effect_pp"] < -2.0 and b02["badge"] in ("likely", "strong")
    assert b4["effect_pp"] > +2.0 and b4["badge"] in ("likely", "strong")
    assert b02["effect_pp"] < b3["effect_pp"] < b4["effect_pp"]
    assert b02["ci_lo"] < b02["effect_pp"] < b02["ci_hi"]

    # Split-half gating on individual fixer cards:
    # - Consistent Dual (+0.28 in BOTH halves) MUST be included with both halves > 0.
    # - Fluky Prism (+0.55 in half 0, -0.25 in half 1) MUST be excluded!
    fc_names = [f["name"] for f in res["fixer_cards"]]
    assert "Consistent Dual" in fc_names
    assert "Fluky Prism" not in fc_names
    cd_row = next(f for f in res["fixer_cards"] if f["name"] == "Consistent Dual")
    assert cd_row["effect_pp"] > 2.0 and cd_row["badge"] in ("likely", "strong")
    assert cd_row["halves_pp"][0] > 0.5 and cd_row["halves_pp"][1] > 0.5
    assert res["n_fixers_tested"] >= 2


def test_caching_read_only_write_dir_bundled_and_bundle_sets(tmp_path, monkeypatch):
    """Verify read_only makes zero writes, disk cache round-trips cleanly with zero absolute paths,
    write_dir leaves APP_HOME untouched, bundled cache serves without corpus, and bundle_sets precomputes it."""
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    sc = "SYN"
    cards, games, dc, betas = _generate_synthetic_dataset(seed=77)

    # Populate corpus + model in home
    cd = config.corpus_dir(sc)
    md = config.model_dir(sc)
    cd.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)

    cards.write_parquet(cd / "cards.parquet")
    games.write_parquet(cd / "games.parquet")
    dc.write_parquet(cd / "deck_cards.parquet")
    decks_df = games.select("deck_key").unique().with_columns(pl.lit(40).cast(pl.Int16).alias("n_cards"), pl.lit(17).cast(pl.Int16).alias("n_lands"))
    decks_df.write_parquet(cd / "decks.parquet")
    for extra in ("builds", "hands", "pools", "pool_audit"):
        pl.DataFrame({"x": [1]}).write_parquet(cd / f"{extra}.parquet")
    corpus_at = "2026-11-20T00:00:00+00:00"
    (cd / "manifest.json").write_text(
        json.dumps(dict(set=sc, built_at=corpus_at, files=[], audit=dict(n_games_by_fmt=dict(bo3=games.height)))),
        encoding="utf-8",
    )

    mcards = cards.with_columns(pl.Series("beta_bo3", [betas[int(c)] for c in cards["card_id"].to_list()], dtype=pl.Float64))
    mcards.write_parquet(md / "cards.parquet")
    built_at = "2026-11-21T00:00:00+00:00"
    (md / "meta.json").write_text(
        json.dumps(dict(set_code=sc, built_at=built_at, built_corpus_at=corpus_at, formats=["bo3"], source_files=[])),
        encoding="utf-8",
    )
    np.savez(md / "draws.npz", beta=np.arange(3.0))

    # 1. read_only=True computes and writes NOTHING
    r_ro = se.splash_economics(sc, "bo3", read_only=True)
    assert r_ro["available"] is True and r_ro["cached"] is False
    assert not se.cache_path(sc, "bo3").exists()

    # 2. write_dir writes ONLY into write_dir, leaving APP_HOME cache untouched
    wdir = tmp_path / "out_cache"
    r_wd = se.splash_economics(sc, "bo3", write_dir=wdir)
    assert r_wd["available"] is True
    assert (wdir / "splash_economics_bo3.json").is_file()
    assert not se.cache_path(sc, "bo3").exists()

    # Zero absolute paths / personal strings in the written JSON
    assert export_public.scan(["splash_economics_bo3.json"], root=wdir) == []

    # 3. Normal API call writes cache and second call returns cached=True
    r1 = api.splash_economics(sc, "bo3")
    assert r1["available"] is True and r1["cached"] is False
    assert se.cache_path(sc, "bo3").is_file()
    r2 = api.splash_economics(sc, "bo3")
    assert r2["available"] is True and r2["cached"] is True
    assert r2["bands"] == r1["bands"]

    # 4. Bundled ready-made set without corpus tables still serves cached splash_economics_bo3.json
    home_bundled = tmp_path / "home_bundled"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home_bundled))
    bcache = config.cache_dir(sc)
    bcache.mkdir(parents=True, exist_ok=True)
    (bcache / "splash_economics_bo3.json").write_text((wdir / "splash_economics_bo3.json").read_text(encoding="utf-8"), encoding="utf-8")
    r_bun = se.splash_economics(sc, "bo3")
    assert r_bun["available"] is True and r_bun["cached"] is True
    assert len(r_bun["bands"]) == 3

    # 5. bundle_sets precomputes splash_economics_bo3.json into dest/cache without touching APP_HOME cache
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    se.cache_path(sc, "bo3").unlink()
    assert not se.cache_path(sc, "bo3").exists()
    (home / "scryfall_sets.json").write_text(json.dumps(dict(fetched_at=time.time(), sets={sc: "2026-11-01"})), encoding="utf-8")
    (home / "sets" / sc / "registry.json").write_text(json.dumps(dict(version=1, files=[])), encoding="utf-8")
    # Remove draws.npz so bundle_sets skips model_scores (tested separately) while running splash_economics precompute
    (md / "draws.npz").unlink()
    bout = tmp_path / "bundle_out"
    bundle_sets.build(bout, [sc], 5, skip_written=True)
    assert "splash_economics_*.json" in bundled.CACHE_PATTERNS
    assert (bout / sc / "cache" / "splash_economics_bo3.json").is_file()
    assert not se.cache_path(sc, "bo3").exists()   # APP_HOME never touched!


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def test_gui_report_tab_splash_economics_section(qapp, tmp_path, monkeypatch):
    """Offscreen ReportTab renders Splash economics by fixer count (0-2, 3, 4+ fixers), split-half fixer table or plain note,
    observed-only disclaimer, and keeps the first 3 nav items unchanged."""
    from PySide6.QtWidgets import QApplication, QLabel
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.gui import workers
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
            SetStatus(set_code="TST", files=[], has_corpus=True, has_model=True, stale=False,
                      n_games={"bo1": 1000, "bo3": 2000}, formats=["bo1", "bo3"], built_at="2026-11-27")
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
                if tab._loaded_key == (sc, fmt) and not tab.task.running:
                    return
                time.sleep(0.01)
            raise AssertionError(f"timed out loading {sc} {fmt}; errors={errors[-1:]}")

        wait_loaded("TST", "bo3")

        # First 3 nav items MUST stay unchanged: Summary, Set at a glance, Color pairs
        nav_labels = [tab.nav.item(r).text() for r in range(tab.nav.count())]
        assert nav_labels[:3] == ["Summary", "Set at a glance", "Color pairs"]
        assert "splash_economics" in tab._secs

        ssec = tab._secs["splash_economics"]
        joined = " ".join(w.text() for w in ssec.findChildren(QLabel))
        assert "Splash economics by fixer count" in joined
        assert "0–2 fixers" in joined and "3 fixers" in joined and "4+ fixers" in joined
        assert "Scoured Crossroads" in joined
        assert se.OBSERVED_NOTE in joined

        # Verify plain-note fallback when zero individual fixer cards replicate across halves
        orig_se = fake_api.splash_economics

        def no_rep_se(sc: str, fmt: str = "bo3", refresh: bool = False):
            d = orig_se(sc, fmt, refresh=refresh)
            d["fixer_cards"] = []
            d["n_fixers_replicated"] = 0
            d["n_fixers_tested"] = 5
            return d

        monkeypatch.setattr(fake_api, "splash_economics", no_rep_se)
        tab.load(refresh=True)
        wait_loaded("TST", "bo3")
        ssec2 = tab._secs["splash_economics"]
        joined2 = " ".join(w.text() for w in ssec2.findChildren(QLabel))
        assert "None of the 5 fixer cards" in joined2
        assert se.OBSERVED_NOTE in joined2
    finally:
        tab.wait(3000)
        tab.close()
        QApplication.processEvents()
