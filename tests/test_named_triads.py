"""Task 1.4: Named 3-color groups instead of one "tri" bucket + observed `splash_fixed` lens."""
from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest

from sealed_lab import export_html, report as R, report_facts as RF
from sealed_lab.model import mana_sources as MS


# --------------------------------------------------------------------------- helpers & canonical triad naming

def test_named_triad_helpers_and_backwards_compat():
    assert len(R.TRIADS) == 10
    assert set(R.TRIADS) == {"WUB", "WUR", "WUG", "WBR", "WBG", "WRG", "UBR", "UBG", "URG", "BRG"}
    # canonical WUBRG order regardless of input permutation
    assert R.color_group("URW") == "WUR"
    assert R.color_group("BGU") == "UBG"
    assert R.color_group("RWB") == "WBR"
    assert R.color_group("GUR") == "URG"
    assert R.color_group("GWU") == "WUG"
    assert R.color_group("RGW") == "WRG"
    assert R.color_group("WUB") == "WUB"
    assert R.color_group("WU") == "WU"
    assert R.color_group("G") == "mono"
    assert R.color_group("WUBG") == "other"
    assert R.color_group("WUBRG") == "other"
    assert R.color_group("") is None and R.color_group(None) is None

    # plain readable names matching COLOR_NAMES
    assert R.group_label("WUB") == "White-Blue-Black"
    assert R.group_label("URG") == "Blue-Red-Green"
    assert R.group_label("other") == "Other 3+ color"

    # backwards compatibility for callers of pair_group / group_label("tri")
    assert R.pair_group("WUB") == "tri"
    assert R.pair_group("WUBRG") == "tri"
    assert R.group_label("tri").startswith("Three")


# --------------------------------------------------------------------------- mana_sources fixer detection

def test_mana_sources_fixer_detection():
    cards = pl.DataFrame([
        # fixers
        dict(card_id=1, name="Tapped Dual", types="Land", oracle_text="This land enters tapped.\n{T}: Add {W} or {U}.",
             produces="WU", is_land=True, is_basic=False, mana_value=0.0),
        dict(card_id=2, name="Tri Land", types="Land", oracle_text="This land enters tapped.\n{T}: Add {W}, {U}, or {B}.",
             produces="WUB", is_land=True, is_basic=False, mana_value=0.0),
        dict(card_id=3, name="Evolving Fetch", types="Land",
             oracle_text="{T}, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.",
             produces="", is_land=True, is_basic=False, mana_value=0.0),
        dict(card_id=4, name="Land Searcher", types="Sorcery",
             oracle_text="Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.",
             produces="", is_land=False, is_basic=False, mana_value=2.0),
        dict(card_id=5, name="Basic Cycler", types="Creature — Giant",
             oracle_text="Basic landcycling {2}",
             produces="", is_land=False, is_basic=False, mana_value=6.0),
        dict(card_id=6, name="Treasure Spell", types="Instant",
             oracle_text="Draw two cards and create two Treasure tokens.",
             produces="", is_land=False, is_basic=False, mana_value=4.0),
        dict(card_id=7, name="Rainbow Dork", types="Creature — Elf Druid",
             oracle_text="{T}: Add one mana of any color.",
             produces="WUBRG", is_land=False, is_basic=False, mana_value=2.0),
        dict(card_id=8, name="Verge Dual", types="Land",
             oracle_text="{T}: Add {W}.\n{T}: Add {U}. Activate only if you control a Plains or an Island.",
             produces="WU", is_land=True, is_basic=False, mana_value=0.0),
        # non-fixers
        dict(card_id=10, name="Forest", types="Basic Land — Forest", oracle_text="({T}: Add {G}.)",
             produces="G", is_land=True, is_basic=True, mana_value=0.0),
        dict(card_id=11, name="Utility Land", types="Land", oracle_text="{T}: Add {C}.",
             produces="C", is_land=True, is_basic=False, mana_value=0.0),
        dict(card_id=12, name="Mono Dork", types="Creature — Elf", oracle_text="{T}: Add {G}.",
             produces="G", is_land=False, is_basic=False, mana_value=1.0),
        dict(card_id=13, name="Vanilla Bear", types="Creature — Bear", oracle_text="",
             produces="", is_land=False, is_basic=False, mana_value=2.0),
        dict(card_id=14, name="Mono Land", types="Land", oracle_text="{T}: Add {R}.",
             produces="R", is_land=True, is_basic=False, mana_value=0.0),
    ])
    fixers = R.fixer_card_ids(cards)
    assert fixers == {1, 2, 3, 4, 5, 6, 7, 8}
    assert not (fixers & {10, 11, 12, 13, 14})
    assert R.is_fixer_source(None) is False
    assert R.is_fixer_source(MS.LAND_NONE) is False


def test_splash_fixed_group_classification():
    # 2 colors without splash -> two_color
    assert R.splash_fixed_group("WU", "", 0) == "two_color"
    assert R.splash_fixed_group("WU", "", 3) == "two_color"
    assert R.splash_fixed_group("WU", "W", 0) == "two_color"      # splash color already in main
    # 2 colors + splash -> splash_fixed
    assert R.splash_fixed_group("WU", "R", 0) == "splash_fixed"
    assert R.splash_fixed_group("WU", "RB", 2) == "splash_fixed"
    # 3 colors with >= 1 fixer -> splash_fixed; 0 fixers -> unfixed_tri
    assert R.splash_fixed_group("WUB", "", 1) == "splash_fixed"
    assert R.splash_fixed_group("GUR", "", 4) == "splash_fixed"
    assert R.splash_fixed_group("WUB", "", 0) == "unfixed_tri"
    assert R.splash_fixed_group("WUB", "R", 0) == "unfixed_tri"
    # 4+ colors
    assert R.splash_fixed_group("WUBG", "", 2) == "four_plus"
    assert R.splash_fixed_group("WUBG", "", 0) == "unfixed_tri"
    # mono / empty
    assert R.splash_fixed_group("W", "", 0) == "mono"
    assert R.splash_fixed_group("", "", 0) is None


# --------------------------------------------------------------------------- synthetic games: named triads & splash_fixed regression

def _synthetic_games_and_fixers(seed: int = 42) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Synthetic Sealed games with pilot skill confounder, named triads of varying sizes, small triads/4c remainder,
    and fixed vs unfixed 3c decks."""
    rng = np.random.default_rng(seed)
    # (main_colors, splash_colors, n_decks, games_per_deck, n_fixers, true_logit_shift, skill_bias)
    specs = [
        ("WU", "", 240, 4, 1, +0.05, 0.0),
        ("BG", "", 220, 4, 1, -0.05, 0.0),
        ("WR", "", 180, 4, 1, 0.00, 0.0),
        ("WU", "R", 130, 4, 2, +0.18, 0.0),          # 2c + splash -> splash_fixed (positive)
        ("URG", "", 110, 5, 3, +0.40, 0.03),         # top triad by games (550 games), strong positive
        ("UBG", "", 120, 3, 2, -0.25, -0.02),        # 2nd triad by games (360 games, more decks than URG!), negative
        ("WBG", "", 65, 4, 2, +0.02, 0.0),           # 3rd triad by games (260 games)
        ("WBR", "", 70, 4, 0, -0.45, -0.02),         # 4th triad (280 games), 0 fixers -> unfixed_tri (strongly negative)
        ("WUB", "", 15, 4, 2, 0.00, 0.0),            # below MIN_PAIR_DECKS -> folded into "other"
        ("WUG", "", 12, 4, 1, 0.00, 0.0),            # below MIN_PAIR_DECKS -> folded into "other"
        ("WUBG", "", 25, 4, 3, -0.10, 0.0),          # 4c -> folded into "other" (and four_plus in splash_fixed)
    ]
    rows = []
    fixer_rows = []
    deck_key = 1
    from datetime import datetime, timedelta

    t0 = datetime(2026, 7, 1, 12, 0, 0)
    for main, spl, nd, gpd, nfix, shift, sbias in specs:
        for i in range(nd):
            dk = deck_key
            deck_key += 1
            did = f"d{dk}"
            skill = float(np.clip(0.55 + sbias + rng.normal(0.0, 0.04), 0.42, 0.68))
            fixer_rows.append(dict(deck_key=dk, n_fixers=nfix))
            for gnum in range(gpd):
                on_play = bool(rng.random() < 0.5)
                mull = int(rng.random() < 0.1)
                logit = 0.0 + 4.0 * (skill - 0.55) + (0.08 if on_play else 0.0) - 0.3 * mull + shift
                p = 1.0 / (1.0 + np.exp(-logit))
                won = bool(rng.random() < p)
                rows.append(dict(
                    fmt="bo1",
                    event="Sealed",
                    draft_id=did,
                    deck_key=dk,
                    match_number=gnum + 1,
                    game_number=1,
                    game_time=t0 + timedelta(minutes=dk * 5 + gnum),
                    main_colors=main,
                    splash_colors=spl,
                    on_play=on_play,
                    num_mulligans=mull,
                    opp_num_mulligans=0,
                    opp_colors="WU",
                    num_turns=9,
                    won=won,
                    skill=float(skill),
                ))
    return pl.DataFrame(rows), pl.DataFrame(fixer_rows)


def test_pairs_section_named_triads_ordering_and_other_bucket():
    g, fixers = _synthetic_games_and_fixers()
    sec = R.pairs_section(g, deck_fixers=fixers)
    assert json.dumps(sec)
    by_key = {r["key"]: r for r in sec["rows"]}

    # No opaque "tri" bucket; named triads are present with 3-color keys and readable labels
    assert "tri" not in by_key
    assert {"URG", "UBG", "WBR", "WBG"} <= set(by_key)
    assert by_key["URG"]["label"] == "Blue-Red-Green" and by_key["URG"]["colors"] == "URG" and by_key["URG"]["kind"] == "triad"
    assert by_key["WU"]["colors"] == "WU" and by_key["WU"]["kind"] == "pair"

    # Small triads (WUB=15, WUG=12) + 4c (WUBG=25) are folded cleanly into "other" (= 52 decks >= MIN_PAIR_DECKS)
    assert "WUB" not in by_key and "WUG" not in by_key and "WUBG" not in by_key
    assert "other" in by_key
    assert by_key["other"]["label"] == "Other 3+ color" and by_key["other"]["colors"] == "" and by_key["other"]["n_decks"] == 52
    assert not by_key["other"]["hidden"]

    # sec["triads"] is ordered by n_games descending (URG=550 > UBG=360 > WBR=280 > WBG=260), NOT by n_decks (UBG has 120 > URG 110)
    tri_keys = [r["key"] for r in sec["triads"]]
    assert tri_keys == ["URG", "UBG", "WBR", "WBG"]
    assert [r["n_games"] for r in sec["triads"]] == sorted((r["n_games"] for r in sec["triads"]), reverse=True)

    # Capping max_triads=2 keeps top 2 by games and folds the rest into "other"
    sec2 = R.pairs_section(g, max_triads=2)
    assert [r["key"] for r in sec2["triads"]] == ["URG", "UBG"]
    other2 = next(r for r in sec2["rows"] if r["key"] == "other")
    assert other2["n_decks"] == 52 + 65 + 70

    # Statistical sanity: shares sum to 1, planted URG > 0 and WBR < 0, CI text has no jargon
    assert sum(r["share"] for r in sec["rows"]) == pytest.approx(1.0, abs=1e-6)
    assert by_key["URG"]["effect_pp"] > 3.0 and by_key["URG"]["badge"] in ("likely", "strong")
    assert by_key["WBR"]["effect_pp"] < -4.0 and by_key["WBR"]["badge"] in ("likely", "strong")
    for r in sec["rows"]:
        assert r["se_pp"] > 0 and np.isfinite(r["effect_pp"])
        assert "CI" not in r["range"] and "p-value" not in r["range"]


def test_splash_fixed_lens_regression_and_distinction():
    g, fixers = _synthetic_games_and_fixers()
    sf = R.splash_fixed_section(g, fixers)
    assert json.dumps(sf)
    assert not sf.get("too_few")
    assert "Observed only" in sf["note"]
    by = {r["key"]: r for r in sf["rows"]}

    # Check exact deck classification counts:
    # two_color: WU(240) + BG(220) + WR(180) = 640
    # splash_fixed: WU+R(130) + URG(110) + UBG(120) + WBG(65) + WUB(15) + WUG(12) = 452 (130 two+splash, 322 tri_fixed)
    # unfixed_tri: WBR(70) = 70
    # four_plus: WUBG(25) = 25 (hidden < 40)
    assert by["two_color"]["n_decks"] == 640
    assert by["splash_fixed"]["n_decks"] == 452
    assert by["splash_fixed"]["n_two_plus_splash"] == 130
    assert by["splash_fixed"]["n_tri_fixed"] == 322
    assert by["unfixed_tri"]["n_decks"] == 70 and not by["unfixed_tri"]["hidden"]
    assert by["four_plus"]["n_decks"] == 25 and by["four_plus"]["hidden"]
    assert sum(r["share"] for r in sf["rows"]) == pytest.approx(1.0, abs=1e-6)

    # Planted unfixed_tri (-0.45 logit) is clearly worse than splash_fixed
    assert by["unfixed_tri"]["effect_pp"] < by["splash_fixed"]["effect_pp"] - 5.0
    assert by["unfixed_tri"]["badge"] in ("likely", "strong")
    assert sf["summary"]["key"] == "splash_fixed"
    assert sf["text"]


# --------------------------------------------------------------------------- backwards compatibility & ReportTab GUI

def test_backwards_compatibility_with_facts_export_and_old_report():
    from sealed_lab.gui import fake_api

    rep1 = fake_api.set_report("TST", "bo1")
    rep3 = fake_api.set_report("TST", "bo3")
    assert rep1["triads"]["rows"] and rep1["pairs"]["splash_fixed"]["summary"]
    facts = RF.facts_from_reports("TST", {"bo1": rep1, "bo3": rep3})
    all_ids = set(facts["facts"]) | set(facts["noclear"])
    assert "PAIR.bo1.URG" in all_ids
    assert "SPLASH.bo1.FIXED" in all_ids
    if "SPLASH.bo1.FIXED" in facts["facts"]:
        assert facts["facts"]["SPLASH.bo1.FIXED"]["builder_uses"] == "observed"

    # CLI summary & HTML export include splash_fixed
    txt = R.summary_text(rep1)
    assert "Splashes & fixed 3-color decks" in txt
    html = export_html.export_set_html("TST", None, {"bo1": rep1, "bo3": rep3}, facts)
    assert "Splashes &amp; fixed 3-color decks" in html
    assert "Blue-Red-Green" in html

    # Old cached report dict without `triads` or `splash_fixed` degrades cleanly
    old_rep = dict(rep1)
    old_rep.pop("triads", None)
    old_rep["pairs"] = {k: v for k, v in rep1["pairs"].items() if k not in ("triads", "splash_fixed")}
    old_facts = RF.facts_from_reports("TST", {"bo1": old_rep})
    assert "SPLASH.bo1.FIXED" not in old_facts["facts"] and "SPLASH.bo1.FIXED" not in old_facts["noclear"]
    assert "Set report TST bo1" in R.summary_text(old_rep)
    assert "Color pairs" in export_html.export_set_html("TST", None, {"bo1": old_rep}, old_facts)


def test_report_tab_renders_named_triads_and_splash_fixed():
    from PySide6.QtWidgets import QApplication, QFrame, QLabel
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.gui.widgets import ColorPips, ElidedLabel

    app = QApplication.instance() or QApplication([])
    rt = ReportTab(fake_api)
    rep = fake_api.set_report("TST", "bo1")
    rt.current = rep
    rt._loaded_key = ("TST", "bo1")
    rt.render()
    app.processEvents()

    pairs_sec = rt._secs["pairs"]
    labels = [lab.full_text() for lab in pairs_sec.findChildren(ElidedLabel)]
    all_text = " ".join(lab.text() for lab in pairs_sec.findChildren(QLabel))

    # Named 3-color triads shown with 3-color ColorPips instead of one "Three or more main colors" bucket
    assert "Blue-Red-Green" in labels
    assert "Blue-Black-Green" in labels
    assert "Three or more main colors" not in labels
    pips_lens = {len(p._colors) for p in pairs_sec.findChildren(ColorPips)}
    assert 3 in pips_lens and 2 in pips_lens

    # Compact splash_fixed lens block rendered and marked observed only
    sf_block = pairs_sec.findChild(QFrame, "splashFixedBlock")
    assert sf_block is not None
    assert "Splashes &amp; fixed 3-color decks" in all_text or "Splashes & fixed 3-color decks" in all_text
    assert "2 colors + splash, or 3 colors with fixing" in labels
    assert "Observed only" in all_text

    # Safe fallback when an older report lacks `splash_fixed` / `triads`
    old_rep = dict(rep)
    old_rep.pop("triads", None)
    old_rep["pairs"] = {k: v for k, v in rep["pairs"].items() if k not in ("triads", "splash_fixed")}
    rt.current = old_rep
    rt.render()
    app.processEvents()
    assert rt._secs["pairs"].findChild(QFrame, "splashFixedBlock") is None
    rt.deleteLater()
    app.processEvents()
