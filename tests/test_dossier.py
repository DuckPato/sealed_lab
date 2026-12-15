"""Tests for the per-archetype HTML dossier (sealed_lab.dossier, CLI, and ReportTab button)."""
from __future__ import annotations

import copy
import os
import re
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from sealed_lab import cli, dossier
from sealed_lab.attribution import DATASETS_URL, LICENSE_URL
from sealed_lab.gui import fake_api

VOID = {"meta", "br", "hr", "img", "input", "link"}


class HtmlCheck(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.urls: list[str] = []
        self.tabs: list[str] = []
        self.panels: list[str] = []

    def handle_starttag(self, tag, attrs):
        ad = dict(attrs)
        for k in ("src", "href"):
            v = ad.get(k)
            if v and not v.startswith("#"):
                self.urls.append(v)
        if ad.get("role") == "tab" and ad.get("data-tab"):
            self.tabs.append(ad["data-tab"])
        if ad.get("role") == "tabpanel" and ad.get("id"):
            self.panels.append(ad["id"])
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unbalanced </{tag}> (open: {self.stack[-3:]})")
            if tag in self.stack:
                while self.stack and self.stack.pop() != tag:
                    pass
        else:
            self.stack.pop()


def _parse_html(html: str) -> HtmlCheck:
    c = HtmlCheck()
    c.feed(html)
    c.close()
    return c


@pytest.fixture(autouse=True)
def fast_fake(monkeypatch):
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0")


# ---------------------------------------------------------------------------------------------
# 1. Pure computation: winning vs losing build (event-cluster bootstrap by draft_id)
# ---------------------------------------------------------------------------------------------

def test_cluster_bootstrap_diff_detects_shape_and_card_differences_with_draft_clustering():
    rng = np.random.default_rng(42)
    n_events = 80
    # 2 decks per event (tests genuine draft_id clustering!)
    draft_ids = np.repeat([f"d{i:03d}" for i in range(n_events)], 2)
    # First 40 events are strong builds, last 40 are weak builds
    is_strong = np.repeat(np.arange(n_events) < 40, 2)
    is_weak = ~is_strong

    lands = np.where(is_strong, 16.5, 17.5) + rng.normal(0.0, 0.25, size=len(draft_ids))
    creatures = np.where(is_strong, 16.0, 13.5) + rng.normal(0.0, 0.4, size=len(draft_ids))
    two_drops = np.where(is_strong, 5.0, 3.0) + rng.normal(0.0, 0.3, size=len(draft_ids))
    avg_mv = np.where(is_strong, 2.75, 3.20) + rng.normal(0.0, 0.08, size=len(draft_ids))
    splash = np.where(is_strong, rng.random(len(draft_ids)) < 0.2, rng.random(len(draft_ids)) < 0.6).astype(float)

    # 3 cards: card 0 strongly in winning builds, card 1 strongly in losing builds, card 2 neutral
    c0 = np.where(is_strong, rng.random(len(draft_ids)) < 0.80, rng.random(len(draft_ids)) < 0.20).astype(float)
    c1 = np.where(is_strong, rng.random(len(draft_ids)) < 0.15, rng.random(len(draft_ids)) < 0.75).astype(float)
    c2 = (rng.random(len(draft_ids)) < 0.50).astype(float)
    B = sp.csr_matrix(np.column_stack([c0, c1, c2]))
    names = ["Star Two-Drop", "Clunky Trap", "Neutral Filler"]
    mask = np.array([True, True, True])

    res = dossier.cluster_bootstrap_diff(
        draft_ids, is_strong, is_weak,
        dict(lands=lands, creatures=creatures, two_drops=two_drops, avg_mv=avg_mv, splash=splash),
        card_bin=B, card_names=names, card_mask=mask,
        strong_def="5+ wins", weak_def="0–2 wins", n_boot=300, seed=7,
    )
    assert res["available"] is True
    assert res["n_strong"] == 80 and res["n_weak"] == 80 and res["n_clusters"] == 80
    by_k = {r["key"]: r for r in res["shape"]}
    assert by_k["lands"]["diff"] < -0.5 and by_k["lands"]["ci_hi"] < 0 and by_k["lands"]["clear"]
    assert by_k["creatures"]["diff"] > 1.5 and by_k["creatures"]["ci_lo"] > 0 and by_k["creatures"]["clear"]
    assert by_k["avg_mv"]["diff"] < -0.25 and by_k["avg_mv"]["ci_hi"] < 0 and by_k["avg_mv"]["clear"]
    assert by_k["splash"]["diff"] < -15.0 and by_k["splash"]["ci_hi"] < 0
    assert res["cards_more"] and res["cards_more"][0]["name"] == "Star Two-Drop" and res["cards_more"][0]["ci_lo"] > 0
    assert res["cards_less"] and res["cards_less"][0]["name"] == "Clunky Trap" and res["cards_less"][0]["ci_hi"] < 0

    # Clustering check: duplicating every deck inside the same draft_id should keep CI width essentially unchanged
    # (whereas naive deck-level bootstrap would shrink CI width by ~1/sqrt(4)).
    dup_ids = np.repeat(draft_ids, 4)
    res_dup = dossier.cluster_bootstrap_diff(
        dup_ids, np.repeat(is_strong, 4), np.repeat(is_weak, 4),
        dict(lands=np.repeat(lands, 4)),
        n_boot=300, seed=7,
    )
    w1 = by_k["lands"]["ci_hi"] - by_k["lands"]["ci_lo"]
    w4 = res_dup["shape"][0]["ci_hi"] - res_dup["shape"][0]["ci_lo"]
    assert abs(w4 - w1) < 1e-9  # identical cluster sufficient stats & identical seed -> exact same CI width!


def test_cluster_bootstrap_diff_too_few_builds():
    dids = np.array([f"d{i}" for i in range(10)])
    res = dossier.cluster_bootstrap_diff(
        dids, np.arange(10) < 5, np.arange(10) >= 5,
        dict(lands=np.full(10, 17.0)),
        min_group=15,
    )
    assert res["available"] is False and "Too few builds" in res["reason"]


# ---------------------------------------------------------------------------------------------
# 2. Pure computation: how it wins (with and without replay shards)
# ---------------------------------------------------------------------------------------------

def _synth_games(n_drafts: int = 180, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 7, 1, 12, 0, 0)
    rows = []
    archs = ["WR", "UB", "UBG"]
    for i in range(n_drafts):
        did = f"ev_{i:04d}"
        mc = archs[i % len(archs)]
        sk = float(0.50 + 0.05 * rng.normal())
        for m in (1, 2):
            for gn in (1, 2, 3):
                if gn == 3 and rng.random() < 0.5:
                    continue
                # WR wins short games more often; UB wins long games more often
                if mc == "WR":
                    turns = int(rng.choice([5, 6, 7, 8, 9, 12], p=[0.18, 0.22, 0.18, 0.12, 0.10, 0.20]))
                    p_win = 0.72 if turns <= 7 else (0.35 if turns >= 11 else 0.52)
                elif mc == "UB":
                    turns = int(rng.choice([6, 7, 9, 11, 12, 14], p=[0.12, 0.13, 0.15, 0.20, 0.20, 0.20]))
                    p_win = 0.35 if turns <= 7 else (0.72 if turns >= 11 else 0.50)
                else:
                    turns = int(rng.choice([6, 7, 9, 11, 12], p=[0.15, 0.15, 0.3, 0.2, 0.2]))
                    p_win = 0.52
                dk = (i * 10 + m * 2) if (gn == 1 or rng.random() < 0.45) else (i * 10 + m * 2 + 1)
                rows.append(dict(
                    fmt="bo3", event="TradSealed", draft_id=did, deck_key=dk,
                    match_number=m, game_number=gn,
                    game_time=t0 + timedelta(hours=i * 2 + m),
                    main_colors=mc, splash_colors="R" if (mc == "UB" and i % 3 == 0) else "",
                    on_play=bool(rng.random() < 0.5),
                    num_mulligans=int(rng.random() < (0.35 if gn == 1 else 0.10)),
                    opp_num_mulligans=int(rng.random() < 0.15),
                    opp_colors=archs[(i + m) % len(archs)],
                    num_turns=turns,
                    won=bool(rng.random() < p_win),
                    skill=sk,
                ))
    return pl.DataFrame(rows)


def test_how_it_wins_with_and_without_replays():
    g = _synth_games(180, seed=5)
    # Without replays
    how_no_rp = dossier.compute_how_it_wins(g, ["WR", "UB", "UBG"], replay_games=None)
    assert how_no_rp["WR"]["replay_available"] is False
    assert how_no_rp["WR"]["replay"] is None
    assert how_no_rp["WR"]["short"] is not None and how_no_rp["UB"]["long"] is not None
    assert how_no_rp["WR"]["short"]["effect_pp"] > how_no_rp["UB"]["short"]["effect_pp"]
    assert how_no_rp["UB"]["long"]["effect_pp"] > how_no_rp["WR"]["long"]["effect_pp"]
    assert how_no_rp["WR"]["mean_win_turn"] < how_no_rp["UB"]["mean_win_turn"]

    # With synthetic replay shard games
    rng = np.random.default_rng(11)
    rg = g.select("draft_id", "match_number", "game_number", "main_colors").with_columns(
        pl.lit(6, dtype=pl.Int8).alias("turns_done"),
        pl.lit(4, dtype=pl.Int8).alias("lands_4"),
        pl.lit(4, dtype=pl.Int8).alias("hand_4"),
        pl.when(pl.col("main_colors") == "WR").then(1).otherwise(0).cast(pl.Int8).alias("mana_1"),
        pl.when(pl.col("main_colors") == "WR").then(2).otherwise(1).cast(pl.Int8).alias("mana_2"),
        pl.lit(3, dtype=pl.Int8).alias("mana_3"),
        pl.lit(3, dtype=pl.Int8).alias("mana_4"),
        pl.when(pl.col("main_colors") == "WR").then(1).otherwise(0).cast(pl.Int8).alias("cre_1"),
        pl.when(pl.col("main_colors") == "WR").then(1).otherwise(0).cast(pl.Int8).alias("cre_2"),
        pl.lit(1, dtype=pl.Int8).alias("cre_3"),
        pl.lit(1, dtype=pl.Int8).alias("cre_4"),
        pl.lit(0, dtype=pl.Int8).alias("ncre_2"),
        pl.lit(0, dtype=pl.Int8).alias("inst_2"),
    )
    how_rp = dossier.compute_how_it_wins(g, ["WR", "UB", "UBG"], replay_games=rg)
    assert how_rp["WR"]["replay_available"] is True
    assert how_rp["WR"]["replay"] is not None
    assert how_rp["WR"]["replay"]["mana_t1_4"] > how_rp["UB"]["replay"]["mana_t1_4"]
    assert how_rp["WR"]["replay"]["t2_cre_rate"] == pytest.approx(1.0)
    assert how_rp["UB"]["replay"]["t2_cre_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------------------------
# 3. Pure computation: Bo3 G1 -> G2+ shift & sideboarding
# ---------------------------------------------------------------------------------------------

def test_compute_bo3_shift_metrics_and_sideboarding():
    g = _synth_games(90, seed=9)
    # Build synthetic cards + deck_cards so every odd deck_key swaps card 10 out and card 11 in
    cards = pl.DataFrame({
        "card_id": [0, 1, 10, 11],
        "name": ["Plains", "Bear", "Maindeck Clunker", "Sideboard Silver Bullet"],
        "is_land": [True, False, False, False],
        "is_basic": [True, False, False, False],
        "is_creature": [False, True, True, False],
        "mana_value": [0.0, 2.0, 5.0, 2.0],
    })
    dks = sorted(g["deck_key"].unique().to_list())
    dc_rows = []
    for dk in dks:
        dc_rows.append((dk, 0, 17))
        dc_rows.append((dk, 1, 22))
        dc_rows.append((dk, 11 if (dk % 2 == 1) else 10, 1))
    deck_cards = pl.DataFrame(dc_rows, schema=["deck_key", "card_id", "n"], orient="row")

    res = dossier.compute_bo3_shift(g, ["WR", "UB", "UBG"], deck_cards=deck_cards, cards=cards, n_boot=200, seed=0)
    assert res["WR"]["available"] is True
    assert res["WR"]["n_g1"] >= 30 and res["WR"]["n_g2"] >= 30
    assert res["WR"]["wr_lo"] is not None and res["WR"]["wr_hi"] is not None
    assert res["WR"]["mull_g1"] > res["WR"]["mull_g2"]
    sb = res["WR"]["sideboard"]
    assert sb is not None and sb["n_boarded"] > 0 and sb["board_rate"] > 0.2
    assert sb["avg_swapped"] == pytest.approx(1.0)
    assert sb["top_in"] and sb["top_in"][0]["name"] == "Sideboard Silver Bullet"
    assert sb["top_out"] and sb["top_out"][0]["name"] == "Maindeck Clunker"
    assert sb["delta_creatures"] == pytest.approx(-1.0)
    assert sb["delta_avg_mv"] < 0.0

    # Empty Bo3 fallback
    empty = dossier.compute_bo3_shift(None, ["WR"])
    assert empty["WR"]["available"] is False


# ---------------------------------------------------------------------------------------------
# 4. Standalone HTML validity, tabs, print CSS, size, escaping, no external assets/paths
# ---------------------------------------------------------------------------------------------

def test_standalone_html_structure_print_and_escaping():
    html = fake_api.export_archetype_dossier("TST", "bo3")
    c = _parse_html(html)
    assert c.errors == [] and c.stack == []
    assert len(c.tabs) >= 5 and c.tabs == c.panels
    assert "tab-UBG" in c.tabs  # named 3-color triad tab present
    assert "Sultai" in html

    # All 6 required sections rendered
    for heading in (
        "1. Overview",
        "2. How it wins",
        "3. Core cards",
        "4. Frequently played, clearly negative value",
        "5. Winning vs losing build (observed, not causal)",
        "6. Best-of-3 Game 1 → Game 2+ shift",
    ):
        assert heading in html, heading

    # Print rules expand all panels & hide tab bar
    assert "@media print" in html
    assert ".tabs{display:none}" in html
    assert "display:block!important" in html

    # Zero external CDN / images / scripts; only the 17Lands credit links
    assert sorted(c.urls) == sorted([DATASETS_URL, LICENSE_URL])
    assert " src=" not in html
    assert "data:image/" not in html
    assert len(html.encode("utf-8")) < 200 * 1024

    # No replay data fallback message on ECL
    html_ecl = fake_api.export_archetype_dossier("ECL", "bo3")
    assert "No replay data available for ECL" in html_ecl

    # Escaping of special characters in card names
    rep = fake_api.set_report("TST", "bo3")
    data = dossier.synthetic_dossier_data("TST", "bo3", rep, fake_api.card_info("TST"))
    data = copy.deepcopy(data)
    nasty = 'Evil "Card" <script>alert(1)</script> & Co'
    data["archetypes"][0]["core_cards"][0]["name"] = nasty
    escaped_html = dossier.render_dossier_html(data)
    assert "<script>alert(1)</script>" not in escaped_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in escaped_html
    c2 = _parse_html(escaped_html)
    assert c2.errors == [] and c2.stack == []

    # Zero personal Windows user paths
    assert not re.search(r"[A-Za-z]:\\Users\\", html)


# ---------------------------------------------------------------------------------------------
# 5. CLI command
# ---------------------------------------------------------------------------------------------

def test_cli_dossier_writes_html(tmp_path, monkeypatch, capsys):
    from sealed_lab import api as real_api

    monkeypatch.setattr(real_api, "export_archetype_dossier", fake_api.export_archetype_dossier)
    out_file = tmp_path / "dossier_TST.html"
    rc = cli.main(["dossier", "TST", "--fmt", "bo3", "--out", str(out_file)])
    assert rc == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "TST Sealed archetype dossier — Best of 3" in content
    captured = capsys.readouterr().out
    assert "Wrote" in captured and "KB" in captured


# ---------------------------------------------------------------------------------------------
# 6. Offscreen ReportTab GUI test triggering dossier export
# ---------------------------------------------------------------------------------------------

def test_report_tab_dossier_button_offscreen(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import export_ui
    from sealed_lab.gui.report_tab import ReportTab

    app = QApplication.instance() or QApplication([])
    fake_api.reset()
    rt = ReportTab(fake_api)
    rt.refresh_sets(fake_api.list_sets())
    rt.show()
    app.processEvents()

    # Wait for report load
    import time
    t_end = time.time() + 5.0
    while (rt.current is None or rt.task.running) and time.time() < t_end:
        app.processEvents()
        time.sleep(0.01)
    assert rt.current is not None
    assert rt.dossier_action.text().startswith("Archetype dossier")
    assert rt.dossier_action.isEnabled()

    target = tmp_path / "out" / "tst_dossier.html"
    target.parent.mkdir()
    asked, opened, statuses = [], [], []
    rt.statusMessage.connect(statuses.append)
    monkeypatch.setattr(export_ui, "get_save_file_name", lambda parent, title, start, flt: (asked.append(start) or str(target), flt))
    monkeypatch.setattr(export_ui, "open_file", lambda path: opened.append(path) or True)

    fmt = rt.fmt()
    rt.dossier_action.trigger()
    assert asked and Path(asked[0]).name == f"TST_{fmt}_dossier.html"

    t_end = time.time() + 5.0
    while (not opened or rt.dossier_task.running) and time.time() < t_end:
        app.processEvents()
        time.sleep(0.01)
    assert opened == [str(target)]
    assert target.exists()
    html = target.read_text(encoding="utf-8")
    assert f"TST Sealed archetype dossier — Best of {fmt[-1]}" in html
    assert any("Saved the archetype dossier" in s for s in statuses)

    # Cancelled dialog writes nothing
    target.unlink()
    monkeypatch.setattr(export_ui, "get_save_file_name", lambda parent, title, start, flt: ("", flt))
    rt.dossier_action.trigger()
    app.processEvents()
    assert not target.exists() and len(opened) == 1

    # Disabled on ALL sets
    rt.select_set("ALL")
    t_end = time.time() + 5.0
    while (rt._loaded_key != ("ALL", "") or rt.task.running) and time.time() < t_end:
        app.processEvents()
        time.sleep(0.01)
    assert not rt.dossier_action.isEnabled() and "Not available for All sets" in rt.dossier_action.toolTip()

    rt.wait()
    rt.close()
