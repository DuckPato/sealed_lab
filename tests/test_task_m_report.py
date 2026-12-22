"""Group 3 (Task M) Report and statistics regression tests (items 13–19)."""
from __future__ import annotations

import inspect
import json
import sys
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sealed_lab import (  # noqa: E402
    archetype_wins as AW,
    color_commitment as CC,
    config,
    dossier,
    draft_provisional as DP,
    draft_rank_picks as DRP,
    draft_stats as DS,
    report_facts as RF,
    splash_economics as SE,
)
from sealed_lab.gui import draft_tab, report_tab, workers  # noqa: E402
from sealed_lab.types import SetBusy  # noqa: E402


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------------------------------------
# Item 13: Recalculate report asks for color commitment and Diamond+ picks again, both with refresh=False
# ---------------------------------------------------------------------------------------------

def test_item13_report_refresh_checks_cc_and_drp_with_refresh_false():
    _app()
    calls: list[tuple[str, bool]] = []

    class FakeApi:
        def set_report(self, sc, fm, refresh=False, progress=None, cancel=None):
            return dict(set_code=sc, fmt=fm, glance={}, pairs={}, cards={}, deck={}, evolution={})

        def mulligan_summary(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def draft_sleepers(self, sc, refresh=False):
            return dict(available=False, set_code=sc)

        def splash_economics(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def archetype_wins(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def color_commitment(self, sc, refresh=False):
            calls.append(("cc", bool(refresh)))
            return dict(available=False, set_code=sc)

        def draft_rank_picks(self, sc, refresh=False):
            calls.append(("drp", bool(refresh)))
            return dict(available=False, set_code=sc)

        def written_report(self, sc):
            return None

    tab = report_tab.ReportTab(FakeApi())
    tab.render = lambda: None
    try:
        captured = []
        tab.task.run = lambda job, label="": (captured.append(job), True)[1]  # type: ignore[method-assign]
        tab.draft_task.run = lambda job, label="": (job(None, threading.Event()), True)[1]  # type: ignore[method-assign]
        tab._mode = "draft"
        tab._set_code = "AAA"
        tab._bo = "bo3"

        tab.load(refresh=False)
        res1 = captured.pop()(lambda _f, _m="": None, threading.Event())
        tab._on_result(res1)
        assert calls == []                                    # the report does not wait for the draft sections
        tab.current = tab.reports[("AAA", "bo3")]
        tab._load_draft_pieces()
        assert calls == [("cc", False), ("drp", False)]

        tab.load(refresh=True)
        res2 = captured.pop()(lambda _f, _m="": None, threading.Event())
        tab._on_result(res2)
        tab._load_draft_pieces()
        assert calls == [("cc", False), ("drp", False), ("cc", False), ("drp", False)]
    finally:
        tab.close()


# ---------------------------------------------------------------------------------------------
# Item 14: Dossier CI uses ONE single model (with splash) and full delta-method gradient
# ---------------------------------------------------------------------------------------------

def test_item14_dossier_single_model_no_fallback_ci():
    src = inspect.getsource(dossier._fit_arch_effects)
    assert "_regime_win_rates" not in src
    assert "exact same interval" not in src
    assert "b_own" not in src  # old broken fallback CI deleted

    rng = np.random.default_rng(14)
    n = 360
    arches = rng.choice(["WU", "BR", "RG"], size=n, p=[0.4, 0.35, 0.25])
    splashes = rng.choice(["", "G"], size=n, p=[0.65, 0.35])
    dids = [f"d{i // 3}" for i in range(n)]
    logit = np.where(arches == "WU", 0.35, np.where(arches == "BR", -0.25, 0.0)) + np.where(splashes != "", -0.4, 0.0)
    won = rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))
    g = pl.DataFrame(
        dict(
            draft_id=dids,
            main_colors=arches.tolist(),
            splash_colors=splashes.tolist(),
            won=won.tolist(),
            on_play=[(i % 2 == 0) for i in range(n)],
            num_mulligans=[0] * n,
            opp_num_mulligans=[0] * n,
            opp_colors=["UB"] * n,
            skill=[0.55] * n,
            event=["Sealed"] * n,
            game_number=[1] * n,
            game_time=[None] * n,
        )
    )
    fit = dossier._fit_arch_effects(g, arches, ["WU", "BR", "RG"])
    assert set(fit.keys()) == {"WU", "BR", "RG"}
    # Effects and marginal WRs must order identically because both come from the exact same model
    assert sorted(fit, key=lambda k: fit[k]["effect_pp"]) == sorted(fit, key=lambda k: fit[k]["wr"])
    for row in fit.values():
        assert 0.0 < row["wr_lo"] < row["wr"] < row["wr_hi"] < 1.0


# ---------------------------------------------------------------------------------------------
# Item 15: DRAFT_STATS_VERSION == 2 & public draft_stats() agrees with draft_provisional_insights()
# ---------------------------------------------------------------------------------------------

def test_item15_public_draft_stats_and_provisional_agree_with_and_without_sleepers(tmp_path, monkeypatch):
    assert DS.DRAFT_STATS_VERSION >= 2
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "AGR"
    from tests.test_draft_provisional import _register_pick_file, _synthetic_set_data, _write_model, _write_pick_csv

    cards, rows = _synthetic_set_data()
    pcsv = _write_pick_csv(tmp_path / f"draft_data_public.{sc}.PremierDraft.csv.gz", cards, rows)
    _register_pick_file(sc, pcsv)
    _write_model(sc, cards, is_provisional=False, with_draws=True)

    DS.forget()
    ds1 = DS.draft_stats(sc, fmt="bo1", refresh=True)
    dp1 = DP.draft_provisional_insights(sc, refresh=True)
    assert ds1["available"] and dp1["available"]
    f_ds1 = {c["name"]: c["pick_flag"] for c in ds1["cards"]}
    f_dp1 = {c["name"]: c["pick_flag"] for c in dp1["cards"]}
    assert f_ds1 == f_dp1

    # Now write a draft_sleepers.json override and confirm BOTH public entry points agree!
    sl_card = cards[0]["name"]
    ov_card = cards[1]["name"]
    (config.model_dir(sc) / DS.SLEEPERS_FILENAME).write_text(
        json.dumps(
            {
                "available": True,
                "sleepers": [{"name": sl_card, "expected_pp": 0.0, "resid_pp": 3.5, "z": 4.0}],
                "overdrafted": [{"name": ov_card, "expected_pp": 2.0, "resid_pp": -3.0, "z": -3.5}],
            }
        ),
        encoding="utf-8",
    )
    DS.forget()
    ds2 = DS.draft_stats(sc, fmt="bo1", refresh=True)
    dp2 = DP.draft_provisional_insights(sc, refresh=True)
    f_ds2 = {c["name"]: c["pick_flag"] for c in ds2["cards"]}
    f_dp2 = {c["name"]: c["pick_flag"] for c in dp2["cards"]}
    assert f_ds2 == f_dp2
    assert f_ds2[sl_card] == "later"
    assert f_ds2[ov_card] == "earlier"


# ---------------------------------------------------------------------------------------------
# Item 16: splash_economics n_fixers_tested counts only fits that actually ran + fixer note
# ---------------------------------------------------------------------------------------------

def test_item16_splash_n_fixers_tested_and_note():
    assert "at least two colors" in SE.OBSERVED_NOTE.lower()

    # Every splash deck uses the SAME single fixer -> other_sp is empty -> _fit_one returns None -> n_fixers_tested == 0!
    cards = pl.DataFrame(
        dict(
            card_id=[0, 1, 2, 3, 4],
            name=["Plains", "Island", "White Card", "Splash Bomb", "Dual Fixer"],
            colors=["", "", "W", "B", ""],
            is_land=[True, True, False, False, True],
            is_basic=[True, True, False, False, False],
            types=["Basic Land — Plains", "Basic Land — Island", "Creature", "Creature", "Land"],
            oracle_text=["{T}: Add {W}.", "{T}: Add {U}.", "", "", "{T}: Add {W} or {B}."],
            produces=["W", "U", "", "", "WB"],
            mana_value=[0.0, 0.0, 2.0, 4.0, 0.0],
        )
    )
    rng = np.random.default_rng(16)
    g_rows = []
    dc_rows = []
    for i in range(160):
        is_sp = i < 80
        did = f"d{i}"
        dk = i + 1
        dc_rows.extend([(dk, 0, 8), (dk, 1, 8), (dk, 2, 22)])
        if is_sp:
            dc_rows.extend([(dk, 3, 1), (dk, 4, 1)])  # ALL splash decks have Dual Fixer (no other_sp!)
        else:
            dc_rows.append((dk, 2, 2))
        for g_i in range(3):
            g_rows.append(
                dict(
                    draft_id=did,
                    deck_key=dk,
                    main_colors="WU",
                    splash_colors="B" if is_sp else "",
                    won=bool(rng.random() < 0.5),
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
    games = pl.DataFrame(g_rows)
    dc = pl.DataFrame(dc_rows, schema=["deck_key", "card_id", "n"], orient="row").group_by("deck_key", "card_id").agg(pl.col("n").sum())
    res = SE.compute_from_tables(
        cards, games, dc, {2: 0.05, 3: 0.1, 4: 0.02},
        min_games=100, min_band_decks=10, min_fixer_decks=10, min_fixer_games=20,
        min_fixer_half_decks=4, min_fixer_half_games=8,
    )
    assert res["available"] is True
    assert res["fixer_halves_ran"] is True
    assert res["n_fixers_tested"] == 0  # candidate was skipped because other_sp was empty!


# ---------------------------------------------------------------------------------------------
# Item 17: Bundle fallbacks — write_dir never reads app-home sleepers; bundle_sets skips stale cc/drp
# ---------------------------------------------------------------------------------------------

def test_item17_write_dir_no_app_home_sleepers_fallback_and_bundle_skips_unverified_cc_drp(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "BND"
    from tests.test_draft_provisional import _register_pick_file, _synthetic_set_data, _write_model, _write_pick_csv

    cards, rows = _synthetic_set_data()
    pcsv = _write_pick_csv(tmp_path / f"draft_data_public.{sc}.PremierDraft.csv.gz", cards, rows)
    _register_pick_file(sc, pcsv)
    _write_model(sc, cards, is_provisional=False, with_draws=False)

    # Put a sleeper override ONLY in app home, NOT in write_dir
    (config.model_dir(sc) / DS.SLEEPERS_FILENAME).write_text(
        json.dumps({"available": True, "sleepers": [{"name": cards[0]["name"]}], "overdrafted": []}),
        encoding="utf-8",
    )
    wdir = tmp_path / "empty_bundle_model"
    wdir.mkdir()
    DS.forget()
    res = DS.draft_stats(sc, fmt="bo1", refresh=True, write_dir=wdir)
    # Must NOT fall back to app-home draft_sleepers.json when write_dir is given!
    assert res["sleepers_source"] == "isotonic"

    # bundle_sets._copy_set without local pick files must NOT copy unverified color_commitment / draft_rank_picks
    import bundle_sets

    src = inspect.getsource(bundle_sets._copy_set)
    assert "skip_raw_caches" in src
    assert "color_commitment.CACHE_FILENAME" in src
    assert "draft_rank_picks.CACHE_FILENAME" in src


# ---------------------------------------------------------------------------------------------
# Item 18: SetBusy does not flood errors.log + PickListPanel backs off 2.5, 5, 10, 30 s
# ---------------------------------------------------------------------------------------------

def test_item18_set_busy_not_logged_and_pick_list_exponential_backoff(tmp_path, monkeypatch):
    _app()
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(workers, "_closing", False)

    # 1) Worker running a job that raises SetBusy must NOT create/append errors.log
    ctrl = workers.TaskController()
    seen_errs: list[str] = []
    ctrl.error.connect(seen_errs.append)

    def raise_busy(progress=None, cancel=None):
        raise SetBusy("TST is calculating")

    assert ctrl.run(raise_busy, label="busy test")
    ctrl.wait(5000)
    QApplication.processEvents()
    assert len(seen_errs) == 1 and "SetBusy" in seen_errs[0]
    assert not workers.error_log_path().exists()

    # 2) PickListPanel backs off 2500 -> 5000 -> 10000 -> 30000 -> 30000 and resets on success
    panel = draft_tab.PickListPanel(object())
    panel._set_code = "TST"
    panel._fmt = "bo1"
    panel._task_key = ("TST", "bo1")
    intervals: list[int] = []
    for _ in range(5):
        panel._on_error("sealed_lab.types.SetBusy: busy")
        intervals.append(panel._busy_timer.interval())
        panel._busy_timer.stop()
    assert intervals == [2500, 5000, 10000, 30000, 30000]

    # Reset on result
    panel._on_result({"available": False, "set_code": "TST", "fmt": "bo1", "cards": []})
    assert panel._busy_attempt == 0
    assert panel._busy_timer.interval() == 2500


# ---------------------------------------------------------------------------------------------
# Item 19: Report facts splash wording names comparison group and stays compact
# ---------------------------------------------------------------------------------------------

def test_item19_report_facts_splash_comparison_group():
    rep = dict(
        set_code="TST",
        fmt="bo1",
        built_at="2026-11-28T10:00:00+00:00",
        glance=dict(n_decks=500, n_games=2500, median_turns=9.0, mulligan_rate=0.14),
        pairs=dict(
            rows=[],
            splash=dict(share=0.25, effect_pp=-1.6, se_pp=0.4, badge="strong"),
        ),
        cards={},
        archetypes=dict(pairs=[]),
        shape={},
        pair_details=dict(
            rows=[
                dict(
                    key="WU",
                    label="White-Blue",
                    splash=[dict(color="R", label="Red", n_decks=80, effect_pp=1.4, se_pp=0.5, badge="likely")],
                )
            ]
        ),
        evolution=dict(too_few=True),
    )
    bundle = RF.facts_from_reports("TST", {"bo1": rep})
    by_id = {fid: f["text"] for fid, f in bundle["facts"].items()}
    assert "than non-splashing decks" in by_id["SPLASH.bo1"]
    assert "than non-splashing decks" in by_id["PAIRDET.bo1.WU.SPLASH.R"]
