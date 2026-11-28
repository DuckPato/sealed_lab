"""Group 4 (Task M) small-item regression tests."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from sealed_lab import (
    color_commitment as CC,
    config,
    draft_insights as DI,
    draft_provisional as DP,
    draft_rank_picks as DRP,
    draft_stats as DS,
)
from sealed_lab.gui import report_tab
from sealed_lab.gui.report_tab import CardLink
from sealed_lab.types import Cancelled


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_small1_splash_fixer_caption_escapes_html():
    _app()

    class _DummyApi:
        def splash_economics(self, sc, fmt, refresh=False):
            return None

    tab = report_tab.ReportTab(_DummyApi())
    try:
        tab.splash_econ[("TST", "bo1")] = dict(
            available=True,
            n_splash_decks=100,
            n_splash_games=400,
            n_no_splash_decks=200,
            n_no_splash_games=800,
            bands=[],
            fixer_cards=[
                dict(
                    name='A <script>& "B"',
                    n_decks=50,
                    n_games=200,
                    effect_pp=2.1,
                    se_pp=0.5,
                    ci_lo=1.1,
                    ci_hi=3.1,
                    range="+1.1 to +3.1",
                    badge="strong",
                    halves_pp=[2.0, 2.2],
                )
            ],
            n_fixers_tested=1,
            n_fixers_replicated=1,
            fixer_halves_ran=True,
        )
        sec = tab._splash_economics({"set_code": "TST", "fmt": "bo1"})
        assert sec is not None
        links = sec.findChildren(CardLink)
        assert len(links) == 1
        assert "<script>" not in links[0].caption
        assert "&lt;script&gt;&amp; &quot;B&quot;" in links[0].caption
    finally:
        tab.close()


def test_small2_docstrings_reference_cache_dir():
    for mod, fn in ((CC, CC.color_commitment), (DRP, DRP.draft_rank_picks)):
        assert "sets/<SET>/cache/" in (mod.__doc__ or "")
        assert "sets/<SET>/model/" not in (mod.__doc__ or "")
        assert "sets/<SET>/cache/" in (fn.__doc__ or "")
        assert "sets/<SET>/model/" not in (fn.__doc__ or "")


def test_small3_load_draft_stage_values_propagates_cancelled_and_catches_io(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "CNL"
    cdir = config.corpus_dir(sc)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "games.parquet").write_bytes(b"")
    (cdir / "cards.parquet").write_bytes(b"")

    from sealed_lab.model import pipeline

    # Cancelled must propagate (not swallowed by bare except Exception)
    monkeypatch.setattr(pipeline, "load_inputs", lambda _sc: (_ for _ in ()).throw(Cancelled("stop")))
    with pytest.raises(Cancelled):
        DI._load_draft_stage_values(sc, n_jobs=1)

    # OSError / missing files still fall back cleanly to None
    monkeypatch.setattr(pipeline, "load_inputs", lambda _sc: (_ for _ in ()).throw(FileNotFoundError("missing")))
    assert DI._load_draft_stage_values(sc, n_jobs=1) is None


def test_small4_bootstrap_redraws_wording():
    assert "bootstrap re-draw" in (DS.__doc__ or "").lower()
    assert "bootstrap re-draw" in (DP.__doc__ or "").lower()
    assert "bootstrap re-draw" in (DI.__doc__ or "").lower()

    _app()

    class _DummyApi:
        def draft_sleepers(self, sc, refresh=False):
            return None

    tab = report_tab.ReportTab(_DummyApi())
    try:
        tab.draft_sleepers["TRK"] = dict(
            available=True,
            provisional=True,
            value_source="provisional",
            halves_source="bootstrap_draws",
            n_picks=5000,
            n_eligible=100,
            min_half_pp=1.0,
            sleepers_robust=[
                dict(
                    name="Test Card",
                    rarity="common",
                    ata=8.5,
                    takes=600,
                    tws=0.4,
                    value_pp=2.5,
                    expected=0.5,
                    resid=2.0,
                    ci_lo=1.5,
                    ci_hi=3.5,
                    gap_ci_lo=1.0,
                    gap_ci_hi=3.0,
                    r0=1.8,
                    r1=2.2,
                )
            ],
            overdrafted_robust=[],
            early_late=dict(available=False),
        )
        sec = tab._draft_sleepers("TRK")
        assert sec is not None
        from PySide6.QtWidgets import QLabel

        texts = " ".join(lbl.text() for lbl in sec.findChildren(QLabel))
        assert "bootstrap re-draws" in texts.lower()
        links = sec.findChildren(CardLink)
        assert len(links) == 1
        assert "bootstrap re-draws" in links[0].caption.lower()
    finally:
        tab.close()
