"""Tests for Task J Group 3 — Performance and cache fixes (items 14, 16, 17, 18, 19)."""
from __future__ import annotations

import csv
import gzip
import json
import sys
import threading
import time
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sealed_lab import (  # noqa: E402
    api,
    bundled,
    color_commitment as CC,
    config,
    draft_rank_picks as DRP,
    draft_stats as DSTATS,
    live_pick,
)
from sealed_lab.gui import live_pick_panel, report_tab  # noqa: E402
from sealed_lab.types import Cancelled  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Item 14: ReportTab refresh keeps color_commitment/draft_rank_picks, checks cancel/progress,
#          and keeps old caches if refresh fails or is cancelled.
# ---------------------------------------------------------------------------------------------

def test_item14_report_refresh_skips_format_independent_and_preserves_cache_on_cancel():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    calls = {"cc": 0, "drp": 0, "rep": 0}
    fail_second = {"on": False}
    progress_msgs: list[str] = []

    class FakeStatus:
        def __init__(self, code: str):
            self.set_code = code
            self.has_model = True
            self.formats = ["bo1", "bo3"]
            self.provisional = False

    class FakeApi:
        def list_sets(self):
            return [FakeStatus("AAA")]

        def set_report(self, sc, fm, refresh=False, progress=None, cancel=None):
            calls["rep"] += 1
            if progress:
                progress(0.5, "building")
            if fail_second["on"]:
                raise Cancelled("Cancelled")
            return dict(set_code=sc, fmt=fm, cached=not refresh, glance={}, pairs={}, cards={}, deck={}, evolution={})

        def mulligan_summary(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def draft_sleepers(self, sc, refresh=False):
            return dict(available=False, set_code=sc)

        def splash_economics(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def archetype_wins(self, sc, fm, refresh=False):
            return dict(available=False, set_code=sc, fmt=fm)

        def color_commitment(self, sc, refresh=False):
            calls["cc"] += 1
            return dict(available=False, set_code=sc)

        def draft_rank_picks(self, sc, refresh=False):
            calls["drp"] += 1
            return dict(available=False, set_code=sc)

        def written_report(self, sc):
            return None

    tab = report_tab.ReportTab(FakeApi())
    tab.render = lambda: None  # avoid full widget rendering overhead in unit test
    try:
        # Capture the job submitted to TaskController synchronously
        captured = []

        def fake_run(job, label=""):
            captured.append(job)
            return True

        tab.task.run = fake_run  # type: ignore[method-assign]
        tab.draft_task.run = lambda job, label="": (job(None, threading.Event()), True)[1]  # type: ignore[method-assign]
        tab._mode = "draft"
        tab._set_code = "AAA"
        tab._bo = "bo3"

        # Initial load computes color_commitment and draft_rank_picks once
        k0 = tab.key()
        assert k0 is not None
        tab.load(refresh=False)
        assert len(captured) == 1
        res1 = captured.pop()(lambda f, m="": progress_msgs.append(m), threading.Event())
        tab._on_result(res1)
        assert calls["cc"] == 0                              # the report does not wait for the draft sections
        tab.current = tab.reports[k0]
        tab._load_draft_pieces()
        tab._load_draft_pieces()                             # (already there: not asked again)
        assert calls["cc"] == 1
        assert calls["drp"] == 1
        assert k0 in tab.reports
        assert any("splash" in m.lower() or "opening" in m.lower() for m in progress_msgs)

        # Refresh does NOT recompute color_commitment or draft_rank_picks, and does NOT pop old cache early
        tab.load(refresh=True)
        assert k0 in tab.reports  # still cached while worker runs!
        assert len(captured) == 1
        job_refresh = captured.pop()
        # Cancelling mid-job raises Cancelled and preserves old cache!
        ev = threading.Event()
        ev.set()
        with pytest.raises(Cancelled):
            job_refresh(lambda f, m="": None, ev)
        assert k0 in tab.reports  # old cache preserved!

        # Completing refresh re-checks cc & drp with refresh=False so cache signatures catch pick/model changes
        res2 = job_refresh(lambda f, m="": None, threading.Event())
        tab._on_result(res2)
        tab._load_draft_pieces()
        assert calls["cc"] == 2
        assert calls["drp"] == 2
        assert calls["rep"] >= 3
    finally:
        tab.close()
        app.processEvents()


# ---------------------------------------------------------------------------------------------
# Item 16: color_commitment and draft_rank_picks cache under sets/<SET>/cache/ even without model/
# ---------------------------------------------------------------------------------------------

def test_item16_picks_only_sets_cache_under_cache_dir_without_model_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "PKO"
    assert not config.model_dir(sc).exists()

    # Minimal cards.parquet in corpus/ only (NO model/ directory!)
    cdir = config.corpus_dir(sc)
    cdir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        dict(
            card_id=[0, 1, 2],
            name=["Card W", "Card U", "Card B"],
            mana_cost=["{1}{W}", "{1}{U}", "{1}{B}"],
            colors=["W", "U", "B"],
            rarity=["common", "common", "common"],
            mana_value=[2.0, 2.0, 2.0],
            is_land=[False, False, False],
            is_creature=[True, True, True],
            is_basic=[False, False, False],
        )
    ).write_parquet(cdir / "cards.parquet")

    # Minimal pick CSV with 3 complete drafts (3 packs x 4 picks = 12 picks) + rank column
    pcsv = tmp_path / f"draft_data_public.{sc}.PremierDraft.csv.gz"
    with gzip.open(pcsv, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["draft_id", "draft_time", "rank", "pack_number", "pick_number", "pick",
                    "event_match_wins", "event_match_losses", "user_game_win_rate_bucket",
                    "pack_card_Card W", "pack_card_Card U", "pack_card_Card B"])
        for d in range(3):
            for pk in range(3):
                for pi in range(4):
                    nm = ["Card W", "Card U", "Card B"][(pk + pi) % 3]
                    w.writerow([f"d{d}", "2026-11-10 10:00:00", "diamond" if d == 0 else "gold",
                                pk, pi, nm, 3, 2, 0.55, 1, 1, 1])

    sd = config.set_dir(sc)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "registry.json").write_text(
        json.dumps(
            dict(
                version=1,
                files=[
                    dict(
                        path=str(pcsv),
                        kind="draft",
                        set_code=sc,
                        event="PremierDraft",
                        fmt="draft",
                        size=pcsv.stat().st_size,
                        fingerprint="fp_pko",
                        mtime=1.0,
                    )
                ],
            )
        ),
        encoding="utf-8",
    )

    assert not config.model_dir(sc).exists()
    cc_res = CC.color_commitment(sc)
    assert cc_res["available"] is True
    assert (config.cache_dir(sc) / CC.CACHE_FILENAME).is_file()
    assert not config.model_dir(sc).exists()

    _drp_res = DRP.draft_rank_picks(sc)
    assert (config.cache_dir(sc) / DRP.CACHE_FILENAME).is_file()
    assert not config.model_dir(sc).exists()

    assert CC.CACHE_FILENAME in bundled.CACHE_PATTERNS
    assert DRP.CACHE_FILENAME in bundled.CACHE_PATTERNS


# ---------------------------------------------------------------------------------------------
# Item 17: 5s poll interval, incremental byte-offset tail reading, session unknown-id cache, docstring
# ---------------------------------------------------------------------------------------------

def test_item17_live_pick_poll_interval_incremental_tail_and_unknown_id_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    assert live_pick_panel.WATCH_POLL_MS == 5000
    doc = (api.live_draft_state.__doc__ or "").lower()
    assert "read-only" not in doc
    assert "arena_ids.json" in doc

    live_pick.reset_tail_cache()
    log_file = tmp_path / "Player.log"
    line1 = '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify {"DraftId":"dr1","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"999991,999992"}\n'
    log_file.write_text(line1, encoding="utf-8")

    # First read reads full file; second poll reads 0 bytes; third poll after append reads ONLY appended bytes!
    sz1 = log_file.stat().st_size
    _d1, _m1, n1 = live_pick._read_log_incremental(log_file)
    assert n1 == sz1
    _d2, _m2, n2 = live_pick._read_log_incremental(log_file)
    assert n2 == 0

    line2 = '[UnityCrossThreadLogger]2026-11-28 10:01:00 AM Draft.Notify {"DraftId":"dr1","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":2,"PackCards":"999992"}\n'
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(line2)
    sz2 = log_file.stat().st_size
    _d3, _m3, n3 = live_pick._read_log_incremental(log_file)
    assert n3 == sz2 - sz1

    # Session unknown-id cache prevents re-querying Scryfall on repeated polls
    resolve_calls: list[list[int]] = []

    def fake_resolve(ids, set_code, offline=False, http=None, **kw):
        resolve_calls.append(list(ids))
        return {}, list(ids), [], []

    monkeypatch.setattr(live_pick.arenalog, "resolve_ids", fake_resolve)
    live_pick.reset_tail_cache()
    s1 = live_pick.live_draft_state(log_file, offline=False)
    assert s1["available"] is True
    assert 999992 in s1["unknown_ids"]
    assert len(resolve_calls) == 1

    # Second poll with same unknown id must NOT call resolve_ids again!
    s2 = live_pick.live_draft_state(log_file, offline=False)
    assert s2["available"] is True
    assert 999992 in s2["unknown_ids"]
    assert len(resolve_calls) == 1


# ---------------------------------------------------------------------------------------------
# Item 18: draft_stats reads bundle's write_dir draft_sleepers.json first & bundle_sets writes sleepers first
# ---------------------------------------------------------------------------------------------

def test_item18_bundle_writes_sleepers_before_draft_stats_and_reads_from_write_dir(tmp_path, monkeypatch):
    import bundle_sets
    import inspect

    src = inspect.getsource(bundle_sets._copy_set)
    # In both provisional and full-set branches, draft_sleepers precedes draft_stats
    assert src.index("draft_insights.draft_sleepers") < src.index("draft_stats.draft_stats")

    # Verify draft_stats reads sleepers from write_dir before config.model_dir
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "SLB"
    from tests.test_draft_provisional import _register_pick_file, _synthetic_set_data, _write_model, _write_pick_csv

    cards, rows = _synthetic_set_data()
    pcsv = _write_pick_csv(tmp_path / f"draft_data_public.{sc}.PremierDraft.csv.gz", cards, rows)
    _register_pick_file(sc, pcsv)
    _write_model(sc, cards, is_provisional=False, with_draws=False)

    wdir = tmp_path / "bundle_model"
    wdir.mkdir()
    (wdir / "draft_sleepers.json").write_text(
        json.dumps(
            dict(
                available=True,
                sleepers=[dict(name="Kappa Common", resid_pp=2.5, expected_pp=-1.0, z=3.5)],
                overdrafted=[],
            )
        ),
        encoding="utf-8",
    )
    res = DSTATS.draft_stats(sc, "bo1", refresh=True, write_dir=wdir)
    assert res["available"] is True
    assert res["sleepers_source"] == "draft_sleepers.json"
    by_name = {c["name"]: c for c in res["cards"]}
    assert by_name["Kappa Common"]["pick_flag"] == "later"


# ---------------------------------------------------------------------------------------------
# Item 19: color_commitment uses modal picks per pack (one odd row does not leave zero complete drafts)
# ---------------------------------------------------------------------------------------------

def test_item19_color_commitment_modal_picks_per_pack_survives_odd_row():
    cards = pl.DataFrame(
        dict(
            card_id=[0, 1, 2],
            name=["Card W", "Card U", "Card B"],
            mana_cost=["{1}{W}", "{1}{U}", "{1}{B}"],
            colors=["W", "U", "B"],
            is_land=[False, False, False],
            is_basic=[False, False, False],
        )
    )
    rows = []
    # 10 normal 14-pick-per-pack drafts (42 picks each)
    for d in range(10):
        for pk in range(3):
            for pi in range(14):
                rows.append(dict(draft_id=f"d{d}", pack_number=pk, pick_number=pi, pick=["Card W", "Card U", "Card B"][pi % 3]))
    # Plus ONE stray odd row with pick_number=14 (would have turned max(_pick)+1 into 15 and left 0 complete drafts!)
    rows.append(dict(draft_id="d_odd", pack_number=0, pick_number=14, pick="Card W"))

    res = CC.compute_from_picks(pl.DataFrame(rows), cards)
    assert res["available"] is True
    assert res["picks_per_pack"] == 14
    assert res["n_picks"] == 42
    assert res["n_drafts"] == 10
