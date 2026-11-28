"""Regression tests for Task J Group 1 bug fixes (items 1-6)."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _wait_until(qapp, pred, timeout: float = 10.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if pred():
            qapp.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def _init_qt(monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.path.isdir(r"C:\Windows\Fonts"):
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    os.environ["SEALED_LAB_FAKE_API"] = "1"
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
    cfg = tempfile.mkdtemp(prefix="sealed_lab_taskj_bugs_")
    monkeypatch.setenv("SEALED_LAB_SETTINGS", os.path.join(cfg, "settings.ini"))
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui import workers
    from sealed_lab.gui.widgets import apply_theme, new_settings

    monkeypatch.setattr(workers, "_closing", False)
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    new_settings().clear()
    return app


def test_bug1_live_pick_pending_rerank_and_stale_drop(monkeypatch):
    """Item 1: format/sort change mid-rank queues a pending re-run and drops stale results."""
    app = _init_qt(monkeypatch)
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    fake_api.reset()
    gate = threading.Event()
    calls: list[tuple[str, str]] = []
    real_rank = fake_api.rank_draft_pack

    def slow_first_rank(set_code, pack, picked=None, fmt="bo1", sort="value"):
        calls.append((fmt, sort))
        if len(calls) == 1:
            gate.wait(timeout=3.0)
        return real_rank(set_code, pack, picked=picked, fmt=fmt, sort=sort)

    monkeypatch.setattr(fake_api, "rank_draft_pack", slow_first_rank)
    panel = LivePickPanel(fake_api)
    try:
        panel.refresh_sets(fake_api.list_sets())
        panel.show()
        panel._active_pack = ["Dawn Knight", "Fire // Ice"]
        panel._active_picked = ["Dawn Knight"]
        panel._run_ranking("TST", panel._active_pack, panel._active_picked)
        assert panel.rank_task.running
        # Switch to Bo3 while the Bo1 rank is still running -> must queue pending & re-run on ended
        panel.fmt_bo3.setChecked(True)
        app.processEvents()
        assert panel._pending_rank is not None
        gate.set()
        _wait_until(
            app,
            lambda: len(calls) >= 2 and not panel.rank_task.running and (panel.last_result or {}).get("fmt") == "bo3",
            what="pending bo3 rank",
        )
        assert panel.last_result["fmt"] == "bo3"

        # Explicitly verify a stale result payload is ignored
        stale_key = ("TST", "bo1", "value", tuple(panel._active_pack), tuple(panel._active_picked))
        panel._on_rank_result(dict(_rank_key=stale_key, payload=dict(fmt="bo1", set_code="TST", cards=[])))
        assert panel.last_result["fmt"] == "bo3"
    finally:
        gate.set()
        panel.wait(3000)
        panel.close()
        app.processEvents()


def test_bug2_and_bug6_live_pick_detected_unmodelled_set_and_newest_first_order(monkeypatch):
    """Item 2: log-detected unmodelled set shows 'no model' instead of ranking with old set.
    Item 6: set combo preserves Sets-tab order (newest first), not alphabetical."""
    app = _init_qt(monkeypatch)
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    @dataclass
    class _St:
        set_code: str
        has_model: bool = True
        formats: tuple[str, ...] = ("bo1", "bo3")

    fake_api.reset()
    panel = LivePickPanel(fake_api)
    try:
        # Item 6: pass newest-first non-alphabetical order -> must preserve exact order
        panel.refresh_sets([_St("TRK"), _St("SOS"), _St("FRA"), _St("AAA")])
        items = [panel.set_combo.itemData(i) for i in range(panel.set_combo.count())]
        assert items == ["TRK", "SOS", "FRA", "AAA"]

        # Item 2: detected set UNM is not modelled -> must NOT rank against selected set TRK
        rank_called = []
        monkeypatch.setattr(fake_api, "rank_draft_pack", lambda *a, **k: rank_called.append(a))
        panel._on_log_result(
            dict(
                available=True,
                set_code="UNM",
                event_name="PremierDraft_UNM_20261128",
                pack_number=1,
                pick_number=1,
                pack_cards=["Some Card"],
                picked_cards=[],
                warnings=[],
            )
        )
        app.processEvents()
        assert rank_called == []
        assert panel.table.rowCount() == 0
        assert "UNM" in panel.pack_header.text()
        assert any("no model is calculated" in ln for ln in panel.warn_box.lines)
    finally:
        panel.wait(3000)
        panel.close()
        app.processEvents()


def test_bug3_evidence_pack_format_text_handles_z_none():
    """Item 3: format_text does not crash when a draft_sleepers row has z=None."""
    from sealed_lab import evidence_pack as EP

    pack = dict(
        version=EP.EVIDENCE_PACK_VERSION,
        set="TST",
        formats=["bo1"],
        facts={},
        noclear={},
        tables=dict(
            formats={},
            draft_sleepers=dict(
                sleepers=[dict(name="Mystery Card", rarity="common", ata=7.2, resid_pp=1.5, z=None)],
                overdrafted=[dict(name="Over Card", rarity="rare", ata=2.1, resid_pp=-1.8, z=-3.2)],
            ),
        ),
        card_context={},
    )
    txt = EP.format_text(pack)
    assert "Mystery Card (common, ATA 7.2, resid +1.5 pp)" in txt
    assert "Over Card (rare, ATA 2.1, resid -1.8 pp, z -3.2)" in txt


def test_bug4_draft_tab_setbusy_does_not_spin(monkeypatch):
    """Item 4: SetBusy on DraftTab schedules a single-shot timer instead of immediately spinning load()."""
    app = _init_qt(monkeypatch)
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.draft_tab import DraftTab
    from sealed_lab.types import SetBusy

    fake_api.reset()
    calls = []

    def busy_stats(sc, fmt="bo1", refresh=False):
        calls.append((sc, fmt))
        raise SetBusy(f"{sc} is busy")

    monkeypatch.setattr(fake_api, "draft_stats", busy_stats)
    dt = DraftTab(fake_api)
    try:
        dt._busy_timer.setInterval(60_000)  # keep timer pending so we prove no immediate spin
        dt.show()
        dt.refresh_sets(fake_api.list_sets())
        dt.select_set("TST")
        _wait_until(app, lambda: len(calls) >= 1 and not dt.task.running, what="initial busy call")
        # Pump events briefly: must NOT spin and call draft_stats repeatedly
        for _ in range(15):
            app.processEvents()
            time.sleep(0.005)
        assert len(calls) == 1
        assert dt._busy_timer.isActive()
    finally:
        dt._busy_timer.stop()
        dt.wait(3000)
        dt.close()
        app.processEvents()


def test_bug5_report_tab_provisional_no_infinite_loop_without_insights(monkeypatch):
    """Item 5: _on_provisional_ended records 'tried' per set so missing provisional_insights never loops."""
    app = _init_qt(monkeypatch)
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.report_tab import ReportTab

    fake_api.reset()
    fake_api.add_pick_only_set("PRV", calculated=True)
    calls = []
    monkeypatch.setattr(fake_api, "draft_provisional_insights", lambda sc, refresh=False: calls.append(sc) or None)
    monkeypatch.setattr(fake_api, "draft_sleepers", lambda sc, refresh=False: dict(available=False, set_code=sc))

    rt = ReportTab(fake_api)
    try:
        rt.show()
        rt.refresh_sets(fake_api.list_sets())
        rt.select_set("PRV")
        _wait_until(app, lambda: len(calls) >= 1 and not rt.provisional_task.running, what="provisional try")
        for _ in range(20):
            app.processEvents()
            time.sleep(0.005)
        assert len(calls) == 1
        assert "PRV" in rt._prov_tried
    finally:
        rt.wait(3000)
        rt.close()
        app.processEvents()
