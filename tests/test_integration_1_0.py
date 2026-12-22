"""Integration checks for `gemini-1.0`: GUI-thread safety and unified Report tab section order."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _wait_until(qapp, pred, timeout: float = 10.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if pred():
            qapp.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def test_report_tab_never_computes_on_gui_thread_and_orders_sealed_before_draft(monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.path.isdir(r"C:\Windows\Fonts"):
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    os.environ["SEALED_LAB_FAKE_API"] = "1"
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
    cfg = tempfile.mkdtemp(prefix="sealed_lab_int_cfg_")
    monkeypatch.setenv("SEALED_LAB_SETTINGS", os.path.join(cfg, "settings.ini"))

    from PySide6.QtWidgets import QApplication, QLabel

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.gui.widgets import apply_theme, new_settings

    monkeypatch.setattr(workers, "_closing", False)
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    fake_api.reset()
    new_settings().clear()

    rt = ReportTab(fake_api)
    try:
        rt.show()
        rt.refresh_sets(fake_api.list_sets())
        rt.select_set("TST")
        _wait_until(app, lambda: rt.current is not None and not rt.task.running, what="TST report")

        # 1) Limited Lab: the Report shows the Sealed sections in Sealed mode and the Drafting ones in Draft mode, notes last in both
        sealed_keys = ["summary", "glance", "pairs", "cards", "archetypes", "archetype_wins", "shape", "pool_luck", "splash_economics", "mulligans", "evolution", "compare"]
        draft_keys = ["draft_sleepers", "commitment", "draft_ranks"]
        keys = list(rt._secs.keys())
        for k in sealed_keys + ["notes"]:
            assert k in keys, f"missing section {k} in {keys}"
        assert keys.index("pool_luck") + 1 == keys.index("splash_economics"), f"pool_luck must precede splash_economics: {keys}"
        assert not set(draft_keys) & set(keys) and keys[-1] == "notes", f"bad Sealed page: {keys}"
        for r in range(rt.nav.count()):                                   # nav short names stay concise
            assert len(rt.nav.item(r).text()) <= 18, rt.nav.item(r).text()
        assert not rt.draft_sleepers and not rt.commitments and not rt.draft_ranks      # nothing is worked out for a page nobody looks at
        rt.set_mode("draft")
        _wait_until(app, rt.settled, what="draft sections")
        keys = list(rt._secs.keys())
        assert keys[-1] == "notes" and set(keys[:-1]) == set(draft_keys), f"bad Draft page: {keys}"
        for r in range(rt.nav.count()):
            assert len(rt.nav.item(r).text()) <= 18, rt.nav.item(r).text()
        rt.set_mode("sealed")

        # 2) Verify rendering with missing per-section caches NEVER calls API on the GUI thread
        import threading

        gui_thread, off_thread, release = threading.get_ident(), [], threading.Event()

        def slow(name):
            def fn(*_a, **_k):
                off_thread.append((name, threading.get_ident() != gui_thread))
                release.wait(10)
                return dict(available=False, reason=f"{name} has arrived")
            return fn

        for fn_name in ("mulligan_summary", "pool_luck", "splash_economics", "archetype_wins", "draft_sleepers", "color_commitment", "draft_rank_picks"):
            monkeypatch.setattr(
                fake_api,
                fn_name,
                slow(fn_name),
            )
        rt.mulligans.clear()
        rt.pool_luck_data.clear()
        rt.splash_econ.clear()
        rt.arch_wins.clear()
        rt.draft_sleepers.clear()
        rt.commitments.clear()
        rt.draft_ranks.clear()
        for mode, sec_keys in (("sealed", ("mulligans", "pool_luck", "splash_economics", "archetype_wins")),
                               ("draft", ("draft_sleepers", "commitment", "draft_ranks"))):
            rt.set_mode(mode)
            rt.render()
            app.processEvents()
            for sec_key in sec_keys:
                sec = rt._secs[sec_key]
                txt = " ".join(lab.text() for lab in sec.findChildren(QLabel)).lower()
                assert ("not ready yet" if mode == "sealed" else "working this out") in txt, (sec_key, txt)
        # 3) the Drafting sections take their places when they arrive, one by one, and the page stays where it is
        rt._secs["commitment"].set_open(False)
        release.set()
        _wait_until(app, rt.settled, what="draft sections")
        assert [n for n, _off in off_thread] == ["draft_sleepers", "color_commitment", "draft_rank_picks"] and all(off for _n, off in off_thread)
        txt = " ".join(lab.text() for lab in rt._secs["draft_sleepers"].findChildren(QLabel))
        assert "draft_sleepers has arrived" in txt and list(rt._secs)[:3] == draft_keys
        assert not rt._secs["commitment"].is_open()
    finally:
        rt.wait(3000)
        rt.close()
        app.processEvents()
        monkeypatch.setattr(workers, "_closing", False)
