"""Group 1 (Task M) privacy regression tests for live_pick and ColorsSoFarPanel."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import QApplication

from sealed_lab import live_pick
from sealed_lab.gui.draft_assistant_tab import ColorsSoFarPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_missing_log_reason_and_source_omit_paths(tmp_path: Path):
    live_pick.reset_tail_cache()
    missing = tmp_path / "Users" / "secretuser" / "AppData" / "Player.log"
    st = live_pick.live_draft_state(missing, offline=True)
    assert st["available"] is False
    assert st["reason"] == (
        "Arena log not found. Start Arena once with Detailed Logs (Plugin Support) enabled (Options > Account)."
    )
    assert st["source"] == ""
    assert "secretuser" not in st["reason"]
    assert str(tmp_path) not in st["reason"]


def test_oserror_reason_and_logs_omit_paths(tmp_path: Path, monkeypatch, caplog):
    live_pick.reset_tail_cache()
    log_dir = tmp_path / "Users" / "secretuser" / "AppData"
    log_dir.mkdir(parents=True)
    p = log_dir / "Player.log"
    p.write_text("dummy\n", encoding="utf-8")

    def boom(_path, **_kwargs):
        raise PermissionError(13, "Permission denied", str(p))

    monkeypatch.setattr(live_pick, "_read_and_update_tail", boom)

    with caplog.at_level(logging.INFO, logger="sealed_lab.live_pick"):
        assert live_pick.read_live_draft(p) is None
        st = live_pick.live_draft_state(p, offline=True)

    assert st["available"] is False
    assert st["reason"] == "Arena log could not be read (Permission denied)."
    assert st["source"] == "Player.log"
    assert "secretuser" not in st["reason"]
    assert "secretuser" not in st["source"]
    assert str(log_dir) not in st["reason"]
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "PermissionError" in log_text
    assert "Permission denied" in log_text
    assert "secretuser" not in log_text
    assert str(log_dir) not in log_text


def test_available_state_and_colors_panel_have_no_paths(tmp_path: Path):
    live_pick.reset_tail_cache()
    log_dir = tmp_path / "Users" / "secretuser" / "Logs"
    log_dir.mkdir(parents=True)
    p = log_dir / "Player.log"
    p.write_text(
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"DraftId":"d-priv","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001"}\n',
        encoding="utf-8",
    )
    raw = live_pick.read_live_draft(p)
    assert raw is not None
    assert raw.source == "Player.log"
    assert "secretuser" not in raw.source

    st = live_pick.live_draft_state(p, offline=True)
    assert st["available"] is True
    assert st["source"] == "Player.log"
    assert "secretuser" not in st["source"]

    _app()
    panel = ColorsSoFarPanel()
    missing_st = live_pick.live_draft_state(log_dir / "missing.log", offline=True)
    panel.set_draft_state(missing_st)
    assert "secretuser" not in panel.empty_label.text()
    assert str(log_dir) not in panel.empty_label.text()
    assert "Arena log not found" in panel.empty_label.text()
