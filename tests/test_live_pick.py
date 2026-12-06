"""Tests for Task 2.3: Live pick helper from Arena's Player.log + safe plain value & color-fit ranker + Qt UI."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import polars as pl
import pytest

from sealed_lab import api, config, live_pick
from sealed_lab.deck import arenalog

HEADER = "Mono path[0] = 'C:/x'\nDETAILED LOGS: ENABLED\nStartup Timestamp: 25/06/2026 19:00:00\n"


def _entry(stamp: str, prefix: str, doc: dict, pretty: bool = False) -> str:
    body = json.dumps(doc, indent=2) if pretty else json.dumps(doc, separators=(",", ":"))
    return f"[UnityCrossThreadLogger]{stamp}\n{prefix} {body}\n"


def _seed_model(home: Path, set_code: str = "SOS", provisional: bool = False) -> Path:
    """Write a minimal valid model/cards.parquet + meta.json for `set_code` inside the tmp `home`."""
    mdir = config.model_dir(set_code)
    mdir.mkdir(parents=True, exist_ok=True)
    cards = pl.DataFrame(
        {
            "card_id": [0, 1, 2, 3, 4, 5, 6, 7],
            "name": [
                "Solar Vanguard",     # W, strong on-color
                "Aether Sentinel",    # U, good on-color
                "Skybridge Griffin",  # WU, on-color gold
                "Stormy Drake",       # UR, partial/splash (shares U with WU)
                "Magma Titan",        # RR, off-color bomb
                "Grove Stalker",      # G, off-color single pip
                "Relic Automaton",    # Colorless, low data
                "Sunlit Expanse",     # Land
            ],
            "colors": ["W", "U", "WU", "UR", "R", "G", "", ""],
            "mana_value": [3.0, 2.0, 4.0, 3.0, 5.0, 2.0, 4.0, 0.0],
            "rarity": ["uncommon", "common", "rare", "uncommon", "mythic", "common", "rare", "common"],
            "is_land": [False, False, False, False, False, False, False, True],
            "is_basic": [False, False, False, False, False, False, False, False],
            "produces": ["", "", "", "", "", "", "", "WU"],
            "pip_W": [1, 0, 1, 0, 0, 0, 0, 0],
            "pip_U": [0, 1, 1, 1, 0, 0, 0, 0],
            "pip_B": [0, 0, 0, 0, 0, 0, 0, 0],
            "pip_R": [0, 0, 0, 1, 2, 0, 0, 0],
            "pip_G": [0, 0, 0, 0, 0, 1, 0, 0],
            "beta_bo1": [0.06, 0.04, 0.08, 0.05, 0.10, -0.02, 0.03, 0.01],
            "se_bo1": [0.01, 0.01, 0.015, 0.012, 0.02, 0.01, 0.03, 0.01],
            "exposure_bo1": [5000.0, 6200.0, 3100.0, 2800.0, 4000.0, 7000.0, 850.0, 4200.0],
            "beta_bo3": [0.04, 0.07, 0.08, 0.05, 0.09, -0.01, 0.02, 0.01],
            "se_bo3": [0.015, 0.015, 0.02, 0.018, 0.025, 0.015, 0.04, 0.015],
            "exposure_bo3": [2400.0, 3000.0, 1500.0, 1800.0, 2200.0, 3500.0, 400.0, 2100.0],
        }
    )
    cards.write_parquet(mdir / "cards.parquet")
    meta: dict = {"set_code": set_code, "formats": ["bo1", "bo3"], "built_at": "2026-06-25T18:00:00Z"}
    if provisional:
        meta["provisional"] = {"source": "pick_files", "n_runs": 1200}
    (mdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return mdir


# =============================================================================================
# Arena Player.log live draft parser tests
# =============================================================================================

def test_parse_human_premier_draft_notify_and_picks():
    text = HEADER
    text += _entry(
        "25/06/2026 19:01:00",
        "<== EventJoin(1)",
        {"Course": {"InternalEventName": "PremierDraft_SOS_20260625", "ModulePayload": json.dumps({"DraftId": "draft-abc"})}},
    )
    text += _entry(
        "25/06/2026 19:02:00",
        "Draft.Notify",
        {"draftId": "draft-abc", "SelfPack": 1, "SelfPick": 1, "PackCards": "91001,91002,91003,91004"},
    )
    # Outgoing RPC pick wrapped as JSON-encoded string in "request" (real Arena format)
    text += _entry(
        "25/06/2026 19:02:25",
        "==> EventPlayerDraftMakePick",
        {"id": "15", "request": json.dumps({"DraftId": "draft-abc", "GrpIds": [91001], "Pack": 1, "Pick": 1})},
    )
    # Duplicate retry for the same slot should overwrite, not duplicate
    text += _entry(
        "25/06/2026 19:02:27",
        "==> EventPlayerDraftMakePick",
        {"id": "16", "request": json.dumps({"DraftId": "draft-abc", "GrpIds": [91001], "Pack": 1, "Pick": 1})},
    )
    text += _entry(
        "25/06/2026 19:03:00",
        "Draft.Notify",
        {"draftId": "draft-abc", "SelfPack": 1, "SelfPick": 2, "PackCards": "91010,91011,91012"},
    )
    # Alternative human pick format: Draft.MakeHumanDraftPick with GrpId
    text += _entry(
        "25/06/2026 19:03:18",
        "==> Draft.MakeHumanDraftPick",
        {"DraftId": "draft-abc", "GrpId": 91011, "PackNumber": 1, "PickNumber": 2},
    )
    text += _entry(
        "25/06/2026 19:04:00",
        "Draft.Notify",
        {"draftId": "draft-abc", "SelfPack": 1, "SelfPick": 3, "PackCards": [91020, 91021]},
    )

    state = live_pick.parse_live_draft(text)
    assert state is not None
    assert state.event_name == "PremierDraft_SOS_20260625"
    assert state.set_code == "SOS"
    assert state.draft_id == "draft-abc"
    assert state.pack_number == 1 and state.pick_number == 3
    assert state.pack_grp_ids == [91020, 91021]
    assert state.picked_grp_ids == [91001, 91011]
    assert state.completed is False


def test_parse_quick_bot_draft_pack_and_completion():
    text = HEADER
    text += _entry(
        "25/06/2026 20:00:00",
        "<== BotDraft_DraftStatus(1)",
        {
            "DraftStatus": "Draft.PickNext",
            "EventName": "QuickDraft_FRA_20261001",
            "PackNumber": 0,
            "PickNumber": 3,
            "DraftPack": ["81010", "81011", "81012"],
            "PickedCards": ["81001", "81002", "81003"],
        },
        pretty=True,
    )
    state = live_pick.parse_live_draft(text)
    assert state is not None
    assert state.event_name == "QuickDraft_FRA_20261001"
    assert state.set_code == "FRA"
    assert state.pack_number == 1 and state.pick_number == 4  # 0-based normalized to 1-based
    assert state.pack_grp_ids == [81010, 81011, 81012]
    assert state.picked_grp_ids == [81001, 81002, 81003]
    assert state.completed is False

    # Now append Draft.Complete status
    text += _entry(
        "25/06/2026 20:20:00",
        "<== BotDraft_DraftStatus(42)",
        {
            "DraftStatus": "Draft.Complete",
            "EventName": "QuickDraft_FRA_20261001",
            "PackNumber": 2,
            "PickNumber": 13,
            "DraftPack": [],
            "PickedCards": [str(81000 + i) for i in range(42)],
        },
    )
    done = live_pick.parse_live_draft(text)
    assert done is not None and done.completed is True and len(done.picked_grp_ids) == 42


def test_multiple_drafts_latest_wins_and_course_completion_flag():
    text = HEADER
    # Older completed draft
    text += _entry(
        "24/06/2026 10:00:00",
        "<== EventJoin(1)",
        {"Course": {"InternalEventName": "TradDraft_TRK_20261110", "ModulePayload": json.dumps({"DraftId": "d-old"})}},
    )
    text += _entry(
        "24/06/2026 10:01:00",
        "Draft.Notify",
        {"DraftId": "d-old", "PackNumber": 1, "PickNumber": 1, "PackCards": "70001,70002"},
    )
    text += _entry(
        "24/06/2026 10:30:00",
        "<== EventGetCoursesV2(2)",
        {"Courses": [{"InternalEventName": "TradDraft_TRK_20261110", "CardPool": [70000 + i for i in range(42)]}]},
    )
    # Newer active draft
    text += _entry(
        "25/06/2026 18:00:00",
        "<== EventJoin(3)",
        {"Course": {"InternalEventName": "PremierDraft_SOS_20260625", "ModulePayload": json.dumps({"DraftId": "d-new"})}},
    )
    text += _entry(
        "25/06/2026 18:01:00",
        "Draft.Notify",
        {"DraftId": "d-new", "SelfPack": 2, "SelfPick": 5, "PackCards": "91050,91051,91052"},
    )
    state = live_pick.parse_live_draft(text)
    assert state is not None
    assert state.draft_id == "d-new" and state.set_code == "SOS"
    assert state.pack_number == 2 and state.pick_number == 5
    assert state.pack_grp_ids == [91050, 91051, 91052]
    assert state.completed is False

    # Following completed draft course (>=40 CardPool) marks d-new completed
    text += _entry(
        "25/06/2026 18:35:00",
        "<== EventGetCoursesV2(4)",
        {"Courses": [{"InternalEventName": "PremierDraft_SOS_20260625", "CardPool": [91000 + i for i in range(42)]}]},
    )
    done = live_pick.parse_live_draft(text)
    assert done is not None and done.completed is True


def test_infer_set_from_cached_arena_ids_when_event_absent(home):
    arenalog.save_ids("SOS", {91001: "Solar Vanguard", 91002: "Aether Sentinel", 91003: "Skybridge Griffin"}, searched=True)
    text = HEADER + _entry(
        "25/06/2026 19:00:00",
        "Draft.Notify",
        {"draftId": "no-event-draft", "SelfPack": 1, "SelfPick": 1, "PackCards": "91001,91002,91003"},
    )
    state = live_pick.parse_live_draft(text)
    assert state is not None and state.event_name == "" and state.set_code == "SOS"


def test_missing_empty_and_huge_logs_handled_safely(tmp_path):
    assert live_pick.read_live_draft(tmp_path / "does_not_exist.log") is None
    empty = tmp_path / "empty.log"
    empty.write_text("", encoding="utf-8")
    assert live_pick.read_live_draft(empty) is None

    # Huge log: bounded tail read still recovers the header and the latest live pack
    big = tmp_path / "Player.log"
    filler = "Unity noise line for padding the log file safely\n" * 2000
    tail = _entry(
        "25/06/2026 21:00:00",
        "<== BotDraft_DraftStatus(9)",
        {"EventName": "QuickDraft_SOS_20260625", "PackNumber": 0, "PickNumber": 2, "DraftPack": [91001, 91002], "PickedCards": [91003, 91004]},
    )
    big.write_text(HEADER + filler + tail, encoding="utf-8")
    state = live_pick.read_live_draft(big, max_bytes=4096)
    assert state is not None
    assert state.set_code == "SOS" and state.pack_number == 1 and state.pick_number == 3
    assert state.detailed_logs is True


# =============================================================================================
# Safe plain value + color-fit ranker tests
# =============================================================================================

def test_rank_pack_plain_value_color_fit_low_data_and_provisional(home):
    _seed_model(home, "SOS", provisional=True)
    # 3 colored picks: 2 W + 1 U -> top colors WU
    picked = ["Solar Vanguard", "Solar Vanguard", "Aether Sentinel"]
    pack = [
        "Solar Vanguard",     # W -> On-color, beta=0.06 -> +1.485 pp
        "Aether Sentinel",    # U -> On-color, beta=0.04 -> +0.99 pp
        "Skybridge Griffin",  # WU -> On-color, beta=0.08 -> +1.98 pp
        "Stormy Drake",       # UR -> Partial / Splash (shares U), beta=0.05 -> +1.2375 pp
        "Magma Titan",        # RR -> Off-color, beta=0.10 -> +2.475 pp
        "Grove Stalker",      # G -> Off-color, beta=-0.02 -> -0.495 pp
        "Relic Automaton",    # Colorless -> Colorless / Land, low_data (exposure=850 < 2000)
        "Sunlit Expanse",     # WU dual land in WU pool -> On-color
    ]

    res = live_pick.rank_pack("SOS", pack, picked, fmt="bo1", sort="value")
    assert res["set_code"] == "SOS" and res["fmt"] == "bo1" and res["provisional"] is True
    assert "not a validated pick-order policy" in res["disclaimer"]
    assert res["pool_summary"]["top_colors"] == ["W", "U"] and res["pool_summary"]["pool_open"] is False

    # Default view ("value"): ordered strictly by plain beta * 24.75 descending
    names_val = [c["name"] for c in res["cards"]]
    assert names_val == [
        "Magma Titan",
        "Skybridge Griffin",
        "Solar Vanguard",
        "Stormy Drake",
        "Aether Sentinel",
        "Relic Automaton",
        "Sunlit Expanse",
        "Grove Stalker",
    ]
    by_name = {c["name"]: c for c in res["cards"]}
    assert by_name["Magma Titan"]["value_pp"] == pytest.approx(0.10 * 24.75, abs=0.01)
    assert by_name["Magma Titan"]["se_pp"] == pytest.approx(0.02 * 24.75, abs=0.01)
    assert by_name["Magma Titan"]["color_fit"] == "Off-color"
    assert by_name["Skybridge Griffin"]["color_fit"] == "On-color"
    assert by_name["Solar Vanguard"]["color_fit"] == "On-color"
    assert by_name["Stormy Drake"]["color_fit"] == "Partial / Splash"
    assert by_name["Grove Stalker"]["color_fit"] == "Off-color"
    assert by_name["Relic Automaton"]["color_fit"] == "Colorless / Land"
    assert by_name["Relic Automaton"]["low_data"] is True
    assert by_name["Sunlit Expanse"]["color_fit"] == "On-color"
    assert by_name["Solar Vanguard"]["low_data"] is False

    # Color-fit-first view ("color_fit"): On-color & Colorless/Land (score 3) before Partial/Splash (2) before Off-color (1)
    res_fit = live_pick.rank_pack("SOS", pack, picked, fmt="bo1", sort="color_fit")
    fits = [c["fit_score"] for c in res_fit["cards"]]
    assert fits == sorted(fits, reverse=True)
    assert res_fit["cards"][0]["name"] == "Skybridge Griffin"  # top on-color card
    assert res_fit["cards"][-2]["name"] == "Magma Titan"       # off-color bomb drops behind splash
    assert res_fit["cards"][-1]["name"] == "Grove Stalker"

    # Early pick (< 3 colored picks): pool is open, every colored card is On-color
    early = live_pick.rank_pack("SOS", ["Magma Titan", "Solar Vanguard"], ["Solar Vanguard"], fmt="bo1")
    assert early["pool_summary"]["pool_open"] is True
    assert all(c["color_fit"] == "On-color" for c in early["cards"])


def test_api_live_draft_state_and_rank_draft_pack(home, tmp_path):
    _seed_model(home, "SOS", provisional=False)
    arenalog.save_ids("SOS", {91000: "Solar Vanguard", 91001: "Aether Sentinel", 91004: "Magma Titan"}, searched=True)
    log_file = tmp_path / "Player.log"
    log_file.write_text(
        HEADER
        + _entry("25/06/2026 19:01:00", "<== EventJoin(1)", {"Course": {"InternalEventName": "PremierDraft_SOS_20260625"}})
        + _entry("25/06/2026 19:02:00", "Draft.Notify", {"draftId": "d1", "SelfPack": 1, "SelfPick": 2, "PackCards": "91000,91004"})
        + _entry("25/06/2026 19:02:10", "==> EventPlayerDraftMakePick", {"DraftId": "d1", "GrpIds": [91001], "Pack": 1, "Pick": 1}),
        encoding="utf-8",
    )
    st = api.live_draft_state(log_path=str(log_file))
    assert st["available"] is True and st["set_code"] == "SOS"
    assert st["pack_cards"] == ["Solar Vanguard", "Magma Titan"]
    assert st["picked_cards"] == ["Aether Sentinel"]

    ranked = api.rank_draft_pack("SOS", st["pack_cards"], st["picked_cards"], fmt="bo1")
    assert ranked["cards"][0]["name"] == "Magma Titan" and ranked["cards"][1]["name"] == "Solar Vanguard"
    assert ranked["provisional"] is False


# =============================================================================================
# Offscreen Qt GUI tests for LivePickPanel & MainWindow hookup
# =============================================================================================

def _wait_until(qapp, pred, timeout: float = 10.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if pred():
            qapp.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def test_live_pick_panel_gui_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.app import MainWindow
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    workers._closing = False

    cfg = tempfile.mkdtemp(prefix="sealed_lab_live_pick_gui_")
    os.environ["SEALED_LAB_SETTINGS"] = os.path.join(cfg, "settings.ini")
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.001"
    fake_api.reset()

    qapp = QApplication.instance() or QApplication([])
    panel = LivePickPanel(fake_api)
    panel.refresh_sets(fake_api.list_sets())
    panel.show()

    # Honest framing note is visible and auto-watch is off by default (no spinning timers)
    assert "not a validated draft recommendation rule" in panel.disclaimer_label.text()
    assert "not a validated pick-order policy" in panel.disclaimer_detail.text()
    assert panel.auto_watch_cb.isChecked() is False
    assert panel.watch_timer.isActive() is False

    # 1) Read Arena log (fake_api returns synthetic Pack 1 Pick 4 for TST)
    panel.read_log_btn.click()
    _wait_until(qapp, lambda: panel.last_result is not None and not panel.log_task.running and not panel.rank_task.running, what="live pack load")
    assert "Pack 1, Pick 4" in panel.pack_header.text() and "TST" in panel.pack_header.text()
    assert panel.table.rowCount() == 12
    assert "WU" in panel.color_bar.summary_label.text()
    # Low-data marker appears for at least one card
    data_col = [panel.table.item(r, 8).text() for r in range(panel.table.rowCount())]
    assert any("Low data" in t for t in data_col)

    # 2) Toggle Bo1 -> Bo3 re-ranks cleanly
    bo1_vals = [panel.table.item(r, 5).text() for r in range(panel.table.rowCount())]
    panel.fmt_bo3.click()
    _wait_until(qapp, lambda: panel.last_result is not None and panel.last_result["fmt"] == "bo3" and not panel.rank_task.running, what="bo3 rerank")
    bo3_vals = [panel.table.item(r, 5).text() for r in range(panel.table.rowCount())]
    assert bo3_vals != bo1_vals

    # 3) Toggle sort mode to color_fit
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("value"))
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("color_fit"))
    _wait_until(qapp, lambda: panel.last_result["sort"] == "color_fit" and not panel.rank_task.running, what="color_fit sort")
    fits = [c["fit_score"] for c in panel.last_result["cards"]]
    assert fits == sorted(fits, reverse=True)

    # 4) Manual pack ranking
    panel.manual_section.set_expanded(True)
    panel.manual_pack_edit.setPlainText("Dawn Knight\nFire // Ice\nScoured Crossroads\nJötun's Rage, the Unbowed\n")
    panel.manual_picked_edit.setPlainText("Dawn Drake\nDawn Goblin\nTide Ghoul\n")
    panel.rank_manual_btn.click()
    _wait_until(qapp, lambda: panel.last_result is not None and len(panel.last_result["cards"]) == 4 and not panel.rank_task.running, what="manual rank")
    assert "Manual pack" in panel.pack_header.text()
    fit_by_name = {c["name"]: c["color_fit"] for c in panel.last_result["cards"]}
    assert fit_by_name["Dawn Knight"] == "On-color"
    assert fit_by_name["Fire // Ice"] == "Partial / Splash"
    assert fit_by_name["Scoured Crossroads"] == "On-color"
    assert fit_by_name["Jötun's Rage, the Unbowed"] == "Off-color"
    panel.wait(2000)
    panel.close()

    # 5) MainWindow: the Deck Builder's "Live pick" opens the Draft Assistant tab on its Live pick part (no separate dialog)
    win = MainWindow(fake_api, auto_refresh=False, auto_check=False)
    try:
        assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == [
            "Sets", "Report", "Deck Builder", "Draft Assistant", "Format Explorer", "My Events"]
        win.open_live_pick()
        assert win.tabs.currentWidget() is win.draft_assistant_tab
        assert win.draft_assistant_tab.tabs.currentWidget() is win.draft_assistant_tab.live_panel
    finally:
        win.close()
        qapp.processEvents()
        workers._closing = False


def test_live_pick_sort_defaults_to_color_fit_and_is_remembered():
    """Pre-release audit 2026-11-29, finding 5: "Plain value" put an off-color card on top in about half the picks after
    pack 1, so "Color fit first" is the default; a drafter's own choice is kept for the next start."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    workers._closing = False
    cfg = tempfile.mkdtemp(prefix="sealed_lab_live_pick_sort_")
    old = os.environ.get("SEALED_LAB_SETTINGS")
    os.environ["SEALED_LAB_SETTINGS"] = os.path.join(cfg, "settings.ini")
    try:
        QApplication.instance() or QApplication([])
        p1 = LivePickPanel(fake_api)
        assert p1.sort_mode() == "color_fit"
        p1.sort_combo.setCurrentIndex(p1.sort_combo.findData("value"))
        p2 = LivePickPanel(fake_api)
        assert p2.sort_mode() == "value"
        p1.deleteLater()
        p2.deleteLater()
    finally:
        if old is None:
            os.environ.pop("SEALED_LAB_SETTINGS", None)
        else:
            os.environ["SEALED_LAB_SETTINGS"] = old
