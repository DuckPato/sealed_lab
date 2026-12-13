"""Tests for Task K: DraftAssistantTab (Live pick, Pick list, Colors so far) using fake_api."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab import live_pick  # noqa: E402
from sealed_lab.gui import fake_api, workers  # noqa: E402
from sealed_lab.gui.draft_assistant_tab import DraftAssistantTab  # noqa: E402
from sealed_lab.gui.draft_tab import DraftTab, PickListPanel  # noqa: E402
from sealed_lab.gui.live_pick_panel import LivePickHelperDialog  # noqa: E402
from sealed_lab.types import FileInfo, SetStatus  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_until(pred, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for Qt condition")


def _status(code: str, *, has_model: bool = True, provisional: bool = False, has_picks: bool = True, formats=None) -> SetStatus:
    files = []
    if has_picks:
        files.append(
            FileInfo(
                path=f"draft_data_public.{code}.PremierDraft.csv.gz",
                kind="draft",
                set_code=code,
                event="PremierDraft",
                fmt="draft",
                size=1024,
                fingerprint=f"fp_{code}",
            )
        )
    return SetStatus(
        set_code=code,
        files=files,
        has_corpus=not provisional,
        has_model=has_model,
        stale=False,
        n_games={} if provisional else {"bo1": 1000, "bo3": 1000},
        formats=list(formats) if formats is not None else (["bo1"] if provisional else ["bo1", "bo3"]),
        built_at="2026-11-28" if has_model else None,
        provisional=provisional,
    )


def test_subtabs_newest_first_order_and_honesty_note(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    tab = DraftAssistantTab(fake_api)
    try:
        # Deliberately non-alphabetical newest-first order
        statuses = [_status("SOS"), _status("TST"), _status("AAA"), _status("ECL", has_picks=False)]
        tab.refresh_sets(statuses)

        # 1. Three sub-tabs exist in exact order
        titles = [tab.tabs.tabText(i) for i in range(tab.tabs.count())]
        assert titles == ["Live pick", "Pick list", "Colors so far"]
        assert isinstance(tab.pick_list_panel, PickListPanel)

        # 2. Set list preserves newest-first order (never sorted alphabetically)
        items = [tab.set_combo.itemData(i) for i in range(tab.set_combo.count())]
        assert items == ["SOS", "TST", "AAA", "ECL"]
        live_items = [tab.live_panel.set_combo.itemData(i) for i in range(tab.live_panel.set_combo.count())]
        assert live_items == ["SOS", "TST", "AAA", "ECL"]

        # 3. Live pick keeps the honesty note and hides duplicate embedded set/fmt selectors
        assert "a guide, not a rule" in tab.live_panel.disclaimer_label.text().lower()
        assert not tab.live_panel._set_box.isVisibleTo(tab.live_panel)
        assert not tab.live_panel._fmt_box.isVisibleTo(tab.live_panel)

        # 4. Colors so far starts with clean "No draft in progress" empty state
        assert tab.colors_panel.empty_label.isVisibleTo(tab.colors_panel)
        assert "no draft in progress" in tab.colors_panel.empty_label.text().lower()
    finally:
        tab.wait(3000)
        tab.close()
        workers._closing = False


def test_changing_set_or_format_reaches_all_three_subtabs(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    tab = DraftAssistantTab(fake_api)
    try:
        fake_api._models["SOS"] = dict(fake_api._models["TST"])
        statuses = [_status("TST"), _status("SOS")]
        tab.refresh_sets(statuses)
        tab.show()

        # Load a manual pack on Live pick using real fake_api card names so both Live pick and Colors so far are active
        c0 = fake_api._CARDS[0]["name"]
        c1 = fake_api._CARDS[1]["name"]
        c10 = fake_api._CARDS[10]["name"]
        c2 = fake_api._CARDS[2]["name"]
        tab.live_panel.manual_pack_edit.setPlainText(f"{c0}\n{c2}\n{c10}")
        tab.live_panel.manual_picked_edit.setPlainText(f"{c0}\n{c1}\n{c10}")
        tab.live_panel.rank_manual_pack()
        _wait_until(lambda: tab.live_panel.last_result is not None and not tab.live_panel.rank_task.running)
        _wait_until(lambda: tab.pick_list_panel._loaded_key == ("TST", "bo1") and not tab.pick_list_panel.task.running)

        assert tab.live_panel.last_result["set_code"] == "TST"
        assert tab.live_panel.last_result["fmt"] == "bo1"
        assert not tab.colors_panel.empty_label.isVisibleTo(tab.colors_panel)
        assert "Best of 1" in tab.colors_panel.header_label.text()
        assert tab.colors_panel.color_table.rowCount() >= 5
        assert tab.colors_panel.picks_table.rowCount() == 3

        # Switch format to Bo3 -> propagates to Live pick, Pick list, AND Colors so far
        tab.fmt_bo3.click()
        _wait_until(
            lambda: (
                tab.live_panel.last_result is not None
                and tab.live_panel.last_result["fmt"] == "bo3"
                and not tab.live_panel.rank_task.running
                and tab.pick_list_panel._loaded_key == ("TST", "bo3")
                and not tab.pick_list_panel.task.running
            )
        )
        assert "Best of 3" in tab.colors_panel.header_label.text()

        # Switch set to SOS -> propagates to all three parts (Live pick re-ranks for SOS, Pick list loads SOS, Colors so far updates to SOS)
        tab.select_set("SOS")
        _wait_until(
            lambda: (
                tab.live_panel.last_result is not None
                and tab.live_panel.last_result["set_code"] == "SOS"
                and not tab.live_panel.rank_task.running
                and tab.pick_list_panel._loaded_key == ("SOS", "bo1")
                and not tab.pick_list_panel.task.running
            )
        )
        assert "SOS" in tab.colors_panel.header_label.text()
    finally:
        tab.wait(3000)
        tab.close()
        workers._closing = False


def test_mid_flight_request_not_lost_in_live_pick_or_pick_list(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    gate_rank = threading.Event()
    gate_stats = threading.Event()
    seen_ranks: list[str] = []
    seen_stats: list[tuple[str, str]] = []

    class SlowApi:
        def list_sets(self):
            return [_status("TST")]

        def draft_stats(self, sc, fmt="bo1", refresh=False):
            seen_stats.append((sc, fmt))
            if len(seen_stats) == 1:
                gate_stats.wait(2.0)
            return fake_api.draft_stats(sc, fmt=fmt, refresh=refresh)

        def rank_draft_pack(self, sc, pack, picked=None, fmt="bo1", sort="value"):
            seen_ranks.append(fmt)
            if len(seen_ranks) == 1:
                gate_rank.wait(2.0)
            return fake_api.rank_draft_pack(sc, pack, picked, fmt=fmt, sort=sort)

        def live_draft_state(self, log_path=None):
            return fake_api.live_draft_state(log_path=log_path)

    tab = DraftAssistantTab(SlowApi())
    try:
        tab.refresh_sets([_status("TST")])
        tab.show()
        tab.live_panel.manual_pack_edit.setPlainText("Dawn Knight\nTide Drake")
        tab.live_panel.rank_manual_pack()
        _wait_until(lambda: tab.live_panel.rank_task.running and tab.pick_list_panel.task.running)

        # Switch format to Bo3 while BOTH Live pick and Pick list workers are mid-flight
        tab.fmt_bo3.click()
        gate_rank.set()
        gate_stats.set()

        _wait_until(
            lambda: (
                tab.live_panel.last_result is not None
                and tab.live_panel.last_result["fmt"] == "bo3"
                and not tab.live_panel.rank_task.running
                and tab.pick_list_panel._loaded_key == ("TST", "bo3")
                and not tab.pick_list_panel.task.running
            )
        )
        assert seen_ranks[-1] == "bo3"
        assert seen_stats[-1] == ("TST", "bo3")
    finally:
        gate_rank.set()
        gate_stats.set()
        tab.wait(3000)
        tab.close()
        workers._closing = False


def test_empty_states_are_clean_single_muted_lines(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    # 1. No Arena log found
    missing_log = tmp_path / "no_such_dir" / "Player.log"
    tab = DraftAssistantTab(fake_api, log_path=missing_log)
    errors: list[str] = []
    tab.errorOccurred.connect(lambda short, tb: errors.append(tb or short))
    try:
        # Add a provisional set to fake_api to test provisional pick-only state cleanly
        statuses = [_status("ECL", has_picks=False), _status("TST", provisional=True, has_picks=True)]
        tab.refresh_sets(statuses)
        tab.show()

        # State A: set with no pick data (ECL)
        _wait_until(lambda: tab.pick_list_panel._loaded_key == ("ECL", "bo1") and not tab.pick_list_panel.task.running)
        assert tab.pick_list_panel.message.isVisibleTo(tab.pick_list_panel)
        assert "no premierdraft pick data" in tab.pick_list_panel.message.text().lower()

        # State B: no Arena log found
        tab.live_panel.read_arena_log(quiet=True)
        _wait_until(lambda: not tab.live_panel.log_task.running and tab.live_panel.draft_state is not None)
        assert tab.live_panel.draft_state["available"] is False
        assert "not found" in tab.live_panel.pack_header.text().lower()
        assert tab.live_panel.table.rowCount() == 0

        # State C: unmodelled set named by Arena log (XYZ not in statuses)
        live_pick.reset_tail_cache()
        unmod_log = tmp_path / "unmodelled_Player.log"
        unmod_log.write_text(
            '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
            '{"DraftId":"d1","EventName":"PremierDraft_XYZ_20261128","SelfPack":1,"SelfPick":1,"PackCards":"111,222"}\n',
            encoding="utf-8",
        )
        tab.live_panel._log_path = str(unmod_log)
        tab.live_panel.read_arena_log(quiet=True)
        _wait_until(lambda: not tab.live_panel.log_task.running and (tab.live_panel.draft_state or {}).get("set_code") == "XYZ")
        assert tab.live_panel.table.rowCount() == 0
        assert any("no model" in ln.lower() for ln in tab.live_panel.warn_box.lines)

        # State D: provisional set (pick data with provisional flag shows clean banner + table, no crash)
        fake_api._models["TST"]["provisional"] = True
        tab.select_set("TST")
        _wait_until(lambda: tab.pick_list_panel._loaded_key == ("TST", "bo1") and not tab.pick_list_panel.task.running)
        assert tab.pick_list_panel.table.isVisibleTo(tab.pick_list_panel)
        assert tab.pick_list_panel.model.rowCount() > 0

        assert errors == []
    finally:
        fake_api.reset()
        tab.wait(3000)
        tab.close()
        workers._closing = False


def test_legacy_draft_tab_and_live_pick_dialog_still_work(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    dtab = DraftTab(fake_api)
    dlg = LivePickHelperDialog(fake_api, statuses=[_status("TST")])
    try:
        dtab.refresh_sets([_status("TST")])
        dtab.show()
        _wait_until(lambda: dtab._loaded_key == ("TST", "bo1") and not dtab.task.running)
        assert dtab.model.rowCount() > 0
        assert dlg.panel.selected_set() == "TST"
    finally:
        dtab.wait(3000)
        dtab.close()
        dlg.close()
        workers._closing = False
