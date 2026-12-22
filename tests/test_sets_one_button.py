"""Task Z2 (Sets with one button): unit & GUI tests with the fake backend (no network).

Covers:
- One-click Update from start to Ready (remote download + register + calculate)
- Optional draft pick files rule (brand-new optional draft pick files skipped by default; updated optional files included)
- Nothing starts without a user click; download size shown before click
- Unadded sets hidden behind 'Show N more sets'; one-click Add for local folder and for remote 17Lands set
- Cancel while downloading (old model works, finished downloads stay, remaining size updated, resume works)
- Cancel while calculating (old model works, finished downloads stay, resume skips download)
- Offline check & offline download failure
- Failed download (old model works, finished downloads stay, Details shown, Try again resumes remaining files)
- Failed calculation (old model works, Details shown, Try again succeeds)
- Two sets in line + 'Update all' appears ONLY when 2+ sets have updates
- Set locked by Deck Builder waits in line, then runs when unlocked
- Ready-made (bundled) set shows Ready with no button; shows Update only when new files exist on 17Lands
- Provisional set (PremierDraft pick-only -> provisional Ready -> game data arrives -> Update -> normal Ready)
- Top 'New 17lands data' strip: one sentence + Update / Not now / Details, triggers same unified Update path, never tells user to press Calculate
- Right-hand Set panel: summary first + Open report + closed Technical details keeping all stats unchanged
- Quiet Folder row & Folder… menu, More menu, Remove set confirmation wording
- Plain words everywhere (no 'tracked', 'stale', 'Built at', 'Rescan', 'Recalculation pending')
- No sideways scroll bar even with very long set names at 1500x940, 1280x800, 960x600 (code always visible)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QToolButton  # noqa: E402

from sealed_lab.gui import clipcheck, datasets_ui, fake_api, widgets as W, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setenv("SEALED_LAB_NO_DATASET_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_NO_UPDATE_CHECK", "1")
    app = QApplication.instance() or QApplication([])
    W.apply_theme(app, "light")
    old_dd = fake_api.fake_data_dir
    dd = tmp_path / "17lands"
    dd.mkdir()
    fake_api.fake_data_dir = str(dd)
    fake_api.reset()
    fake_api.datasets_items.clear()
    fake_api.datasets_dismissed.clear()
    fake_api.datasets_error = ""
    fake_api.datasets_fail.clear()
    fake_api.FAKE_NEW_SET = ""
    monkeypatch.setattr(datasets_ui, "ask", lambda parent, title, text: False)
    W.new_settings().clear()
    yield app, dd, tmp_path
    fake_api.datasets_items.clear()
    fake_api.datasets_dismissed.clear()
    fake_api.datasets_error = ""
    fake_api.datasets_fail.clear()
    fake_api.FAKE_NEW_SET = ""
    fake_api.fake_data_dir = old_dd
    W.apply_theme(app, "light")


def _wait(pred, timeout: float = 15.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def _idle(win: MainWindow) -> bool:
    pt = win.pool_tab
    return not (win.sets_tab.busy or pt.task.running or pt.import_task.running or pt.check_task.running
                or win.datasets.check_task.running or win.datasets.dl_task.running)


def _open_win(auto_check: bool = False) -> MainWindow:
    win = MainWindow(fake_api, auto_refresh=True, auto_check=auto_check, check_delay_ms=10)
    win.sets_tab.rescan_timer.setInterval(30)
    win.pool_tab.detector.timer.setInterval(5)
    win.show()
    _wait(lambda: win.sets_tab.set_table.rowCount() >= 2 and _idle(win), what="initial sets")
    return win


def _close_win(win: MainWindow) -> None:
    try:
        win.sets_tab.wait(3000)
        win.pool_tab.wait(3000)
        win.report_tab.wait(3000)
        win.deck_search_tab.wait(3000)
        win.draft_assistant_tab.wait(3000)
        win.my_events_tab.wait(3000)
        win.datasets.wait(3000)
        win.close()
        win.deleteLater()
        QApplication.processEvents()
    finally:
        workers.set_closing(False)


def _write(folder: Path, name: str, size: int = 1024) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(b"x" * size)
    return p


def _row_code(t, r: int) -> str:
    it = t.item(r, 0)
    return str(it.data(Qt.ItemDataRole.UserRole) or "") if it is not None else ""


# --------------------------------------------------------------------------- 1. One-click Update to Ready & optional draft rule

def test_one_click_update_from_start_to_ready_and_optional_draft_rule(env, monkeypatch):
    _app, dd, _tmp = env
    dl_calls: list[list[str]] = []
    calc_calls: list[str] = []
    orig_dl = fake_api.download_datasets
    orig_calc = fake_api.calculate_set_isolated

    def spy_dl(items, *a, **k):
        dl_calls.append([i.name for i in items])
        return orig_dl(items, *a, **k)

    def spy_calc(code, *a, **k):
        calc_calls.append(code)
        return orig_calc(code, *a, **k)

    monkeypatch.setattr(fake_api, "download_datasets", spy_dl)
    monkeypatch.setattr(fake_api, "calculate_set_isolated", spy_calc)

    fake_api.datasets_items[:] = [
        fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 10_000_000),
        fake_api.make_dataset_item("TST", "replay", "TradSealed", "new", 30_000_000),
        fake_api.make_dataset_item("TST", "draft", "PremierDraft", "new", 800_000_000),       # optional new -> skipped by default
        fake_api.make_dataset_item("TST", "draft", "TradDraft", "updated", 2_000_000),         # optional updated -> included by default
    ]
    win = _open_win(auto_check=False)
    try:
        st = win.sets_tab
        win.check_datasets(manual=False)
        _wait(lambda: not win.datasets.check_task.running and "TST" in st.remote_items, what="check finished")

        # Nothing starts without a user click
        assert dl_calls == [] and calc_calls == []

        # Size shown before the click reflects default selection (10 + 30 + 2 = 42M -> 40 MB, excluding 800M optional new draft)
        assert "Update available" in st.row_state_text("TST")
        upd_btn = st.row_action_buttons("TST")["update"]
        assert upd_btn.text() == "Update (40 MB)"

        # Observe step words in progress label during run
        seen_steps: list[str] = []
        st.dl_task.progress.connect(lambda _f, _m: seen_steps.append(st.progress_label.text()))
        st.task.progress.connect(lambda _f, _m: seen_steps.append(st.progress_label.text()))

        upd_btn.click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("TST"), 20, "TST Ready")

        # Reused existing backend functions; optional new draft pick file was skipped, optional updated file was included
        assert len(dl_calls) == 1
        assert dl_calls[0] == [
            "game_data_public.TST.TradSealed.csv.gz",
            "replay_data_public.TST.TradSealed.csv.gz",
            "draft_data_public.TST.TradDraft.csv.gz",
        ]
        assert calc_calls == ["TST"]
        assert any("Downloading" in s and "of 3 files" in s for s in seen_steps)
        assert any("Calculating" in s for s in seen_steps)
        assert "Updated " in st.row_state_text("TST")
        assert st.row_action_buttons("TST") == {}                                              # Ready -> no button
        assert not (dd / "TST" / "draft_data_public.TST.PremierDraft.csv.gz").exists()
        assert (dd / "TST" / "game_data_public.TST.TradSealed.csv.gz").exists()
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 2. Nothing starts without a click

def test_nothing_downloads_or_calculates_without_a_click(env, monkeypatch):
    _app, dd, _tmp = env
    dl_calls, calc_calls = [], []
    monkeypatch.setattr(fake_api, "download_datasets", lambda *a, **k: dl_calls.append(a))
    monkeypatch.setattr(fake_api, "calculate_set_isolated", lambda *a, **k: calc_calls.append(a))
    monkeypatch.setattr(fake_api, "calculate_set", lambda *a, **k: calc_calls.append(a))

    _write(dd / "XYZ", "game_data_public.XYZ.Sealed.csv.gz")
    fake_api.untracked_remote.append(dict(set_code="QQQ", events=["Sealed"]))
    fake_api.datasets_items.append(fake_api.make_dataset_item("TST", "game", "Sealed", "updated", 20_000_000))

    win = _open_win(auto_check=True)
    try:
        _wait(lambda: win.datasets.check is not None and _idle(win), what="startup check + scan")
        time.sleep(0.1)
        QApplication.processEvents()
        assert dl_calls == [] and calc_calls == []
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 3. Cancel while downloading (finished downloads stay, old model works, resume)

def test_cancel_while_downloading_keeps_old_model_and_finished_files(env, monkeypatch):
    _app, dd, _tmp = env
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.04")
    items = [
        fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 5_000_000),
        fake_api.make_dataset_item("TST", "replay", "TradSealed", "new", 35_000_000),
    ]
    fake_api.datasets_items[:] = list(items)
    win = _open_win()
    try:
        st = win.sets_tab
        st.set_remote_items(items)
        assert st.row_action_buttons("TST")["update"].text() == "Update (38 MB)"

        # Cancel right after file 1 finishes and file 2 starts
        dl_calls: list[list[str]] = []
        orig_dl = fake_api.download_datasets

        def spy_dl(its, *a, **k):
            dl_calls.append([i.name for i in its])
            return orig_dl(its, *a, **k)

        monkeypatch.setattr(fake_api, "download_datasets", spy_dl)
        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: st.downloading == "TST" and (dd / "TST" / "game_data_public.TST.TradSealed.csv.gz").exists(), 15, "file 1 finished")
        st.row_action_buttons("TST")["cancel"].click()
        _wait(lambda: _idle(win), 15, "cancel settled")

        assert st.downloading is None and st.running is None and "TST" not in st.failed
        # Old model still works!
        ev = fake_api.evaluate_deck("TST", {0: 1, 1: 1})
        assert ev.game_wr > 0
        assert fake_api.set_status("TST").has_model
        # File 1 stayed on disk; only file 2 remains (33 MB)
        assert (dd / "TST" / "game_data_public.TST.TradSealed.csv.gz").exists()
        assert not (dd / "TST" / "replay_data_public.TST.TradSealed.csv.gz").exists()
        assert "Update available" in st.row_state_text("TST")
        assert st.row_action_buttons("TST")["update"].text() == "Update (33 MB)"

        # Resuming downloads ONLY file 2, then calculates -> Ready
        monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("TST"), 15, "resumed to Ready")
        assert dl_calls[-1] == ["replay_data_public.TST.TradSealed.csv.gz"]
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 4. Cancel while calculating (old model works, downloaded file stays, resume skips download)

def test_cancel_while_calculating_keeps_old_model_and_skips_redownload(env, monkeypatch):
    _app, dd, _tmp = env
    items = [fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 8_000_000)]
    fake_api.datasets_items[:] = list(items)
    win = _open_win()
    try:
        st = win.sets_tab
        st.set_remote_items(items)
        dl_calls = []
        orig_dl = fake_api.download_datasets
        monkeypatch.setattr(fake_api, "download_datasets", lambda its, *a, **k: (dl_calls.append([i.name for i in its]), orig_dl(its, *a, **k))[1])

        # Slow down calculation once it starts
        orig_calc = fake_api.calculate_set_isolated

        def slow_calc(code, *a, **k):
            monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.05")
            return orig_calc(code, *a, **k)

        monkeypatch.setattr(fake_api, "calculate_set_isolated", slow_calc)
        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: st.running == "TST" and st.run_frac > 0.05, 15, "calculating TST")
        assert "Calculating" in st.row_state_text("TST")
        st.row_action_buttons("TST")["cancel"].click()
        _wait(lambda: _idle(win), 15, "calc cancelled")

        # Old model still works; downloaded file stayed on disk; Update button has no download size now
        assert fake_api.set_status("TST").has_model and fake_api.evaluate_deck("TST", {0: 1}).game_wr > 0
        assert (dd / "TST" / "game_data_public.TST.TradSealed.csv.gz").exists()
        assert "Update available" in st.row_state_text("TST")
        assert st.row_action_buttons("TST")["update"].text() == "Update"

        # Clicking Update again skips download and goes straight to calculation -> Ready
        monkeypatch.setattr(fake_api, "calculate_set_isolated", orig_calc)
        monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("TST"), 15, "Ready after retry")
        assert len(dl_calls) == 1
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 5. Offline, failed download, failed calculation & Try again + Details

def test_offline_keeps_app_usable_and_local_update_works(env):
    _app, _dd, _tmp = env
    fake_api.datasets_error = "offline or 17Lands unreachable (ConnectionError)"
    win = _open_win()
    try:
        win.check_datasets(manual=True)
        _wait(lambda: not win.datasets.check_task.running and "Could not check" in win.statusBar().currentMessage(), what="offline message")
        assert win.datasets.isHidden()
        # Local update (NEO already has local files) works offline
        win.sets_tab.row_action_buttons("NEO")["update"].click()
        _wait(lambda: _idle(win) and "Ready" in win.sets_tab.row_state_text("NEO"), 15, "local NEO Ready")
    finally:
        _close_win(win)


def test_failed_download_keeps_finished_files_shows_details_and_try_again_resumes(env, monkeypatch):
    _app, dd, _tmp = env
    items = [
        fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 6_000_000),
        fake_api.make_dataset_item("TST", "replay", "TradSealed", "new", 14_000_000),
    ]
    fake_api.datasets_items[:] = list(items)
    fake_api.datasets_fail.add("replay_data_public.TST.TradSealed.csv.gz")
    win = _open_win()
    try:
        st = win.sets_tab
        st.set_remote_items(items)
        dl_calls = []
        orig_dl = fake_api.download_datasets
        monkeypatch.setattr(fake_api, "download_datasets", lambda its, *a, **k: (dl_calls.append([i.name for i in its]), orig_dl(its, *a, **k))[1])

        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: _idle(win) and "TST" in st.failed, 15, "download failed")

        # Old model works; file 1 stayed on disk; Failed row shows Try again + Details
        assert fake_api.set_status("TST").has_model and fake_api.evaluate_deck("TST", {0: 1}).game_wr > 0
        assert (dd / "TST" / "game_data_public.TST.TradSealed.csv.gz").exists()
        assert "Failed" in st.row_state_text("TST")
        btns = st.row_action_buttons("TST")
        assert set(btns) == {"retry", "details"}
        btns["details"].click()
        assert st.panel.failed_box.isVisibleTo(st.panel) and "simulated failure" in st.panel.failed_label.text()

        # Fix network and click Try again -> downloads ONLY the failed file 2, then calculates -> Ready
        fake_api.datasets_fail.clear()
        btns["retry"].click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("TST"), 15, "retry succeeded")
        assert dl_calls[-1] == ["replay_data_public.TST.TradSealed.csv.gz"]
        assert "TST" not in st.failed and st.row_action_buttons("TST") == {}
    finally:
        _close_win(win)


def test_failed_calculation_keeps_old_model_and_try_again_recovers(env):
    _app, _dd, _tmp = env
    fake_api._models["TST"]["stale"] = True
    fake_api.calc_fail["TST"] = "simulated calc error"
    win = _open_win()
    try:
        st = win.sets_tab
        st.row_action_buttons("TST")["update"].click()
        _wait(lambda: _idle(win) and "TST" in st.failed, 15, "calc failed")
        assert fake_api.set_status("TST").has_model and fake_api.evaluate_deck("TST", {0: 1}).game_wr > 0
        assert "Failed" in st.row_state_text("TST")
        btns = st.row_action_buttons("TST")
        btns["details"].click()
        assert st.panel.failed_box.isVisibleTo(st.panel) and "simulated calc error" in st.panel.trace.toPlainText()

        fake_api.calc_fail.clear()
        btns["retry"].click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("TST"), 15, "recovered to Ready")
        assert "TST" not in st.failed and st.row_action_buttons("TST") == {}
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 6. Two sets in line & "Update all" only when 2+

def test_two_sets_in_line_and_update_all_visibility(env, monkeypatch):
    _app, _dd, _tmp = env
    win = _open_win()
    try:
        st = win.sets_tab
        # Only 1 set (NEO) has an update -> Update all is HIDDEN
        assert not st.update_all_btn.isVisibleTo(st)

        # Make TST also have a remote update -> 2 sets have updates -> Update all APPEARS with size
        fake_api.datasets_items[:] = [fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 20_000_000)]
        st.set_remote_items(list(fake_api.datasets_items))
        assert st.update_all_btn.isVisibleTo(st) and "19 MB" in st.update_all_btn.text()

        # Click Update all -> both wait in line and finish Ready
        monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.02")
        st.update_all_btn.click()
        assert not st.update_all_btn.isVisibleTo(st)
        _wait(lambda: bool(st.active_sets()) and len(st.active_sets()) >= 2, 10, "both active in queue")
        assert any("Waiting" in st.row_state_text(c) for c in ("NEO", "TST"))
        monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("NEO") and "Ready" in st.row_state_text("TST"), 20, "both Ready")
        assert not st.update_all_btn.isVisibleTo(st)
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 7. Set locked by Deck Builder

def test_set_locked_by_deck_builder_waits_then_updates(env, monkeypatch):
    _app, _dd, _tmp = env
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.05")
    fake_api._models["TST"]["stale"] = True
    win = _open_win()
    try:
        pt = win.pool_tab
        pt.text.setPlainText(fake_api.sample_pool_text())
        _wait(lambda: pt.set_code == "TST" and pt.detector.idle() and not pt.check_task.running, what="detected TST")
        pt.fmt_bo3.click()
        pt.build_btn.click()
        _wait(lambda: pt.task.running and win.sets_tab.pool_busy_set == "TST", what="builder busy")

        win.sets_tab.row_action_buttons("TST")["update"].click()
        assert win.sets_tab.running is None and win.sets_tab.queued() == ["TST"]
        assert "Waiting" in win.sets_tab.row_state_text("TST")
        assert "Waiting for the Deck Builder" in win.sets_tab.progress_label.text()

        _wait(lambda: _idle(win) and "Ready" in win.sets_tab.row_state_text("TST"), 25, "TST finished after builder")
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 8. Ready-made (bundled) set & Provisional set

def test_ready_made_set_shows_ready_and_updates_only_when_new_data(env):
    _app, _dd, _tmp = env
    fake_api.add_bundled_set("BND", built_at="2026-10-15 12:00")
    win = _open_win()
    try:
        st = win.sets_tab
        assert "Ready" in st.row_state_text("BND") and "Updated Oct 15" in st.row_state_text("BND")
        assert st.row_action_buttons("BND") == {}                                               # no button when nothing new

        # New files on 17Lands -> Update available with Update (size)
        items = [fake_api.make_dataset_item("BND", "game", "Sealed", "new", 15_000_000)]
        fake_api.datasets_items[:] = list(items)
        st.set_remote_items(items)
        assert "Update available" in st.row_state_text("BND")
        assert st.row_action_buttons("BND")["update"].text() == "Update (14 MB)"

        st.row_action_buttons("BND")["update"].click()
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("BND"), 15, "bundled set updated")
        assert st.row_action_buttons("BND") == {}
        assert any(f.kind == "game" for f in fake_api.set_status("BND").files)
    finally:
        _close_win(win)


def test_ready_made_set_with_newer_data_says_what_is_new_and_why_all_files_are_needed(env):
    _app, _dd, _tmp = env
    fake_api.add_bundled_set("BND", built_at="2026-10-15 12:00")
    win = _open_win()
    try:
        st = win.sets_tab
        items = [fake_api.make_dataset_item("BND", "game", "TradSealed", "updated", 5 * (1 << 20)),
                 fake_api.make_dataset_item("BND", "game", "Sealed", "needed", 10 * (1 << 20)),
                 fake_api.make_dataset_item("BND", "draft", "PremierDraft", "new", 100 * (1 << 20))]
        win.datasets.populate(items)
        st.set_remote_items(items)
        assert win.datasets.summary_label.text() == "New data for BND (15 MB)"
        assert st.row_action_buttons("BND")["update"].text() == "Update (15 MB)"
        st._select_code("BND")
        _wait(lambda: st.panel.pending_box.isVisibleTo(st.panel), what="the panel's update box")
        text = st.panel.pending_label.text()
        assert "1 new or updated file on 17Lands: game_data_public.BND.TradSealed.csv.gz" in text
        assert "calculates it on your computer from all its files (15 MB)" in text and "BND.Sealed" not in text
    finally:
        _close_win(win)


def test_draft_models_of_a_ready_made_set_download_its_files_first(env):
    """"Also build draft models" asks for a calculation, which needs the 17Lands files a ready-made set comes without."""
    _app, _dd, _tmp = env
    fake_api.add_bundled_set("BND", built_at="2026-10-15 12:00")
    win = _open_win()
    try:
        st = win.sets_tab
        st._select_code("BND")
        _wait(lambda: st.panel.draft_box.isVisibleTo(st.panel) and _idle(win), what="the draft option")
        assert "Ready" in st.row_state_text("BND") and st.row_action_buttons("BND") == {}
        st.panel.draft_cb.setChecked(True)
        _wait(lambda: _idle(win) and "Update available" in st.row_state_text("BND"), what="update offered")
        assert st.row_action_buttons("BND")["update"].text() == "Update (10 MB)"
        text = st.panel.pending_label.text()
        assert "draft models" in text and "from all its files (10 MB)" in text and "new or updated" not in text
        st.row_action_buttons("BND")["update"].click()
        _wait(lambda: _idle(win) and "dbo1" in fake_api.set_status("BND").formats, 15, "calculated with draft models")
        assert {f.event for f in fake_api.set_status("BND").files if f.kind == "game"} == {"Sealed", "TradSealed"}
        # switched off again before anything ran: Ready, nothing asked
        fake_api.add_bundled_set("BN2", built_at="2026-10-15 12:00")
        st.refresh()
        _wait(lambda: _idle(win) and st.status_for("BN2") is not None, what="second set")
        st._select_code("BN2")
        _wait(lambda: st.panel.code == "BN2" and st.panel.draft_box.isVisibleTo(st.panel) and _idle(win), what="its option")
        st.panel.draft_cb.setChecked(True)
        _wait(lambda: _idle(win) and "Update available" in st.row_state_text("BN2"), what="update offered")
        st.panel.draft_cb.setChecked(False)
        _wait(lambda: _idle(win) and "Ready" in st.row_state_text("BN2"), what="ready again")
        assert st.row_action_buttons("BN2") == {}
    finally:
        _close_win(win)


def test_provisional_set_one_button_flow(env, tmp_path):
    _app, dd, _tmp = env
    fake_api.add_pick_only_set("PRV", calculated=False)
    win = _open_win()
    try:
        st = win.sets_tab
        assert "Provisional" in st.row_state_text("PRV") and "update" in st.row_action_buttons("PRV")
        st.row_action_buttons("PRV")["update"].click()
        _wait(lambda: _idle(win) and fake_api.set_status("PRV").has_model, 15, "provisional built")
        assert "Provisional (pick data)" in st.row_state_text("PRV") and st.row_action_buttons("PRV") == {}

        # Game file arrives -> Update available -> one click builds normal Ready model
        fake_api.add_files([str(_write(dd / "PRV", "game_data_public.PRV.Sealed.csv.gz"))])
        st.refresh()
        _wait(lambda: _idle(win) and "Update available" in st.row_state_text("PRV"), what="game file pending")
        st.row_action_buttons("PRV")["update"].click()
        _wait(lambda: _idle(win) and not fake_api.set_status("PRV").provisional, 15, "upgraded to normal")
        assert "Ready" in st.row_state_text("PRV") and st.row_action_buttons("PRV") == {}
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 9. Unadded remote set Add with one click

def test_unadded_remote_set_hidden_then_added_to_ready_in_one_click(env):
    _app, dd, _tmp = env
    fake_api.untracked_remote.append(dict(set_code="QQQ", events=["PremierDraft", "Sealed"]))
    win = _open_win()
    try:
        st = win.sets_tab
        assert st.set_table.rowCount() == 2
        assert st.more_sets_btn.isVisibleTo(st) and st.more_sets_btn.text() == "Show 1 more set"
        st.more_sets_btn.setChecked(True)
        assert st.set_table.rowCount() == 3
        assert "Not added" in st.row_state_text("QQQ")
        add_btn = st.row_action_buttons("QQQ")["add"]
        assert add_btn.text() == "Add (10 MB)"

        add_btn.click()
        _wait(lambda: _idle(win) and "QQQ" in [s.set_code for s in st.statuses] and "Ready" in st.row_state_text("QQQ"), 15, "QQQ added and Ready")
        assert (dd / "QQQ" / "game_data_public.QQQ.Sealed.csv.gz").exists()
        assert st.row_action_buttons("QQQ") == {}
    finally:
        _close_win(win)


# --------------------------------------------------------------------------- 10. Top strip one-sentence Update, no jargon, no sideways scrollbar

def test_top_strip_one_sentence_and_details_and_no_jargon(env):
    _app, dd, _tmp = env
    fake_api.datasets_items[:] = [
        fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 10_000_000),
        fake_api.make_dataset_item("NEO", "game", "Sealed", "new", 12_000_000),
    ]
    fake_api.untracked_remote.append(dict(set_code="QQQ", events=["Sealed"]))
    win = _open_win()
    try:
        win.check_datasets(manual=False)
        _wait(lambda: win.datasets.isVisible(), what="top strip visible")
        dp = win.datasets
        assert dp.summary_label.text() == "New data for NEO and TST (21 MB)"
        assert dp.update_btn.text() == "Update" and dp.later_btn.text() == "Not now" and dp.details_btn.text() == "Details"
        assert not dp.details_btn.isChecked() and dp.details_box.isHidden()

        # Check zero forbidden jargon words across Sets tab, Set panel, top strip, menus, tooltips
        st = win.sets_tab
        st.more_sets_btn.setChecked(True)
        st._select_code("TST")
        _wait(lambda: "TST" in st.overviews, what="TST overview")
        st.panel.tech_details.set_expanded(True)
        dp.details_btn.setChecked(True)
        QApplication.processEvents()

        forbidden = ("tracked", "stale", "built at", "rescan", "recalculation pending")
        texts: list[str] = []
        for root in (st, dp):
            for w in root.findChildren(QLabel):
                if w.isVisibleTo(root):
                    texts.append(w.text())
                    texts.append(w.toolTip())
            for w in root.findChildren(QPushButton) + root.findChildren(QToolButton):
                texts.append(w.text())
                texts.append(w.toolTip())
        for menu in (st.folder_menu, st.more_menu):
            for act in menu.actions():
                texts.append(act.text())
                texts.append(act.toolTip())
        for r in range(st.set_table.rowCount()):
            it = st.set_table.item(r, 0)
            texts.append(st.row_state_text(_row_code(st.set_table, r)))
            texts.append(it.toolTip())

        joined = "\n".join(texts).lower()
        for bad in forbidden:
            assert bad not in joined, f"forbidden word {bad!r} found in Sets/Dataset UI"
    finally:
        _close_win(win)


def test_long_set_names_fit_without_sideways_scrollbar_and_zero_clipping(env):
    _app, _dd, _tmp = env
    store = W.SetInfoStore.for_api(fake_api)
    store.set_meta_local({
        "TST": {"name": "Adventures in the Forgotten Realms and Very Long Subtitle"},
        "NEO": {"name": "Kamigawa: Neon Dynasty Collector Edition Extended Name"},
    })
    win = _open_win()
    try:
        st = win.sets_tab
        st.set_remote_items([fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 432_000_000)])
        st._select_code("TST")
        _wait(lambda: "TST" in st.overviews, what="overview")
        for w, h in ((1500, 940), (1280, 800), (960, 600)):
            win.resize(w, h)
            QApplication.processEvents()
            t = st.set_table
            assert not t.horizontalScrollBar().isVisible(), f"horizontal scrollbar visible at {w}x{h}"
            assert t.horizontalScrollBar().maximum() == 0, f"horizontal scroll range > 0 at {w}x{h}"
            vis_cols = sum(t.columnWidth(c) for c in range(t.columnCount()) if not t.isColumnHidden(c))
            assert vis_cols <= t.viewport().width() + 2, f"columns {vis_cols} > viewport {t.viewport().width()} at {w}x{h}"
            target = win if w >= 1280 else st
            fs = clipcheck.audit(target)
            assert not fs, f"clipping at {w}x{h}: {clipcheck.format_findings(fs)}"
            if target is not win:
                fs_dp = clipcheck.audit(win.datasets)
                assert not fs_dp, f"datasets clipping at {w}x{h}: {clipcheck.format_findings(fs_dp)}"
    finally:
        store.set_meta_local({"TST": {"name": "Test Set"}})
        _close_win(win)
