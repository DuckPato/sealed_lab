"""Task KK: one shared set and Bo1 | Bo3 choice owned by MainWindow (plan step 3).

Covers:
- Shared SetCombo (newest first) and compact Bo1 | Bo3 toggle at the top right of the tab bar
- All 6 tabs visible without scroll arrows at 1280x720 and zero clipping (Day & Night, 100% & 150%)
- Changing shared set / Bo / mode updates Report, Draft Assistant (Live pick, Pick list, Colors so far),
  Format Discovery, Format Explorer pages, Deck Builder Pool trainer, and Deck Search's starting set
- Duplicate per-tab set and Bo pickers removed; Deck Search keeps its own filters
- Pasted/opened pool keeps detected set without changing shared set, showing muted "This pool is <CODE>"
- Arena events (live draft, My Events Open in Deck Builder, Arena log import) set shared set, mode and Bo,
  unless another set is being calculated in Sets
- Missing format (SOS Bo1, set without draft model) keeps per-tab messages without altering shared choice
- Shared set, mode and Bo survive a restart
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ["SEALED_LAB_FAKE_API"] = "1"
os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
_CFG = tempfile.mkdtemp(prefix="sealed_lab_kk_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QRadioButton  # noqa: E402

from sealed_lab.gui import clipcheck, fake_api, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.widgets import SetCombo, apply_theme, new_settings  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def wait_until(pred, timeout: float = 15.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def _add_second_modelled_set(code: str = "HOB") -> None:
    """Add a second modelled set alongside TST in fake_api."""
    sc = code.upper()
    fake_api._models[sc] = dict(fake_api._models["TST"])
    fake_api._files[sc] = [
        fake_api._fi(f"/fake/{sc}/game_data_public.{sc}.Sealed.csv.gz", "game", sc, "Sealed", "bo1", 40000.0),
        fake_api._fi(f"/fake/{sc}/game_data_public.{sc}.TradSealed.csv.gz", "game", sc, "TradSealed", "bo3", 18000.0),
        fake_api._fi(f"/fake/{sc}/game_data_public.{sc}.PremierDraft.csv.gz", "game", sc, "PremierDraft", "draft", 90000.0),
        fake_api._fi(f"/fake/{sc}/draft_data_public.{sc}.PremierDraft.csv.gz", "draft", sc, "PremierDraft", "draft", 60000.0),
    ]


@pytest.fixture()
def make_win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    old = fake_api.fake_data_dir
    d = tmp_path / "17lands"
    d.mkdir()
    fake_api.fake_data_dir = str(d)
    made: list[MainWindow] = []

    def make(*, clear_settings: bool = True, extra_set: str | None = "HOB", no_bo1: str | None = None) -> MainWindow:
        fake_api.reset()
        if extra_set:
            _add_second_modelled_set(extra_set)
        if no_bo1:
            fake_api.add_no_bo1_set(no_bo1)
        if clear_settings:
            new_settings().clear()
        w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
        w.pool_tab.detector.timer.setInterval(5)
        w.resize(1280, 720)
        w.show()
        want_n = 2 + (1 if extra_set else 0) + (1 if no_bo1 else 0)
        wait_until(lambda: w.sets_tab.set_table.rowCount() >= want_n and not w.sets_tab.busy and bool(w.set_code()),
                   what="initial sets")
        made.append(w)
        return w

    yield make
    for w in made:
        w.close()
    QApplication.processEvents()
    apply_theme(qapp, "light")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.fake_data_dir = old


def test_shared_choice_corner_bar_no_duplicates_and_1280x720_fit(make_win):
    win = make_win()
    assert win.tabs.cornerWidget(Qt.Corner.TopRightCorner) is win.choice_bar
    assert isinstance(win.set_combo, SetCombo)
    assert [win.bo_switch.buttons[k].text() for k in ("bo1", "bo3")] == ["Bo1", "Bo3"]
    assert win.credit.isVisible()
    win.tabs.setCurrentWidget(win.my_events_tab)                                    # Bo1 | Bo3 means nothing in My Events
    assert win.bo_switch.isHidden() and not win.set_combo.isHidden()
    win.tabs.setCurrentWidget(win.report_tab)
    assert not win.bo_switch.isHidden()

    # Duplicate per-tab set and Bo pickers are gone
    assert not hasattr(win.report_tab, "set_combo")
    assert win.report_tab.findChildren(QRadioButton) == []
    assert win.pool_tab.findChildren(QRadioButton) == []
    assert not hasattr(win.pool_tab, "trainer_set_combo")
    assert not hasattr(win.draft_assistant_tab, "set_combo")
    assert win.draft_assistant_tab.findChildren(QRadioButton) == []
    assert not hasattr(win.format_explorer_tab.meta_page.header, "set_combo")
    assert not hasattr(win.format_explorer_tab.meta_page.header, "fmt_buttons")
    assert not hasattr(win.format_explorer_tab.pair_page, "set_combo")
    assert not hasattr(win.format_explorer_tab.pair_page, "fmt_combo")
    assert not hasattr(win.format_explorer_tab.compare_page, "pair_combo")
    assert not hasattr(win.format_explorer_tab.specialists_page, "fmt_combo")
    # Deck Search keeps its own set picker
    assert isinstance(win.deck_search_tab.set_combo, SetCombo)

    # At 1280x720 in Day and Night: all 6 tabs fit without scroll arrows and zero clipping
    bar = win.tabs.tabBar()
    for theme in ("light", "dark"):
        win.set_theme(theme)
        win.resize(1280, 720)
        QApplication.processEvents()
        assert bar.tabRect(bar.count() - 1).right() <= bar.width(), f"tab overflow in {theme}"
        findings = clipcheck.audit(win)
        t0 = time.monotonic()
        while findings and time.monotonic() - t0 < 3:                   # (the report may still be loading: the layout has 3 s to settle)
            QApplication.processEvents()
            time.sleep(0.02)
            findings = clipcheck.audit(win)
        assert findings == [], clipcheck.format_findings(findings)


def test_changing_shared_set_and_bo_updates_every_following_tab(make_win):
    win = make_win(extra_set="HOB")
    assert win.set_combo.findData("TST") >= 0 and win.set_combo.findData("HOB") >= 0

    # Switch shared choice to HOB + Bo3 + Sealed
    win.set_shared_choice(set_code="HOB", mode="sealed", bo="bo3")
    assert win.set_code() == "HOB" and win.bo() == "bo3" and win.mode() == "sealed"
    assert win.report_tab.set_code() == "HOB" and win.report_tab.fmt() == "bo3"
    assert win.draft_assistant_tab.set_code() == "HOB" and win.draft_assistant_tab.fmt() == "bo3"
    fe = win.format_explorer_tab
    assert fe.discovery_ctrl.set_code == "HOB" and fe.discovery_ctrl.fmt == "bo3"
    assert fe.pair_page.set_code() == "HOB" and fe.pair_page.fmt() == "bo3"
    assert fe.specialists_page.set_code() == "HOB" and fe.specialists_page.fmt() == "bo3"
    assert fe.compare_page.set_code() == "HOB" and fe.compare_page.pair() == "bo3"
    assert win.deck_search_tab.set_code() == "HOB"

    # Pool trainer follows shared set and Bo
    assert win.pool_tab.start_trainer()
    wait_until(lambda: win.pool_tab.trainer_state is not None and not win.pool_tab.task.running, what="HOB trainer")
    assert win.pool_tab.trainer_state["set_code"] == "HOB"
    assert win.pool_tab.trainer_state["fmt"] == "bo3"

    # Switch shared set to TST + Draft mode + Bo1 -> updates every following tab (including active trainer & Discovery fmt="draft")
    win.set_shared_choice(set_code="TST", mode="draft", bo="bo1")
    wait_until(
        lambda: win.pool_tab.trainer_state is not None
        and win.pool_tab.trainer_state["set_code"] == "TST"
        and not win.pool_tab.task.running,
        what="TST trainer",
    )
    assert win.report_tab.set_code() == "TST" and win.report_tab.fmt() == "bo1"
    assert win.draft_assistant_tab.set_code() == "TST" and win.draft_assistant_tab.fmt() == "bo1"
    assert fe.discovery_ctrl.set_code == "TST" and fe.discovery_ctrl.fmt == "draft"
    assert fe.pair_page.set_code() == "TST" and fe.pair_page.fmt() == "draft"
    assert fe.specialists_page.set_code() == "TST" and fe.specialists_page.fmt() == "draft"
    assert fe.compare_page.set_code() == "TST" and fe.compare_page.pair() == "bo1"
    assert win.deck_search_tab.set_code() == "TST"
    win.pool_tab.trainer_exit_btn.click()

    # Changing Deck Search's own set filter does NOT change MainWindow's shared set
    ix = win.deck_search_tab.set_combo.findData("HOB")
    win.deck_search_tab.set_combo.setCurrentIndex(ix)
    win.deck_search_tab._apply_set()
    assert win.deck_search_tab.set_code() == "HOB"
    assert win.set_code() == "TST"


def test_detected_pool_set_keeps_own_set_and_shows_mismatch_line(make_win, monkeypatch):
    win = make_win(extra_set="HOB")
    win.set_set("HOB")
    monkeypatch.setattr(fake_api, "detect_set", lambda text: dict(set_code="TST", matched=59, total=59, scores={"TST": 59}))
    win.tabs.setCurrentWidget(win.pool_tab)
    pt = win.pool_tab
    pt.text.setPlainText(fake_api.sample_pool_text())
    wait_until(lambda: pt.set_code == "TST" and pt.detector.idle() and not pt.check_task.running, what="TST detected")

    # Shared set is NOT changed by detecting a pasted pool; muted line explains the difference
    assert win.set_code() == "HOB"
    assert pt.set_code == "TST"
    assert pt.pool_set_diff_note.isVisibleTo(pt)
    assert pt.pool_set_diff_note.text() == "This pool is TST"

    # Matching shared set hides the mismatch line
    win.set_set("TST")
    assert not pt.pool_set_diff_note.isVisibleTo(pt)


def test_arena_events_set_shared_choice_unless_another_set_is_calculating(make_win, monkeypatch):
    win = make_win(extra_set="HOB")
    win.set_shared_choice(set_code="TST", mode="sealed", bo="bo1")

    # 1. Live draft read in Draft Assistant sets shared set, mode="draft", and Bo
    fake_state = dict(fake_api.live_draft_state(), set_code="HOB", event_name="TradDraft_HOB_20261101", draft_id="d_hob_1")
    monkeypatch.setattr(fake_api, "live_draft_state", lambda log_path=None: fake_state)
    win.draft_assistant_tab.live_panel.read_arena_log(quiet=True)
    wait_until(lambda: not win.draft_assistant_tab.live_panel.log_task.running and win.set_code() == "HOB",
               what="live draft updates shared choice")
    assert win.mode() == "draft" and win.bo() == "bo3" and win.set_code() == "HOB"

    # 2. My Events "Open in Deck Builder" for a Sealed Bo1 event sets shared set, mode="sealed", and bo="bo1"
    win.open_event_in_builder("TST", "bo1", fake_api.sample_pool_text())
    assert win.set_code() == "TST" and win.mode() == "sealed" and win.bo() == "bo1"

    # 3. While a calculation for another set ("NEO") is running in Sets tab, Arena events do NOT change shared choice
    win.sets_tab.running = "NEO"
    try:
        win.open_event_in_builder("HOB", "dbo3", fake_api.sample_pool_text())
        assert win.set_code() == "TST" and win.mode() == "sealed" and win.bo() == "bo1"

        fake_state2 = dict(fake_api.live_draft_state(), set_code="HOB", event_name="PremierDraft_HOB_20261102", draft_id="d_hob_2")
        monkeypatch.setattr(fake_api, "live_draft_state", lambda log_path=None: fake_state2)
        win.draft_assistant_tab.live_panel.read_arena_log(quiet=True)
        wait_until(lambda: not win.draft_assistant_tab.live_panel.log_task.running, what="live draft while calc")
        assert win.set_code() == "TST" and win.mode() == "sealed" and win.bo() == "bo1"
    finally:
        win.sets_tab.running = None


def test_missing_format_keeps_per_tab_messages_and_never_changes_shared_choice(make_win, monkeypatch):
    win = make_win(extra_set=None, no_bo1="SOS")
    monkeypatch.setattr(fake_api, "detect_set", lambda text: dict(set_code="TST", matched=59, total=59, scores={"TST": 59}))
    win.set_shared_choice(set_code="SOS", mode="sealed", bo="bo1")
    # Shared choice stays bo1 — NEVER flipped behind the user's back
    assert win.set_code() == "SOS" and win.bo() == "bo1" and win.mode() == "sealed"

    # Report shows Factionalized Sealed note while keeping shared bo1
    win.tabs.setCurrentWidget(win.report_tab)
    wait_until(lambda: win.report_tab.current is not None and not win.report_tab.task.running, what="SOS report")
    assert win.bo() == "bo1"
    assert win.report_tab.fmt_note.isVisibleTo(win.report_tab)
    assert "Factionalized Sealed" in win.report_tab.fmt_note.text()

    # Format Discovery shows its per-tab message while keeping shared bo1
    win.tabs.setCurrentWidget(win.format_explorer_tab)
    ctrl = win.format_explorer_tab.discovery_ctrl
    wait_until(lambda: ctrl.state == "empty" and not ctrl.task.running, what="SOS discovery bo1 empty")
    assert win.bo() == "bo1"
    assert "Factionalized Sealed" in ctrl.message

    # Draft mode on a set without draft models keeps Deck Builder's draft fallback note without flipping mode
    win.set_mode("draft")
    win.tabs.setCurrentWidget(win.pool_tab)
    win.pool_tab.text.setPlainText(fake_api.sample_pool_text())
    wait_until(lambda: win.pool_tab.set_code == "TST" and win.pool_tab.detector.idle(), what="TST detected")
    assert win.mode() == "draft"
    assert win.pool_tab.draft_note.isVisibleTo(win.pool_tab)


def test_shared_choice_survives_restart(make_win):
    win = make_win(extra_set="HOB")
    win.set_shared_choice(set_code="HOB", mode="draft", bo="bo3", save=True)
    assert str(new_settings().value("set_code")) == "HOB"
    assert str(new_settings().value("mode")) == "draft"
    assert str(new_settings().value("bo")) == "bo3"
    win.close()
    workers.set_closing(False)

    win2 = make_win(clear_settings=False, extra_set="HOB")
    assert win2.set_code() == "HOB"
    assert win2.mode() == "draft"
    assert win2.bo() == "bo3"
    assert win2.set_combo.currentData() == "HOB"
    assert win2.report_tab.mode_choice.mode() == "draft"
    assert win2.bo_switch.bo() == "bo3"
    assert win2.report_tab.set_code() == "HOB" and win2.report_tab.fmt() == "bo3" and win2.report_tab.mode() == "draft"
    assert win2.draft_assistant_tab.set_code() == "HOB" and win2.draft_assistant_tab.fmt() == "bo3"
    assert win2.format_explorer_tab.discovery_ctrl.set_code == "HOB"
    assert win2.format_explorer_tab.discovery_ctrl.fmt == "draft"


def test_150_percent_scale_has_no_clipping_and_all_tabs_fit(tmp_path):
    """Run MainWindow at QT_SCALE_FACTOR=1.5 in a fresh subprocess at 1280x720 logical (1920x1080 physical)."""
    script = tmp_path / "check_kk_150.py"
    script.write_text(
        "\n".join([
            "import os, sys, time",
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'",
            "os.environ['QT_SCALE_FACTOR'] = '1.5'",
            "os.environ['SEALED_LAB_FAKE_API'] = '1'",
            "os.environ['SEALED_LAB_FAKE_DELAY'] = '0.002'",
            f"os.environ['SEALED_LAB_SETTINGS'] = {str(tmp_path / 's150.ini')!r}",
            f"sys.path.insert(0, {str(ROOT)!r})",
            "if os.path.isdir(r'C:\\Windows\\Fonts'): os.environ.setdefault('QT_QPA_FONTDIR', r'C:\\Windows\\Fonts')",
            "from PySide6.QtWidgets import QApplication",
            "from sealed_lab.gui import clipcheck, fake_api",
            "from sealed_lab.gui.app import MainWindow",
            "from sealed_lab.gui.widgets import apply_theme",
            "app = QApplication([])",
            "apply_theme(app, 'light')",
            "fake_api.reset()",
            f"fake_api.fake_data_dir = {str(tmp_path)!r}",
            "win = MainWindow(fake_api, auto_refresh=True, auto_check=False)",
            "win.resize(1280, 720)",
            "win.show()",
            "t0 = time.monotonic()",
            "while time.monotonic() - t0 < 10:",
            "    app.processEvents()",
            "    if win.set_code() and not win.sets_tab.busy:",
            "        break",
            "    time.sleep(0.01)",
            "bar = win.tabs.tabBar()",
            "for theme in ('light', 'dark'):",
            "    win.set_theme(theme)",
            "    for tab in (win.report_tab, win.pool_tab, win.draft_assistant_tab, win.format_explorer_tab):",
            "        win.tabs.setCurrentWidget(tab)",
            "        for _ in range(10): app.processEvents(); time.sleep(0.01)",
            "        assert bar.tabRect(bar.count() - 1).right() <= bar.width(), f'tab overflow {theme} {tab}'",
            "        fs, t1 = clipcheck.audit(win), time.monotonic()",
            "        while fs and time.monotonic() - t1 < 3:   # (a page that has just loaded is laid out one pass later; a finding that stays is real)",
            "            app.processEvents(); time.sleep(0.01); fs = clipcheck.audit(win)",
            "        assert not fs, f'{theme} {type(tab).__name__}: ' + clipcheck.format_findings(fs)",
            "win.close()",
            "print('OK_150')",
        ]),
        encoding="utf-8",
    )
    res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert res.returncode == 0 and "OK_150" in res.stdout, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
