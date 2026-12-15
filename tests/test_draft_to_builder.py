"""Draft Assistant: "Open in Deck Builder" and "Copy pool"; the Deck Builder's "Copy pool"."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from sealed_lab.gui import fake_api, workers
from sealed_lab.gui.app import MainWindow
from tests.test_follow_draft_format import Api, qapp  # noqa: F401
from tests.test_draft_assistant_tab import _wait_until


@pytest.fixture()
def win(qapp, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()
    w = MainWindow(Api())
    w.show()
    _wait_until(lambda: "TST" in w.pool_tab.statuses)
    w.builds = []
    monkeypatch.setattr(w.pool_tab, "build", lambda: w.builds.append((w.pool_tab.set_code, w.pool_tab.fmt(), w.pool_tab.mode())))
    yield w
    w.close()
    workers._closing = False


def _full(api, event="PremierDraft_TST_20260625", n=42):
    names = [c["name"] for c in (fake_api._CARDS[i] for i in range(20))]
    api.draft(event, completed=True, pack_cards=[], picked_cards=[names[i % 20] for i in range(n)])


def test_full_draft_opens_and_builds(win):
    _full(win.api)
    tab = win.draft_assistant_tab
    assert tab.live_panel.draft_state is None or not tab.live_panel.current_picks()      # nothing was read yet: the button reads it
    tab.open_builder_btn.click()
    _wait_until(lambda: win.builds)
    assert win.tabs.currentWidget() is win.pool_tab and win.pool_tab.mode() == "draft"
    assert win.builds[0][0] == "TST" and win.builds[0][1].endswith("bo1")
    lines = win.pool_tab.text.toPlainText().splitlines()
    assert lines[0] == "Deck" and sum(int(ln.split(" ", 1)[0]) for ln in lines[1:]) == 42


def test_the_last_picks_are_read_on_the_click_and_a_part_draft_is_not_built(win):
    tab = win.draft_assistant_tab
    tab.live_panel.read_arena_log(quiet=True)
    _wait_until(lambda: tab.live_panel.last_result is not None and not tab.live_panel.rank_task.running)
    win.api.state = dict(win.api.state, picked_cards=win.api.state["picked_cards"] + [fake_api._CARDS[5]["name"], "98765"])
    tab.open_builder_btn.click()
    _wait_until(lambda: win.tabs.currentWidget() is win.pool_tab)
    assert fake_api._CARDS[5]["name"] in win.pool_tab.text.toPlainText() and "98765" not in win.pool_tab.text.toPlainText()
    assert not win.builds
    assert "1 could not be named" in win.statusBar().currentMessage()


def test_trad_draft_uses_best_of_3(win):
    _full(win.api, "TradDraft_TST_20260625")
    win.draft_assistant_tab.open_builder_btn.click()
    _wait_until(lambda: win.builds)
    assert win.builds[0][1].endswith("bo3")


def test_copy_pool_in_both_tabs(win):
    QApplication.clipboard().setText("before")
    tab = win.draft_assistant_tab
    tab.copy_pool_btn.click()
    _wait_until(lambda: QApplication.clipboard().text() != "before")
    text = QApplication.clipboard().text()
    assert text.startswith("Deck\n") and all(n in text for n in win.api.state["picked_cards"])
    assert "3 cards" in win.statusBar().currentMessage() and win.tabs.currentWidget() is not win.pool_tab

    assert not win.pool_tab.copy_pool_btn.isEnabled()
    win.pool_tab.text.setPlainText("Deck\n2 Dawn Knight")
    win.pool_tab.copy_pool_btn.click()
    assert QApplication.clipboard().text().strip() == "Deck\n2 Dawn Knight"


def test_pasted_picks_are_used_as_they_are(win):
    tab = win.draft_assistant_tab
    c = fake_api._CARDS
    tab.select_set("TST")
    tab.live_panel.manual_pack_edit.setPlainText(c[2]["name"])
    tab.live_panel.manual_picked_edit.setPlainText(f"{c[0]['name']}\n{c[0]['name']}")
    tab.live_panel.rank_manual_pack()
    tab.copy_pool_btn.click()
    assert QApplication.clipboard().text() == f"Deck\n2 {c[0]['name']}\n"


def test_no_draft_says_so(win):
    win.api.state = dict(available=False, reason="No active draft pack found.")
    QApplication.clipboard().setText("kept")
    win.draft_assistant_tab.copy_pool_btn.click()
    _wait_until(lambda: "No active draft" in win.statusBar().currentMessage())
    assert QApplication.clipboard().text() == "kept"
