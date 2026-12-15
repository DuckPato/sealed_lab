"""The Draft Assistant and Live pick use the format of the draft read from Arena."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from sealed_lab.gui import fake_api, workers
from sealed_lab.gui.draft_assistant_tab import DraftAssistantTab
from sealed_lab.gui.live_pick_panel import LivePickPanel, draft_state_format, draft_state_key
from tests.test_draft_assistant_tab import _status, _wait_until, qapp  # noqa: F401


class Api:
    """The fake backend with a chosen draft, remembering which win rates were asked for."""

    def __init__(self):
        self.state = fake_api.live_draft_state()
        self.rates: list[tuple[str, str]] = []

    def __getattr__(self, name):
        return getattr(fake_api, name)

    def draft(self, event, draft_id="d1", **kw):
        self.state = dict(fake_api.live_draft_state(), event_name=event, draft_id=draft_id, **kw)

    def live_draft_state(self, log_path=None):
        return self.state

    def card_winrates(self, sc, fmt="bo1", refresh=False):
        self.rates.append((sc, fmt))
        return fake_api.card_winrates(sc, fmt)


@pytest.fixture()
def api(qapp, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()
    yield Api()
    workers._closing = False


def _read(panel):
    panel.last_result = None
    panel.read_arena_log(quiet=True)
    _wait_until(lambda: panel.last_result is not None and not panel.log_task.running and not panel.rank_task.running)


@pytest.fixture()
def tab(api):
    t = DraftAssistantTab(api)
    t.refresh_sets([_status("TST")])
    t.show()
    yield t
    t.wait(3000)
    t.close()


@pytest.mark.parametrize("event,fmt", [
    ("PremierDraft_TST_20260625", "bo1"), ("QuickDraft_TST_20260625", "bo1"), ("PickTwoDraft_TST_20260625", "bo1"),
    ("TradDraft_TST_20260625", "bo3"), ("Traditional_Draft_TST", "bo3"), ("Sealed_TST_20260625", ""), ("", "")])
def test_format_of_event(event, fmt):
    st = dict(available=True, event_name=event)
    assert draft_state_format(st) == fmt
    assert bool(draft_state_key(st)) == bool(fmt)
    assert draft_state_key(dict(st, completed=True)) == ""
    assert draft_state_format(dict(st, available=False)) == "" and draft_state_format(None) == ""


def test_header_follows_the_draft(api, tab):
    tab.fmt_bo3.click()                                         # remembered for the set
    api.draft("PremierDraft_TST_20260625")
    _read(tab.live_panel)
    assert tab.fmt() == "bo1" and tab.live_panel.last_result["fmt"] == "bo1"
    assert api.rates[-1] == ("TST", "bo1") and "Best of 1" in tab.live_panel.pack_header.text()
    _wait_until(lambda: tab.pick_list_panel._loaded_key == ("TST", "bo1") and not tab.pick_list_panel.task.running)

    tab.refresh_sets([_status("TST")])                          # a refresh of the set list does not bring Best of 3 back
    assert tab.fmt() == "bo1"

    api.draft("TradDraft_TST_20260625", "d2")
    _read(tab.live_panel)
    assert tab.fmt() == "bo3" and tab.live_panel.last_result["fmt"] == "bo3" and api.rates[-1] == ("TST", "bo3")


def test_a_click_is_kept_for_that_draft_only(api, tab):
    _read(tab.live_panel)
    tab.fmt_bo3.click()
    _wait_until(lambda: not tab.live_panel.rank_task.running)
    api.state = dict(api.state, pick_number=5)
    _read(tab.live_panel)
    tab.refresh_sets([_status("TST")])
    assert tab.fmt() == "bo3"
    api.draft("PremierDraft_TST_20260626", "d2")
    _read(tab.live_panel)
    assert tab.fmt() == "bo1"


def test_a_finished_draft_changes_nothing(api, tab):
    tab.fmt_bo3.click()
    api.draft("PremierDraft_TST_20260625", completed=True)
    _read(tab.live_panel)
    assert tab.fmt() == "bo3"


def test_set_without_bo1_values_shows_the_drafts_win_rates(api, tab):
    tab.refresh_sets([_status("TST", formats=["bo3"])])
    _read(tab.live_panel)
    assert tab.live_panel.last_result["fmt"] == "bo3" and api.rates[-1] == ("TST", "bo1")
    assert any("has no Best of 1 card values" in ln for ln in tab.live_panel.warn_box.lines)


def test_standalone_panel_follows_too(api):
    p = LivePickPanel(api)
    try:
        p.refresh_sets([_status("TST")])
        api.draft("TradDraft_TST_20260625")
        _read(p)
        assert p.fmt() == "bo3" and p.last_result["fmt"] == "bo3"
        p.fmt_bo1.click()
        _read(p)
        assert p.fmt() == "bo1"
    finally:
        p.wait(3000)
