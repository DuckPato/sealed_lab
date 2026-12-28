"""The Deck Builder's "Event" choice (Sealed queue | Arena Direct / Qualifier): only for sets whose model has it, selected by the pool's own event."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from sealed_lab.gui import fake_api, helptext as H  # noqa: E402
from sealed_lab.gui.widgets import run_rule_text  # noqa: E402
from tests.test_gui_shared_choice import MainWindow, qapp, wait_until, workers  # noqa: E402,F401

F = H.COMPETITIVE


@pytest.fixture()
def win(qapp, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()
    m = fake_api._models["TST"]
    m["formats"], m["n_games"] = [*m["formats"], F], {**m["n_games"], F: 70_000}
    w = MainWindow(fake_api)
    w.show()
    w.tabs.setCurrentWidget(w.pool_tab)
    wait_until(lambda: "TST" in w.pool_tab.statuses, what="sets")
    yield w
    w.close()
    workers._closing = False
    fake_api.reset()


def _idle(pt):
    return not pt.task.running and not pt.import_task.running


def test_choice_shows_only_where_it_applies(win):
    pt = win.pool_tab
    assert pt.event_row.isHidden()                                             # no pool yet
    assert pt.load_exported_deck("TST", "bo1", fake_api.sample_pool_text(), auto_score=False)
    assert pt.fmt() == "bo1" and not pt.event_row.isHidden() and pt.event_choice.currentText() == "Sealed queue"
    assert "Arena Direct" in pt.event_choice.toolTip() and [pt.event_choice.itemText(i) for i in range(2)] == ["Sealed queue", "Arena Direct / Qualifier"]
    pt.event_choice.setCurrentIndex(1)
    pt.event_choice.activated.emit(1)
    assert pt.fmt() == F and win.bo() == "bo1"
    win.set_mode("draft")
    assert pt.event_row.isHidden() and pt.fmt() in ("bo1", "dbo1")
    win.set_mode("sealed")
    assert pt.fmt() == F and pt.event_choice.currentIndex() == 1
    win.set_bo("bo3")
    assert pt.fmt() == "bo3" and pt.event_row.isHidden()
    win.set_bo("bo1")
    assert pt.fmt() == "bo1" and pt.event_choice.currentIndex() == 0           # (a new choice starts from the queue)


def test_a_set_without_that_model_never_shows_it(win):
    pt = win.pool_tab
    fake_api._models["TST"]["formats"].remove(F)
    pt.refresh_sets(fake_api.list_sets())
    win.open_event_in_builder("TST", F, fake_api.sample_pool_text())
    wait_until(lambda: _idle(pt), what="score")
    assert pt.fmt() == "bo1" and pt.event_row.isHidden()


def test_the_pools_own_event_selects_it(win):
    pt = win.pool_tab
    seen = []
    pt.openEventRequested.connect(lambda *a: seen.append(a[1]))
    pt._open_event(dict(set="TST", fmt="bo1", event="ArenaDirect_TST_Play_Sealed_20261210", pool_text=fake_api.sample_pool_text()))
    wait_until(lambda: _idle(pt) and pt.result is not None, what="score")
    assert seen == [F] and pt.fmt() == F and pt.result.fmt == F and H.EVENT_NAME in pt.pool_strip_label.full_text()
    assert win.bo() == "bo1" and win.mode() == "sealed"
    pt._open_event(dict(set="TST", fmt="bo1", event="Sealed_TST_20261210", pool_text=fake_api.sample_pool_text()))
    wait_until(lambda: _idle(pt), what="score")
    assert seen[-1] == "bo1" and pt.fmt() == "bo1"


def test_import_from_arena_selects_it_and_leaves_it(win):
    pt = win.pool_tab
    res = fake_api.import_arena_log("TST")
    res.event = "ArenaDirect_TST_Play_Sealed_20261210"
    pt._on_import_result(("ok", res))
    wait_until(lambda: pt.set_code == "TST" and _idle(pt) and not pt.check_task.running, what="set found")
    assert pt.fmt() == F and "Arena Direct / Qualifier selected" in pt.import_msg.text()
    res.event = "Sealed_TST_20261210"
    pt._on_import_result(("ok", res))
    wait_until(lambda: pt.set_code == "TST" and _idle(pt) and not pt.check_task.running, what="set found")
    assert pt.fmt() == "bo1" and "selected" not in pt.import_msg.text()


def test_names():
    assert H.fmt_name(F) == "Arena Direct / Qualifier" and H.fmt_tag(F) == "Arena Direct" and "Arena Direct" in H.game_caption(F)
    assert run_rule_text(F) == "Arena Direct: run ends at 7 wins or 2 losses"
    assert H.event_builder_fmt(dict(fmt="bo3", event="ArenaDirect_X_Sealed")) == "bo3" and H.event_builder_fmt({}) == "bo1"
