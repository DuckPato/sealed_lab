"""The slow pages (Draft report, Format Discovery) are worked out ahead, in the background, and make way for everything else."""
import json
import time

import pytest

from sealed_lab import api, bundled, config, prepare
from sealed_lab.types import Cancelled


# ---------------------------------------------------------------- what is prepared
def _model(home, code="TST", **meta):
    d = config.model_dir(code)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(built_at="2026-12-21T10:00:00", formats=["bo1", "bo3"]) | meta), encoding="utf-8")


def test_a_set_is_prepared_once_per_model_and_one_failure_does_not_cost_the_rest(home, monkeypatch):
    assert prepare.pages_prepared("TST")                          # no model: nothing to prepare
    _model(home)
    assert not prepare.pages_prepared("TST")
    ran = []

    def bad():
        raise ValueError("no")
    monkeypatch.setattr(prepare, "steps", lambda sc: [("a", lambda: ran.append("a")), ("b", bad), ("c", lambda: ran.append("c"))])
    seen = []
    assert prepare.prepare("TST", progress=lambda f, m: seen.append(m)) == ["b"]
    assert ran == ["a", "c"] and seen == ["a", "b", "c", "Done"] and prepare.pages_prepared("TST")
    _model(home, built_at="2026-12-22T10:00:00")                  # calculated again
    assert not prepare.pages_prepared("TST")
    _model(home, provisional=True)
    assert prepare.pages_prepared("TST")


def test_a_ready_made_set_comes_with_its_pages(home, monkeypatch):
    _model(home)
    monkeypatch.setattr(bundled, "read_marker", lambda sc: {"built_at": "x"})
    assert prepare.pages_prepared("TST")


def test_steps_name_every_slow_page(home, monkeypatch):
    calls = []
    for f in ("draft_sleepers", "color_commitment", "draft_rank_picks", "discovery", "archetype_wins", "mulligan_summary", "draft_stats", "pair_cards"):
        monkeypatch.setattr(api, f, lambda *a, _f=f, **k: calls.append((_f, *a)))
    monkeypatch.setattr(api, "set_status", lambda sc: type("S", (), dict(formats=["bo3"]))())
    for _what, call in prepare.steps("tst"):
        call()
    assert ("discovery", "TST", "draft") in calls and ("discovery", "TST", "bo3") in calls and ("draft_sleepers", "TST") in calls
    assert not any("bo1" in c for c in calls)                     # a set without a Bo1 model


def test_the_child_process_runs_and_stops(home, tmp_path):
    import threading

    _model(home)
    prepare.prepare_isolated("NIX")                               # no such set: nothing to do, ends well
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        prepare.prepare_isolated("NIX", cancel=cancel)


# ---------------------------------------------------------------- when
class Api:
    def __init__(self, hold=0.0):
        self.done, self.hold, self.cancelled = [], hold, 0

    def pages_prepared(self, sc):
        return sc in self.done

    def prepare_pages(self, sc, progress=None, cancel=None):
        progress(0.1, "Format Discovery")
        t = time.time()
        while time.time() - t < self.hold:
            if cancel.is_set():
                self.cancelled += 1
                raise Cancelled("Cancelled")
            time.sleep(0.01)
        self.done.append(sc)


class Bot:
    def __init__(self, app):
        self.app = app

    def wait(self, ms):
        t = time.time()
        while time.time() - t < ms / 1000:
            self.app.processEvents()
            time.sleep(0.005)

    def waitUntil(self, ok, timeout=5000):
        t = time.time()
        while not ok():
            assert time.time() - t < timeout / 1000, "timed out"
            self.wait(10)


@pytest.fixture
def qtbot():
    from PySide6.QtWidgets import QApplication

    return Bot(QApplication.instance() or QApplication([]))


@pytest.fixture
def prep(qtbot, monkeypatch):
    from PySide6.QtCore import QObject

    from sealed_lab.gui import page_preparer as P
    from sealed_lab.gui.workers import TaskController

    for k in ("AFTER_CALC_MS", "AFTER_CHOICE_MS", "AFTER_PAUSE_MS", "SLOW_PAGE_MS"):
        monkeypatch.setattr(P, k, 30)
    parent, made = QObject(), []

    def make(api):
        p = P.PagePreparer(api, parent)
        made.append(p)
        return p
    yield make
    for p in made:
        p.timer.stop()
        for task in p.findChildren(TaskController):               # (a thread destroyed while it runs ends the whole process)
            task.wait()
    qtbot.wait(20)
    parent.deleteLater()


def test_the_calculated_set_comes_first_then_the_chosen_one(qtbot, prep):
    a = Api()
    p = prep(a)
    said = []
    p.statusChanged.connect(said.append)
    p.set_calculated("HOB")
    p.set_chosen("TRK")
    qtbot.waitUntil(lambda: a.done == ["HOB", "TRK"], timeout=5000)
    qtbot.waitUntil(lambda: said and said[-1] == "", timeout=2000)
    assert "Preparing HOB's pages in the background: Format Discovery" in said
    p.set_chosen("")
    p.set_chosen("TRK")
    qtbot.wait(100)
    assert a.done == ["HOB", "TRK"]                               # once


def test_a_calculation_stops_it_and_it_goes_on_afterwards(qtbot, prep):
    a = Api(hold=0.4)
    p = prep(a)
    p.set_chosen("TRK")
    qtbot.waitUntil(lambda: p.task.running, timeout=3000)
    p.set_calculating(True)
    qtbot.waitUntil(lambda: a.cancelled == 1 and not p.task.running, timeout=3000)
    qtbot.wait(120)
    assert a.done == [] and not p.task.running
    p.set_calculating(False)
    qtbot.waitUntil(lambda: a.done == ["TRK"], timeout=5000)


def test_only_a_page_that_takes_long_stops_it(qtbot, prep, monkeypatch):
    from sealed_lab.gui import page_preparer as P
    from sealed_lab.gui.workers import TaskController

    a = Api(hold=1.5)
    p = prep(a)
    monkeypatch.setattr(P, "SLOW_PAGE_MS", 700)
    page = TaskController(p)
    p.follow(page)
    p.set_chosen("TRK")
    qtbot.waitUntil(lambda: p.task.running, timeout=3000)
    page.run(lambda progress, cancel: None)                       # read from its saved file
    qtbot.waitUntil(lambda: a.done == ["TRK"] and not p.task.running, timeout=5000)       # (over, not only done: the next one has to start)
    assert a.cancelled == 0
    a.hold = 20.0                                                 # (long enough to be stopped on a busy computer too)
    p.set_calculated("HOB")
    qtbot.waitUntil(lambda: p.task.running and p._set == "HOB", timeout=5000)

    def slow_page(progress, cancel):
        t = time.time()
        while not a.cancelled and not cancel.is_set() and time.time() - t < 15:
            time.sleep(0.01)

    page.run(slow_page)
    qtbot.waitUntil(lambda: a.cancelled == 1, timeout=12000)
    a.hold = 0.05
    qtbot.waitUntil(lambda: a.done == ["TRK", "HOB"], timeout=8000)


def test_the_window_without_a_preparing_backend_never_tries(qtbot, prep):
    p = prep(object())
    p.set_calculated("HOB")
    qtbot.wait(80)
    assert not p.enabled and not p.task.running
