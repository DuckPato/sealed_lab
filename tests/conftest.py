from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# App preferences go to a throw-away .ini, never the user's registry (QSettings.setPath does not redirect the Windows
# registry-backed native format); see gui.widgets.new_settings.
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(tempfile.mkdtemp(prefix="sealed_lab_cfg_"), "settings.ini"))

# The Arena-log watcher of the Pool tab polls the log folder: tests never see the real one (they point it at their own folder).
os.environ["SEALED_LAB_ARENA_LOG_DIR"] = tempfile.mkdtemp(prefix="sealed_lab_arena_")

# The automatic "is there a new release" check goes to github.com: never from a test (test_update_ui drives a fake updater).
os.environ["SEALED_LAB_NO_UPDATE_CHECK"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# `built` and `calc` are session fixtures and each points SEALED_LAB_HOME at its own home when it is first created.  Left alone,
# the home a test (and every fixture and worker process it starts) sees is the one of whichever was created last, i.e. it depends
# on the alphabetical order of the test files.  So each test is given the home of the one it asks for (`calc` when it asks for
# both): before any of its fixtures is set up (the hook, so module / session fixtures built for it see it too) and again once its
# session fixtures exist (`_session_home`).  A home set by a narrower fixture of the test's own module is left alone.
_HOMES: dict[str, str] = {}           # "built" / "calc" -> the home that fixture created
_FIXTURE_HOMES: set[str] = set()      # every home conftest itself put into SEALED_LAB_HOME


def _wanted_home(fixturenames) -> str | None:
    key = "calc" if "calc" in fixturenames else "built" if "built" in fixturenames else None
    home = _HOMES.get(key) if key else None
    return home if home and os.environ.get("SEALED_LAB_HOME") in _FIXTURE_HOMES else None


# SEALED_LAB_QUICK_TESTS=1 (the GitHub workflow): a free runner has 2-4 cores and the full suite fits synthetic models for well over
# an hour there, so it runs only the tests that need none of the model fixtures; the full suite stays a local step before a release
# (DEVELOPING.md).  Timing tests are skipped too: a shared runner's speed says nothing about the code.
HEAVY_FIXTURES = {"synth_dir", "built", "calc", "model"}
HEAVY_TESTS = ("test_layout_clipping.py", "test_calcproc.py", "test_featurize_speed",
               # modules whose own module-scoped fixtures fit models (30 s to several minutes each on a fast machine)
               "test_oppflags.py", "test_attributes.py", "test_prior_strength.py", "test_validation_cache.py", "test_extra_draft.py",
               "test_model_pipeline.py",
               "test_gui.py",
               # gzip pick-file fixtures that the GitHub runners fail to read back (pass locally; maintainer-only bundle tool)
               "test_bundle_sets_precomputes_color_commitment_without_writing_to_app_home",
               "test_cache_invalidation_readonly_write_dir_and_bundled_serving")      # ~8 minutes of screenshots on 12 cores; test_update_ui / test_gui_deck_search still build the window


def pytest_configure(config):
    try:
        from tests._progress import register_plugin

        register_plugin(config)
    except Exception:
        pass


def pytest_collection_modifyitems(config, items):
    if not os.environ.get("SEALED_LAB_QUICK_TESTS"):
        return
    skip = pytest.mark.skip(reason="SEALED_LAB_QUICK_TESTS: needs a fitted model or a fast machine (run the full suite locally)")
    for item in items:
        if HEAVY_FIXTURES & set(getattr(item, "fixturenames", ())) or any(h in item.nodeid for h in HEAVY_TESTS):
            item.add_marker(skip)


def _window_thread_collects(step: bool = False) -> None:
    """As in the app (gui/gcguard.py): once there is a QApplication, no background thread frees reference cycles with window parts in them."""
    qt = sys.modules.get("PySide6.QtWidgets")
    app = qt.QApplication.instance() if qt is not None else None
    if app is not None:
        from sealed_lab.gui import gcguard

        c = gcguard.install(app)
        if step:
            c.step()


@pytest.fixture(autouse=True)
def _collect_on_the_window_thread():
    _window_thread_collects()
    yield
    _window_thread_collects(step=True)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    home = _wanted_home(getattr(item, "fixturenames", ()))
    if home:
        os.environ["SEALED_LAB_HOME"] = home


@pytest.fixture(scope="session", autouse=True)
def _scratch_app_home(tmp_path_factory):
    """No test may touch the real app home (%LOCALAPPDATA%/sealed_lab: errors.log, registries, models): default the app home to a scratch
    folder for the whole session (tests that need their own home still monkeypatch SEALED_LAB_HOME)."""
    mp = pytest.MonkeyPatch()
    if not os.environ.get("SEALED_LAB_HOME"):
        mp.setenv("SEALED_LAB_HOME", str(tmp_path_factory.mktemp("scratch_home")))
        _FIXTURE_HOMES.add(os.environ["SEALED_LAB_HOME"])
    yield
    mp.undo()


@pytest.fixture(scope="session", autouse=True)
def _no_real_arena_card_db(tmp_path_factory):
    """No test reads the real Arena card database (it could name grpIds that tests expect to be unknown): point the override at a
    file that does not exist for the whole session (tests of the lookup set their own)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("SEALED_LAB_ARENA_CARD_DB", str(tmp_path_factory.mktemp("no_card_db") / "missing.mtga"))
    yield
    mp.undo()


@pytest.fixture(scope="session", autouse=True)
def _no_blocking_message_boxes():
    """No test may wait on a person: the GUI tests run on the real desktop platform, where a modal box (the close-while-calculating
    question, the new-data Download / Later box, an export's "open it now?") would block the whole run until someone clicks it (a
    full-suite run once stalled an hour that way).  `QMessageBox.exec` returns at once with no button clicked and the static
    `question` answers Yes; tests that check a box's answer monkeypatch their own."""
    try:
        from PySide6.QtWidgets import QMessageBox
    except ImportError:                                                      # (no Qt: nothing to guard)
        yield
        return
    mp = pytest.MonkeyPatch()
    mp.setattr(QMessageBox, "exec", lambda self, *a, **k: 0)
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _cleanup_closed_qt_windows():
    """Delete closed top-level Qt widgets after each test once their child QThreads are idle.  GUI fixtures call `w.close()`
    without WA_DeleteOnClose, so without this ~200 closed MainWindow trees stay alive in QApplication.topLevelWidgets() and later
    `apply_theme(qapp, ...)` calls re-style all of them (causing multi-minute stalls and multi-GB memory growth in full runs).

    Also resets `sealed_lab.gui.workers._closing` before and after each test (when already imported): `MainWindow.closeEvent`
    sets `_closing = True`, which otherwise blocks `TaskController.run()` in whichever test file runs next on the same worker.
    """
    workers_mod = sys.modules.get("sealed_lab.gui.workers")
    if workers_mod is not None:
        workers_mod.set_closing(False)
    yield
    workers_mod = sys.modules.get("sealed_lab.gui.workers")
    if workers_mod is not None:
        workers_mod.set_closing(False)
    try:
        from PySide6.QtCore import QEvent, QThread
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    for w in list(app.topLevelWidgets()):
        try:
            if w.isVisible():
                continue
            if any(th.isRunning() for th in w.findChildren(QThread)):
                continue
            w.deleteLater()
        except RuntimeError:
            pass
    app.sendPostedEvents(None, int(QEvent.Type.DeferredDelete))
    app.processEvents()


@pytest.fixture(autouse=True)
def _session_home(request):
    """See `_HOMES`: the home of the session fixture this test asks for, now that it exists.  Its own MonkeyPatch, because tests
    call `monkeypatch.undo()` half-way."""
    home = _wanted_home(request.fixturenames)
    if home is None:
        yield
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SEALED_LAB_HOME", home)
        yield


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    """Synthetic 17lands-format data set (scale 0.2), generated once per test session."""
    from sealed_lab.synth.generate import generate

    d = tmp_path_factory.mktemp("synth")
    generate(d, set_code="TST", seed=0, scale=0.2)
    return d


@pytest.fixture()
def home(tmp_path, monkeypatch) -> Path:
    h = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(h))
    return h


@pytest.fixture(scope="session")
def built(synth_dir, tmp_path_factory):
    """A corpus built once from the synthetic data (read-only for tests)."""
    mp = pytest.MonkeyPatch()
    h = tmp_path_factory.mktemp("built_home")
    mp.setenv("SEALED_LAB_HOME", str(h))
    _HOMES["built"] = str(h)
    _FIXTURE_HOMES.add(str(h))
    from sealed_lab import api
    from sealed_lab.ingest.corpus import build_corpus

    api.add_files([str(synth_dir)])
    man = build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    yield {"home": h, "manifest": man, "synth": synth_dir}
    mp.undo()


@pytest.fixture(scope="session")
def calc(tmp_path_factory):
    """Synthetic set -> corpus -> model, once per session (shared by the model and deck tests).

    Yields dict(home, synth, meta, truth, progress, seconds). SEALED_LAB_HOME points at the built home while it lives.
    """
    import json
    import time

    from sealed_lab import api
    from sealed_lab.model import pipeline
    from sealed_lab.synth.generate import generate

    mp = pytest.MonkeyPatch()
    home = tmp_path_factory.mktemp("model_home")
    synth = tmp_path_factory.mktemp("model_synth")
    mp.setenv("SEALED_LAB_HOME", str(home))
    _HOMES["calc"] = str(home)
    _FIXTURE_HOMES.add(str(home))
    generate(synth, set_code="TST", seed=0, scale=0.3)
    api.add_files([str(synth)])
    from sealed_lab.ingest.corpus import build_corpus

    build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    log: list[tuple[float, str]] = []
    t0 = time.time()
    meta = pipeline.calculate("TST", progress=lambda f, m: log.append((f, m)), n_jobs=2, n_boot=4)
    yield dict(home=home, synth=synth, meta=meta, truth=json.loads((synth / "truth.json").read_text(encoding="utf-8")),
               progress=log, seconds=time.time() - t0)
    mp.undo()


@pytest.fixture(scope="session")
def draft_calc(calc, tmp_path_factory):
    """`calc`'s home copied (never linked) and recalculated with the draft formats on (4 Sealed draws, 3 draft draws): a TST model with
    dbo1 / dbo3.  Shared by the draft-format and Sealed-vs-Draft tests."""
    import shutil

    from sealed_lab.model import pipeline

    home = tmp_path_factory.mktemp("draft_home") / "h"
    shutil.copytree(calc["home"], home)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SEALED_LAB_HOME", str(home))
        meta = pipeline.calculate("TST", n_jobs=2, n_boot=4, draft_formats=True, draft_boot=3)
    return dict(home=home, meta=meta)


@pytest.fixture(scope="session")
def model(calc):
    from sealed_lab.model.artifact import SetModel

    return SetModel.load("TST")
