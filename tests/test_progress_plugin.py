"""Tests for the pytest progress, time-left, and hang-warning plugin (tests/_progress.py) and scripts/test_progress.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import _progress as prog

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- estimate_time_left

def test_estimate_uses_saved_durations_and_median_for_unknown():
    saved = {"a": 1.0, "b": 2.0, "c": 10.0}              # median = 2.0
    eta, scale = prog.estimate_time_left(["a", "b", "unknown"], saved, {})
    assert scale == 1.0
    assert eta == pytest.approx(1.0 + 2.0 + 2.0)


def test_estimate_scales_by_observed_speed_and_clamps():
    saved = {f"t{i}": 2.0 for i in range(10)}
    # First 5 tests ran at 1.5x slower (3.0s each instead of 2.0s)
    completed = {f"t{i}": 3.0 for i in range(5)}
    remaining = [f"t{i}" for i in range(5, 10)]
    eta, scale = prog.estimate_time_left(remaining, saved, completed)
    assert scale == pytest.approx(1.5)
    assert eta == pytest.approx(5 * 2.0 * 1.5)

    # Extreme slowdown clamps to 4.0x
    slow_completed = {f"t{i}": 20.0 for i in range(5)}
    eta_hi, scale_hi = prog.estimate_time_left(remaining, saved, slow_completed)
    assert scale_hi == pytest.approx(4.0)
    assert eta_hi == pytest.approx(5 * 2.0 * 4.0)

    # Extreme speedup clamps to 0.25x
    fast_completed = {f"t{i}": 0.05 for i in range(5)}
    eta_lo, scale_lo = prog.estimate_time_left(remaining, saved, fast_completed)
    assert scale_lo == pytest.approx(0.25)
    assert eta_lo == pytest.approx(5 * 2.0 * 0.25)


def test_estimate_subtracts_current_elapsed_and_handles_cold_run():
    saved = {"a": 10.0, "b": 20.0}
    eta, _ = prog.estimate_time_left(["a", "b"], saved, {}, current_nodeid="a", current_elapsed=4.0)
    assert eta == pytest.approx(6.0 + 20.0)

    # Already exceeded expected duration for current test -> contributes 0, not negative
    eta2, _ = prog.estimate_time_left(["a", "b"], saved, {}, current_nodeid="a", current_elapsed=25.0)
    assert eta2 == pytest.approx(20.0)

    # Cold run (no saved durations) falls back to mean of completed tests
    eta_cold, scale_cold = prog.estimate_time_left(["c", "d"], {}, {"a": 1.0, "b": 3.0})
    assert scale_cold == 1.0
    assert eta_cold == pytest.approx(4.0)

    # No saved and no completed -> unknown (None)
    eta_none, _ = prog.estimate_time_left(["a"], {}, {})
    assert eta_none is None

    # Nothing left -> 0.0
    eta_done, _ = prog.estimate_time_left([], saved, {"a": 1.0})
    assert eta_done == 0.0


# --------------------------------------------------------------------------- hang_warning

def test_hang_warning_threshold_and_format():
    # Default threshold is 10 min (600s) when last_duration is small or missing
    assert prog.hang_threshold(None) == 600.0
    assert prog.hang_threshold(30.0) == 600.0
    assert prog.hang_warning("tests/test_a.py::test_x", 599.0, 30.0) is None
    msg = prog.hang_warning("tests/test_a.py::test_x", 630.0, 30.0)
    assert msg == "POSSIBLY HUNG: tests/test_a.py::test_x (10.5 min)"

    # Long test whose previous run took 200s -> threshold is 5 * 200 = 1000s
    assert prog.hang_threshold(200.0) == 1000.0
    assert prog.hang_warning("tests/test_slow.py::test_big", 900.0, 200.0) is None
    msg2 = prog.hang_warning("tests/test_slow.py::test_big", 1020.0, 200.0)
    assert msg2 == "POSSIBLY HUNG: tests/test_slow.py::test_big (17.0 min)"


# --------------------------------------------------------------------------- render & size cap

def test_render_puts_hang_warning_first_and_stays_under_2kb():
    many_failures = [f"tests/test_long_module_name_{i:03d}.py::test_very_descriptive_failure_case_{i:03d}" for i in range(120)]
    text = prog.render_progress(
        status="running",
        done=120,
        total=500,
        passed=0,
        failed=120,
        skipped=0,
        elapsed=900.0,
        eta=1800.0,
        scale=1.1,
        current_nodeid="tests/test_stuck.py::test_hang",
        current_elapsed=720.0,
        current_last_duration=5.0,
        failures=many_failures,
    )
    assert text.splitlines()[0].startswith("POSSIBLY HUNG: tests/test_stuck.py::test_hang")
    assert len(text.encode("utf-8")) <= prog.MAX_BYTES
    assert "... and " in text


# --------------------------------------------------------------------------- plugin lifecycle & safety

def test_plugin_hooks_write_progress_and_save_durations(tmp_path):
    p = tmp_path / "prog.txt"
    plugin = prog.ProgressPlugin(prog_path=p, watchdog_interval=0.0)
    items = [SimpleNamespace(nodeid=n) for n in ("t::pass", "t::fail", "t::skip")]
    plugin.pytest_collection_finish(SimpleNamespace(items=items))
    assert p.exists()
    assert "0/3" in p.read_text(encoding="utf-8")

    # Test 1: pass (setup + call + teardown)
    plugin.pytest_runtest_logstart("t::pass", None)
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::pass", when="setup", duration=0.1, passed=True, failed=False, skipped=False))
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::pass", when="call", duration=0.4, passed=True, failed=False, skipped=False))
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::pass", when="teardown", duration=0.05, passed=True, failed=False, skipped=False))
    plugin.pytest_runtest_logfinish("t::pass", None)

    # Test 2: fail
    plugin.pytest_runtest_logstart("t::fail", None)
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::fail", when="call", duration=0.2, passed=False, failed=True, skipped=False))
    plugin.pytest_runtest_logfinish("t::fail", None)

    # Test 3: skip
    plugin.pytest_runtest_logstart("t::skip", None)
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::skip", when="setup", duration=0.01, passed=False, failed=False, skipped=True))
    plugin.pytest_runtest_logfinish("t::skip", None)

    plugin.pytest_sessionfinish(SimpleNamespace(), 1)
    body = p.read_text(encoding="utf-8")
    assert "Status: done (3/3, 100.0%)" in body
    assert "passed=1 failed=1 skipped=1" in body
    assert "t::fail" in body

    saved = prog.load_durations(prog.durations_path(p))
    assert saved["t::pass"] == pytest.approx(0.55)
    assert saved["t::fail"] == pytest.approx(0.2)
    assert saved["t::skip"] == pytest.approx(0.01)


def test_plugin_never_raises_on_unwritable_path(tmp_path):
    # Point at an existing directory so open/replace fails; hooks must swallow errors
    bad = tmp_path / "is_a_dir"
    bad.mkdir()
    plugin = prog.ProgressPlugin(prog_path=bad, watchdog_interval=0.0)
    plugin.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid="t::a")]))
    plugin.pytest_runtest_logstart("t::a", None)
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t::a", when="call", duration=0.1, passed=True, failed=False, skipped=False))
    plugin.pytest_runtest_logfinish("t::a", None)
    plugin.pytest_sessionfinish(SimpleNamespace(), 0)


def test_plugin_skips_xdist_worker_and_collectonly(monkeypatch):
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert prog.should_register(SimpleNamespace(option=SimpleNamespace(collectonly=False))) is True
    assert prog.should_register(SimpleNamespace(option=SimpleNamespace(collectonly=True))) is False
    assert prog.should_register(SimpleNamespace(workerinput={"workerid": "gw0"}, option=SimpleNamespace(collectonly=False))) is False


def test_plugin_works_in_real_pytest_run_and_cli_prints_it(tmp_path):
    prog_file = tmp_path / "run_progress.txt"
    xml_file = tmp_path / "out.xml"
    env = dict(os.environ)
    env[prog.ENV_VAR] = str(prog_file)
    env["PYTHONPATH"] = str(ROOT)
    env.pop("SEALED_LAB_QUICK_TESTS", None)                  # (the GitHub workflow sets it; the inner run counts all 3 tests)
    for k in list(env):                                      # inner pytest is a fresh top-level run, not an xdist worker
        if k.startswith("PYTEST_XDIST_"):
            env.pop(k, None)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", f"--junitxml={xml_file}", "tests/test_setinfo.py"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert xml_file.exists()
    assert prog_file.exists()
    assert prog.durations_path(prog_file).exists()

    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "test_progress.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0
    assert "Status: done (3/3, 100.0%)" in cli.stdout
    assert "passed=3 failed=0 skipped=0" in cli.stdout
