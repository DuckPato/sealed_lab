"""Tests for scripts/run_tests.py (opt-in parallel test runner)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_tests", ROOT / "scripts" / "run_tests.py")
assert _spec is not None and _spec.loader is not None
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)


def test_resolve_jobs_defaults_caps_and_warns():
    assert rt.resolve_jobs(1) == (1, None)
    assert rt.resolve_jobs(2) == (2, None)
    assert rt.resolve_jobs(3) == (3, None)

    j4, w4 = rt.resolve_jobs(4)
    assert j4 == 4 and w4 is not None and "4" in w4

    j8, w8 = rt.resolve_jobs(8)
    assert j8 == 4 and w8 is not None and "capping" in w8.lower()

    with pytest.raises(ValueError):
        rt.resolve_jobs(0)
    with pytest.raises(ValueError):
        rt.resolve_jobs(-2)


def test_build_command_sequential_vs_parallel():
    seq = rt.build_command(1, ["-k", "smoke"], python_exe="py")
    assert seq == ["py", "-m", "pytest", "-k", "smoke"]
    assert "-n" not in seq and "--dist" not in seq

    par = rt.build_command(3, ["tests/test_setinfo.py", "-v"], python_exe="py")
    assert par == ["py", "-m", "pytest", "-n", "3", "--dist", "loadfile", "tests/test_setinfo.py", "-v"]


def test_main_forwards_args_sets_quick_and_cleans_screenshots(tmp_path, capsys):
    shots = tmp_path / "docs" / "screenshots"
    shots.mkdir(parents=True)
    for name in rt.UNTRACKED_SCREENSHOTS:
        (shots / name).write_bytes(b"png")
    keep = shots / "keep_me.png"
    keep.write_bytes(b"png")

    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0)

    rc = rt.main(
        ["--jobs", "5", "--quick", "--", "-k", "foo"],
        root=tmp_path,
        run_fn=fake_run,
        check_xdist=False,
    )
    assert rc == 0
    out, err = capsys.readouterr()
    assert "capping --jobs 5 to 4" in err.lower()
    assert "Wall time:" in out and "jobs=4, quick, exit=0" in out

    # Call 0: pytest invocation capped at 4 with --dist loadfile and SEALED_LAB_QUICK_TESTS=1
    py_cmd, py_kw = calls[0]
    assert py_cmd[1:] == ["-m", "pytest", "-n", "4", "--dist", "loadfile", "-k", "foo"]
    assert py_kw["env"]["SEALED_LAB_QUICK_TESTS"] == "1"
    assert py_kw["cwd"] == str(tmp_path)

    # Call 1: git checkout -- docs/screenshots
    git_cmd, git_kw = calls[1]
    assert git_cmd == ["git", "checkout", "--", "docs/screenshots"]
    assert git_kw["cwd"] == str(tmp_path)

    # Known untracked screenshots removed; other files untouched
    for name in rt.UNTRACKED_SCREENSHOTS:
        assert not (shots / name).exists()
    assert keep.exists()


def test_main_sequential_default_and_nonzero_exit_still_cleans(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SEALED_LAB_QUICK_TESTS", raising=False)
    shots = tmp_path / "docs" / "screenshots"
    shots.mkdir(parents=True)
    extra = shots / "report_all_sets.png"
    extra.write_bytes(b"png")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0)
        assert "SEALED_LAB_QUICK_TESTS" not in kwargs["env"]
        return subprocess.CompletedProcess(cmd, 1)

    rc = rt.main(["tests/test_setinfo.py"], root=tmp_path, run_fn=fake_run, check_xdist=False)
    assert rc == 1
    out, err = capsys.readouterr()
    assert err == ""
    assert "jobs=1, exit=1" in out
    assert calls[0][1:] == ["-m", "pytest", "tests/test_setinfo.py"]
    assert calls[1] == ["git", "checkout", "--", "docs/screenshots"]
    assert not extra.exists()


def test_run_tests_script_end_to_end_parallel(tmp_path, monkeypatch, capsys):
    # Strip any outer xdist env so the inner -n 2 invocation starts cleanly, and avoid
    # racing `git checkout -- docs/screenshots` with test_gui.py when this file itself runs under xdist.
    for k in list(rt.os.environ):
        if k.startswith("PYTEST_XDIST_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SEALED_LAB_TEST_PROGRESS", str(tmp_path / "prog.txt"))
    monkeypatch.delenv("SEALED_LAB_QUICK_TESTS", raising=False)
    cleaned: list[Path] = []
    monkeypatch.setattr(rt, "restore_screenshots", lambda root=ROOT, run_fn=None: cleaned.append(Path(root)))

    rc = rt.main(
        ["--jobs", "2", "-p", "no:cacheprovider", "tests/test_setinfo.py", "tests/test_progress_plugin.py"],
        root=ROOT,
    )
    out, err = capsys.readouterr()
    assert rc == 0, out + err
    assert "Wall time:" in out and "jobs=2, exit=0" in out
    assert cleaned == [ROOT]
