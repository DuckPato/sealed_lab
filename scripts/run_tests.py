"""Run the sealed_lab test suite sequentially (default) or with opt-in file-level parallelism.

Usage:
    python scripts/run_tests.py [--jobs N] [--quick] [pytest args...]

Defaults to ``--jobs 1`` (plain sequential pytest, identical to ``python -m pytest``).
With ``--jobs N`` (N > 1), runs ``pytest -n N --dist loadfile`` so tests within each file
stay together and share module fixtures.  Workers are capped at 4 (2-3 recommended to avoid
overloading the PC).  Afterward restores ``docs/screenshots`` and prints the wall time.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_JOBS = 4
WARN_ABOVE_JOBS = 3
UNTRACKED_SCREENSHOTS = (
    "report_all_sets.png",
    "report_pool_dark.png",
    "report_tab_summary.png",
)


def resolve_jobs(requested: int) -> tuple[int, str | None]:
    """Clamp requested worker count to ``[1, MAX_JOBS]`` and return ``(effective_jobs, warning_or_none)``."""
    if requested < 1:
        raise ValueError("--jobs must be at least 1")
    if requested > MAX_JOBS:
        return (
            MAX_JOBS,
            f"Warning: capping --jobs {requested} to {MAX_JOBS} (above {WARN_ABOVE_JOBS} workers can put heavy load on the PC; 2-3 recommended).",
        )
    if requested > WARN_ABOVE_JOBS:
        return (
            requested,
            f"Warning: running {requested} parallel workers (above {WARN_ABOVE_JOBS} can put heavy load on the PC; 2-3 recommended).",
        )
    return requested, None


def build_command(jobs: int, pytest_args: Sequence[str], *, python_exe: str = sys.executable) -> list[str]:
    """Build the pytest command line (plain sequential for jobs == 1; xdist loadfile for jobs > 1)."""
    cmd = [python_exe, "-m", "pytest"]
    if jobs > 1:
        cmd.extend(["-n", str(jobs), "--dist", "loadfile"])
    cmd.extend(pytest_args)
    return cmd


def format_wall_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.1f}s"
    total = int(round(s))
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s ({s:.1f}s)"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s ({s:.1f}s)"


def restore_screenshots(root: Path = ROOT, run_fn: Callable[..., object] = subprocess.run) -> None:
    """Restore tracked files under ``docs/screenshots`` and remove known untracked screenshot artifacts."""
    shots_dir = root / "docs" / "screenshots"
    try:
        run_fn(
            ["git", "checkout", "--", "docs/screenshots"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        pass
    for name in UNTRACKED_SCREENSHOTS:
        p = shots_dir / name
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        prog="run_tests.py",
        description="Run the sealed_lab pytest suite (sequential by default, opt-in --jobs N parallel).",
    )
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel test workers (default: 1 = sequential; capped at 4; 2-3 recommended).",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Set SEALED_LAB_QUICK_TESTS=1 (the quick subset run by GitHub CI).",
    )
    ns, rest = ap.parse_known_args(argv)
    if rest and rest[0] == "--":
        rest = rest[1:]
    return ns, rest


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    run_fn: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    check_xdist: bool = True,
) -> int:
    ns, pytest_args = parse_args(argv)
    try:
        jobs, warning = resolve_jobs(ns.jobs)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if warning:
        print(warning, file=sys.stderr, flush=True)
    if jobs > 1 and check_xdist and importlib.util.find_spec("xdist") is None:
        print("Error: pytest-xdist is not installed. Run: uv sync --frozen --extra dev", file=sys.stderr)
        return 2

    env = dict(os.environ)
    if ns.quick:
        env["SEALED_LAB_QUICK_TESTS"] = "1"

    cmd = build_command(jobs, pytest_args)
    t0 = time.monotonic()
    rc = 1
    try:
        res = run_fn(cmd, cwd=str(root), env=env, check=False)
        rc = int(getattr(res, "returncode", 0))
    finally:
        elapsed = time.monotonic() - t0
        restore_screenshots(root, run_fn=run_fn)
        mode = f"jobs={jobs}" + (", quick" if ns.quick else "")
        print(f"Wall time: {format_wall_time(elapsed)} [{mode}, exit={rc}]", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
