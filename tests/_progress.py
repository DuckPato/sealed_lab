"""Lightweight pytest progress, time-left, and hang-warning plugin.

Writes a compact (<= 2 KB) status file atomically to the system temp directory
(override via ``SEALED_LAB_TEST_PROGRESS``) after every test and periodically
while a long test is running.  Stores per-test durations in a sibling JSON file
at the end of a run so subsequent runs estimate remaining time accurately.

Never writes into the repository or ``%LOCALAPPDATA%\\sealed_lab``, and wraps
every I/O operation in ``try/except`` so it can never fail a test run.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ENV_VAR = "SEALED_LAB_TEST_PROGRESS"
DEFAULT_FILENAME = "sealed_lab_test_progress.txt"
MAX_BYTES = 2048
HANG_MIN_SECONDS = 600.0
HANG_MULTIPLIER = 5.0
WATCHDOG_INTERVAL_SECONDS = 10.0


def progress_path(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    override = (src.get(ENV_VAR) or "").strip()
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / DEFAULT_FILENAME


def durations_path(prog_path: Path) -> Path:
    return prog_path.with_name(f"{prog_path.stem}_durations.json")


def format_duration(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if not math.isfinite(s):
        return "0s"
    total = int(round(s))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


def hang_threshold(last_duration: float | None = None) -> float:
    prev = max(0.0, float(last_duration)) if last_duration is not None and math.isfinite(last_duration) else 0.0
    return max(HANG_MIN_SECONDS, HANG_MULTIPLIER * prev)


def hang_warning(nodeid: str | None, running_seconds: float, last_duration: float | None = None) -> str | None:
    if not nodeid:
        return None
    if running_seconds > hang_threshold(last_duration):
        return f"POSSIBLY HUNG: {nodeid} ({running_seconds / 60.0:.1f} min)"
    return None


def estimate_time_left(
    remaining_nodeids: Sequence[str],
    saved_durations: Mapping[str, float],
    completed_durations: Mapping[str, float],
    *,
    current_nodeid: str | None = None,
    current_elapsed: float = 0.0,
) -> tuple[float | None, float]:
    """Estimate remaining seconds and the speed scale vs the saved run.

    Remaining tests without a saved duration fall back to the median of saved
    durations (or, when no prior run exists yet, the mean of tests completed in
    this run).  The saved sum is scaled by how fast overlapping completed tests
    ran compared with their saved durations, clamped to ``[0.25, 4.0]``.
    """
    pending = [n for n in remaining_nodeids if n != current_nodeid]
    if not pending and not current_nodeid:
        return 0.0, 1.0

    saved = {k: float(v) for k, v in saved_durations.items() if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0}
    completed = {k: float(v) for k, v in completed_durations.items() if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0}

    if saved:
        default_dur = float(statistics.median(saved.values()))
    elif completed:
        default_dur = sum(completed.values()) / len(completed)
    else:
        return None, 1.0

    overlap = [n for n in completed if n in saved]
    saved_overlap = sum(saved[n] for n in overlap)
    actual_overlap = sum(completed[n] for n in overlap)
    if len(overlap) >= 5 and saved_overlap >= 5.0:
        scale = max(0.25, min(4.0, actual_overlap / saved_overlap))
    else:
        scale = 1.0

    eta = sum(saved.get(n, default_dur) for n in pending) * scale
    if current_nodeid:
        expected_cur = saved.get(current_nodeid, default_dur) * scale
        eta += max(0.0, expected_cur - max(0.0, float(current_elapsed)))
    return max(0.0, eta), scale


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "\n"
    limit = max(0, max_bytes - len(suffix))
    cut = raw[:limit]
    while cut:
        try:
            return cut.decode("utf-8") + suffix
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


def render_progress(
    *,
    status: str,
    done: int,
    total: int,
    passed: int,
    failed: int,
    skipped: int,
    elapsed: float,
    eta: float | None,
    scale: float,
    current_nodeid: str | None,
    current_elapsed: float,
    current_last_duration: float | None,
    failures: Sequence[str],
    max_bytes: int = MAX_BYTES,
) -> str:
    lines: list[str] = []
    warn = hang_warning(current_nodeid, current_elapsed, current_last_duration) if status == "running" else None
    if warn:
        lines.append(warn)

    pct = (100.0 * done / total) if total > 0 else 0.0
    lines.append(f"Status: {status} ({done}/{total}, {pct:.1f}%)")
    lines.append(f"Counts: passed={passed} failed={failed} skipped={skipped}")

    if status == "done":
        left_str = "0s"
    elif eta is None:
        left_str = "unknown"
    else:
        pace = f" (pace {scale:.2f}x)" if abs(scale - 1.0) >= 0.01 else ""
        left_str = f"~{format_duration(eta)}{pace}"
    lines.append(f"Time:   elapsed {format_duration(elapsed)} | left {left_str}")

    if status == "running" and current_nodeid:
        lines.append(f"Current: {current_nodeid} ({format_duration(current_elapsed)})")

    if failures:
        header = f"Failures ({len(failures)}):"
        base = "\n".join(lines + [header]) + "\n"
        if len(base.encode("utf-8")) < max_bytes:
            lines.append(header)
            for idx, name in enumerate(failures):
                rem = len(failures) - idx
                entry = f"  - {name}"
                more_line = f"  ... and {rem} more"
                candidate = "\n".join(lines + [entry]) + "\n"
                if rem > 1:
                    reserve = len(("\n" + f"  ... and {rem - 1} more").encode("utf-8"))
                else:
                    reserve = 0
                if len(candidate.encode("utf-8")) + reserve <= max_bytes:
                    lines.append(entry)
                else:
                    tail = "\n".join(lines + [more_line]) + "\n"
                    if len(tail.encode("utf-8")) <= max_bytes:
                        lines.append(more_line)
                    break

    text = "\n".join(lines) + "\n"
    return _truncate_utf8(text, max_bytes)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_durations(path: Path) -> dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0:
            out[k] = float(v)
    return out


def save_durations(path: Path, existing: Mapping[str, float], new_runs: Mapping[str, float]) -> None:
    merged = dict(existing)
    for k, v in new_runs.items():
        if isinstance(k, str) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0:
            merged[k] = round(float(v), 3)
    atomic_write_text(path, json.dumps(merged, sort_keys=True) + "\n")


class ProgressPlugin:
    """Pytest plugin writing live progress and hang warnings to a temp file."""

    def __init__(self, prog_path: Path | None = None, watchdog_interval: float = WATCHDOG_INTERVAL_SECONDS) -> None:
        self.path = prog_path or progress_path()
        self.dur_path = durations_path(self.path)
        self.watchdog_interval = float(watchdog_interval)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float = time.monotonic()
        self._status = "running"
        self._total = 0
        self._remaining: dict[str, None] = {}
        self._saved_durations: dict[str, float] = {}
        self._completed_durations: dict[str, float] = {}
        self._node_durations: dict[str, float] = {}
        self._node_outcome: dict[str, str] = {}
        self._active: dict[str, float] = {}
        self._passed = 0
        self._failed = 0
        self._skipped = 0
        self._failures: list[str] = []

    def _start_watchdog(self) -> None:
        if self._thread is not None or self.watchdog_interval <= 0:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._watchdog_loop, name="sealed-lab-test-progress", daemon=True)
        self._thread.start()

    def _stop_watchdog(self) -> None:
        self._stop.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def _watchdog_loop(self) -> None:
        while not self._stop.wait(self.watchdog_interval):
            try:
                self._write_now()
            except Exception:
                pass

    def _longest_active(self, now: float) -> tuple[str | None, float]:
        if not self._active:
            return None, 0.0
        nodeid, start = min(self._active.items(), key=lambda kv: kv[1])
        return nodeid, max(0.0, now - start)

    def _render_locked(self, now: float) -> str:
        cur_id, cur_elapsed = self._longest_active(now)
        done = len(self._completed_durations)
        total = max(self._total, done + len(self._remaining))
        eta, scale = estimate_time_left(
            list(self._remaining.keys()),
            self._saved_durations,
            self._completed_durations,
            current_nodeid=cur_id if self._status == "running" else None,
            current_elapsed=cur_elapsed,
        )
        return render_progress(
            status=self._status,
            done=done,
            total=total,
            passed=self._passed,
            failed=self._failed,
            skipped=self._skipped,
            elapsed=max(0.0, now - self._started_at),
            eta=eta,
            scale=scale,
            current_nodeid=cur_id,
            current_elapsed=cur_elapsed,
            current_last_duration=self._saved_durations.get(cur_id) if cur_id else None,
            failures=self._failures,
        )

    def _write_now(self) -> None:
        with self._lock:
            text = self._render_locked(time.monotonic())
        atomic_write_text(self.path, text)

    def _init_collection(self, nodeids: Sequence[str]) -> None:
        with self._lock:
            self._started_at = time.monotonic()
            self._saved_durations = load_durations(self.dur_path)
            self._remaining = dict.fromkeys(nodeids)
            self._total = len(self._remaining)
            self._status = "running"
        self._start_watchdog()
        self._write_now()

    def pytest_collection_finish(self, session: Any) -> None:
        try:
            items = getattr(session, "items", None) or []
            if items:
                self._init_collection([it.nodeid for it in items])
        except Exception:
            pass

    def pytest_runtest_logstart(self, nodeid: str, location: Any) -> None:
        try:
            with self._lock:
                self._active[nodeid] = time.monotonic()
                self._node_durations[nodeid] = 0.0
                if nodeid not in self._remaining and nodeid not in self._completed_durations:
                    self._remaining[nodeid] = None
                    self._total = max(self._total, len(self._completed_durations) + len(self._remaining))
        except Exception:
            pass

    def pytest_runtest_logreport(self, report: Any) -> None:
        try:
            nodeid = report.nodeid
            when = getattr(report, "when", "")
            dur = float(getattr(report, "duration", 0.0) or 0.0)
            with self._lock:
                self._node_durations[nodeid] = self._node_durations.get(nodeid, 0.0) + max(0.0, dur)
                prev = self._node_outcome.get(nodeid)
                if report.failed:
                    if prev != "failed":
                        if prev == "passed":
                            self._passed = max(0, self._passed - 1)
                        elif prev == "skipped":
                            self._skipped = max(0, self._skipped - 1)
                        self._failed += 1
                        self._node_outcome[nodeid] = "failed"
                        if nodeid not in self._failures:
                            self._failures.append(nodeid)
                elif report.skipped:
                    if prev is None:
                        self._skipped += 1
                        self._node_outcome[nodeid] = "skipped"
                elif when == "call" and report.passed:
                    if prev is None:
                        self._passed += 1
                        self._node_outcome[nodeid] = "passed"
        except Exception:
            pass

    def pytest_runtest_logfinish(self, nodeid: str, location: Any) -> None:
        try:
            with self._lock:
                start = self._active.pop(nodeid, None)
                self._remaining.pop(nodeid, None)
                dur = self._node_durations.get(nodeid)
                if dur is None and start is not None:
                    dur = max(0.0, time.monotonic() - start)
                self._completed_durations[nodeid] = max(0.0, float(dur or 0.0))
            self._write_now()
        except Exception:
            pass

    def pytest_sessionfinish(self, session: Any, exitstatus: int) -> None:
        try:
            self._stop_watchdog()
            with self._lock:
                self._status = "done"
                self._active.clear()
                completed = dict(self._completed_durations)
                saved = dict(self._saved_durations)
            self._write_now()
            if completed:
                save_durations(self.dur_path, saved, completed)
        except Exception:
            pass

    def pytest_unconfigure(self, config: Any) -> None:
        try:
            self._stop_watchdog()
        except Exception:
            pass


def register_plugin(config: Any) -> ProgressPlugin | None:
    if not should_register(config):
        return None
    plugin = ProgressPlugin()
    config.pluginmanager.register(plugin, name="sealed_lab_progress")
    if config.pluginmanager.hasplugin("xdist"):
        class _XdistCollectionBridge:
            def pytest_xdist_node_collection_finished(self, node: Any, ids: Sequence[str]) -> None:
                try:
                    with plugin._lock:
                        already = plugin._total > 0
                    if not already and ids:
                        plugin._init_collection(ids)
                except Exception:
                    pass
        config.pluginmanager.register(_XdistCollectionBridge(), name="sealed_lab_progress_xdist")
    return plugin


def should_register(config: Any) -> bool:
    if hasattr(config, "workerinput") or os.environ.get("PYTEST_XDIST_WORKER"):
        return False
    opt = getattr(config, "option", None)
    if getattr(opt, "collectonly", False):
        return False
    return True
