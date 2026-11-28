"""Print live progress of the pytest suite from its temp progress file.

Usage:
    python scripts/test_progress.py
    python scripts/test_progress.py --watch
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ENV_VAR = "SEALED_LAB_TEST_PROGRESS"
DEFAULT_FILENAME = "sealed_lab_test_progress.txt"


def default_progress_path() -> Path:
    override = (os.environ.get(ENV_VAR) or "").strip()
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / DEFAULT_FILENAME


def read_block(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "No test run progress file found yet."
    except OSError as exc:
        return f"Could not read progress file: {exc}"
    return text or "Progress file is empty."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show progress and estimated time left for a running pytest suite.")
    parser.add_argument("--watch", action="store_true", help="Refresh every 10 seconds until interrupted.")
    parser.add_argument("--interval", type=float, default=10.0, help="Refresh interval in seconds for --watch (default: 10).")
    parser.add_argument("--path", type=Path, default=None, help="Explicit path to a progress file (defaults to SEALED_LAB_TEST_PROGRESS or system temp).")
    args = parser.parse_args(argv)

    path = args.path or default_progress_path()
    if not args.watch:
        print(read_block(path))
        return 0

    interval = max(0.5, float(args.interval))
    try:
        first = True
        while True:
            if not first:
                print("---", flush=True)
            first = False
            block = read_block(path)
            print(block, flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
