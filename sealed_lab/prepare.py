"""Works out a set's slow pages ahead of time, in a process of its own at low priority: the Draft sections of the Report, Format Discovery,
the card tables.  Each of them is cached by its own module, so a page opened afterwards is there at once; a page nobody prepared still
works itself out when it is opened, as before.

`pages_prepared(SET)` compares a small stamp file (model + data files) with the set as it is now; `prepare_isolated` runs `main` below in a
child process, which ends within a moment when it is cancelled (nothing is lost: finished pages stay cached).
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Callable

from sealed_lab import config
from sealed_lab.types import Cancelled, SetBusy

log = logging.getLogger(__name__)

VERSION = 2                             # raise it when a page is added: sets prepared before then get the new one (the others are cached)
STAMP = "prepared.json"


def _stamp_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / STAMP


def _stamp(set_code: str) -> dict | None:
    """What the pages were made from; None for a set without a full model."""
    from sealed_lab.ingest import registry

    try:
        meta = json.loads((config.model_dir(set_code.upper()) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or not meta.get("built_at") or meta.get("provisional"):
        return None
    files = sorted(str(d.get("fingerprint")) for d in registry.entries(set_code.upper()) if d.get("kind") == "draft")
    return dict(version=VERSION, built_at=str(meta["built_at"]), pick_files=files)


def pages_prepared(set_code: str) -> bool:
    """True when there is nothing to prepare: done for this model and these files, a ready-made set (it comes with its pages), or no model."""
    from sealed_lab import bundled

    want = _stamp(set_code)
    if want is None or bundled.read_marker(set_code.upper()) is not None:
        return True
    try:
        return json.loads(_stamp_path(set_code).read_text(encoding="utf-8")) == want
    except (OSError, ValueError):
        return False


def steps(set_code: str) -> list[tuple[str, Callable[[], object]]]:
    """(what it is, the call) in the order a player is likely to need them.  Every call reads its cache first."""
    from sealed_lab import api

    sc = set_code.upper()
    have = list(api.set_status(sc).formats or [])
    sealed = [f for f in ("bo1", "bo3") if f in have]
    out: list[tuple[str, Callable[[], object]]] = [
        ("draft values", lambda: api.draft_sleepers(sc)),
        ("color commitment", lambda: api.color_commitment(sc)),
        ("Diamond+ picks", lambda: api.draft_rank_picks(sc)),
        ("Format Discovery, Draft", lambda: api.discovery(sc, "draft")),
    ]
    for f in sealed:
        name = "Bo1" if f == "bo1" else "Bo3"
        out += [(f"Format Discovery, Sealed {name}", lambda f=f: api.discovery(sc, f)),
                (f"how archetypes win, {name}", lambda f=f: api.archetype_wins(sc, f)),
                (f"opening hands, {name}", lambda f=f: api.mulligan_summary(sc, f)),
                (f"pick statistics, {name}", lambda f=f: api.draft_stats(sc, f))]
    out += [(f"cards by color pair, {f}", lambda f=f: api.pair_cards(sc, f)) for f in ["draft"] + sealed]
    out.append(("theme cards", lambda: api.deck_themes(sc)))
    out.append(("when to play it", lambda: api.when_to_play(sc)))
    return out


def prepare(set_code: str, progress=None, cancel: threading.Event | None = None) -> list[str]:
    """Run every step; returns the ones that failed (logged: the page then tries again when it is opened)."""
    sc, want, failed = set_code.upper(), _stamp(set_code), []
    if want is None:
        return failed
    todo = steps(sc)
    for i, (what, call) in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise Cancelled("Cancelled")
        if progress is not None:
            progress(i / len(todo), what)
        try:
            call()
        except (SetBusy, Cancelled):
            raise
        except Exception:  # noqa: BLE001 - one page must not cost the others
            log.warning("could not prepare %s of %s", what, sc, exc_info=True)
            failed.append(what)
    if _stamp(sc) == want:                                # (the set was not calculated again meanwhile)
        from sealed_lab.ingest import registry

        registry.write_text_atomic(_stamp_path(sc), json.dumps(want))
    if progress is not None:
        progress(1.0, "Done")
    return failed


def prepare_isolated(set_code: str, progress=None, cancel: threading.Event | None = None) -> None:
    """`prepare` in a low-priority child process (the GUI's way)."""
    from sealed_lab import api, calcproc

    cancel_file = os.path.join(tempfile.gettempdir(), f"sealed_lab_cancel_{os.getpid()}_{uuid.uuid4().hex}")
    cmd = api._calc_child_cmd(set_code.upper(), {}, cancel_file)
    cmd[cmd.index("sealed_lab.calcproc")] = "sealed_lab.prepare"
    threads = str(max(2, (os.cpu_count() or 4) // 3))
    try:
        rc, tail = api._run_calc_child(cmd, progress, cancel, cancel_file, env=dict(POLARS_MAX_THREADS=threads, OMP_NUM_THREADS=threads,
                                                                                     OPENBLAS_NUM_THREADS=threads))
    finally:
        try:
            os.remove(cancel_file)
        except OSError:
            pass
    api._JSON_CACHE.clear()
    if cancel is not None and cancel.is_set() or rc == calcproc.EXIT_CANCELLED:
        raise Cancelled("Cancelled")
    if rc == calcproc.EXIT_BUSY:
        raise SetBusy(f"{set_code} is being calculated")
    if rc != 0:
        raise RuntimeError(tail[-4000:] or f"preparing {set_code} ended with code {rc}")


def _low_priority() -> None:
    try:
        if os.name == "nt":
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x00004000)      # BELOW_NORMAL (its workers inherit it)
        else:
            os.nice(10)
    except Exception:  # noqa: BLE001 - only politeness
        log.debug("could not lower the priority", exc_info=True)


def main() -> int:
    from sealed_lab.calcproc import EXIT_BUSY, EXIT_ERROR
    from sealed_lab.procguard import process_alive

    args = json.loads(sys.argv[1])
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    _low_priority()
    cancel_file, parent = args.get("cancel_file"), args.get("parent_pid")
    stop = threading.Event()

    def watch() -> None:                                  # no checkpoints to wait for: every page writes its file in one move
        while not stop.wait(0.3):
            if (cancel_file and os.path.exists(cancel_file)) or (parent and not process_alive(parent)):
                os._exit(2)
    threading.Thread(target=watch, name="watch-cancel", daemon=True).start()

    def progress(frac: float, msg: str) -> None:
        print(f"P {frac:.6f}\t{msg}".replace("\n", " "), flush=True)

    try:
        prepare(args["set_code"], progress=progress)
    except SetBusy:
        return EXIT_BUSY
    except BaseException:  # noqa: BLE001 - reported to the parent
        log.exception("preparing %s failed", args["set_code"])
        return EXIT_ERROR
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
