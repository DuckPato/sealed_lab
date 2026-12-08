"""Data files set aside ("held back") because this version of the app could not use them.

When a newly added 17Lands file breaks a calculation (17Lands changed its layout, a card name the readers do not expect...),
the file is held back: the set is calculated as if it were not there, and the Sets tab says so.  A held-back file is tried
again automatically after an app update (the hold records the app version), or when the file itself changes (a new
fingerprint is a new file).  Stored per set in `<set dir>/held_back.json`; never touches the data files themselves.

A held-back game file that REPLACED an earlier version (17Lands updates its files under the same name) keeps the earlier
version's already-read data in use when its shard is still there: `registry.files` then lists that earlier version in its place
(the corpus keeps the previous generation's shards for this).
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from sealed_lab import __version__, config

log = logging.getLogger(__name__)
_LOCK = threading.Lock()
FILE = "held_back.json"

MESSAGE = ("{n} new data file{s} {are} set aside for now: {names}.  {This_file} could not be read by this version of the "
           "app (17Lands may have changed {its} format), so {set} was calculated {how}.  Nothing else is affected, and "
           "{it} will be used automatically once an app update can read {it}.")


def _path(set_code: str) -> Path:
    return config.set_dir(set_code.upper()) / FILE


def _read(set_code: str) -> dict:
    try:
        d = json.loads(_path(set_code).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def held(set_code: str) -> dict[str, dict]:
    """{fingerprint: {path, kind, reason, at}} of the files held back by THIS app version (holds from an older version have
    expired: those files are tried again)."""
    d = _read(set_code)
    if d.get("app_version") != __version__:
        return {}
    files = d.get("files")
    return dict(files) if isinstance(files, dict) else {}


def previous_version(set_code: str, f) -> dict | None:
    """The earlier version of game file `f` (same event) whose data is still read in the corpus (its shard exists), as a
    registry-like dict, or None."""
    if getattr(f, "kind", None) != "game":
        return None
    from sealed_lab.ingest import game_data

    cdir = config.corpus_dir(set_code.upper())
    try:
        man = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for d in list(man.get("files") or []) + list(man.get("previous_files") or []):
        if (d.get("kind") == "game" and d.get("event") == f.event and d.get("fingerprint") != f.fingerprint
                and game_data.shard_valid(cdir, d.get("fingerprint", ""))):
            return dict(path=d["path"], kind="game", set_code=set_code.upper(), event=d.get("event"), fmt=d.get("fmt"),
                        size=int(d.get("size") or 0), fingerprint=d["fingerprint"])
    return None


def fallbacks(set_code: str) -> list[dict]:
    """Registry-like dicts of the earlier versions used in place of held-back files."""
    return [e["fallback"] for e in held(set_code).values() if e.get("fallback")]


def hold(set_code: str, files, reason: str) -> None:
    """Hold back `files` (FileInfo-like: path, kind, fingerprint, event) with a short technical `reason` (kept for the log)."""
    with _LOCK:
        cur = held(set_code)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for f in files:
            cur[f.fingerprint] = dict(path=str(f.path), kind=f.kind, reason=str(reason)[:2000], at=now,
                                      fallback=previous_version(set_code, f))
            log.warning("%s: holding back %s (%s): %s", set_code, Path(f.path).name, f.kind, str(reason)[:300])
        p = _path(set_code)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(app_version=__version__, files=cur), indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


def release(set_code: str, fingerprints=None) -> None:
    """Stop holding back `fingerprints` (all when None)."""
    with _LOCK:
        cur = held(set_code)
        if fingerprints is None:
            cur = {}
        else:
            for fp in fingerprints:
                cur.pop(fp, None)
        p = _path(set_code)
        if not cur:
            p.unlink(missing_ok=True)
            return
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(app_version=__version__, files=cur), indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


def message(set_code: str, entries: dict[str, dict] | None = None) -> str | None:
    """The plain-language warning for the set's held-back files, or None."""
    entries = held(set_code) if entries is None else entries
    if not entries:
        return None
    names = [Path(e["path"]).name for e in entries.values()]
    one = len(names) == 1
    it = "it" if one else "them"
    prev = sum(1 for e in entries.values() if e.get("fallback"))
    how = (f"with the previous version of {it}" if prev == len(names) else f"without {it}" if not prev
           else "with the previous version where there is one, without the others")
    return MESSAGE.format(n=len(names), s="" if one else "s", are="is" if one else "are", names=", ".join(names),
                          This_file="This file" if one else "These files", its="its" if one else "their",
                          set=set_code.upper(), it=it, how=how)
