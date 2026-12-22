"""My events: the player's own Sealed and Draft events, kept in a journal.

`Player.log` (this session) and `Player-prev.log` (the previous one) lose an event after two restarts of Arena.  So two more sources are
read when they are there: Arena's own session logs in its install folder (`UTC_Log - *.log`, a few days) and the log of the 17Lands
client, which holds every event list it sent to 17Lands (about a week; only the events are taken from it, nothing else in it is
kept).  Matches played on a phone count too: Arena sends the event's record to this computer the next time it starts.  Every time the
logs are read, what they hold about Sealed and Draft events is merged into `APP_HOME/my_events/journal.json`; an entry is never dropped.  The journal holds no file system paths (the log is called "Arena
log" everywhere), and card names come from the offline id cache only: updating the journal never uses the network.

Entry (one per event run, key = Arena's CourseId, else event name + a hash of the sorted pool):
    key, event, set, kind ("sealed" | "draft"), fmt ("bo1" | "bo3" | "dbo1" | "dbo3"), first_seen, last_seen (ISO local time),
    pool [grpId], main {grpId: n}, side {grpId: n}, wins, losses (None = the log gave no record), completed, closed (True = Arena's
    list of current events no longer has it, but no log showed its final record), picks (a draft's pick-by-pick history [{pack, pick, pack_cards, picked, picked_all?, time}]; None when the log never showed it), draft_id (Arena's
    id of the draft, when known), names {grpId: name}.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import threading
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from sealed_lab import config
from sealed_lab.deck import arenalog

log = logging.getLogger(__name__)

VERSION = 1
_LOCK = threading.RLock()

_QUEUES = (("arenadirect", "Arena Direct Sealed"), ("qualifierplayin", "Qualifier Play-In"), ("midweekmagic", "Midweek Magic"),
           ("limitedchampionshipqualifier", "Limited Championship Qualifier"), ("contenderdraft", "Contender Draft"),
           ("picktwotraddraft", "Pick Two Traditional Draft"), ("picktwodraft", "Pick Two Draft"), ("premierdraft", "Premier Draft"),
           ("traddraft", "Traditional Draft"), ("quickdraft", "Quick Draft"), ("tradsealed", "Traditional Sealed"),
           ("sealed", "Sealed"), ("draft", "Draft"))


def journal_path() -> Path:
    return config.app_home() / "my_events" / "journal.json"


def event_kind(event: str) -> str | None:
    """"sealed" | "draft" for a Sealed or Draft event name, None for anything else (Constructed, Explorer, ...)."""
    if arenalog.SEALED_RE.search(event or ""):
        return "sealed"
    if arenalog.DRAFT_RE.search(event or ""):
        return "draft"
    return None


def event_fmt(event: str) -> str:
    """Model format of the event: Sealed "bo1" / "bo3" (config.event_format on the queue token), draft "dbo1" / "dbo3"."""
    if event_kind(event) == "draft":
        return arenalog.draft_format_of(event)
    fmt = config.event_format((event or "").split("_")[0])
    if fmt not in ("bo1", "bo3"):                         # "ArenaDirect_TRK_Play_Sealed_...": the first word does not say Sealed
        fmt = config.event_format(event)
    return fmt if fmt in ("bo1", "bo3") else "bo1"


def _spaced(name: str) -> str:
    """"CubeSpecial" -> "Cube Special": an event name this app does not know, in words."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


def event_label(event: str, set_code: str | None = None) -> str:
    """Readable name: "PremierDraft_TRK_20261110" -> "Premier Draft - TRK" (an en dash in the text shown to the user)."""
    queue = (event or "").split("_")[0]
    low = queue.lower()
    name = next((n for k, n in _QUEUES if low == k), None) or next((n for k, n in _QUEUES if k in low), None) or _spaced(queue) or "Event"
    sc = set_code or arenalog.event_set(event or "")
    return f"{name} — {sc}" if sc else name


MIN_YEAR = 2000          # Arena writes 0001-01-01 for "never"; no real event is older than this


def clean_time(t: str) -> str:
    """The ISO time `t`, or "" when it is empty, unparseable or a placeholder date (year 1)."""
    try:
        d = datetime.fromisoformat(t)
    except (TypeError, ValueError):
        return ""
    return t if d.year >= MIN_YEAR else ""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_key(course_id: str, event: str, pool: list[int]) -> str:
    if course_id:
        return course_id
    h = hashlib.sha1(",".join(str(i) for i in sorted(pool)).encode()).hexdigest()[:12]
    return f"{event}:{h}"


# ---------------------------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------------------------

def _int_map(d) -> dict[int, int]:
    out: dict[int, int] = {}
    for k, v in (d or {}).items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def _int_list(v) -> list[int]:
    out: list[int] = []
    for i in v or []:
        try:
            out.append(int(i))
        except (TypeError, ValueError):                   # one bad card id costs that card, not the event
            continue
    return out


def _from_json(e: dict) -> dict:
    """A journal entry as the app uses it.  Raises when it cannot be one (no event name, a list where a table belongs)."""
    e = dict(e)
    if not isinstance(e.get("event"), str) or not e["event"]:
        raise ValueError("an event without a name")
    e["pool"] = _int_list(e.get("pool"))
    e["main"] = _int_map(e.get("main"))
    e["side"] = _int_map(e.get("side"))
    e["names"] = {int(k): str(v) for k, v in (e.get("names") or {}).items() if str(k).lstrip("-").isdigit()}
    e["first_seen"], e["last_seen"] = str(e.get("first_seen") or ""), str(e.get("last_seen") or "")
    e.setdefault("kind", event_kind(e["event"]))
    e.setdefault("fmt", event_fmt(e["event"]))
    e.setdefault("set", arenalog.event_set(e["event"]))
    for k in ("wins", "losses", "completed", "picks"):
        e.setdefault(k, None)
    return e


def _to_json(e: dict) -> dict:
    out = dict(e)
    out["main"] = {str(k): v for k, v in sorted(e["main"].items())}
    out["side"] = {str(k): v for k, v in sorted(e["side"].items())}
    out["names"] = {str(k): v for k, v in sorted(e["names"].items())}
    return out


KEEP_BACKUPS = 7         # days with a refresh whose last journal is kept
_UNREADABLE = "unreadable_events"      # entries this version cannot read: kept in the file as they were found


@dataclass
class Journal:
    """What the journal file holds.  `writable` is False when the file is there but could not be read or set aside: saving would
    then replace the player's history with the few events still in Arena's logs."""
    entries: dict[str, dict] = field(default_factory=dict)
    last_refresh: str = ""
    warnings: list[str] = field(default_factory=list)
    unreadable: dict = field(default_factory=dict)
    writable: bool = True
    restored: bool = False


def backups_dir() -> Path:
    return journal_path().with_name("backups")


def _backups() -> list[Path]:
    """The journal's backups, newest first."""
    try:
        return sorted(backups_dir().glob("journal-*.json"), reverse=True)
    except OSError:
        return []


def _parse(text: str) -> Journal:
    """Raises ValueError when `text` is not a journal at all; a single entry that cannot be read is put in `unreadable`."""
    raw = json.loads(text)
    evs = raw.get("events") if isinstance(raw, dict) else None
    if not isinstance(evs, dict):
        raise ValueError("not a journal")
    j = Journal(last_refresh=str(raw.get("last_refresh") or ""))
    kept = raw.get(_UNREADABLE)
    for k, v in [*(kept.items() if isinstance(kept, dict) else ()), *evs.items()]:
        try:
            j.entries[k] = {"key": k} | _from_json(v)
            j.unreadable.pop(k, None)
        except (ValueError, TypeError, AttributeError):
            j.unreadable[k] = v
    if j.unreadable:
        j.warnings.append(f"{len(j.unreadable)} event(s) in the my-events journal could not be read and are not shown; they stay in the file.")
    return j


def _from_backup(warning: str, writable: bool) -> Journal:
    for b in _backups():
        try:
            j = _parse(b.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        j.warnings = [f"{warning} Your events come from the backup of {b.stem[-10:]}."]
        j.writable, j.restored = writable, True
        return j
    return Journal(warnings=[warning], writable=writable)


def _set_aside(p: Path) -> bool:
    """Move the damaged journal to a name of its own, never over an earlier one."""
    names = ["journal.broken.json", f"journal.broken-{datetime.now():%Y%m%d-%H%M%S-%f}.json"]
    dest = next((p.with_name(n) for n in names if not p.with_name(n).exists()), None)
    try:
        if dest is not None:
            os.replace(p, dest)
            return True
    except OSError:
        log.warning("the damaged my-events journal could not be set aside", exc_info=True)
    return False


def _load(set_aside: bool = True) -> Journal:
    """The journal.  A file that cannot be opened (another program has it) is left alone and nothing may be saved over it; a damaged
    one is set aside (unless `set_aside` is False: only looking).  Either way the newest readable backup stands in."""
    from sealed_lab.ingest import registry

    p = journal_path()
    try:
        return _parse(registry.read_text_patient(p))
    except FileNotFoundError:
        if _backups():
            return _from_backup("The my-events journal was missing.", writable=True)
        return Journal()
    except OSError:
        log.warning("the my-events journal could not be opened", exc_info=True)
        return _from_backup("The my-events journal is in use by another program; nothing was saved. Press Refresh to try again.", writable=False)
    except ValueError:
        log.warning("the my-events journal is damaged", exc_info=True)
        moved = _set_aside(p) if set_aside else False
        return _from_backup("The my-events journal was damaged and was set aside." if moved else "The my-events journal is damaged.", writable=moved)


def _save(entries: dict[str, dict], last_refresh: str, unreadable: dict | None = None) -> None:
    from sealed_lab.ingest import registry

    doc = dict(version=VERSION, last_refresh=last_refresh, events={k: _to_json(v) for k, v in entries.items()})
    if unreadable:
        doc[_UNREADABLE] = unreadable
    text = json.dumps(doc, ensure_ascii=False, indent=1)
    registry.write_text_atomic(journal_path(), text)
    if not entries:
        return
    try:                                                  # one copy per day; a failed backup never fails the save
        registry.write_text_atomic(backups_dir() / f"journal-{datetime.now():%Y-%m-%d}.json", text)
        for old in _backups()[KEEP_BACKUPS:]:
            old.unlink()
    except OSError:
        log.warning("the my-events backup could not be written", exc_info=True)


# ---------------------------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------------------------

def _max_or_none(a, b):
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None


def _stamp(c: arenalog.CourseEntry) -> str:
    return max(c.last_played or "", c.timestamp or "")


def _new_entry(c: arenalog.CourseEntry, key: str, now: str) -> dict:
    """`c` has clean times (possibly ""): without any, the event was first seen now."""
    times = [t for t in (c.timestamp, c.last_played) if t]
    return dict(key=key, event=c.event, set=arenalog.event_set(c.event), kind=event_kind(c.event), fmt=event_fmt(c.event),
                first_seen=min(times) if times else now, last_seen=max(times) if times else now, pool=list(c.pool),
                main=dict(c.main), side=dict(c.side), wins=c.wins, losses=c.losses, completed=_ended(c, c.completed),
                picks=None, names={})


def _ended(c: arenalog.CourseEntry, completed: bool) -> bool:
    if completed:
        return True
    if c.wins is None or c.losses is None:
        return False
    fmt = event_fmt(c.event)
    mw, ml = config.RUN_RULES.get(fmt, (None, None))
    mw, ml = c.max_wins or mw, c.max_losses or ml
    return bool((mw and c.wins >= mw) or (ml and c.losses >= ml))


def _merge(old: dict, c: arenalog.CourseEntry, now: str) -> bool:
    """Merge a course seen in the logs into the journal entry; True when something changed.  A course not older than the entry
    replaces its pool / deck / sideboard (when non-empty); wins and losses only grow; `completed` never goes back to False."""
    before = json.dumps(_to_json(old), sort_keys=True)
    stamp = _stamp(c)
    newer = not stamp or not old["last_seen"] or stamp >= old["last_seen"]
    if newer:
        if c.pool:
            old["pool"] = list(c.pool)
        if c.main or c.side:
            old["main"], old["side"] = dict(c.main), dict(c.side)
    else:
        old["pool"] = old["pool"] or list(c.pool)
        if not (old["main"] or old["side"]):
            old["main"], old["side"] = dict(c.main), dict(c.side)
    old["wins"] = _max_or_none(old.get("wins"), c.wins)
    old["losses"] = _max_or_none(old.get("losses"), c.losses)
    old["completed"] = bool(old.get("completed")) or _ended(c, c.completed)
    if old["completed"] or (old.get("closed") and stamp and stamp > old["last_seen"]):      # its end was found, or it is still running
        old.pop("closed", None)
    changed = json.dumps(_to_json(old), sort_keys=True) != before
    old["first_seen"] = min(x for x in (old["first_seen"], c.timestamp, c.last_played) if x)     # never later
    if stamp:
        old["last_seen"] = max(old["last_seen"], stamp)
    elif changed:                                         # the log gives no time: the refresh that saw it change
        old["last_seen"] = max(old["last_seen"], now)
    return changed or json.dumps(_to_json(old), sort_keys=True) != before


def _resolve(entry: dict, online: bool = False, http=None, sleep=None, notes: list[str] | None = None) -> None:
    """Fill `names` for the ids still without one: the offline id cache, or with `online` Scryfall too (`arenalog.resolve_ids`:
    cached per set, rate limited; a network error leaves ids unresolved and adds a note)."""
    ids = set(entry["pool"]) | set(entry["main"]) | set(entry["side"])
    for pk in entry.get("picks") or []:                   # the cards of the packs too (the pick review names them)
        ids.update(int(i) for i in pk.get("pack_cards") or [])
    want = sorted(i for i in ids if i not in entry["names"])
    sc = entry.get("set")
    if not want or not sc:
        return
    try:
        kw = {} if sleep is None else dict(sleep=sleep)
        names, _unknown, got = arenalog.resolve_ids(want, sc, offline=not online, http=http, **kw)
        for n in got:
            if notes is not None and n not in notes:
                notes.append(n)
    except Exception:  # noqa: BLE001 - names are a convenience
        log.info("could not resolve card names offline", exc_info=True)
        return
    entry["names"].update(names)


# ---------------------------------------------------------------------------------------------
# reading the logs
# ---------------------------------------------------------------------------------------------

_READ_VERSION = 1                                         # raise it when old logs must be read again (the parser learned something)
_TRACKER_RE = re.compile(r"Posting /api/client/\w+ of (\{.*)")


def _tracker_dir() -> Path | None:
    """The folder of the 17Lands client's log (Windows), or None."""
    base = os.environ.get("APPDATA") if sys.platform == "win32" else None
    d = Path(base) / "17Lands" if base else None
    return d if d is not None and d.is_dir() else None


def _older_logs(log_dir, session_dir, tracker_dir) -> list[tuple[str, Path]]:
    """[("arena" | "17lands", file)], oldest first: the logs beyond Player.log and Player-prev.log.  The usual folders are used only with
    the usual Arena log folder: a caller (or SEALED_LAB_ARENA_LOG_DIR) that names another one gets just what it names."""
    if log_dir is None and not os.environ.get("SEALED_LAB_ARENA_LOG_DIR"):
        session_dir = session_dir or arenalog.session_log_dir()
        tracker_dir = tracker_dir or _tracker_dir()
    found: list[tuple[float, str, Path]] = []
    for kind, d, pat in (("arena", session_dir, "UTC_Log*.log"), ("17lands", tracker_dir, "17lands_mtga_client.log*")):
        try:
            found += [(f.stat().st_mtime, kind, f) for f in Path(d).glob(pat) if f.is_file()] if d else []
        except OSError:
            continue
    return [(k, f) for _t, k, f in sorted(found, key=lambda x: (x[0], x[2].name))]


def _scan_tracker(text: str) -> tuple[list[arenalog.CourseEntry], list[tuple[str, frozenset[str]]]]:
    """`arenalog.scan_log` for the 17Lands client's log: the same course objects of Arena, inside the messages it sent."""
    out: list[arenalog.CourseEntry] = []
    lists: list[tuple[str, frozenset[str]]] = []
    for n, line in enumerate(text.splitlines()):
        m = _TRACKER_RE.search(line) if '"CourseId"' in line else None
        if m is None:
            continue
        try:
            d = json.loads(m.group(1))
        except ValueError:
            continue
        when = clean_time(str(d.get("time") or "")[:19])
        every = d.get("courses")
        load = d.get("payload")
        one = load.get("Course") if isinstance(load, dict) else None
        for c in [x for x in (every if isinstance(every, list) else [one]) if isinstance(x, dict)]:
            e = arenalog.course_entry(c, when, "17Lands client log", n)
            if e is not None:
                out.append(e)
        if isinstance(every, list) and when:
            ids = frozenset(str(c["CourseId"]) for c in every if isinstance(c, dict) and c.get("CourseId"))
            if ids:
                lists.append((when, ids))
    return out, lists


def _read_older(files: list[tuple[str, Path]], done: dict) -> tuple[list, list, list[dict], dict]:
    """(courses, event lists, drafts, {file name: [size, mtime]}) of the older logs; a file read before (`done`) and unchanged since is
    skipped.  A file that cannot be read is left for the next time."""
    courses: list = []
    lists: list = []
    drafts: list[dict] = []
    now_done: dict = {}
    for kind, f in files:
        try:
            st = f.stat()
            mark = [st.st_size, st.st_mtime_ns]
            if done.get(f.name) != mark:
                text = arenalog._read_log_bounded(f)
                ref = datetime.fromtimestamp(st.st_mtime)
                cs, ls = _scan_tracker(text) if kind == "17lands" else arenalog.scan_log(text, "Arena log", ref)
                courses += cs
                lists += ls
                if kind == "arena":
                    drafts += _read_drafts(text, ref)
            now_done[f.name] = mark
        except OSError:
            log.info("an older Arena log could not be read", exc_info=True)
    return courses, lists, drafts, now_done


def _done_path() -> Path:
    return journal_path().with_name("read_logs.json")


def _load_done() -> dict:
    try:
        raw = json.loads(_done_path().read_text(encoding="utf-8"))
        return dict(raw["files"]) if raw.get("version") == _READ_VERSION else {}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return {}


def _save_done(files: dict) -> None:
    p = _done_path()
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(dict(version=_READ_VERSION, files=files), indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _close_missing(entries: dict[str, dict], lists: list[tuple[str, frozenset[str]]]) -> None:
    """Mark the unfinished events that a later list of the player's current events no longer has: they are over, though no log showed
    how they ended."""
    for k, e in entries.items():
        if not e.get("completed") and not e.get("closed") and any(k not in ids and when > e["last_seen"] for when, ids in lists):
            e["closed"] = True


def _read_courses(log_dir) -> tuple[list[arenalog.CourseEntry], list[str], bool, bool | None, list[dict], list]:
    """(courses of both logs oldest first = previous session, then the current one, each in log order; warnings; a log was read;
    the detailed-logs flag of the newest log; the drafts of both logs, oldest log first; their event lists)."""
    paths = arenalog.find_logs(log_dir)                    # newest file first
    if not paths:
        return [], ["Arena log not found. Start Arena once with Detailed Logs (Plugin Support) enabled (Options > Account)."], False, None, [], []
    warnings: list[str] = []
    per_file: list[list[arenalog.CourseEntry]] = []
    drafts_per_file: list[list[dict]] = []
    lists: list = []
    detailed: bool | None = None
    for p in paths:
        try:
            text = arenalog._read_log_bounded(p)
            ref = datetime.fromtimestamp(p.stat().st_mtime)
        except OSError:
            warnings.append("An Arena log file could not be read.")
            continue
        if not per_file:
            detailed = arenalog.detailed_logs_state(text[:arenalog.LOG_HEAD_BYTES])
        cs, ls = arenalog.scan_log(text, p.name, ref)
        per_file.append(cs)
        lists += ls
        drafts_per_file.append(_read_drafts(text, ref))
    out = [c for found in reversed(per_file) for c in found]
    drafts = [d for found in reversed(drafts_per_file) for d in found]
    return out, warnings, bool(per_file), detailed, drafts, lists


# ---------------------------------------------------------------------------------------------
# draft picks
# ---------------------------------------------------------------------------------------------

def _read_drafts(text: str, ref) -> list[dict]:
    """The drafts `live_pick.draft_picks` finds in one log's text ([] when it finds none or cannot parse)."""
    try:
        from sealed_lab import live_pick

        return list(live_pick.draft_picks(text, ref=ref) or [])
    except Exception:  # noqa: BLE001 - picks are a convenience; the courses are what matters
        log.info("could not read the draft picks of an Arena log", exc_info=True)
        return []


def _clean_pick(r: dict) -> dict | None:
    """The journal's copy of one pick record (only the known fields, ints as ints), None when it has no usable number."""
    try:
        out: dict = dict(pack=int(r["pack"]), pick=int(r["pick"]), pack_cards=[int(i) for i in r.get("pack_cards") or []],
                         picked=None if r.get("picked") is None else int(r["picked"]), time=str(r.get("time") or ""))
        if r.get("picked_all") is not None:
            pa = r["picked_all"]
            out["picked_all"] = [int(i) for i in pa] if isinstance(pa, (list, tuple)) else [int(pa)]
        return out
    except (KeyError, TypeError, ValueError):
        return None


def _merge_picks(old: list[dict] | None, new: list[dict]) -> list[dict]:
    """Per (pack, pick) the new record replaces the old one, except that a record without the picked card never replaces one with it;
    records only in `old` stay, so the list never gets shorter."""
    by: dict[tuple[int, int], dict] = {(r["pack"], r["pick"]): r for r in old or []}
    for r in new:
        k = (r["pack"], r["pick"])
        o = by.get(k)
        if o is not None and r.get("picked") is None and o.get("picked") is not None:
            continue
        by[k] = r
    return [by[k] for k in sorted(by)]


def _picked_counter(picks: list[dict]) -> Counter:
    c: Counter = Counter()
    for r in picks:
        c.update(r["picked_all"] if r.get("picked_all") is not None else ([r["picked"]] if r.get("picked") is not None else []))
    return c


def _parse_time(t: str):
    try:
        return datetime.fromisoformat(t)
    except (TypeError, ValueError):
        return None


def _attach_picks(entries: dict[str, dict], drafts: list[dict]) -> bool:
    """Store the picks of the logs' drafts in the matching draft entries; True when an entry changed.  A draft matches an entry with the
    same event name whose pool equals, as a multiset, the picked cards (`picked_all`, else `picked`): a draft's card pool is what was
    picked (Arena's draft id is not the journal key; an entry already holding that draft id matches too).  Several matches: the entry
    first seen closest to the draft's last pick; a tie, or no match: the draft is left out.  A draft spanning both logs is joined per
    (pack, pick) first.  Stored picks are never replaced by fewer, an empty parse never erases them."""
    joined: list[dict] = []
    for d in drafts:
        picks = [p for p in (_clean_pick(r) for r in d.get("picks") or []) if p is not None]
        if not picks or not d.get("event"):
            continue
        did = d.get("draft_id") or None
        same = next((j for j in joined if did and j["draft_id"] == did and j["event"] == d["event"]), None)
        if same is None:
            joined.append(dict(event=d["event"], draft_id=did, picks=_merge_picks(None, picks)))
        else:
            same["picks"] = _merge_picks(same["picks"], picks)
    changed = False
    for d in joined:
        cands = [e for e in entries.values() if e.get("kind") == "draft" and e["event"] == d["event"]]
        by_id = [e for e in cands if d["draft_id"] and e.get("draft_id") == d["draft_id"]]
        if len(by_id) == 1:
            match = by_id[0]
        else:
            have = _picked_counter(d["picks"])
            ok = [e for e in cands if have and Counter(e["pool"]) == have]
            if not ok:
                continue
            if len(ok) > 1:
                last = _parse_time(max((p["time"] for p in d["picks"] if p["time"]), default=""))
                if last is None:
                    continue
                gaps = sorted((abs((_parse_time(e["first_seen"]) or last) - last), e["key"]) for e in ok)
                if gaps[0][0] == gaps[1][0]:
                    continue
                ok = [entries[gaps[0][1]]]
            match = ok[0]
        merged = _merge_picks(match.get("picks"), d["picks"])
        if merged != match.get("picks"):
            match["picks"] = merged
            changed = True
        if d["draft_id"] and match.get("draft_id") != d["draft_id"]:
            match["draft_id"] = d["draft_id"]
            changed = True
    return changed


def update_journal(log_dir=None, online: bool = False, http=None, sleep=None, session_dir=None, tracker_dir=None) -> dict:
    """Read Player.log and Player-prev.log, plus the older logs (`_older_logs`: Arena's session logs in `session_dir` and the 17Lands
    client's log in `tracker_dir`; by default their usual folders), and merge their Sealed and Draft courses into the journal.  Returns
    {added, updated, total, warnings, log_found, detailed_logs, last_refresh}; a missing log or detailed logs being off is a
    warning, never an exception.  Entries are never removed.  Card names come from the offline id cache; with `online` ids still
    unknown are looked up on Scryfall (rate limited, cached), a failure only adds a warning."""
    with _LOCK:
        courses, warnings, log_found, detailed, drafts, lists = _read_courses(log_dir)
        jr = _load()
        entries, last_refresh = jr.entries, jr.last_refresh
        # a restored journal may lack what the older logs held, so they are all read again
        older, older_lists, older_drafts, done = _read_older(_older_logs(log_dir, session_dir, tracker_dir), _load_done() if entries and not jr.restored else {})
        courses, lists, drafts = older + courses, older_lists + lists, older_drafts + drafts
        warnings = jr.warnings + warnings
        if log_found and detailed is False:
            warnings.append("Arena is not writing detailed logs: enable Options > Account > Detailed Logs (Plugin Support), "
                            "restart Arena and play or open your events.")
        now = _now()
        for e in entries.values():                        # a placeholder date stored by an earlier version counts as missing
            e["first_seen"] = clean_time(e.get("first_seen", "")) or clean_time(e.get("last_seen", "")) or now
            e["last_seen"] = clean_time(e.get("last_seen", "")) or e["first_seen"]
            if e.get("kind") == "sealed" and e.get("fmt") not in ("bo1", "bo3"):      # Arena Direct was stored as "draft" up to 0.2.12
                e["fmt"] = event_fmt(e["event"])
        added, updated = 0, set()
        for c in courses:
            if event_kind(c.event) is None or not c.pool:
                continue
            c = replace(c, timestamp=clean_time(c.timestamp), last_played=clean_time(c.last_played))
            key = make_key(c.course_id, c.event, c.pool)
            old = entries.get(key)
            if old is None:
                entries[key] = _new_entry(c, key, now)
                added += 1
            elif _merge(old, c, now):
                updated.add(key)
        _close_missing(entries, lists)
        _attach_picks(entries, drafts)
        notes: list[str] = []
        for e in entries.values():
            _resolve(e, online, http, sleep, notes)
        warnings += notes
        unnamed = [e for e in entries.values() if any(i not in e["names"] for i in set(e["pool"]) | set(e["main"]) | set(e["side"]))]
        if unnamed:
            warnings.append(f"Some cards in {len(unnamed)} event(s) could not be named (Arena's card list and Scryfall do not know them "
                            "yet); they are left out when a deck is opened in the Deck builder.")
        if log_found:
            last_refresh = now
        try:
            if jr.writable:
                _save(entries, last_refresh, jr.unreadable)
                if done:
                    _save_done(done)
        except OSError:
            log.warning("the my-events journal could not be saved", exc_info=True)
            jr.warnings.append("The my-events journal could not be saved. Press Refresh to try again.")
            warnings.append(jr.warnings[-1])
        return dict(added=added, updated=len(updated), total=len(entries), warnings=warnings, log_found=log_found,
                    detailed_logs=detailed, last_refresh=last_refresh, journal_note=" ".join(jr.warnings))


def _cards(counts: dict[int, int], names: dict[int, str]) -> list[dict]:
    by_name: dict[str, int] = {}
    for gid, n in counts.items():
        nm = names.get(gid) or f"Unknown card (#{gid})"
        by_name[nm] = by_name.get(nm, 0) + n
    return [dict(name=k, n=v) for k, v in sorted(by_name.items(), key=lambda kv: (kv[0].casefold()))]


def list_events() -> list[dict]:
    """The journal's events, newest first.  Each entry plus: label, n_cards (pool size), main_cards / rest_cards ([{name, n}]: the
    deck, and the rest of the pool), pool_text (the whole pool as Arena-export text, "" when no name is known) and model_score
    (None here: `api.my_events` fills it) and builder_text (the deck + sideboard when the event has a 40+ card deck, else the pool)."""
    with _LOCK:
        entries = _load(set_aside=False).entries
    out = []
    for e in entries.values():
        names = e["names"]
        pool_counts: dict[int, int] = {}
        for g in e["pool"]:
            pool_counts[g] = pool_counts.get(g, 0) + 1
        rest = {g: n - e["main"].get(g, 0) for g, n in pool_counts.items() if n - e["main"].get(g, 0) > 0}
        named: dict[str, int] = {}
        for g, n in pool_counts.items():
            if names.get(g):
                named[names[g]] = named.get(names[g], 0) + n
        d = dict(e)
        d.update(label=event_label(e["event"], e.get("set")), n_cards=len(e["pool"]), main_cards=_cards(e["main"], names),
                 rest_cards=_cards(rest, names), pool_text=arenalog.pool_to_text(named) if named else "", model_score=None)
        d["builder_text"] = deck_text(d, strict=False) if sum(c["n"] for c in d["main_cards"]) >= 40 else ""
        d["builder_text"] = d["builder_text"] or d["pool_text"]
        out.append(d)
    out.sort(key=lambda d: (d["last_seen"] or d["first_seen"] or "", d["first_seen"] or ""), reverse=True)
    return out


def last_refresh() -> str:
    with _LOCK:
        return _load(set_aside=False).last_refresh


def deck_text(ev: dict, strict: bool = True) -> str:
    """Arena-export text of the event's deck (Deck, then the rest of the pool as Sideboard); "" when it has no deck.  `strict`: also ""
    when a card of the deck has no name (a score of a partial deck would mislead); otherwise unnamed cards are left out."""
    if not ev.get("main_cards") or (strict and any(c["name"].startswith("Unknown card") for c in ev["main_cards"])):
        return ""
    lines = ["Deck"] + [f"{c['n']} {c['name']}" for c in ev["main_cards"] if not c["name"].startswith("Unknown card")]
    rest = [c for c in ev.get("rest_cards") or [] if not c["name"].startswith("Unknown card")]
    if rest:
        lines += ["", "Sideboard"] + [f"{c['n']} {c['name']}" for c in rest]
    return "\n".join(lines) + "\n"
