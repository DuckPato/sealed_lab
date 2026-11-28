"""My events: the player's own Sealed and Draft events, kept in a journal.

Arena keeps only `Player.log` (this session) and `Player-prev.log` (the previous one), so an event is gone from the logs after two
restarts.  Every time the logs are read, what they hold about Sealed and Draft events is merged into
`APP_HOME/my_events/journal.json`; an entry is never dropped.  The journal holds no file system paths (the log is called "Arena
log" everywhere), and card names come from the offline id cache only: updating the journal never uses the network.

Entry (one per event run, key = Arena's CourseId, else event name + a hash of the sorted pool):
    key, event, set, kind ("sealed" | "draft"), fmt ("bo1" | "bo3" | "dbo1" | "dbo3"), first_seen, last_seen (ISO local time),
    pool [grpId], main {grpId: n}, side {grpId: n}, wins, losses (None = the log gave no record), completed, picks (a draft's
    pick-by-pick history [{pack, pick, pack_cards, picked, picked_all?, time}]; None when the log never showed it), draft_id (Arena's
    id of the draft, when known), names {grpId: name}.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from sealed_lab import config
from sealed_lab.deck import arenalog

log = logging.getLogger(__name__)

VERSION = 1
_LOCK = threading.RLock()

_QUEUES = (("picktwotraddraft", "Pick Two Traditional Draft"), ("picktwodraft", "Pick Two Draft"), ("premierdraft", "Premier Draft"),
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
    return config.event_format((event or "").split("_")[0]) or "bo1"


def event_label(event: str, set_code: str | None = None) -> str:
    """Readable name: "PremierDraft_TRK_20261110" -> "Premier Draft - TRK" (an en dash in the text shown to the user)."""
    queue = (event or "").split("_")[0]
    low = queue.lower()
    name = next((n for k, n in _QUEUES if low == k), None) or next((n for k, n in _QUEUES if k in low), None) or queue or "Event"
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


def _from_json(e: dict) -> dict:
    e = dict(e)
    e["pool"] = [int(i) for i in e.get("pool") or []]
    e["main"] = _int_map(e.get("main"))
    e["side"] = _int_map(e.get("side"))
    e["names"] = {int(k): str(v) for k, v in (e.get("names") or {}).items() if str(k).lstrip("-").isdigit()}
    return e


def _to_json(e: dict) -> dict:
    out = dict(e)
    out["main"] = {str(k): v for k, v in sorted(e["main"].items())}
    out["side"] = {str(k): v for k, v in sorted(e["side"].items())}
    out["names"] = {str(k): v for k, v in sorted(e["names"].items())}
    return out


def _load() -> tuple[dict[str, dict], str, list[str]]:
    """(entries by key, last refresh, warnings).  An unreadable journal is moved aside, never overwritten."""
    p = journal_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        ents = {k: _from_json(v) for k, v in (raw.get("events") or {}).items() if isinstance(v, dict)}
        return ents, str(raw.get("last_refresh") or ""), []
    except FileNotFoundError:
        return {}, "", []
    except (OSError, ValueError, AttributeError, TypeError):
        try:
            os.replace(p, p.with_name("journal.broken.json"))
        except OSError:
            pass
        return {}, "", ["The my-events journal could not be read; it was set aside and a new one started."]


def _save(entries: dict[str, dict], last_refresh: str) -> None:
    p = journal_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    doc = dict(version=VERSION, last_refresh=last_refresh, events={k: _to_json(v) for k, v in entries.items()})
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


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

def _read_courses(log_dir) -> tuple[list[arenalog.CourseEntry], list[str], bool, bool | None, list[dict]]:
    """(courses of both logs oldest first = previous session, then the current one, each in log order; warnings; a log was read;
    the detailed-logs flag of the newest log; the drafts of both logs, oldest log first)."""
    paths = arenalog.find_logs(log_dir)                    # newest file first
    if not paths:
        return [], ["Arena log not found. Start Arena once with Detailed Logs (Plugin Support) enabled (Options > Account)."], False, None, []
    warnings: list[str] = []
    per_file: list[list[arenalog.CourseEntry]] = []
    drafts_per_file: list[list[dict]] = []
    detailed: bool | None = None
    for k, p in enumerate(paths):
        try:
            text = arenalog._read_log_bounded(p)
            ref = datetime.fromtimestamp(p.stat().st_mtime)
        except OSError:
            warnings.append("An Arena log file could not be read.")
            continue
        if not per_file:
            detailed = arenalog.detailed_logs_state(text[:arenalog.LOG_HEAD_BYTES])
        per_file.append(arenalog.scan_courses(text, p.name, ref))
        drafts_per_file.append(_read_drafts(text, ref))
    out = [c for found in reversed(per_file) for c in found]
    drafts = [d for found in reversed(drafts_per_file) for d in found]
    return out, warnings, bool(per_file), detailed, drafts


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


def update_journal(log_dir=None, online: bool = False, http=None, sleep=None) -> dict:
    """Read Player.log and Player-prev.log and merge their Sealed and Draft courses into the journal.  Returns
    {added, updated, total, warnings, log_found, detailed_logs, last_refresh}; a missing log or detailed logs being off is a
    warning, never an exception.  Entries are never removed.  Card names come from the offline id cache; with `online` ids still
    unknown are looked up on Scryfall (rate limited, cached), a failure only adds a warning."""
    with _LOCK:
        courses, warnings, log_found, detailed, drafts = _read_courses(log_dir)
        entries, last_refresh, jw = _load()
        warnings = jw + warnings
        if log_found and detailed is False:
            warnings.append("Arena is not writing detailed logs: enable Options > Account > Detailed Logs (Plugin Support), "
                            "restart Arena and play or open your events.")
        now = _now()
        for e in entries.values():                        # a placeholder date stored by an earlier version counts as missing
            e["first_seen"] = clean_time(e.get("first_seen", "")) or clean_time(e.get("last_seen", "")) or now
            e["last_seen"] = clean_time(e.get("last_seen", "")) or e["first_seen"]
        added = updated = 0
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
                updated += 1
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
            _save(entries, last_refresh)
        except OSError:
            warnings.append("The my-events journal could not be saved.")
        return dict(added=added, updated=updated, total=len(entries), warnings=warnings, log_found=log_found,
                    detailed_logs=detailed, last_refresh=last_refresh)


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
        entries, _last, _w = _load()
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
        return _load()[1]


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
