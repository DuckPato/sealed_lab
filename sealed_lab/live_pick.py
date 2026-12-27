"""Live draft pick helper from MTG Arena's Player.log.

Reads the current active draft pack and already-picked cards from Arena's `Player.log`
(human Premier/Traditional draft `Draft.Notify` + `EventPlayerDraftMakePick` /
`Draft.MakeHumanDraftPick`, and Quick/Bot draft `DraftPack` / `DraftStatus`), and
ranks the pack by model card value (`beta_<fmt> * 24.75`), average mana and curve help,
and color fit with your picks so far.

The default order, "colors" (shown as "Recommended: score, then my colors"), is the Score order until your two colors
are clear; from then on the cards that fit them come first, by win rate in decks of that pair (`docs/pair_score/RESULT_2.md`).

"my_colors" ("Best win rate in my colors") goes by that win rate from the first two colors on; the drafter's own choice, not tested early.

The Score order, "color_penalty" (not in the Order box since 1.3), adds each card's average
mana and curve help (`sealed_lab/deck_help.py`, arm L1: spells and nonbasic lands; passed
`docs/deck_help/RULE.md` in simulated drafts and real games), applies the nonbasic land
adjustment (`docs/land_rank_sim/RULE.md`), and subtracts a growing penalty for cards that do
not fit your two highest-value colors (`docs/soft_color/RULE.md`). Your two colors are read
from plain values alone; the older "color_fit" and "value" orders stay unchanged.

Honesty constraint: this module applies no other mispricing override and no learned pick-order
policy. Every ranked payload includes `DISCLAIMER`.
"""
from __future__ import annotations

import codecs
import copy
import json
import logging
import math
import re
import statistics
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sealed_lab import config
from sealed_lab.deck import arena as arena_mod
from sealed_lab.deck import arenalog
from sealed_lab.deck.names import NameIndex

log = logging.getLogger(__name__)

PP_SCALE = 24.75
LOW_DATA_EXPOSURE = 2000.0
SORT_DEFAULT = "color_penalty"
SORT_COLORS = "colors"      # Live pick's default: the "color_penalty" order (Score) until your two colors are clear, then win rate in them
SORT_MINE = "my_colors"     # win rate in your top two colors so far, clear or not (Score until the picks show two)
SORTS = ("color_penalty", "color_fit", "value")
PAIR_RATE = "pair_rate"     # a result's `sort` when SORT_COLORS or SORT_MINE ordered the pack by win rate (else it is "color_penalty")
CLEAR_PICKS = 14            # SORT_COLORS, passed docs/pair_score/RULE_2.md: from the 15th pick on ...
CLEAR_CARDS = 4             # ... with at least this many nonland cards of each of your two colors ...
CLEAR_OTHER = 0.5           # ... and no other color with more than this share of the weaker one's cards
PAIR_PRIOR = 200            # a win rate is pulled toward the pair's average as if the card had this many average games more
PENALTY_PP = 4.0            # off-color penalty once it is full grown (a partly fitting card: half); passed docs/soft_color/RULE.md (arm P4_N14_quality)
PENALTY_FULL_PICKS = 14     # picks made when it is full grown; it grows evenly from 0
PENALTY_SHARE = {3: 0.0, 2: 0.5, 1: 1.0}       # by fit score: on-color or colorless, partial, off-color
LAND_SHIFT_SCALE = 0.5      # share of `land_rank_shift_pp` that lands are ranked lower by; passed docs/land_rank_sim/RULE.md (arm H)
COLORS = "WUBRG"
COLOR_NAMES = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
MIN_COLORED_PICKS = 3
MIN_COMPLETED_POOL = 40
COMPLETE_DRAFT_PICKS = 42

DISCLAIMER = (
    "The default order adds each card's average mana and curve help and takes off a growing color penalty. "
    "It built better decks in simulated drafts (real games agreed for decks with helpful cards), though the "
    "pick order as a whole was not tested in real games and does not see your own curve or synergies."
)
COLORS_DISCLAIMER = (
    "Until your two colors are clear, the Score order is used. They are clear from the 15th pick on, with at least 4 cards of each and no "
    "third color with more than half as many as the weaker one. Then the cards that fit both come first, by their win rate in decks of "
    "exactly those colors. On real games of six sets this picked better cards than Score (about 0.4 points of win rate per draft, close to "
    "none in four of the six). The Score order as a whole was tested in simulated drafts, not tested in real games. Neither sees your own curve or synergies."
)
COLORS_SHORT_NOTE = "Ranked by Score, then by win rate in your colors once they are clear — a guide, not a rule."
PICK_REVIEW_NOTE = (
    "Compares each pick with Live pick's default order: Score (value, mana and curve help, color fit, and land adjustment; in a close call "
    "the safest score comes first), and once your two colors were clear, win rate in decks of those colors. The Score order as a whole was tested in simulated drafts only. A lower-ranked pick may be a deliberate color, curve, or synergy choice."
)
UI_SHORT_NOTE = "Ranked by value, mana and curve help, and color fit — a guide, not a rule."

DRAFT_EVENT_RE = re.compile(r"draft", re.IGNORECASE)
_EXTRA_NOT_SETS = {"bot", "two", "pick", "pod", "pvp", "mtga", "hum"}

_DRAFT_SCAN_KEYS = (
    "PackCards",
    "packCards",
    "DraftPack",
    "draftPack",
    "DraftStatus",
    "PickedCards",
    "pickedCards",
    "SelfPack",
    "SelfPick",
    "DraftId",
    "draftId",
    "GrpIds",
    "GrpId",
    "grpIds",
    "grpId",
    "CardId",
    "cardId",
    "InternalEventName",
    "EventName",
    "eventName",
    "CardPool",
    "Courses",
    "Course",
    "CourseDeck",
    "EventPlayerDraftMakePick",
    "MakeHumanDraftPick",
)

_PICK_PREFIX_RE = re.compile(
    r"EventPlayerDraftMakePick|MakeHumanDraftPick|BotDraft_DraftPick|Draft\.MakePick",
    re.IGNORECASE,
)
_NOTIFY_PREFIX_RE = re.compile(r"Draft\.Notify|BotDraft", re.IGNORECASE)
_COMPLETE_STATUS_RE = re.compile(r"complete|finished|ended", re.IGNORECASE)


@dataclass
class LiveDraftState:
    """Latest draft state parsed from an MTG Arena `Player.log`."""

    event_name: str = ""
    set_code: str | None = None
    draft_id: str = ""
    pack_number: int = 0
    pick_number: int = 0
    pack_grp_ids: list[int] = field(default_factory=list)
    picked_grp_ids: list[int] = field(default_factory=list)
    completed: bool = False
    timestamp: str = ""
    source: str = ""
    detailed_logs: bool | None = None
    kind: str = ""  # "human" | "bot" | ""
    missing_seen_pick: int = 0  # pick number at which this pack was seen before (wheel), 0 = none
    missing_grp_ids: list[int] = field(default_factory=list)  # cards the other drafters took since then
    missing_own_pick_known: bool = True
    pick_history: list[dict[str, Any]] = field(default_factory=list)  # 1-based (pack, pick) records of THIS draft only


# =============================================================================================
# Arena Player.log live draft parser
# =============================================================================================

def _extract_event_set(event_name: str) -> str | None:
    """Extract a 3-4 letter set code from an Arena draft event name such as `PremierDraft_SOS_20260625`."""
    if not event_name:
        return None
    sc = arenalog.event_set(event_name)
    if sc is not None:
        return sc
    # Fallback when the set is brand-new or not yet in known_set_codes()
    for part in re.split(r"[_\-\s]+", event_name):
        low = part.lower()
        if (
            re.fullmatch(r"[A-Za-z0-9]{3,4}", part)
            and not arenalog.SEALED_RE.search(part)
            and low not in arenalog._NOT_SETS
            and low not in _EXTRA_NOT_SETS
            and not arenalog._NOT_SET_RE.fullmatch(part)
        ):
            return part.upper()
    return None


def _parse_grp_ids(val: Any) -> list[int]:
    """Parse Arena grpIds from a comma-separated string, list of ints/strings, or single int/string."""
    if val is None:
        return []
    out: list[int] = []
    if isinstance(val, int) and not isinstance(val, bool):
        return [int(val)]
    if isinstance(val, str):
        for tok in re.split(r"[\s,;]+", val.strip()):
            if tok and tok.lstrip("-").isdigit():
                n = int(tok)
                if n > 0:
                    out.append(n)
        return out
    if isinstance(val, (list, tuple)):
        for item in val:
            if isinstance(item, int) and not isinstance(item, bool) and item > 0:
                out.append(int(item))
            elif isinstance(item, str) and item.strip().isdigit():
                n = int(item.strip())
                if n > 0:
                    out.append(n)
    return out


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _unwrap_doc(doc: dict, depth: int = 0) -> list[dict]:
    """Return `doc` plus any nested dict or JSON-encoded string in common Arena wrapper fields."""
    out = [doc]
    if depth >= 3:
        return out
    for key in ("request", "Request", "payload", "Payload", "params", "Params", "ModulePayload"):
        sub = doc.get(key)
        if isinstance(sub, dict):
            out.extend(_unwrap_doc(sub, depth + 1))
        elif isinstance(sub, str) and "{" in sub:
            s = sub.strip()
            if s.startswith("{"):
                try:
                    parsed = json.loads(s)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    out.extend(_unwrap_doc(parsed, depth + 1))
    return out


_ENTRY_START_RE = re.compile(
    r"^\s*(?:\[UnityCrossThreadLogger\]|<==|==>|\[[A-Za-z]+\]\s*(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})"
    r"|(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})[T ]?\d{1,2}:\d{2})"
)


def _starts_log_entry(line: str) -> bool:
    """True when `line` begins a new Arena log entry (so a multi-line JSON block being gathered ended before it)."""
    return bool(_ENTRY_START_RE.match(line))


def _iter_draft_docs(
    lines: list[str],
    *,
    start_idx: int = 0,
    last_ts: str = "",
    prev_nonempty: str = "",
    allow_incomplete: bool = False,
) -> tuple[list[tuple[int, str, dict, str]], str, str, list[str]]:
    """Scan `lines` for draft-relevant JSON documents in log order.

    Returns `(docs, last_ts, prev_nonempty, pending_lines)` where `docs` is a list of
    `(line_idx, prefix, json_doc, ts_str)` and `pending_lines` holds any incomplete trailing
    multi-line JSON block when `allow_incomplete=True`.
    """
    dec = json.JSONDecoder()
    docs: list[tuple[int, str, dict, str]] = []
    pending: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        j = line.find("{")
        ts = arenalog._line_ts(line if j < 0 else line[:j])
        if ts:
            last_ts = ts
        if j < 0:
            if line.strip():
                prev_nonempty = line.strip()
            i += 1
            continue
        prefix = line[:j].strip() or prev_nonempty
        text = line[j:]
        used = 1
        obj = None
        if any(k in text for k in _DRAFT_SCAN_KEYS) or _PICK_PREFIX_RE.search(prefix) or _NOTIFY_PREFIX_RE.search(prefix):
            try:
                obj, _ = dec.raw_decode(text)
            except ValueError:
                obj = None
        if (
            obj is None
            and text.rstrip().endswith(("{", "[", ","))
            and (
                _PICK_PREFIX_RE.search(prefix)
                or _NOTIFY_PREFIX_RE.search(prefix)
                or any(k in lines[m] for m in range(i, min(n, i + 10)) for k in _DRAFT_SCAN_KEYS)
            )
        ):
            buf = [text]
            depth = text.count("{") - text.count("}")
            k = 1
            while depth > 0 and k < arenalog.MAX_JSON_LINES and i + k < n:
                if _starts_log_entry(lines[i + k]):
                    break                                   # an unclosed block ends where the next log entry starts
                buf.append(lines[i + k])
                depth += lines[i + k].count("{") - lines[i + k].count("}")
                k += 1
            if depth > 0 and i + k == n and allow_incomplete and k < arenalog.MAX_JSON_LINES:
                pending = lines[i:]
                break
            try:
                obj, _ = dec.raw_decode("\n".join(buf))
                used = k
            except ValueError:
                obj = None
        if isinstance(obj, dict):
            docs.append((start_idx + i, prefix, obj, last_ts))
        if line.strip():
            prev_nonempty = line.strip()
        i += used
    return docs, last_ts, prev_nonempty, pending


@dataclass
class _DraftSession:
    draft_id: str = ""
    event_name: str = ""
    kind: str = ""
    pack_number: int = 0
    pick_number: int = 0
    pack_grp_ids: list[int] = field(default_factory=list)
    bot_picked: list[int] | None = None
    human_picks: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    human_pick_order: list[tuple[int, int]] = field(default_factory=list)
    zero_based: bool | None = None
    completed: bool = False
    timestamp: str = ""
    last_order: int = -1
    last_kind: str = ""  # "pack" | "pick" | "course"
    pick_records: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    pick_order: list[tuple[int, int]] = field(default_factory=list)
    last_open_slot: tuple[int, int] | None = None

    def _ensure_slot(self, slot: tuple[int, int]) -> dict[str, Any]:
        rec = self.pick_records.get(slot)
        if rec is None:
            rec = {
                "pack": int(slot[0]),
                "pick": int(slot[1]),
                "pack_cards": [],
                "picked": None,
                "picked_all": [],
                "time": "",
            }
            self.pick_records[slot] = rec
            self.pick_order.append(slot)
        return rec

    def record_pack(self, slot: tuple[int, int], pack_ids: list[int], ts_iso: str = "") -> None:
        if slot[0] <= 0 or slot[1] <= 0:
            return
        rec = self._ensure_slot(slot)
        if pack_ids:
            rec["pack_cards"] = list(pack_ids)
        if ts_iso and not rec["time"]:
            rec["time"] = ts_iso
        self.last_open_slot = slot

    def record_pick_choice(self, slot: tuple[int, int], grp_ids: int | list[int] | None, ts_iso: str = "") -> None:
        if slot[0] <= 0 or slot[1] <= 0:
            return
        rec = self._ensure_slot(slot)
        if isinstance(grp_ids, int) and not isinstance(grp_ids, bool):
            ids = [int(grp_ids)]
        elif isinstance(grp_ids, (list, tuple)):
            ids = [int(x) for x in grp_ids]
        else:
            ids = []
        if ids:
            rec["picked"] = ids[0]
            rec["picked_all"] = list(ids)
        if ts_iso:
            rec["time"] = ts_iso
        if self.last_open_slot == slot and ids:
            self.last_open_slot = None

    def record_human_pick(self, slot: tuple[int, int], grp_ids: list[int], ts_iso: str = "") -> None:
        if not grp_ids:
            return
        if slot not in self.human_picks:
            self.human_pick_order.append(slot)
        self.human_picks[slot] = list(grp_ids)
        self.record_pick_choice(slot, grp_ids, ts_iso=ts_iso)

    def ordered_pick_records(self) -> list[dict[str, Any]]:
        slots = sorted(self.pick_records.keys())
        return [
            {
                "pack": int(self.pick_records[sl]["pack"]),
                "pick": int(self.pick_records[sl]["pick"]),
                "pack_cards": list(self.pick_records[sl]["pack_cards"]),
                "picked": int(self.pick_records[sl]["picked"]) if self.pick_records[sl]["picked"] is not None else None,
                "picked_all": list(self.pick_records[sl].get("picked_all") or []),
                "time": str(self.pick_records[sl]["time"] or ""),
            }
            for sl in slots
        ]

    def all_picked(self) -> list[int]:
        if self.bot_picked is not None:
            return list(self.bot_picked)
        out: list[int] = []
        for slot in self.human_pick_order:
            out.extend(self.human_picks.get(slot, []))
        return out


def _peek_normalized_pack_pick(
    raw_pack: int | None,
    raw_pick: int | None,
    session: _DraftSession,
    is_self_fields: bool,
    is_bot: bool,
    n_picked: int,
) -> tuple[int, int] | None:
    """Compute 1-based `(pack, pick)` without mutating `session.zero_based`."""
    if raw_pack is None and raw_pick is None:
        return None
    p = raw_pack if raw_pack is not None else 0
    k = raw_pick if raw_pick is not None else 0
    if is_self_fields:
        return max(1, p) if p > 0 else p + 1, max(1, k) if k > 0 else k + 1
    if session.zero_based is True or p == 0 or k == 0:
        return p + 1, k + 1
    if session.zero_based is False:
        return p, k
    if is_bot and 1 <= p <= 2 and n_picked >= 12 * p:
        return p + 1, k + 1
    return p, k


def _normalize_pack_pick(raw_pack: int | None, raw_pick: int | None, session: _DraftSession,
                         is_self_fields: bool, is_bot: bool, n_picked: int) -> tuple[int, int]:
    """Normalize 0-based or 1-based pack/pick numbers to 1-based `(pack_number, pick_number)`."""
    p = raw_pack if raw_pack is not None else 0
    k = raw_pick if raw_pick is not None else 0
    if is_self_fields:
        return max(1, p) if p > 0 else p + 1, max(1, k) if k > 0 else k + 1
    if p == 0 or k == 0:
        session.zero_based = True
    if session.zero_based is True:
        return p + 1, k + 1
    if session.zero_based is False:
        return p, k
    # Ambiguous first sighting where both p >= 1 and k >= 1:
    # In Quick/Bot draft, PickedCards length reveals whether PackNumber is 0-based (e.g. PackNumber=1 with 14 picks -> Pack 2).
    if is_bot and p >= 1 and p <= 2 and n_picked >= 12 * p:
        session.zero_based = True
        return p + 1, k + 1
    session.zero_based = False
    return p, k


def _infer_set_from_cached_ids(grp_ids: list[int]) -> str | None:
    """Infer set code from locally cached `APP_HOME/images/<SET>/arena_ids.json` files (offline, zero network)."""
    want = set(grp_ids)
    if not want:
        return None
    img_root = config.app_home() / "images"
    if not img_root.is_dir():
        return None
    best_code: str | None = None
    best_hits = 0
    try:
        entries = sorted(img_root.iterdir())
    except OSError:
        return None
    for sub in entries:
        if not sub.is_dir():
            continue
        code = config.valid_set_code(sub.name)
        if code is None:
            continue
        known = arenalog.load_ids(code)
        if not known:
            continue
        hits = sum(1 for gid in want if gid in known)
        if hits > best_hits:
            best_hits = hits
            best_code = code
    min_req = 1 if len(want) == 1 else max(2, len(want) // 3)
    return best_code if best_hits >= min_req else None


def _deck_card_count(course: dict) -> int:
    deck = course.get("CourseDeck") or {}
    tot = 0
    for sec in ("MainDeck", "Sideboard"):
        for item in deck.get(sec) or []:
            if isinstance(item, dict):
                q = _as_int(item.get("quantity"))
                if q and q > 0:
                    tot += q
    return tot


@dataclass
class _IncrementalParserState:
    """Incremental parser state stored alongside the log tail cache so polls only parse new chunks."""

    sessions: list[_DraftSession] = field(default_factory=list)
    by_draft_id: dict[str, _DraftSession] = field(default_factory=dict)
    draft_id_to_event: dict[str, str] = field(default_factory=dict)
    last_draft_event: str = ""
    line_idx: int = 0
    last_ts: str = ""
    prev_nonempty: str = ""
    pending_lines: list[str] = field(default_factory=list)


def _feed_draft_lines(
    pstate: _IncrementalParserState,
    lines: list[str],
    *,
    ref: datetime | None = None,
    allow_incomplete: bool = False,
) -> None:
    """Feed new log lines into `pstate` in place (single shared parser for full and incremental reads)."""
    if pstate.pending_lines:
        combined = pstate.pending_lines + lines
        start_idx = pstate.line_idx - len(pstate.pending_lines)
        pstate.pending_lines = []
    else:
        combined = lines
        start_idx = pstate.line_idx
    if not combined:
        return

    docs, last_ts, prev_nonempty, pending = _iter_draft_docs(
        combined,
        start_idx=start_idx,
        last_ts=pstate.last_ts,
        prev_nonempty=pstate.prev_nonempty,
        allow_incomplete=allow_incomplete,
    )
    pstate.line_idx = start_idx + len(combined)
    pstate.last_ts = last_ts
    pstate.prev_nonempty = prev_nonempty
    pstate.pending_lines = pending

    sessions = pstate.sessions
    by_draft_id = pstate.by_draft_id
    draft_id_to_event = pstate.draft_id_to_event

    def get_session(
        draft_id: str,
        event_name: str,
        kind: str,
        raw_pack: int | None,
        raw_pick: int | None,
        is_new_pack: bool,
        *,
        is_self_fields: bool = False,
        picked_ids: list[int] | None = None,
    ) -> _DraftSession:
        if draft_id and draft_id in by_draft_id:
            s = by_draft_id[draft_id]
            if event_name and not s.event_name:
                s.event_name = event_name
            return s
        if not draft_id and sessions:
            cur = sessions[-1]
            same_event = (not event_name) or (not cur.event_name) or (event_name == cur.event_name)
            same_kind = (not kind) or (not cur.kind) or (kind == cur.kind)
            restarted = False
            if kind == "bot" and cur.kind == "bot" and picked_ids is not None:
                prev_len = len(cur.bot_picked) if cur.bot_picked is not None else len(cur.all_picked())
                if len(picked_ids) < prev_len:
                    restarted = True
                elif len(picked_ids) == 0 and (prev_len > 0 or cur.completed or cur.pack_number > 1 or cur.pick_number > 1):
                    restarted = True
            elif is_new_pack:
                n_prev = len(picked_ids) if picked_ids is not None else len(cur.all_picked())
                norm = _peek_normalized_pack_pick(
                    raw_pack,
                    raw_pick,
                    cur,
                    is_self_fields=is_self_fields,
                    is_bot=(kind == "bot"),
                    n_picked=n_prev,
                )
                if norm == (1, 1) and (cur.completed or cur.pack_number > 1 or cur.pick_number > 1):
                    restarted = True
            if same_event and same_kind and not restarted:
                if event_name and not cur.event_name:
                    cur.event_name = event_name
                return cur
        s = _DraftSession(draft_id=draft_id, event_name=event_name, kind=kind)
        sessions.append(s)
        if draft_id:
            by_draft_id[draft_id] = s
        return s

    for line_idx, prefix, root_doc, ts_raw in docs:
        ts_iso = arenalog._parse_ts(ts_raw, ref) if ts_raw else ""
        unwrapped = _unwrap_doc(root_doc)

        # 1) Track draft event names & Course / CardPool completion signals
        # (Skip registering draft_id_to_event from bare MakePick messages so unknown-DraftId picks don't self-register.)
        is_pick_line_pre = bool(_PICK_PREFIX_RE.search(prefix))
        doc_event = ""
        doc_draft_id = ""
        for d in unwrapped:
            ev = d.get("InternalEventName") or d.get("EventName") or d.get("eventName")
            if isinstance(ev, str) and DRAFT_EVENT_RE.search(ev):
                doc_event = ev
                if not is_pick_line_pre:
                    pstate.last_draft_event = ev
            did = d.get("DraftId") or d.get("draftId") or d.get("CourseId") or d.get("courseId")
            if isinstance(did, str) and did:
                doc_draft_id = did
        if doc_draft_id and doc_event and not is_pick_line_pre:
            draft_id_to_event[doc_draft_id] = doc_event
            if doc_draft_id in by_draft_id and not by_draft_id[doc_draft_id].event_name:
                by_draft_id[doc_draft_id].event_name = doc_event

        for course in arenalog._courses_in(root_doc):
            ev = str(course.get("InternalEventName") or "")
            if not DRAFT_EVENT_RE.search(ev):
                continue
            pstate.last_draft_event = ev
            for sub in _unwrap_doc(course):
                did = sub.get("DraftId") or sub.get("draftId") or sub.get("CourseId") or sub.get("courseId")
                if isinstance(did, str) and did:
                    draft_id_to_event[did] = ev
                    if did in by_draft_id and not by_draft_id[did].event_name:
                        by_draft_id[did].event_name = ev
            pool_ids = arenalog._pool_ids(course)
            deck_n = _deck_card_count(course)
            done = arenalog._is_completed(course) or len(pool_ids) >= MIN_COMPLETED_POOL or deck_n >= MIN_COMPLETED_POOL
            if done and sessions:
                c_set = _extract_event_set(ev)
                for s in reversed(sessions):
                    s_set = _extract_event_set(s.event_name)
                    if (s.event_name and s.event_name == ev) or (c_set and s_set == c_set) or not s.event_name:
                        if line_idx >= s.last_order:
                            s.completed = True
                            if not s.event_name:
                                s.event_name = ev
                            if pool_ids and len(pool_ids) > len(s.all_picked()):
                                s.bot_picked = list(pool_ids)
                        break

        # 2) Human / Premier / Traditional Draft pack: Draft.Notify / PackCards
        handled_pack = False
        for d in unwrapped:
            if "PackCards" in d or "packCards" in d:
                pack_raw = d.get("PackCards") if "PackCards" in d else d.get("packCards")
                pack_ids = _parse_grp_ids(pack_raw)
                did = str(d.get("DraftId") or d.get("draftId") or doc_draft_id or "")
                ev = str(
                    d.get("EventName")
                    or d.get("InternalEventName")
                    or d.get("eventName")
                    or doc_event
                    or draft_id_to_event.get(did)
                    or pstate.last_draft_event
                    or ""
                )
                is_self = any(k in d for k in ("SelfPack", "SelfPick", "selfPack", "selfPick"))
                rp = _as_int(
                    d.get("SelfPack")
                    if "SelfPack" in d
                    else d.get("selfPack")
                    if "selfPack" in d
                    else d.get("PackNumber")
                    if "PackNumber" in d
                    else d.get("packNumber")
                )
                rk = _as_int(
                    d.get("SelfPick")
                    if "SelfPick" in d
                    else d.get("selfPick")
                    if "selfPick" in d
                    else d.get("PickNumber")
                    if "PickNumber" in d
                    else d.get("pickNumber")
                )
                s = get_session(did, ev, "human", rp, rk, is_new_pack=True, is_self_fields=is_self)
                pnum, knum = _normalize_pack_pick(rp, rk, s, is_self_fields=is_self, is_bot=False, n_picked=len(s.all_picked()))
                s.pack_number = pnum
                s.pick_number = knum
                s.pack_grp_ids = pack_ids
                s.record_pack((pnum, knum), pack_ids, ts_iso=ts_iso)
                s.completed = False
                s.last_order = line_idx
                s.last_kind = "pack"
                if ts_iso:
                    s.timestamp = ts_iso
                handled_pack = True
                break
        if handled_pack:
            continue

        # 3) Quick / Bot Draft pack: DraftPack / DraftStatus
        for d in unwrapped:
            if "DraftPack" in d or "draftPack" in d or ("DraftStatus" in d and ("PickedCards" in d or "pickedCards" in d)):
                pack_raw = d.get("DraftPack") if "DraftPack" in d else d.get("draftPack")
                pack_ids = _parse_grp_ids(pack_raw)
                picked_raw = d.get("PickedCards") if "PickedCards" in d else d.get("pickedCards")
                picked_ids = _parse_grp_ids(picked_raw) if picked_raw is not None else None
                status = str(d.get("DraftStatus") or "")
                did = str(d.get("DraftId") or d.get("draftId") or doc_draft_id or "")
                ev = str(
                    d.get("EventName")
                    or d.get("InternalEventName")
                    or d.get("eventName")
                    or doc_event
                    or draft_id_to_event.get(did)
                    or pstate.last_draft_event
                    or ""
                )
                rp = _as_int(d.get("PackNumber") if "PackNumber" in d else d.get("packNumber"))
                rk = _as_int(d.get("PickNumber") if "PickNumber" in d else d.get("pickNumber"))
                s = get_session(did, ev, "bot", rp, rk, is_new_pack=bool(pack_ids), picked_ids=picked_ids)
                prev_bot = list(s.bot_picked) if s.bot_picked is not None else []
                n_prev = len(picked_ids) if picked_ids is not None else len(s.all_picked())
                # If PickedCards grew by 1 (multiset difference) since the last open pack and no explicit pick line
                # was logged, infer the chosen card for the previous open pack slot (verifying it was in the open pack).
                if picked_ids is not None and s.last_open_slot is not None:
                    prev_rec = s.pick_records.get(s.last_open_slot)
                    if prev_rec is not None and prev_rec["picked"] is None:
                        added = list((Counter(picked_ids) - Counter(prev_bot)).elements())
                        if len(added) == 1:
                            cand = int(added[0])
                            if not prev_rec["pack_cards"] or cand in prev_rec["pack_cards"]:
                                s.record_pick_choice(s.last_open_slot, [cand], ts_iso=ts_iso)
                if rp is not None or rk is not None:
                    pnum, knum = _normalize_pack_pick(rp, rk, s, is_self_fields=False, is_bot=True, n_picked=n_prev)
                    s.pack_number = pnum
                    s.pick_number = knum
                    if pack_ids:
                        s.record_pack((pnum, knum), pack_ids, ts_iso=ts_iso)
                if picked_ids is not None:
                    s.bot_picked = picked_ids
                if pack_ids or not _COMPLETE_STATUS_RE.search(status):
                    s.pack_grp_ids = pack_ids
                s.completed = bool(_COMPLETE_STATUS_RE.search(status)) or (not pack_ids and len(s.all_picked()) >= MIN_COMPLETED_POOL)
                s.last_order = line_idx
                s.last_kind = "pack"
                if ts_iso:
                    s.timestamp = ts_iso
                handled_pack = True
                break
        if handled_pack:
            continue

        # 4) Human / Bot MakePick messages
        is_pick_line = bool(_PICK_PREFIX_RE.search(prefix))
        for d in unwrapped:
            has_pick_key = any(k in d for k in ("GrpIds", "GrpId", "grpIds", "grpId")) or (
                is_pick_line and any(k in d for k in ("CardId", "cardId"))
            )
            if not has_pick_key:
                continue
            pick_ids = (
                _parse_grp_ids(d.get("GrpIds"))
                or _parse_grp_ids(d.get("grpIds"))
                or _parse_grp_ids(d.get("GrpId"))
                or _parse_grp_ids(d.get("grpId"))
                or _parse_grp_ids(d.get("CardId"))
                or _parse_grp_ids(d.get("cardId"))
            )
            if not pick_ids:
                continue
            did = str(d.get("DraftId") or d.get("draftId") or doc_draft_id or "")
            ev = str(
                d.get("EventName")
                or d.get("InternalEventName")
                or d.get("eventName")
                or doc_event
                or draft_id_to_event.get(did)
                or pstate.last_draft_event
                or ""
            )
            rp = _as_int(d.get("Pack") if "Pack" in d else d.get("PackNumber") if "PackNumber" in d else d.get("pack"))
            rk = _as_int(d.get("Pick") if "Pick" in d else d.get("PickNumber") if "PickNumber" in d else d.get("pick"))
            if did:
                s = by_draft_id.get(did)
                if s is None:
                    if sessions and not sessions[-1].draft_id:
                        cur = sessions[-1]
                        same_event = (not ev) or (not cur.event_name) or (ev == cur.event_name)
                        if same_event:
                            s = cur
                            s.draft_id = did
                            by_draft_id[did] = s
                            if ev and not s.event_name:
                                s.event_name = ev
                    if s is None and did in draft_id_to_event:
                        kind = "bot" if "BotDraft" in prefix else "human"
                        s = get_session(did, ev, kind, rp, rk, is_new_pack=False)
                    if s is None:
                        continue  # drop pick with unknown DraftId (no phantom 1-pick draft)
            else:
                s = sessions[-1] if sessions else None
                if s is None:
                    continue
            if rp is not None and rk is not None:
                slot = _normalize_pack_pick(rp, rk, s, is_self_fields=False, is_bot=(s.kind == "bot"), n_picked=len(s.all_picked()))
            else:
                pnum = max(1, s.pack_number)
                knum = max(1, s.pick_number)
                existing = s.pick_records.get((pnum, knum))
                if existing is not None and existing["picked"] is not None:
                    knum += 1
                    s.pack_number = pnum
                    s.pick_number = knum
                slot = (pnum, knum)
            if s.bot_picked is not None:
                # Quick/Bot draft manual pick before next DraftStatus arrives
                s.bot_picked = list(s.bot_picked) + pick_ids
                s.record_pick_choice(slot, pick_ids, ts_iso=ts_iso)
            else:
                s.record_human_pick(slot, pick_ids, ts_iso=ts_iso)
            s.last_order = line_idx
            s.last_kind = "pick"
            if ts_iso:
                s.timestamp = ts_iso
            # Detect completion when picking the final card of Pack 3 or >= 42 total picks
            total_picked = len(s.all_picked())
            if (s.pack_number >= 3 and len(s.pack_grp_ids) == 1) or total_picked >= COMPLETE_DRAFT_PICKS:
                s.completed = True
            break


def _parse_draft_sessions(text: str, ref: datetime | None = None) -> list[_DraftSession]:
    """Single shared Arena Player.log draft parser used by both `parse_live_draft` and `draft_picks`."""
    if not text:
        return []
    pstate = _IncrementalParserState()
    _feed_draft_lines(pstate, text.splitlines(), ref=ref, allow_incomplete=False)
    return pstate.sessions


POD_SIZE = 8


def wheel_missing(
    records: dict[tuple[int, int], dict[str, Any]],
    pack_number: int,
    pick_number: int,
    current_pack: list[int],
    pod_size: int = POD_SIZE,
) -> dict[str, Any] | None:
    """Cards the other drafters took from a pack that wheeled (seen at pick k - pod_size, again at pick k).

    Returns None when the pick is not a wheel pick, the earlier pack was not logged, the current pack is
    empty, or the current pack is not contained in what was left of the earlier pack (not the same
    physical pack, or an incomplete log).
    """
    if pick_number <= pod_size or not current_pack:
        return None
    rec = records.get((int(pack_number), int(pick_number) - pod_size))
    if not rec or not rec.get("pack_cards"):
        return None
    earlier_cards = [int(g) for g in rec["pack_cards"]]
    picked_all = [int(g) for g in (rec.get("picked_all") or [])]
    if not picked_all and rec.get("picked") is not None:
        picked_all = [int(rec["picked"])]
    own_known = bool(picked_all)
    left = Counter(earlier_cards) - Counter(picked_all)
    now = Counter(int(g) for g in current_pack)
    if now - left:
        return None  # current pack is not a subset of what was left
    if not own_known and len(earlier_cards) - len(current_pack) != pod_size:
        return None
    remaining = Counter(left)
    remaining.subtract(now)
    missing: list[int] = []
    pick_budget = Counter(picked_all)
    for g in earlier_cards:
        if pick_budget[g] > 0:
            pick_budget[g] -= 1
            continue
        if remaining[g] > 0:
            remaining[g] -= 1
            missing.append(g)
    return {
        "seen_pick": int(pick_number) - pod_size,
        "missing_grp_ids": missing,
        "your_pick_grp_ids": picked_all,
        "own_pick_known": own_known,
    }


def _state_from_sessions(sessions: list[_DraftSession]) -> LiveDraftState | None:
    if not sessions:
        return None
    latest = sessions[-1]
    picked = latest.all_picked()
    sc = _extract_event_set(latest.event_name)
    if sc is None:
        sc = _infer_set_from_cached_ids(latest.pack_grp_ids + picked)
    wheel = wheel_missing(latest.pick_records, latest.pack_number, latest.pick_number, latest.pack_grp_ids)
    return LiveDraftState(
        missing_seen_pick=int(wheel["seen_pick"]) if wheel else 0,
        missing_grp_ids=list(wheel["missing_grp_ids"]) if wheel else [],
        missing_own_pick_known=bool(wheel["own_pick_known"]) if wheel else True,
        event_name=latest.event_name,
        set_code=sc,
        draft_id=latest.draft_id,
        pack_number=latest.pack_number,
        pick_number=latest.pick_number,
        pack_grp_ids=list(latest.pack_grp_ids),
        picked_grp_ids=picked,
        completed=latest.completed,
        timestamp=latest.timestamp,
        kind=latest.kind,
        pick_history=latest.ordered_pick_records(),
    )


def parse_live_draft(text: str, ref: datetime | None = None) -> LiveDraftState | None:
    """Parse the latest draft state (current pack + picks so far) from Arena `Player.log` text.

    Returns `None` if no live draft pack message is present in `text`.
    """
    return _state_from_sessions(_parse_draft_sessions(text, ref=ref))


def draft_picks(text: str, ref: datetime | None = None) -> list[dict[str, Any]]:
    """Extract pick-by-pick histories for every draft found in Arena `Player.log` text (finished or not).

    Uses the same `_parse_draft_sessions` parser as `parse_live_draft`.
    Each returned dict has:
      - `event`: InternalEventName (str)
      - `set`: 3–4 letter set code (str | None)
      - `draft_id`: Arena draft or course id if present, else None
      - `picks`: list in 1-based `(pack, pick)` order of
        `{"pack": int, "pick": int, "pack_cards": [grpId, ...], "picked": grpId | None, "time": iso}`
    """
    sessions = _parse_draft_sessions(text, ref=ref)
    out: list[dict[str, Any]] = []
    for s in sessions:
        recs = s.ordered_pick_records()
        all_ids: list[int] = []
        for r in recs:
            all_ids.extend(r["pack_cards"])
            if r["picked"] is not None:
                all_ids.append(r["picked"])
        sc = _extract_event_set(s.event_name)
        if sc is None:
            sc = _infer_set_from_cached_ids(all_ids)
        out.append(
            {
                "event": s.event_name,
                "set": sc,
                "draft_id": s.draft_id if s.draft_id else None,
                "picks": recs,
            }
        )
    return out


_TAIL_LOCK = threading.RLock()
_TAIL_CACHE: dict[Path, dict[str, Any]] = {}
_SESSION_UNKNOWN_IDS: set[tuple[str, int]] = set()
_HEAD_CHECK_BYTES = 4096


def reset_tail_cache() -> None:
    """Clear the incremental log-tail buffer and session unknown-id cache (mainly for tests)."""
    with _TAIL_LOCK:
        _TAIL_CACHE.clear()
        _SESSION_UNKNOWN_IDS.clear()


def _split_complete_lines(buf: str) -> tuple[list[str], str]:
    """Split `buf` into complete newline-terminated lines plus any trailing partial line."""
    nl = buf.rfind("\n")
    if nl < 0:
        return [], buf
    return buf[: nl + 1].splitlines(), buf[nl + 1 :]


def _read_and_update_tail(
    path: Path,
    *,
    max_bytes: int = arenalog.MAX_LOG_READ_BYTES,
) -> tuple[dict[str, Any], datetime, int]:
    """Read only bytes appended since the previous poll of `path` and advance its incremental parser.

    Verifies inode, size, and the first 4 KB of the file so in-place truncation followed by growth
    triggers a full bounded re-read. Uses an incremental UTF-8 decoder so multi-byte characters split
    across chunk boundaries are never corrupted.
    """
    resolved = path.resolve()
    st = resolved.stat()
    size = int(st.st_size)
    ino = int(getattr(st, "st_ino", 0) or 0)
    mtime_ns = int(getattr(st, "st_mtime_ns", 0) or 0)
    mtime = datetime.fromtimestamp(st.st_mtime)

    with _TAIL_LOCK:
        entry = _TAIL_CACHE.get(resolved)
        if entry is not None and entry["max_bytes"] == max_bytes and size >= entry["offset"] and (
            entry["ino"] == 0 or ino == 0 or entry["ino"] == ino
        ):
            with resolved.open("rb") as fh:
                head_now = fh.read(_HEAD_CHECK_BYTES)
                prev_head: bytes = entry["head"]
                head_ok = head_now[: len(prev_head)] == prev_head
                if head_ok:
                    delta_len = size - entry["offset"]
                    if delta_len == 0 and mtime_ns == entry["mtime_ns"]:
                        return entry, mtime, 0
                    if delta_len == 0:
                        entry["mtime_ns"] = mtime_ns
                        return entry, mtime, 0
                    if len(prev_head) < _HEAD_CHECK_BYTES and len(head_now) > len(prev_head):
                        entry["head"] = head_now
                    read_from = entry["offset"] if delta_len <= max_bytes else max(0, size - max_bytes)
                    fh.seek(read_from)
                    raw = fh.read(size - read_from)
                    if read_from == entry["offset"]:
                        chunk = entry["decoder"].decode(raw, final=False)
                        complete_lines, partial = _split_complete_lines(entry["partial_line"] + chunk)
                        entry["partial_line"] = partial
                        if complete_lines:
                            _feed_draft_lines(entry["parser"], complete_lines, ref=mtime, allow_incomplete=True)
                    else:
                        # Huge burst exceeded max_bytes: reset decoder & parser on the fresh tail slice
                        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        chunk = decoder.decode(raw, final=False)
                        nl = chunk.find("\n")
                        fresh = chunk[nl + 1 :] if nl >= 0 else chunk
                        pstate = _IncrementalParserState()
                        complete_lines, partial = _split_complete_lines(fresh)
                        if complete_lines:
                            _feed_draft_lines(pstate, complete_lines, ref=mtime, allow_incomplete=True)
                        entry["decoder"] = decoder
                        entry["parser"] = pstate
                        entry["partial_line"] = partial
                    detailed = entry["detailed"]
                    if detailed is None and entry["offset"] < arenalog.LOG_HEAD_BYTES:
                        # Only the head of the file matters for the Detailed Logs header: keep just that, not the tail.
                        head_text = (entry["head_text"] + chunk)[: arenalog.LOG_HEAD_BYTES] if read_from == entry["offset"] else ""
                        detailed = arenalog.detailed_logs_state(head_text)
                        entry["head_text"] = head_text if detailed is None and len(head_text) < arenalog.LOG_HEAD_BYTES else ""
                    entry["offset"] = size
                    entry["ino"] = ino
                    entry["mtime_ns"] = mtime_ns
                    entry["detailed"] = detailed
                    return entry, mtime, len(raw)

        # First read, file shrank/rotated, or head bytes mismatched: full bounded read + fresh parser
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with resolved.open("rb") as fh:
            head_raw = fh.read(arenalog.LOG_HEAD_BYTES)
            head_check = head_raw[:_HEAD_CHECK_BYTES]
            if size <= max_bytes:
                rest = fh.read(max(0, size - len(head_raw)))
                raw = head_raw + rest
                text = decoder.decode(raw, final=False)
                head_text = text[: arenalog.LOG_HEAD_BYTES]
                bytes_read = len(raw)
            else:
                fh.seek(max(0, size - max_bytes))
                raw = fh.read(max_bytes)
                chunk = decoder.decode(raw, final=False)
                nl = chunk.find("\n")
                text = chunk[nl + 1 :] if nl >= 0 else chunk
                head_text = head_raw.decode("utf-8", errors="replace")
                bytes_read = len(raw) + len(head_raw)
        detailed = arenalog.detailed_logs_state(head_text)
        pstate = _IncrementalParserState()
        complete_lines, partial = _split_complete_lines(text)
        if complete_lines:
            _feed_draft_lines(pstate, complete_lines, ref=mtime, allow_incomplete=True)
        entry = {
            "offset": size,
            "ino": ino,
            "mtime_ns": mtime_ns,
            "head": head_check,
            "max_bytes": max_bytes,
            "head_text": head_text if detailed is None and len(head_text) < arenalog.LOG_HEAD_BYTES else "",
            "detailed": detailed,
            "decoder": decoder,
            "parser": pstate,
            "partial_line": partial,
        }
        _TAIL_CACHE[resolved] = entry
        return entry, mtime, bytes_read


def _read_log_incremental(
    path: Path,
    *,
    max_bytes: int = arenalog.MAX_LOG_READ_BYTES,
) -> tuple[bool | None, datetime, int]:
    """Read only bytes appended since the previous poll of `path` (resetting if truncated/rotated).

    Returns `(detailed_logs_state, mtime, bytes_read)`; the parsed state lives in the tail cache entry (no text is kept).
    """
    entry, mtime, bytes_read = _read_and_update_tail(path, max_bytes=max_bytes)
    return entry["detailed"], mtime, bytes_read


def _parse_tail_state(
    path: Path,
    *,
    max_bytes: int = arenalog.MAX_LOG_READ_BYTES,
) -> tuple[LiveDraftState | None, bool | None, datetime, int]:
    """Incrementally read `path` and return `(LiveDraftState | None, detailed, mtime, bytes_read)`
    without re-parsing earlier chunks of the log."""
    detailed, mtime, bytes_read = _read_log_incremental(path, max_bytes=max_bytes)
    resolved = path.resolve()
    with _TAIL_LOCK:
        entry = _TAIL_CACHE.get(resolved)
        if entry is None:                    # cache cleared by another thread between the read and here: next poll re-reads
            return None, detailed, mtime, bytes_read
        pstate: _IncrementalParserState = entry["parser"]
        partial: str = entry["partial_line"]
        if partial.strip():
            # Non-mutating parse of a trailing partial line (no trailing newline yet)
            snap = copy.deepcopy(pstate)
            _feed_draft_lines(snap, [partial], ref=mtime, allow_incomplete=False)
            state = _state_from_sessions(snap.sessions)
        else:
            state = _state_from_sessions(pstate.sessions)
    return state, detailed, mtime, bytes_read


def _resolve_log_path(log_path: str | Path | None) -> Path | None:
    if log_path is None:
        return arenalog.find_log()
    p = Path(log_path)
    if p.is_dir():
        return arenalog.find_log(p)
    return p if p.is_file() else None


def read_live_draft(log_path: str | Path | None = None, *, max_bytes: int = arenalog.MAX_LOG_READ_BYTES) -> LiveDraftState | None:
    """Read and parse the latest live draft state from Arena's `Player.log` (incremental tail-capped read).

    Returns `None` when the log file is missing, unreadable, or contains no draft messages.
    """
    path = _resolve_log_path(log_path)
    if path is None:
        return None
    try:
        state, detailed, _mtime, _nbytes = _parse_tail_state(path, max_bytes=max_bytes)
    except OSError as exc:
        log.info("cannot read Arena log (%s: %s)", type(exc).__name__, exc.strerror or "read error")
        return None
    if state is None:
        return None
    state.source = path.name
    state.detailed_logs = detailed
    return state


def live_draft_state(log_path: str | Path | None = None, *, offline: bool = False, http=None) -> dict[str, Any]:
    """Read the Arena log incrementally and resolve pack & picked grpIds to card names.

    Resolving unknown Arena card ids may query Scryfall over the network and update `arena_ids.json`;
    ids that were genuinely looked up and not found are cached for the session so subsequent polls skip
    the network (while still checking local caches and Arena's local card database).
    """
    path = _resolve_log_path(log_path)
    if path is None:
        return {
            "available": False,
            "reason": "Arena log not found. Start Arena once with Detailed Logs (Plugin Support) enabled (Options > Account).",
            "source": "",
            "detailed_logs": None,
            "event_name": "",
            "kind": "",
            "set_code": None,
            "draft_id": "",
            "pack_number": 0,
            "pick_number": 0,
            "pack_grp_ids": [],
            "pack_cards": [],
            "missing_seen_pick": 0,
            "missing_grp_ids": [],
            "missing_cards": [],
            "missing_own_pick_known": True,
            "picked_grp_ids": [],
            "picked_cards": [],
            "pick_history": [],
            "unknown_ids": [],
            "completed": False,
            "timestamp": "",
            "warnings": [],
        }
    try:
        state, detailed, _mtime, _nbytes = _parse_tail_state(path, max_bytes=arenalog.MAX_LOG_READ_BYTES)
    except OSError as exc:
        err_msg = exc.strerror or type(exc).__name__
        log.info("cannot read Arena log (%s: %s)", type(exc).__name__, err_msg)
        return {
            "available": False,
            "reason": f"Arena log could not be read ({err_msg}).",
            "source": path.name,
            "detailed_logs": None,
            "event_name": "",
            "kind": "",
            "set_code": None,
            "draft_id": "",
            "pack_number": 0,
            "pick_number": 0,
            "pack_grp_ids": [],
            "pack_cards": [],
            "missing_seen_pick": 0,
            "missing_grp_ids": [],
            "missing_cards": [],
            "missing_own_pick_known": True,
            "picked_grp_ids": [],
            "picked_cards": [],
            "pick_history": [],
            "unknown_ids": [],
            "completed": False,
            "timestamp": "",
            "warnings": [],
        }
    if state is None:
        if detailed is False:
            reason = (
                "Arena is not writing detailed logs. Enable Options > Account > "
                "'Detailed Logs (Plugin Support)' in Arena and restart it."
            )
        else:
            reason = "No active draft pack found in Player.log yet. Start or join a draft in Arena, or paste a pack manually."
        return {
            "available": False,
            "reason": reason,
            "source": path.name,
            "detailed_logs": detailed,
            "event_name": "",
            "kind": "",
            "set_code": None,
            "draft_id": "",
            "pack_number": 0,
            "pick_number": 0,
            "pack_grp_ids": [],
            "pack_cards": [],
            "missing_seen_pick": 0,
            "missing_grp_ids": [],
            "missing_cards": [],
            "missing_own_pick_known": True,
            "picked_grp_ids": [],
            "picked_cards": [],
            "pick_history": [],
            "unknown_ids": [],
            "completed": False,
            "timestamp": "",
            "warnings": [],
        }
    all_ids = state.pack_grp_ids + state.picked_grp_ids + state.missing_grp_ids
    all_ids_set = {int(g) for g in all_ids}
    hist_ids: set[int] = set()
    for rec in state.pick_history:
        for g in rec.get("pack_cards") or []:
            hist_ids.add(int(g))
        for g in rec.get("picked_all") or []:
            hist_ids.add(int(g))
        pk_g = rec.get("picked")
        if pk_g is not None:
            hist_ids.add(int(pk_g))
    sc_key = (state.set_code or "").upper()

    # Always check local per-set cache and Arena's local card database ONCE per poll (covering current pack + history).
    known_local = arenalog.load_ids(sc_key) if sc_key else {}
    id_names: dict[int, str] = {int(g): known_local[int(g)] for g in all_ids_set if int(g) in known_local}
    id_names_hist: dict[int, str] = dict(known_local)
    missing_local = sorted((all_ids_set | hist_ids) - set(known_local))
    if missing_local:
        db_hits = arenalog.arena_db_names(missing_local)
        if db_hits:
            id_names_hist.update(db_hits)
            id_names.update({int(g): nm for g, nm in db_hits.items() if int(g) in all_ids_set})
            if sc_key:
                merged = dict(known_local)
                merged.update(db_hits)
                arenalog.save_ids(sc_key, merged, searched=False)
    if id_names:
        with _TAIL_LOCK:
            for g in id_names:
                _SESSION_UNKNOWN_IDS.discard((sc_key, int(g)))

    still_missing = [int(g) for g in all_ids if int(g) not in id_names]
    with _TAIL_LOCK:
        cached_unk = [g for g in still_missing if (sc_key, g) in _SESSION_UNKNOWN_IDS]
        to_resolve = [g for g in still_missing if (sc_key, g) not in _SESSION_UNKNOWN_IDS]

    unknown_new: list[int] = []
    notes: list[str] = []
    if to_resolve:
        net_names, unknown_new, notes, retry_list = arenalog.resolve_ids(
            to_resolve, state.set_code, offline=offline, http=http, return_retryable=True, skip_local_db=True
        )
        retryable = set(retry_list)
        id_names.update(net_names)
        id_names_hist.update(net_names)
        if not offline and unknown_new:
            definitive = [g for g in unknown_new if int(g) not in retryable]
            if definitive:
                with _TAIL_LOCK:
                    for g in definitive:
                        _SESSION_UNKNOWN_IDS.add((sc_key, int(g)))
    unknown = sorted(set(unknown_new) | set(cached_unk))
    pack_cards = [id_names.get(g, str(g)) for g in state.pack_grp_ids]
    picked_cards = [id_names.get(g, str(g)) for g in state.picked_grp_ids]
    missing_cards = [id_names.get(g, str(g)) for g in state.missing_grp_ids]

    pick_history: list[dict[str, Any]] = [
        {
            "pack": int(rec["pack"]),
            "pick": int(rec["pick"]),
            "pack_cards": [id_names_hist.get(int(g), int(g)) for g in (rec.get("pack_cards") or [])],
            "picked": id_names_hist.get(int(rec["picked"]), int(rec["picked"])) if rec.get("picked") is not None else None,
            "picked_all": [id_names_hist.get(int(g), int(g)) for g in (rec.get("picked_all") or [])],
        }
        for rec in state.pick_history
    ]

    warnings = list(notes)
    if unknown:
        warnings.append(
            f"{len(unknown)} Arena card id(s) could not be translated to names: "
            + ", ".join(str(x) for x in unknown[:8])
            + ("..." if len(unknown) > 8 else "")
        )
    return {
        "available": True,
        "reason": "",
        "source": path.name,
        "detailed_logs": detailed,
        "event_name": state.event_name,
        "kind": state.kind,
        "set_code": state.set_code,
        "draft_id": state.draft_id,
        "pack_number": state.pack_number,
        "pick_number": state.pick_number,
        "pack_grp_ids": list(state.pack_grp_ids),
        "pack_cards": pack_cards,
        "missing_seen_pick": state.missing_seen_pick,
        "missing_grp_ids": list(state.missing_grp_ids),
        "missing_cards": missing_cards,
        "missing_own_pick_known": state.missing_own_pick_known,
        "picked_grp_ids": list(state.picked_grp_ids),
        "picked_cards": picked_cards,
        "pick_history": pick_history,
        "unknown_ids": unknown,
        "completed": state.completed,
        "timestamp": state.timestamp,
        "warnings": warnings,
    }


# =============================================================================================
# Safe plain value + color-fit ranker (NO unvalidated pick-order policy)
# =============================================================================================

def _clean_card_query(raw: str) -> str:
    """Normalize a manual card line like '1 Lightning Strike (SOS) 12' or 'Lightning Strike' -> 'Lightning Strike'."""
    s = raw.strip()
    if not s:
        return ""
    parsed = arena_mod.card_name_of_line(s)
    if parsed:
        return parsed
    return arena_mod.clean_card_name(s)


_BASIC_NAMES_LOWER: frozenset[str] = frozenset(k.casefold() for k in config.BASICS)
_LAND_SUBTYPE_COLOR: dict[str, str] = {
    "plains": "W",
    "island": "U",
    "swamp": "B",
    "mountain": "R",
    "forest": "G",
}
_ANY_COLOR_MANA_RE = re.compile(r"\bmana of any(?: one)? color\b", re.IGNORECASE)
_ADD_MANA_CLAUSE_RE = re.compile(r"\badd\b[^.\n]*", re.IGNORECASE)


def is_basic_land(row: dict[str, Any] | None = None, name: str = "") -> bool:
    """True for basic lands (Plains/Island/Swamp/Mountain/Forest, Wastes, and Snow-Covered variants)."""
    if row is not None:
        if bool(row.get("is_basic")):
            return True
        tl = str(row.get("types") or row.get("type_line") or "").casefold()
        if "basic" in tl and "land" in tl:
            return True
        rname = str(row.get("name") or "").strip()
        if rname and rname.casefold() in _BASIC_NAMES_LOWER:
            return True
    if name:
        q = _clean_card_query(name)
        if q and q.casefold() in _BASIC_NAMES_LOWER:
            return True
        if name.strip().casefold() in _BASIC_NAMES_LOWER:
            return True
    return False


def _extract_wubrg(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        raw = "".join(str(x) for x in val).upper()
    else:
        raw = str(val).upper()
    return [c for c in COLORS if c in raw]


def land_produced_colors(row: dict[str, Any]) -> tuple[list[str], bool]:
    """Return `(colors_in_WUBRG_order, produces_any_color)` for a land row.

    Uses `produces` / `produced_mana` when present, falling back to `oracle_text` / `text`,
    basic land subtypes in `types` / `type_line`, and finally `color_identity`.
    """
    for key in ("produces", "produced_mana"):
        if row.get(key):
            cols = _extract_wubrg(row.get(key))
            if cols:
                return cols, len(cols) == 5

    text = str(row.get("oracle_text") or row.get("text") or "")
    if text:
        if _ANY_COLOR_MANA_RE.search(text):
            return list(COLORS), True
        found: set[str] = set()
        for m in _ADD_MANA_CLAUSE_RE.finditer(text):
            seg = m.group(0)
            for c in COLORS:
                if f"{{{c}}}" in seg:
                    found.add(c)
        if found:
            cols = [c for c in COLORS if c in found]
            return cols, len(cols) == 5

    types_low = str(row.get("types") or row.get("type_line") or "").casefold()
    if types_low:
        sub_found = {col for sub, col in _LAND_SUBTYPE_COLOR.items() if re.search(rf"\b{sub}\b", types_low)}
        if sub_found:
            cols = [c for c in COLORS if c in sub_found]
            return cols, len(cols) == 5

    ci = _extract_wubrg(row.get("color_identity"))
    if ci:
        return ci, len(ci) == 5

    return [], False


def _card_pips(row: dict[str, Any]) -> dict[str, int]:
    """Return {W/U/B/R/G: pip count} from a card row (falls back to 1 per color letter if pip_* columns absent)."""
    pips: dict[str, int] = {}
    has_pip_cols = any(f"pip_{c}" in row for c in COLORS)
    cols = str(row.get("colors") or "")
    for c in COLORS:
        if has_pip_cols:
            v = int(row.get(f"pip_{c}") or 0)
        else:
            v = 1 if c in cols else 0
        if v > 0:
            pips[c] = v
    if not pips and cols:
        for c in COLORS:
            if c in cols:
                pips[c] = 1
    return pips


def summarize_picked_colors(picked_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize W/U/B/R/G distribution and plain card values across already-picked cards.

    Identifies top 2 colors once >= 3 colored picks exist.
    """
    counts = {c: 0 for c in COLORS}
    pips = {c: 0 for c in COLORS}
    val_sums = {c: 0.0 for c in COLORS}
    val_cnts = {c: 0 for c in COLORS}
    colorless_count = 0
    colorless_val_sum = 0.0
    land_count = 0
    land_val_sum = 0.0
    total_val_sum = 0.0
    picked_cards: list[dict[str, Any]] = []
    n_colored = 0
    for row in picked_rows:
        beta = row.get("beta")
        vpp = (
            round(float(beta) * PP_SCALE, 2)
            if (beta is not None and math.isfinite(float(beta)))
            else None
        )
        if vpp is not None:
            total_val_sum += vpp
        is_land = bool(row.get("is_land"))
        cols_str = str(row.get("colors") or "")
        picked_cards.append(
            {
                "name": str(row.get("name") or ""),
                "colors": cols_str,
                "is_land": is_land,
                "mana_value": float(row.get("mana_value") or 0.0),
                "rarity": str(row.get("rarity") or ""),
                "value_pp": vpp,
            }
        )
        if is_land:
            land_count += 1
            if vpp is not None:
                land_val_sum += vpp
            continue
        card_cols = [c for c in COLORS if c in cols_str]
        if not card_cols:
            colorless_count += 1
            if vpp is not None:
                colorless_val_sum += vpp
            continue
        n_colored += 1
        cpips = _card_pips(row)
        for c in card_cols:
            counts[c] += 1
            pips[c] += max(1, cpips.get(c, 1))
            if vpp is not None:
                val_sums[c] += vpp
                val_cnts[c] += 1
    total_pips = sum(pips.values())
    shares = {c: (pips[c] / total_pips if total_pips > 0 else 0.0) for c in COLORS}
    values_pp = {c: round(val_sums[c], 2) for c in COLORS}
    mean_values_pp = {c: (round(val_sums[c] / val_cnts[c], 2) if val_cnts[c] > 0 else None) for c in COLORS}
    pool_open = n_colored < MIN_COLORED_PICKS
    if pool_open:
        top_colors: list[str] = []
    else:
        present = [c for c in COLORS if counts[c] > 0]
        present.sort(key=lambda c: (-pips[c], -counts[c], COLORS.index(c)))
        top_colors = present[:2]
    if pool_open:
        label = (
            f"Open pool ({len(picked_rows)} pick{'s' if len(picked_rows) != 1 else ''}, "
            f"{n_colored} colored — color fit activates at {MIN_COLORED_PICKS} colored picks)"
        )
    else:
        names = " / ".join(COLOR_NAMES[c] for c in top_colors)
        label = f"Top colors: {names} ({''.join(top_colors)})"
    return {
        "n_picked": len(picked_rows),
        "n_colored": n_colored,
        "counts": counts,
        "pips": pips,
        "shares": shares,
        "values_pp": values_pp,
        "mean_values_pp": mean_values_pp,
        "colorless_count": colorless_count,
        "colorless_value_pp": round(colorless_val_sum, 2),
        "land_count": land_count,
        "land_value_pp": round(land_val_sum, 2),
        "total_value_pp": round(total_val_sum, 2),
        "picked_cards": picked_cards,
        "top_colors": top_colors,
        "pool_open": pool_open,
        "label": label,
    }


def _land_source_colors(row: dict[str, Any]) -> tuple[list[str], bool, bool] | None:
    """`(colors, any_color, fetches_basic)` of a nonbasic land as the builder's mana sources read its rules text, or None.

    The same reading the Deck builder's castability uses (`model.mana_sources`): colorless-only lands whose sacrifice makes a
    token that taps for any color (TRK's Anomalies) are colorless, mana restricted to some spells (Villainous Hideout) does not
    count, and lands that fetch a basic land fix your colors. None (no rules text, a basic, or not a mana source): the
    older `land_produced_colors` decides.
    """
    text = str(row.get("oracle_text") or "")
    if row.get("is_basic") or not text.strip():
        return None
    try:
        from sealed_lab.model import mana_sources as ms
        d = ms.describe_card(str(row.get("name") or ""), str(row.get("types") or ""), text, str(row.get("produces") or ""),
                             True, False, 0.0)
    except Exception:  # noqa: BLE001 - an unreadable text falls back to the older reading
        log.debug("mana source reading failed for %s", row.get("name"), exc_info=True)
        return None
    if d is None:
        return None
    mask = d.mask | d.cond_second
    if d.fetch and d.fetch != "basic":
        mask |= sum(ms.BIT[c] for c in d.fetch if c in ms.BIT)
    cols = [c for c in COLORS if mask & ms.BIT[c]]
    return cols, len(cols) == 5, d.fetch == "basic"


def _cost_group_fit(row: dict[str, Any], top_set: set[str], top_str: str) -> tuple[str, int, str] | None:
    """Color fit of a spell from the cost it is cast for (`cost_groups`, as the builder's castability reads it), or None.

    `cost_groups` holds one token per colored mana symbol of the castable face, listing the colors that pay it: "RG RG" for
    `{R/G}{R/G}`, "W" for a prepare card's `{3}{W}` main face, "-" for a cost with no colored symbol to pay (Phyrexian). So a
    hybrid card fits any deck holding one of its colors per symbol, and a card is judged by the face it is cast for, not by the
    colors of every face. "" or None (not known): None, and the card's colors decide as before.
    """
    cg = row.get("cost_groups")
    if not isinstance(cg, str) or not cg.strip():
        return None
    groups = [set(t) & set(COLORS) for t in cg.split() if t != "-"]
    groups = [g for g in groups if g]
    if not groups:
        return "On-color", 3, "Castable without colored mana"
    unmet = [g for g in groups if not (g & top_set)]
    if not unmet:
        hyb = " (hybrid)" if any(len(g) > 1 for g in groups) else ""
        return "On-color", 3, f"Castable with your top colors ({top_str}){hyb}"
    off = sorted({c for g in unmet for c in g}, key=COLORS.index)
    if len(unmet) < len(groups):
        return ("Partial / Splash", 2,
                f"Shares {'/'.join(sorted({c for g in groups for c in g & top_set}, key=COLORS.index))} with {top_str}; "
                f"needs {len(unmet)} off-color pip(s) ({'/'.join(off)})")
    detail = f"No colors in {top_str}"
    if len(unmet) == 1 and len(off) == 1:
        detail += f" (single {COLOR_NAMES[off[0]]} pip)"
    return "Off-color", 1, detail


def classify_color_fit(row: dict[str, Any], pool_summary: dict[str, Any]) -> tuple[str, int, str]:
    """Classify a pack card's color fit relative to `pool_summary`.

    Returns `(label, fit_score, detail)`:
      - `"Colorless / Land"` (score 3): colorless spell or colorless utility land; always fits.
      - `"On-color"` (score 3): pool is open (< 3 colored picks), all card/land colors are in `top_colors`, or land produces any color.
      - `"Partial / Splash"` (score 2): shares at least 1 color with `top_colors` and also has/produces an off-color.
      - `"Off-color"` (score 1): none of the card's colors (or land's produced colors) are in `top_colors`.
    """
    is_land = bool(row.get("is_land"))
    if is_land:
        src = _land_source_colors(row)
        if src is not None and src[2]:
            return "On-color", 3, "Fetches a basic land of your colors"
        land_cols, any_color = (src[0], src[1]) if src is not None else land_produced_colors(row)
        if not land_cols and not any_color:
            return "Colorless / Land", 3, "Colorless utility land (fits any color pair)"
        if any_color or len(land_cols) == 5:
            return "On-color", 3, "Land producing any color"
        if pool_summary["pool_open"]:
            return "On-color", 3, "Early pick (< 3 colored picks so far — pool is still open)"
        top_set = set(pool_summary["top_colors"])
        top_str = "".join(pool_summary["top_colors"])
        land_set = set(land_cols)
        prod_str = "/".join(land_cols)
        if land_set <= top_set:
            return "On-color", 3, f"Land producing {prod_str} (matches {top_str})"
        shared = [c for c in land_cols if c in top_set]
        if shared:
            return (
                "Partial / Splash",
                2,
                f"Land producing {prod_str} (shares {'/'.join(shared)} with {top_str})",
            )
        return "Off-color", 1, f"Land producing {prod_str} (no colors in {top_str})"

    card_cols = [c for c in COLORS if c in str(row.get("colors") or "")]
    if not card_cols:
        return "Colorless / Land", 3, "Colorless spell (fits any color pair)"

    if pool_summary["pool_open"]:
        return "On-color", 3, "Early pick (< 3 colored picks so far — pool is still open)"

    top_set = set(pool_summary["top_colors"])
    cost_fit = _cost_group_fit(row, top_set, "".join(pool_summary["top_colors"]))
    if cost_fit is not None:
        return cost_fit
    card_set = set(card_cols)
    if card_set <= top_set:
        return "On-color", 3, f"Matches your top colors ({''.join(pool_summary['top_colors'])})"

    shared = [c for c in card_cols if c in top_set]
    off = [c for c in card_cols if c not in top_set]
    cpips = _card_pips(row)
    off_pips = sum(cpips.get(c, 1) for c in off)
    if shared:
        return (
            "Partial / Splash",
            2,
            f"Shares {'/'.join(shared)} with {''.join(pool_summary['top_colors'])}; needs {off_pips} off-color pip(s) ({'/'.join(off)})",
        )
    detail = f"No colors in {''.join(pool_summary['top_colors'])}"
    if len(off) == 1 and off_pips == 1:
        detail += f" (single {COLOR_NAMES[off[0]]} pip)"
    return "Off-color", 1, detail


# ---------------------------------------------------------------- the "color_penalty" order (docs/soft_color)
def value_top_colors(picked_rows: list[dict[str, Any]], floor_pp: float) -> list[str]:
    """The (up to) two colors where the picks so far hold the most value above `floor_pp`, the weakest spell of a typical deck.

    A card of several colors is split evenly; lands and colorless cards do not count. Ties: more cards, then WUBRG order."""
    worth = dict.fromkeys(COLORS, 0.0)
    n = dict.fromkeys(COLORS, 0)
    for r in picked_rows:
        cols = [c for c in COLORS if c in str(r.get("colors") or "")]
        if r.get("is_land") or not cols:
            continue
        beta = r.get("beta")
        v = float(beta) * PP_SCALE if (beta is not None and math.isfinite(float(beta))) else floor_pp
        for c in cols:
            n[c] += 1
            worth[c] += max(0.0, v - floor_pp) / len(cols)
    have = [c for c in COLORS if n[c]]
    return sorted(have, key=lambda c: (-worth[c], -n[c], COLORS.index(c)))[:2]


def colors_clear(picked_rows: list[dict[str, Any]], top: list[str], n_made: int) -> bool:
    """Do the picks show the two colors `top` clearly?  Nonland cards are counted; a card of two colors counts for both."""
    if len(top) != 2 or n_made < CLEAR_PICKS:
        return False
    cols = [str(r.get("colors") or "") for r in picked_rows if not r.get("is_land")]
    n = {c: sum(c in k for k in cols) for c in COLORS}
    weak = min(n[c] for c in top)
    return weak >= CLEAR_CARDS and max(v for c, v in n.items() if c not in top) <= CLEAR_OTHER * weak


def pair_rates_from(payload: dict[str, Any] | None) -> dict[tuple[int, str], dict[str, float]]:
    """{(card_id, pair): dict(rate, wr, n, average)} from `pair_cards.pair_cards(set, "draft")`: win rate when in hand in two-color draft
    decks of the pair, for cards that fit it.  `rate` orders the cards.  Empty without game data (rebuilt pick-file decks were not tested)."""
    if not payload or not payload.get("available") or payload.get("source") != "games":
        return {}
    avg = {p["key"]: float(p["gih_wr"]) for p in payload.get("pairs") or []}
    out: dict[tuple[int, str], dict[str, float]] = {}
    for c in payload.get("cards") or []:
        for r in c["rows"]:
            if not r["splash"] and r["pair"] in avg:
                n, wr, a = int(r["n"]), float(r["wr"]), avg[r["pair"]]
                out[(int(c["card_id"]), r["pair"])] = dict(rate=(wr * n + a * PAIR_PRIOR) / (n + PAIR_PRIOR), wr=wr, n=n, average=a)
    return out


def _load_pair_rates(set_code: str) -> dict[tuple[int, str], dict[str, float]]:
    from sealed_lab import pair_cards

    try:
        return pair_rates_from(pair_cards.pair_cards(set_code, "draft"))        # (cached; about 2 seconds when it is not)
    except Exception:  # noqa: BLE001 - without them the pack is ranked by Score
        log.warning("win rates by color pair of %s not available", set_code, exc_info=True)
        return {}


def _pair_names(pair: str) -> str:
    return "-".join(COLOR_NAMES[c] for c in pair)


def _order_by_pair_rate(cards: list[dict[str, Any]], pair: str, rates: dict[tuple[int, str], dict[str, float]]) -> list[dict[str, Any]] | None:
    """`cards` (by score) with the ones that fit `pair` and have a win rate there first, best rate first; None when there is none.

    The other cards (lands, other colors, hardly ever drawn) follow in the order they came."""
    rated = []
    for c in cards:
        r = rates.get((c["card_id"], pair)) if c["known"] and c["fit_score"] == 3 and not c["is_land"] else None
        if r is not None:
            c["pair_rate"] = dict(r, pair=pair)
            c["order_note"] = (f"Placed by its win rate in {_pair_names(pair)} decks: {r['rate']:.1f}% "
                               f"({r['n']:,} games with it in hand; average card there: {r['average']:.1f}%).")
            if abs(r["wr"] - r["rate"]) >= 0.5:
                c["order_note"] += f" It won {r['wr']:.1f}% of them; with so few games the number is pulled toward the average."
            rated.append(c)
    if not rated:
        return None
    ids = {id(c) for c in rated}
    return sorted(rated, key=lambda c: -c["pair_rate"]["rate"]) + [c for c in cards if id(c) not in ids]


def color_penalty_pp(fit_score: int, n_made: int) -> float:
    """Points taken off a card's value for its color fit after `n_made` picks."""
    return PENALTY_PP * min(1.0, n_made / PENALTY_FULL_PICKS) * PENALTY_SHARE[fit_score]


def _by_value_summary(summary: dict[str, Any], top: list[str]) -> dict[str, Any]:
    """`summary` with the two colors read from card value instead of mana symbols."""
    top = sorted(top, key=COLORS.index)
    if len(top) == 2:
        label = f"Top colors by value: {COLOR_NAMES[top[0]]} / {COLOR_NAMES[top[1]]} ({''.join(top)})"
    elif top:
        label = f"First color: {COLOR_NAMES[top[0]]} — the second is still open"
    else:
        label = f"No colors yet ({summary['n_picked']} pick{'s' if summary['n_picked'] != 1 else ''}) — every color is open"
    return dict(summary, top_colors=list(top), pool_open=len(top) < 2, label=label, by_value=True)


def fit_in_pool(row: dict[str, Any], summary: dict[str, Any]) -> tuple[str, int, str]:
    """`classify_color_fit`, except that a "color_penalty" pool with fewer than two colors reads the card in the best pair still open."""
    if not summary.get("by_value") or not summary["pool_open"]:
        return classify_color_fit(row, summary)
    top = set(summary["top_colors"])
    pairs = [[a, b] for i, a in enumerate(COLORS) for b in COLORS[i + 1:] if top <= {a, b}]
    label, score, detail = max((classify_color_fit(row, dict(pool_open=False, top_colors=p)) for p in pairs), key=lambda f: f[1])
    if label == "On-color":
        detail = "Fits a color pair that is still open to you"
    elif label != "Colorless / Land":
        detail = "Needs a third color in every pair that is still open to you"
    return label, score, detail


def _format_ci(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "—"
    return f"{lo:+.1f} to {hi:+.1f}"


def rank_pack_from_rows(
    set_code: str,
    card_rows: list[dict[str, Any]],
    pack_cards: list[str | int],
    picked_cards: list[str | int] | None = None,
    *,
    fmt: str = "bo1",
    sort: str = "value",
    provisional: bool = False,
    arena_ids: dict[int, str] | None = None,
    land_shift_pp: float = 0.0,
    floor_pp: float = 0.0,
    help_pp: dict[int, float] | None = None,
    safest_first: bool = True,
    pair_rates: dict[tuple[int, str], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Pure, testable pack ranker over a list of per-card dicts (used by both the real model loader and `fake_api`).

    `sort`: "color_penalty" (value + mana and curve help + land adjustment minus a color penalty that grows with the picks made;
    `floor_pp`, the weakest spell of a typical deck, is used to find your two colors from plain values only), "color_fit"
    (color groups first, then value) or "value".
    "colors" (Live pick's default) is "color_penalty" until the picks show two colors clearly (`colors_clear`); then the cards that fit them
    come first, by their win rate in decks of that pair (`pair_rates`, from `pair_rates_from`; without them, or when no card has one, it
    stays "color_penalty").  "my_colors" does the same as soon as the picks show two colors at all.  The result's `sort` says which
    was used ("pair_rate" or "color_penalty") and `order_line` says it in words.
    `land_shift_pp` (<= 0) is added to a nonbasic land's value for sorting only: a land's value is measured against the basic
    it replaces, a spell's against the average played spell (see `land_rank_shift_pp`).
    `help_pp` ({card_id: points}, optional): average mana and curve help of each card (used only in `"color_penalty"`).
    `safest_first` (used only in `"color_penalty"`): the cards of a close call trade places so that the one with the highest low end of
    its range comes first (`_close_call_by_low_end`, docs/close_call_order). False = by score alone, the order the older tests used."""
    import polars as pl

    sc = set_code.upper()
    by_colors = sort in (SORT_COLORS, SORT_MINE)
    sort_mode = "color_penalty" if by_colors else sort if sort in SORTS else "value"
    by_id: dict[int, dict[str, Any]] = {int(r["card_id"]): r for r in card_rows}
    idx_df = pl.DataFrame(
        {
            "card_id": [int(r["card_id"]) for r in card_rows],
            "name": [str(r["name"]) for r in card_rows],
            "is_basic": [bool(r.get("is_basic")) for r in card_rows],
        }
    ) if card_rows else pl.DataFrame({"card_id": [], "name": [], "is_basic": []})
    name_index = NameIndex(idx_df) if card_rows else None
    aid_map = dict(arena_ids or {})

    def resolve_item(item: str | int) -> tuple[dict[str, Any] | None, str]:
        if isinstance(item, int) and not isinstance(item, bool):
            # Prefer Arena grpId mapping when the integer is in arena_ids; else model card_id.
            if item in aid_map and name_index is not None:
                m = name_index.match(aid_map[item])
                if m.ok and m.card_id in by_id:
                    return by_id[m.card_id], str(by_id[m.card_id]["name"])
            if item in by_id:
                return by_id[item], str(by_id[item]["name"])
            return None, aid_map.get(item, f"Arena #{item}")
        raw = str(item or "").strip()
        if not raw:
            return None, ""
        if raw.isdigit():
            return resolve_item(int(raw))
        q = _clean_card_query(raw)
        if name_index is not None and q:
            m = name_index.match(q)
            if m.ok and m.card_id in by_id:
                return by_id[m.card_id], str(by_id[m.card_id]["name"])
        return None, q or raw

    picked_rows: list[dict[str, Any]] = []
    for item in picked_cards or []:
        r, _nm = resolve_item(item)
        if r is not None:
            picked_rows.append(r)

    pool_summary = summarize_picked_colors(picked_rows)
    n_made = len(picked_cards or [])
    if sort_mode == "color_penalty":
        pool_summary = _by_value_summary(pool_summary, value_top_colors(picked_rows, float(floor_pp or 0.0)))
    exact: dict[int, float] = {}                # index in `ranked` -> unrounded value
    h_exact: dict[int, float] = {}              # index in `ranked` -> unrounded mana/curve help
    help_map = dict(help_pp or {})

    ranked: list[dict[str, Any]] = []
    unmatched: list[str] = []
    skipped_basics = 0
    seen_nonempty = 0
    for item in pack_cards:
        row, display_name = resolve_item(item)
        if not display_name:
            continue
        seen_nonempty += 1
        if is_basic_land(row, display_name):
            skipped_basics += 1
            continue
        if row is None:
            unmatched.append(display_name)
            ranked.append(
                {
                    "rank": 0,
                    "card_id": None,
                    "name": display_name,
                    "colors": "",
                    "mana_value": None,
                    "rarity": "",
                    "is_land": False,
                    "is_basic": False,
                    "value_pp": None,
                    "help_pp": 0.0,
                    "se_pp": None,
                    "se_exact_pp": None,
                    "score_exact_pp": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "ci_text": "—",
                    "exposure": 0.0,
                    "low_data": True,
                    "color_fit": "Unknown",
                    "fit_score": 0,
                    "color_fit_detail": "Card not found in this set's model",
                    "known": False,
                }
            )
            continue

        beta = row.get("beta")
        se = row.get("se")
        expo = float(row.get("exposure") or 0.0)
        cid_int = int(row["card_id"])
        raw_h = help_map.get(cid_int, 0.0)
        h_val = float(raw_h) if (raw_h is not None and math.isfinite(float(raw_h))) else 0.0
        val_pp = float(beta) * PP_SCALE if (beta is not None and math.isfinite(float(beta))) else None
        se_pp = float(se) * PP_SCALE if (se is not None and math.isfinite(float(se)) and float(se) >= 0.0) else None
        ci_lo = (val_pp - 1.96 * se_pp) if (val_pp is not None and se_pp is not None) else None
        ci_hi = (val_pp + 1.96 * se_pp) if (val_pp is not None and se_pp is not None) else None
        low_data = bool(expo < LOW_DATA_EXPOSURE)
        fit_label, fit_score, fit_detail = fit_in_pool(row, pool_summary)
        if val_pp is not None:
            exact[len(ranked)] = val_pp
        h_exact[len(ranked)] = h_val
        ranked.append(
            {
                "rank": 0,
                "card_id": cid_int,
                "name": str(row["name"]),
                "colors": str(row.get("colors") or ""),
                "mana_value": float(row.get("mana_value") or 0.0),
                "rarity": str(row.get("rarity") or ""),
                "is_land": bool(row.get("is_land")),
                "is_basic": False,
                "value_pp": None if val_pp is None else round(val_pp, 2),
                "help_pp": round(h_val, 2),
                "se_pp": None if se_pp is None else round(se_pp, 2),
                "se_exact_pp": se_pp,
                "score_exact_pp": None,
                "ci_lo": None if ci_lo is None else round(ci_lo, 2),
                "ci_hi": None if ci_hi is None else round(ci_hi, 2),
                "ci_text": _format_ci(ci_lo, ci_hi),
                "exposure": round(expo, 1),
                "low_data": low_data,
                "color_fit": fit_label,
                "fit_score": fit_score,
                "color_fit_detail": fit_detail,
                "known": True,
            }
        )

    shift = min(0.0, float(land_shift_pp or 0.0))
    scores: dict[int, float] = {}               # id(card) -> unrounded score of the "color_penalty" order
    for i, c in enumerate(ranked):
        if sort_mode == "color_penalty" and i in exact:
            down = shift if c["is_land"] else 0.0
            h_val = h_exact.get(i, 0.0)
            pen = color_penalty_pp(int(c["fit_score"]), n_made)
            scores[id(c)] = (exact[i] + down) + h_val - pen
            c["score_exact_pp"] = scores[id(c)]
            c["rank_value_pp"] = round(scores[id(c)], 2)
            c["penalty_pp"] = round(pen, 2)
            parts = [f"Value {exact[i]:+.2f}"]
            h_rnd = round(h_val, 2)
            if h_rnd > 0:
                parts.append(f"helps mana and curve {h_val:+.2f}")
            elif h_rnd < 0:
                parts.append(f"hurts mana and curve {h_val:+.2f}")
            if pen > 0:
                parts.append(f"{c['color_fit'].lower()} after {n_made} pick{'s' if n_made != 1 else ''} {-pen:+.2f}")
            if down < 0:
                parts.append(f"land {down:+.2f}")
            c["rank_note"] = ", ".join(parts) + f" = score {c['rank_value_pp']:+.2f}."
            if down < 0:
                c["rank_note"] += (" A land's value is measured against the basic it replaces, a spell's against the average "
                                   "played spell, so lands are ranked lower than their value.")
        elif c.get("is_land") and c["value_pp"] is not None and shift < 0:
            c["rank_value_pp"] = round(float(c["value_pp"]) + shift, 2)
            c["rank_note"] = (f"Ranked as {c['rank_value_pp']:+.2f} pp: a land's value is measured against the basic it "
                              f"replaces, a spell's against the average played spell. A spell that makes your deck pushes "
                              f"out a weaker one, so lands are ranked {-shift:.2f} pp lower than their value.")

    def _sort_key(c: dict[str, Any]):
        known = 1 if (c["known"] and c["value_pp"] is not None) else 0
        val = float(c.get("rank_value_pp", c["value_pp"])) if c["value_pp"] is not None else -1e9
        fit = int(c["fit_score"])
        if sort_mode == "color_penalty":
            return (-known, -scores.get(id(c), -1e9), -fit, c["name"])
        if sort_mode == "color_fit":
            return (-known, -fit, -val, c["name"])
        return (-known, -val, -fit, c["name"])

    ranked.sort(key=_sort_key)
    order_line = ""
    by_rate = None
    top = pool_summary["top_colors"]
    clear = by_colors and colors_clear(picked_rows, top, n_made)
    if sort == SORT_MINE and len(top) != 2:
        order_line = "Your picks do not show two colors yet, so the order is by Score for now."
    elif clear or sort == SORT_MINE:
        pair = "".join(top)
        if pair_rates:
            by_rate = _order_by_pair_rate(ranked, pair, pair_rates)
            order_line = ((f"Your colors are clear: cards that fit {_pair_names(pair)} come first, by their win rate in {pair} decks." if clear else
                           f"Your best two colors so far are {_pair_names(pair)}: cards that fit both come first, by their win rate in {pair} decks. "
                           "Your colors can still change.")
                          if by_rate else f"No card here has a win rate in {_pair_names(pair)} decks, so the order is by Score.")
        elif not provisional or sort == SORT_MINE:
            order_line = f"There are no win rates for {_pair_names(pair)} decks in this set, so the order is by Score."
    if by_rate:
        ranked = by_rate
        sort_mode = PAIR_RATE
    elif sort_mode == "color_penalty" and safest_first:
        ranked = _close_call_by_low_end(ranked)
    for i, c in enumerate(ranked, 1):
        c["rank"] = i

    model_ses: list[float] = []
    for r in card_rows:
        if is_basic_land(r, str(r.get("name") or "")):
            continue
        b_f = _finite_float(r.get("beta"))
        s_f = _finite_float(r.get("se"))
        if b_f is not None and s_f is not None and s_f > 0.0:
            model_ses.append(s_f * PP_SCALE)
    typical_se_pp: float | None = float(statistics.median(model_ses)) if model_ses else None

    only_basics_left = bool(seen_nonempty > 0 and skipped_basics == seen_nonempty and not ranked)
    return {
        "set_code": sc,
        "fmt": fmt,
        "sort": sort_mode,
        "order_line": order_line,
        "provisional": bool(provisional),
        "disclaimer": DISCLAIMER,
        "pool_summary": pool_summary,
        "cards": ranked,
        "typical_se_pp": typical_se_pp,
        "unmatched": unmatched,
        "skipped_basics": skipped_basics,
        "only_basics_left": only_basics_left,
        "message": "Only basic lands left" if only_basics_left else "",
    }


CLOSE_CALL_Z = 1.0
RANGE_Z = 1.96                      # half-width of the 95% range, in standard errors
CLOSE_CALL_NAMED_MAX = 5
CLOSE_CALL_ORDER = "so the safest score comes first"
CLOSE_CALL_ADVICE = "Choose what your deck needs."
CLOSE_CALL_CARD_NOTE = ("Close call: one of the top cards, too close to separate by score alone. The safest score comes first: the one with "
                        "the highest low end of its range.")
CLOSE_CALL_PLACE_NOTE = "Close call: too close to the first cards to separate by score, so it is placed by the low end of its range."
CLOSE_CALL_UNSURE_MAX = 3
MINUS = "\u2212"
COMEBACK_PACK_START = 14
COMEBACK_MAX_PICK = 6


def _finite_float(x: Any) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _card_score_se(card: Any) -> tuple[float, float] | None:
    """Unrounded `(score_pp, se_pp)` of a ranked card dict, or None when value or positive SE is missing."""
    if not isinstance(card, dict) or card.get("value_pp") is None:
        return None
    score = _finite_float(card.get("score_exact_pp"))
    if score is None:
        score = _finite_float(card.get("rank_value_pp"))
    if score is None:
        score = _finite_float(card.get("value_pp"))
    se = _finite_float(card.get("se_exact_pp"))
    if se is None:
        se = _finite_float(card.get("se_pp"))
    if score is None or se is None or se <= 0.0:
        return None
    return score, se


def close_calls(ranked: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cards of a close call: within `z < 1` of the card with the best score, that card included.

    In the app's own order (`safest_first`) those cards were found by score and marked (`close_call`), so the marked ones are returned.
    An unmarked list is by score alone: its cards are compared with the first one.

    Accepts either a `rank_pack_from_rows` / `rank_pack` result dict or an already-ordered list of card dicts.
    Returns `[]` for any order other than `"color_penalty"`, when the first card lacks a value or SE, or when
    only the first card qualifies. Cards without value or valid positive SE are left out.
    """
    if isinstance(ranked, dict):
        if "sort" in ranked and ranked.get("sort") != SORT_DEFAULT:
            return []
        cards = ranked.get("cards") or []
    else:
        cards = list(ranked or [])
    if len(cards) < 2:
        return []
    marked = [c for c in cards if c.get("close_call")]
    if marked:
        return marked
    first = cards[0]
    first_ss = _card_score_se(first)
    if first_ss is None:
        return []
    s0, se0 = first_ss
    out: list[dict[str, Any]] = [first]
    for c in cards[1:]:
        ss = _card_score_se(c)
        if ss is None:
            continue
        sc, sec = ss
        z = abs(s0 - sc) / math.hypot(se0, sec)
        if z < CLOSE_CALL_Z:
            out.append(c)
    return out if len(out) > 1 else []


def _close_call_by_low_end(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`cards` (by score) with the close call's cards ordered by the low end of their 95% range, within the places they hold together.

    So the first card is the safest one, and every card outside the close call keeps its place: a card that is only "close" because its
    range is very wide never moves up past better known ones.

    A card with few games is pulled toward the average, so a weak card nobody plays can tie with cards that are known well. On five sets
    the cards with the widest ranges were worth 0.6 points less than their score, and this order picked better first cards in all five
    (docs/close_call_order/RESULT.md). The scores do not change. The cards of the close call are marked (`close_call`), so the
    banner speaks about the same ones, and a card that moved says why in `order_note`."""
    close = close_calls(cards)
    if not close:
        return cards

    def low_end(c: dict[str, Any]) -> float:
        score, se = _card_score_se(c)
        return round(score - RANGE_Z * se, 9)

    ids = {id(c) for c in close}
    out = list(cards)
    places = [i for i, c in enumerate(cards) if id(c) in ids]
    for i, c in zip(places, sorted(close, key=lambda c: -low_end(c))):          # (equal low ends: by score)
        c["close_call"] = True
        if c is not cards[i]:
            c["order_note"] = CLOSE_CALL_PLACE_NOTE
        out[i] = c
    return out


def close_call_message(close: list[dict[str, Any]], cards: list[dict[str, Any]] | None = None) -> str:
    """Plain-language close-call sentence above the pack pictures, or `""` when the first card is clearly ahead."""
    n = len(close)
    if n <= 1:
        return ""
    if n > CLOSE_CALL_NAMED_MAX:
        return f"Close call: the first cards are too close to separate, {CLOSE_CALL_ORDER}. {CLOSE_CALL_ADVICE}"
    if cards is not None:
        contiguous = len(cards) >= n and all(a is b for a, b in zip(close, cards[:n]))
    else:
        ranks = [c.get("rank") for c in close if isinstance(c, dict)]
        contiguous = (
            len(ranks) != n
            or any(not isinstance(r, int) or r <= 0 for r in ranks)
            or ranks == list(range(1, n + 1))
        )
    if contiguous:
        return f"Close call: the first {n} cards are too close to separate, {CLOSE_CALL_ORDER}. {CLOSE_CALL_ADVICE}"
    return f"Close call: {n} marked cards are too close to separate, {CLOSE_CALL_ORDER}. {CLOSE_CALL_ADVICE}"


def _fmt_signed_pp(val: float, decimals: int = 1) -> str:
    """Format a signed percentage-point figure using the real minus sign (`−`), avoiding `−0.0`."""
    r = round(float(val), decimals)
    if r == 0.0:
        r = 0.0
    return f"{r:+.{decimals}f}".replace("-", MINUS)


def card_half_width_pp(card: Any) -> float | None:
    """95% half-width `1.96 * SE` (unrounded pp) of a card's value, or None when no valid positive SE."""
    if not isinstance(card, dict) or card.get("value_pp") is None:
        return None
    se = _finite_float(card.get("se_exact_pp"))
    if se is None:
        se = _finite_float(card.get("se_pp"))
    if se is None or se <= 0.0:
        return None
    return RANGE_Z * se


def score_range_text(card: Any, *, decimals: int = 1) -> str:
    """95% range of a card's score (`score ± 1.96 * SE`) with real minus sign, e.g. `−1.3 to +1.5`, or `""`."""
    ss = _card_score_se(card)
    if ss is None:
        return ""
    score, se = ss
    hw = RANGE_Z * se
    return f"{_fmt_signed_pp(score - hw, decimals)} to {_fmt_signed_pp(score + hw, decimals)}"


def close_call_groups(ranked: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    """Split the cards of a `"color_penalty"` close call (`close_calls`) into `firm` and `unsure`, seen from the first card.

    Using `typical_se_pp` (median model SE across nonbasic valued cards):
      - `firm`: first card plus cards with `z < 1` and `z_typ < 1` (empty when no other card qualifies).
      - `unsure`: cards with `z < 1` and `z_typ >= 1` (close only because of a wide uncertainty range).
      - In neither: a card of the close call that is well known and clearly behind the first card. (It was close to a little-known card
        with the best score, not to the card that now comes first.) A card with a better score than the first is always in one of the two.
      - `first_unsure`: True when the first card's SE exceeds `typical_se_pp` and at least one `unsure`
        card would already have `z >= 1` if only the first card's SE were capped at `typical_se_pp`.
      - Without `typical_se_pp` (a plain list or legacy dict), every close call stays in `firm` as before.
    """
    if isinstance(ranked, dict):
        if "sort" in ranked and ranked.get("sort") != SORT_DEFAULT:
            return {"firm": [], "unsure": [], "first_unsure": False}
        cards = ranked.get("cards") or []
        typical_se = _finite_float(ranked.get("typical_se_pp"))
        if typical_se is not None and typical_se <= 0.0:
            typical_se = None
    else:
        cards = list(ranked or [])
        typical_se = None

    if len(cards) < 2:
        return {"firm": [], "unsure": [], "first_unsure": False}
    first = cards[0]
    first_ss = _card_score_se(first)
    if first_ss is None:
        return {"firm": [], "unsure": [], "first_unsure": False}
    if typical_se is None:
        return {"firm": close_calls(ranked), "unsure": [], "first_unsure": False}

    s0, se0 = first_ss
    se0_cap = min(se0, typical_se)
    firm_others: list[dict[str, Any]] = []
    unsure_items: list[tuple[dict[str, Any], float, float]] = []
    for c in close_calls(cards):
        ss = _card_score_se(c)
        if ss is None or c is first:
            continue
        sc, sec = ss
        diff = abs(s0 - sc)
        z_typ = diff / math.hypot(se0_cap, min(sec, typical_se))
        if z_typ < CLOSE_CALL_Z or (sc > s0 and sec <= typical_se):
            firm_others.append(c)
        elif sc > s0 or diff / math.hypot(se0, sec) < CLOSE_CALL_Z:
            unsure_items.append((c, sc, sec))

    firm = ([first] + firm_others) if firm_others else []
    unsure = [c for c, _, _ in unsure_items]
    first_unsure = bool(
        unsure_items
        and se0 > typical_se
        and any(abs(s0 - sc) / math.hypot(se0_cap, sec) >= CLOSE_CALL_Z for _, sc, sec in unsure_items)
    )
    return {"firm": firm, "unsure": unsure, "first_unsure": first_unsure}


def close_call_text(groups: dict[str, Any], cards: list[dict[str, Any]] | None = None) -> str:
    """Plain-language close-call banner from `close_call_groups`, showing 1-decimal score ranges with real minus sign."""
    if not isinstance(groups, dict):
        return ""
    firm = list(groups.get("firm") or [])
    unsure = list(groups.get("unsure") or [])
    first_unsure = bool(groups.get("first_unsure"))
    if not firm and not unsure:
        return ""

    firm_msg = close_call_message(firm, cards) if firm else ""
    if not unsure:
        return firm_msg

    if first_unsure:
        first_card = cards[0] if cards else (firm[0] if firm else None)
        fname = str(first_card.get("name") or "").strip() if isinstance(first_card, dict) else ""
        frng = score_range_text(first_card, decimals=1) if first_card is not None else ""
        if fname and frng:
            head = f"The first card, {fname}, has too few games to judge (score {frng}): the next cards may be as good."
        elif fname:
            head = f"The first card, {fname}, has too few games to judge: the next cards may be as good."
        else:
            head = "The first card has too few games to judge: the next cards may be as good."
        return f"{head} {firm_msg}" if firm_msg else head

    shown = unsure[:CLOSE_CALL_UNSURE_MAX]
    entries: list[str] = []
    for c in shown:
        nm = str(c.get("name") or "?").strip() or "?"
        rng = score_range_text(c, decimals=1)
        entries.append(f"{nm} (score {rng})" if rng else nm)
    extra = len(unsure) - len(shown)
    body = "; ".join(entries)                 # card names may hold commas ("Gul Dukat, Colonial Prefect")
    if extra > 0:
        body += f"; and {extra} more"
    uns_msg = f"Too few games to judge: {body}."
    if not firm_msg and cards and cards[0].get("order_note"):       # the first card does not have the best score: say why
        uns_msg += f" {CLOSE_CALL_ORDER[3:].capitalize()}."
    return f"{firm_msg} {uns_msg}" if firm_msg else uns_msg


def comeback_eligible(
    pack_size: int | None,
    pick_number: int | None,
    *,
    event_name: str = "",
    kind: str = "",
) -> bool:
    """True when 17Lands 14-card 8-seat comeback numbers apply (picks 1..6 of a 14-card pack, human 1-pick draft)."""
    if pack_size is None or pick_number is None:
        return False
    if isinstance(pack_size, bool) or isinstance(pick_number, bool):
        return False
    try:
        ps = int(pack_size)
        pk = int(pick_number)
    except (TypeError, ValueError):
        return False
    if pk < 1 or pk > COMEBACK_MAX_PICK:
        return False
    if ps + pk - 1 != COMEBACK_PACK_START:
        return False
    if str(kind or "").strip().lower() == "bot":
        return False
    ev_compact = re.sub(r"[^a-z0-9]+", "", str(event_name or "").strip().lower())
    if any(tag in ev_compact for tag in ("quick", "botdraft", "picktwo", "pick2")):
        return False
    return True


def comeback_prob(
    card_comeback: list[float | None] | tuple[float | None, ...] | None,
    pack_size: int | None,
    pick_number: int | None,
    *,
    event_name: str = "",
    kind: str = "",
) -> float | None:
    """Return the comeback share (0..1) for `card_comeback` at `(pack_size, pick_number)`, or None when unavailable."""
    if not comeback_eligible(pack_size, pick_number, event_name=event_name, kind=kind):
        return None
    if not isinstance(card_comeback, (list, tuple)):
        return None
    idx = int(pick_number) - 1
    if idx < 0 or idx >= len(card_comeback):
        return None
    p = _finite_float(card_comeback[idx])
    if p is None or p < 0.0:
        return None
    return min(1.0, p)


def _pct_word(prob: float) -> str:
    pct = 100.0 * min(1.0, max(0.0, float(prob)))
    if pct < 1.0:
        return "under 1%"
    if pct > 99.0:
        return "over 99%"
    return f"{int(round(pct))}%"


def format_comeback(prob: float | None) -> tuple[str, str]:
    """Format a comeback share `(0..1)` as `(tile_line, hover_text)`, or `("", "")` when None."""
    p = _finite_float(prob)
    if p is None or p < 0.0:
        return "", ""
    val_s = _pct_word(p)
    return (
        f"Comes back: {val_s}",
        f"In 17Lands drafts, {val_s} of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )


TWO_COLOR_PAIRS: tuple[str, ...] = tuple(a + b for i, a in enumerate(COLORS) for b in COLORS[i + 1 :])
LANE_WEIGHTS: dict[int, tuple[float, float]] = {
    2: (0.45, 0.14),
    3: (0.40, 0.10),
}
LANE_MIN_PAIRS = 4
LANE_OLD_MIN = 0.005
LANE_OLD_MAX = 0.995
LANE_LABEL_THRESHOLD = 0.4


def _norm_nonland_colors(info: Any) -> str:
    """Return canonical WUBRG color string for a nonland card, or `""` for lands/colorless/unknown."""
    if isinstance(info, dict):
        if bool(info.get("is_land")):
            return ""
        raw = str(info.get("colors") or "")
    elif isinstance(info, tuple) and len(info) == 2 and isinstance(info[1], bool):
        if info[1]:
            return ""
        raw = str(info[0] or "")
    elif isinstance(info, str):
        raw = info
    else:
        return ""
    up = raw.upper()
    return "".join(c for c in COLORS if c in up)


def _norm_card_key(item: Any) -> Any:
    if isinstance(item, str):
        return item.strip().casefold()
    return item


def _build_lower_lookup(mapping: dict[Any, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(mapping, dict):
        return out
    for k, v in mapping.items():
        if isinstance(k, str):
            ks = k.strip().casefold()
            if ks:
                out.setdefault(ks, v)
                if " // " in ks:
                    out.setdefault(ks.split(" // ", 1)[0].strip(), v)
    return out


def _lookup_card_entry(mapping: dict[Any, Any] | None, lower_map: dict[str, Any], item: Any) -> Any:
    if not isinstance(mapping, dict):
        return None
    if item in mapping:
        return mapping[item]
    if isinstance(item, str):
        ks = item.strip().casefold()
        if ks in lower_map:
            return lower_map[ks]
        if " // " in ks:
            front = ks.split(" // ", 1)[0].strip()
            if front in lower_map:
                return lower_map[front]
    return None


def _logit(p: float) -> float:
    pc = min(LANE_OLD_MAX, max(LANE_OLD_MIN, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def open_lanes(
    history: list[dict[str, Any]] | None,
    comeback: dict[Any, list[float | None] | tuple[float | None, ...]] | None,
    colors: dict[Any, Any] | None,
    *,
    pack_number: int | None = None,
) -> dict[str, float]:
    """Compute the two-color open-lane signal `lane[pair]` for pack 2 or 3 from earlier-pack returns.

    Formula (fixed weights, information only):
      For every pick `k = 0..5` of earlier packs seen at `k` and again at `k + 8`:
        for each card seen once in the pack at `k`, not picked by you, with known `comeback[card][k]`:
          `rest = (1 if still there at k + 8 else 0) - comeback[card][k]`
        accumulate `gold[pair]` (nonland 2-color cards) and `mono[color]` (nonland 1-color cards).
      If fewer than 4 of the 6 return pairs of `pack_number - 1` are known, returns `{}`.
      Otherwise returns `{pair: a * gold[pair] + b * (mono[c1] + mono[c2])}` summed over all earlier
      packs with `(a, b) = (0.45, 0.14)` in pack 2 and `(0.40, 0.10)` in pack 3.
    """
    if not history or not isinstance(comeback, dict) or not isinstance(colors, dict):
        return {}

    raw_recs = [r for r in history if isinstance(r, dict)]
    if not raw_recs:
        return {}

    zero_based = any(
        (r.get("pack") == 0 or r.get("pick") == 0)
        for r in raw_recs
        if r.get("pack") is not None and r.get("pick") is not None
    )
    by_slot: dict[tuple[int, int], dict[str, Any]] = {}
    packs_seen: set[int] = set()
    for r in raw_recs:
        rp = r.get("pack")
        rk = r.get("pick")
        if rp is None or rk is None or isinstance(rp, bool) or isinstance(rk, bool):
            continue
        try:
            p = int(rp) + (1 if zero_based else 0)
            k = int(rk) + (1 if zero_based else 0)
        except (TypeError, ValueError):
            continue
        if p >= 1 and k >= 1:
            by_slot[(p, k)] = r
            packs_seen.add(p)

    if not by_slot:
        return {}

    if pack_number is None:
        max_p = max(packs_seen)
        max_k_in_max_p = max(k for p, k in by_slot if p == max_p)
        target_pack = max_p + 1 if max_k_in_max_p >= POD_SIZE + 1 else max_p
    else:
        if isinstance(pack_number, bool):
            return {}
        try:
            target_pack = int(pack_number)
        except (TypeError, ValueError):
            return {}

    weights = LANE_WEIGHTS.get(target_pack)
    if weights is None:
        return {}
    a_w, b_w = weights

    cb_lower = _build_lower_lookup(comeback)
    col_lower = _build_lower_lookup(colors)

    gold: dict[str, float] = {pair: 0.0 for pair in TWO_COLOR_PAIRS}
    mono: dict[str, float] = {c: 0.0 for c in COLORS}
    known_pairs_by_pack: dict[int, int] = {}

    for p in range(1, target_pack):
        n_pairs = 0
        for k0 in range(COMEBACK_MAX_PICK):  # 0..5 -> 1-based picks 1..6 paired with 9..14
            r0 = by_slot.get((p, k0 + 1))
            r8 = by_slot.get((p, k0 + 1 + POD_SIZE))
            if r0 is None or r8 is None:
                continue
            pack0 = list(r0.get("pack_cards") or [])
            pack8 = list(r8.get("pack_cards") or [])
            if not pack0 or not pack8 or len(pack8) >= len(pack0):
                continue

            taken_raw = list(r0.get("picked_all") or [])
            if not taken_raw and r0.get("picked") not in (None, ""):
                taken_raw = [r0["picked"]]
            if len(taken_raw) != 1:
                continue

            norm0 = [_norm_card_key(x) for x in pack0]
            norm8 = [_norm_card_key(x) for x in pack8]
            norm_taken = [_norm_card_key(x) for x in taken_raw]
            counts0 = Counter(norm0)
            counts_taken = Counter(norm_taken)
            if Counter(norm8) - (counts0 - counts_taken):
                continue

            n_pairs += 1
            taken_set = set(norm_taken)
            returned_set = set(norm8)

            for raw_item, nk in zip(pack0, norm0):
                if counts0[nk] != 1 or nk in taken_set:
                    continue
                col = _norm_nonland_colors(_lookup_card_entry(colors, col_lower, raw_item))
                if len(col) not in (1, 2):
                    continue
                cb_list = _lookup_card_entry(comeback, cb_lower, raw_item)
                if not isinstance(cb_list, (list, tuple)) or k0 >= len(cb_list):
                    continue
                cb_k = _finite_float(cb_list[k0])
                if cb_k is None or cb_k < 0.0 or cb_k > 1.0:
                    continue
                rest = (1.0 if nk in returned_set else 0.0) - cb_k
                if len(col) == 2:
                    gold[col] += rest
                else:
                    mono[col] += rest
        known_pairs_by_pack[p] = n_pairs

    if known_pairs_by_pack.get(target_pack - 1, 0) < LANE_MIN_PAIRS:
        return {}

    return {
        pair: a_w * gold[pair] + b_w * (mono[pair[0]] + mono[pair[1]])
        for pair in TWO_COLOR_PAIRS
    }


def comeback_with_lane(
    card_comeback: list[float | None] | tuple[float | None, ...] | None,
    pack_size: int | None,
    pick_number: int | None,
    *,
    pack_number: int | None = None,
    colors: Any = "",
    is_land: bool = False,
    lanes: dict[str, float] | None = None,
    event_name: str = "",
    kind: str = "",
) -> tuple[float | None, float | None, float | None, str]:
    """Return `(shown_prob, old_prob, lane, pair)` applying open-lane adjustment to 2-color nonlands in packs 2 and 3.

    - All ineligible packs/picks return `(None, None, None, "")`.
    - Pack 1, lands, colorless, 1-color, 3+-color cards, or missing `lanes` return `(old_prob, old_prob, None, "")`.
    """
    old = comeback_prob(card_comeback, pack_size, pick_number, event_name=event_name, kind=kind)
    if old is None:
        return None, None, None, ""
    if pack_number not in LANE_WEIGHTS or is_land or not isinstance(lanes, dict) or not lanes:
        return old, old, None, ""
    pair = _norm_nonland_colors(colors)
    if len(pair) != 2:
        return old, old, None, ""
    lane_val = _finite_float(lanes.get(pair))
    if lane_val is None:
        return old, old, None, ""
    new_prob = _sigmoid(_logit(old) + lane_val)
    return new_prob, old, lane_val, pair


def format_comeback_with_lane(
    prob: float | None,
    old_prob: float | None = None,
    lane: float | None = None,
    pair: str = "",
) -> tuple[str, str, str]:
    """Format `(prob, old_prob, lane, pair)` as `(base_line, lane_tag, hover_text)`.

    - `base_line`: `"Comes back: 62%"` (or `""` when unavailable).
    - `lane_tag`: `"WU open"` when `lane >= 0.4`, `"WU taken"` when `lane <= -0.4`, else `""`.
    - `hover_text`: plain-language explanation noting `"Usually XX%."` and `"probably"` when a lane is open or taken.
    """
    p = _finite_float(prob)
    if p is None or p < 0.0:
        return "", "", ""
    new_s = _pct_word(p)
    base_line = f"Comes back: {new_s}"
    lv = _finite_float(lane)
    old_v = _finite_float(old_prob)
    norm_pair = _norm_nonland_colors(pair) if pair else ""
    if lv is None or old_v is None or len(norm_pair) != 2:
        return (
            base_line,
            "",
            f"In 17Lands drafts, {new_s} of the packs with this card at this pick still had it when they came back, 8 picks later.",
        )

    old_s = _pct_word(old_v)
    c1 = COLOR_NAMES[norm_pair[0]]
    c2 = COLOR_NAMES[norm_pair[1]].lower()
    if lv >= LANE_LABEL_THRESHOLD:
        return (
            base_line,
            f"{norm_pair} open",
            f"Usually {old_s}. {c1} and {c2} cards came back more often than usual in this draft, "
            f"so probably fewer drafters near you play them.",
        )
    if lv <= -LANE_LABEL_THRESHOLD:
        return (
            base_line,
            f"{norm_pair} taken",
            f"Usually {old_s}. {c1} and {c2} cards came back less often than usual in this draft, "
            f"so probably more drafters near you play them.",
        )
    if new_s != old_s:
        return (
            base_line,
            "",
            f"Usually {old_s} in 17Lands drafts (8 picks later); adjusted to {new_s} from how often "
            f"{c1.lower()} and {c2} cards came back earlier in this draft.",
        )
    return (
        base_line,
        "",
        f"In 17Lands drafts, {new_s} of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )


_LAND_SHIFT_CACHE: dict[tuple, float] = {}


def land_rank_shift_pp(set_code: str, fmt: str) -> float:
    """Median value (pp, capped at 0) of the weakest nonland card in the decks the model learned from, for one format.

    A drafted spell that makes the deck pushes out that weakest card; a nonbasic land replaces a basic. `rank_pack` adds
    `LAND_SHIFT_SCALE` of this to a land's value for ranking: the full amount (docs/land_rank_shift) ranked lands too low in
    simulated drafts (docs/land_rank_sim). 0.0 when there are no decks to read."""
    import polars as pl

    sc = set_code.upper()
    mdir, cdir = config.model_dir(sc), config.corpus_dir(sc)
    cards_path = mdir / "cards.parquet"
    games_path, dc_path, pick_dc = cdir / "games.parquet", cdir / "deck_cards.parquet", mdir / "pick_deck_cards.parquet"
    srcs = [p for p in (cards_path, games_path, dc_path, pick_dc) if p.exists()]
    key = (sc, fmt, tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in srcs))
    if key in _LAND_SHIFT_CACHE:
        return _LAND_SHIFT_CACHE[key]
    out = 0.0
    try:
        bcol = f"beta_{fmt}"
        cards = pl.read_parquet(cards_path)
        if bcol in cards.columns:
            cards = cards.select("card_id", "is_land", "is_basic", pl.col(bcol).alias("b"))
            dc = None
            if games_path.exists() and dc_path.exists():
                g = pl.read_parquet(games_path, columns=["deck_key", "fmt"]).filter(pl.col("fmt") == fmt)
                if g.height:
                    keys = g.select(pl.col("deck_key").unique())
                    dc = pl.read_parquet(dc_path, columns=["deck_key", "card_id"]).join(keys, on="deck_key", how="semi")
            if dc is None and pick_dc.exists():
                dc = pl.read_parquet(pick_dc, columns=["deck_key", "card_id"])
            if dc is not None and dc.height:
                worst = (dc.join(cards, on="card_id")
                         .filter(~pl.col("is_land") & ~pl.col("is_basic") & pl.col("b").is_not_null() & pl.col("b").is_finite())
                         .group_by("deck_key").agg(pl.col("b").min().alias("w"))["w"])
                if worst.len():
                    out = min(0.0, float(worst.median()) * PP_SCALE)
    except Exception:  # noqa: BLE001 - no shift rather than no ranking
        log.debug("land rank shift unavailable for %s %s", sc, fmt, exc_info=True)
        out = 0.0
    _LAND_SHIFT_CACHE[key] = out
    return out


def _load_model_rows(set_code: str, fmt: str) -> tuple[str, list[dict[str, Any]], bool, dict[int, str]]:
    """Read `model/cards.parquet`, `model/meta.json`, and local `arena_ids` read-only for `rank_pack` and `pick_review`."""
    import polars as pl

    sc = set_code.upper()
    mdir = config.model_dir(sc)
    cards_path = mdir / "cards.parquet"
    meta_path = mdir / "meta.json"
    if not cards_path.exists() or not meta_path.exists():
        raise ValueError(f"Set {sc} has no calculated model yet. Calculate it on the Sets tab first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    formats = list(meta.get("formats") or [])
    if fmt not in formats:
        raise ValueError(f"Format {fmt!r} is not available for {sc} (available: {', '.join(formats) or 'none'}).")
    df = pl.read_parquet(cards_path)
    beta_col = f"beta_{fmt}"
    se_col = f"se_{fmt}"
    expo_col = f"exposure_{fmt}"
    if beta_col not in df.columns:
        raise ValueError(f"Model card table for {sc} is missing column {beta_col!r}.")

    rows: list[dict[str, Any]] = []
    for r in df.iter_rows(named=True):
        entry: dict[str, Any] = {
            "card_id": int(r["card_id"]),
            "name": str(r["name"]),
            "colors": str(r.get("colors") or ""),
            "mana_value": float(r.get("mana_value") or 0.0),
            "rarity": str(r.get("rarity") or ""),
            "is_land": bool(r.get("is_land")),
            "is_basic": bool(r.get("is_basic")),
            "produces": str(r.get("produces") or ""),
            "color_identity": str(r.get("color_identity") or "") if "color_identity" in df.columns else "",
            "oracle_text": str(r.get("oracle_text") or "") if "oracle_text" in df.columns else "",
            "types": str(r.get("types") or "") if "types" in df.columns else "",
            "cost_groups": r.get("cost_groups") if "cost_groups" in df.columns else None,
            "beta": r.get(beta_col),
            "se": r.get(se_col) if se_col in df.columns else None,
            "exposure": float(r.get(expo_col) or 0.0) if expo_col in df.columns else 0.0,
        }
        for c in COLORS:
            pk = f"pip_{c}"
            if pk in df.columns:
                entry[pk] = int(r.get(pk) or 0)
        rows.append(entry)

    arena_ids = arenalog.load_ids(sc)
    return sc, rows, bool(meta.get("provisional")), arena_ids


def rank_pack(
    set_code: str,
    pack_cards: list[str | int],
    picked_cards: list[str | int] | None = None,
    fmt: str = "bo1",
    sort: str = "value",
) -> dict[str, Any]:
    """Rank a draft pack by model card value (`beta_<fmt> * 24.75`), mana/curve help, and color fit with `picked_cards`.

    Reads `model/cards.parquet`, `model/meta.json`, and cached `model/deck_help.parquet` read-only. Never computes deck help
    synchronously or modifies the model; sets `deck_help_pending=True` when the file is missing/stale on a set with a corpus.
    """
    from sealed_lab import deck_help

    sc, rows, is_prov, arena_ids = _load_model_rows(set_code, fmt)
    floor = land_rank_shift_pp(sc, fmt)
    help_map = None if is_prov else deck_help.read_cached(sc, fmt)
    pending = False if (is_prov or help_map is not None) else deck_help.needs_compute(sc, fmt)
    res = rank_pack_from_rows(
        sc,
        rows,
        pack_cards,
        picked_cards or [],
        fmt=fmt,
        sort=sort,
        provisional=is_prov,
        arena_ids=arena_ids,
        land_shift_pp=LAND_SHIFT_SCALE * floor,     # docs/land_rank_sim/RULE.md
        floor_pp=floor,
        help_pp=help_map,
        pair_rates=_load_pair_rates(sc) if not is_prov and (sort == SORT_MINE or sort == SORT_COLORS and len(picked_cards or []) >= CLEAR_PICKS) else None,
    )
    res["deck_help_pending"] = bool(pending)
    return res


def _resolve_picked_in_pack(
    sc: str,
    card_rows: list[dict[str, Any]],
    picked_item: Any,
    picked_so_far: list[str | int],
    aid_map: dict[int, str],
    order: dict[str, Any],
    has_pack: bool,
    ranked_cards: list[dict[str, Any]],
    pool_before: dict[str, Any],
    used_indices: set[int] | None = None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Resolve one picked item inside `ranked_cards` (handling basic lands and duplicate pack copies)."""
    if picked_item is None:
        return None, None
    single = rank_pack_from_rows(
        sc,
        card_rows,
        [picked_item],
        picked_so_far,
        arena_ids=aid_map,
        **order,
    )
    p_single = (single.get("cards") or [None])[0]
    if p_single is None and single.get("only_basics_left"):
        # Player drafted a basic land (e.g. last pick of a pack): preserve its name and color fit without ranking it in the pack
        if isinstance(picked_item, int) and not isinstance(picked_item, bool):
            bname = aid_map.get(picked_item, "")
            if not bname:
                for r in card_rows:
                    if int(r["card_id"]) == picked_item:
                        bname = str(r["name"])
                        break
            bname = bname or f"Arena #{picked_item}"
        else:
            bname = _clean_card_query(str(picked_item)) or str(picked_item)
        basic_prod = next((v for k, v in config.BASICS.items() if k.casefold() == bname.casefold()), "")
        bfit, bscore, bdetail = fit_in_pool(
            {"name": bname, "is_land": True, "is_basic": True, "produces": basic_prod},
            pool_before,
        )
        return (
            {
                "name": bname,
                "value_pp": None,
                "color_fit": bfit,
                "fit_score": bscore,
                "color_fit_detail": bdetail,
                "low_data": False,
            },
            None,
        )
    if has_pack and p_single is not None:
        # Match the picked card in ranked_cards (by card_id if known, else by name) to read its pack rank
        p_cid = p_single.get("card_id")
        p_name = p_single.get("name")
        matched = None
        matched_idx = None
        for idx, c in enumerate(ranked_cards):
            if used_indices is not None and idx in used_indices:
                continue
            if p_cid is not None and c.get("card_id") == p_cid:
                matched, matched_idx = c, idx
                break
            if p_cid is None and c.get("name") == p_name:
                matched, matched_idx = c, idx
                break
        if matched_idx is not None and used_indices is not None:
            used_indices.add(matched_idx)
        picked_card_info = matched if matched is not None else p_single
        picked_rank = int(matched["rank"]) if (matched is not None and matched.get("known")) else None
        return picked_card_info, picked_rank
    return p_single, None


def pick_review_from_rows(
    set_code: str,
    fmt: str,
    picks: list[dict[str, Any]],
    card_rows: list[dict[str, Any]],
    *,
    provisional: bool = False,
    arena_ids: dict[int, str] | None = None,
    land_shift_pp: float = 0.0,
    floor_pp: float = 0.0,
    help_pp: dict[int, float] | None = None,
    include_pack: bool = False,
    pair_rates: dict[tuple[int, str], dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Pure, testable pick-by-pick review against Live pick's default order, given the picks made before each pick.

    `pair_rates` (as in `rank_pack_from_rows`): once the picks show two colors clearly the order is by win rate in them.
    `value_diff_pp` stays the gap between the two scores, so it can be above 0 there (as in a close call).
    `best_card` is the card that order puts first, `rank_in_pack` the picked card's place in it and `value_diff_pp` the gap between
    their scores (value + mana/curve help + land adjustment minus color penalty). `picked_value_pp` and `best_value_pp` are plain values.

    For Pick Two entries (`picked_all` with 2+ items, or `pick_2` set), both picks belong to one row, are compared against the two best
    cards in the pack, and both count as picked for the next row. One-pick entries produce byte-for-byte identical output.
    """
    order = dict(fmt=fmt, sort=SORT_COLORS if pair_rates else SORT_DEFAULT, provisional=provisional, land_shift_pp=land_shift_pp, floor_pp=floor_pp,
                 help_pp=help_pp, pair_rates=pair_rates)
    sc = set_code.upper()
    aid_map = dict(arena_ids or {})
    picked_so_far: list[str | int] = []
    out: list[dict[str, Any]] = []

    for entry in picks:
        pnum = int(entry.get("pack") or 0)
        knum = int(entry.get("pick") or 0)
        ts = str(entry.get("time") or "")
        pack_cards = list(entry.get("pack_cards") or [])
        picked_item = entry.get("picked")
        has_pack = len(pack_cards) > 0

        raw_all = entry.get("picked_all")
        if isinstance(raw_all, (list, tuple)) and len(raw_all) >= 2:
            pick_two_items = [x for x in raw_all if x is not None and x != ""]
        elif entry.get("pick_2") not in (None, ""):
            pick_two_items = [x for x in (picked_item, entry.get("pick_2")) if x is not None and x != ""]
        else:
            pick_two_items = []
        is_pick_two = len(pick_two_items) >= 2

        # Evaluate the pack via rank_pack_from_rows using only picks made BEFORE this pick
        if has_pack:
            eval_items: list[str | int] = list(pack_cards)
        elif is_pick_two:
            eval_items = list(pick_two_items)
        else:
            eval_items = [picked_item] if picked_item is not None else []
        ranked_pack = (
            rank_pack_from_rows(
                sc,
                card_rows,
                eval_items,
                picked_so_far,
                arena_ids=aid_map,
                **order,
            )
            if eval_items
            else {
                "pool_summary": summarize_picked_colors([]),
                "cards": [],
            }
        )
        ranked_cards = ranked_pack.get("cards") or []
        pool_before = ranked_pack.get("pool_summary") or {}

        if not is_pick_two:
            best_card: str | None = None
            best_val: float | None = None
            best_score: float | None = None
            if has_pack:
                for c in ranked_cards:
                    if c.get("known") and c.get("value_pp") is not None:
                        best_card = str(c["name"])
                        best_val = float(c["value_pp"])
                        best_score = float(c["rank_value_pp"])
                        break

            picked_card_info, picked_rank = _resolve_picked_in_pack(
                sc, card_rows, picked_item, picked_so_far, aid_map, order, has_pack, ranked_cards, pool_before,
            )

            picked_name = str(picked_card_info["name"]) if picked_card_info is not None else None
            picked_val = (
                float(picked_card_info["value_pp"])
                if (picked_card_info is not None and picked_card_info.get("value_pp") is not None)
                else None
            )
            value_diff = (
                round(float(picked_card_info["rank_value_pp"]) - best_score, 2)
                if (picked_val is not None and best_score is not None)
                else None
            )

            row_out: dict[str, Any] = {
                "pack": pnum,
                "pick": knum,
                "time": ts,
                "picked": picked_item,
                "picked_name": picked_name,
                "picked_value_pp": picked_val,
                "best_card": best_card,
                "best_value_pp": best_val,
                "value_diff_pp": value_diff,
                "rank_in_pack": picked_rank,
                "pack_size": len(pack_cards),
                "color_fit": str(picked_card_info["color_fit"]) if picked_card_info is not None else None,
                "color_fit_detail": str(picked_card_info["color_fit_detail"]) if picked_card_info is not None else "",
                "top_colors_before": list(pool_before.get("top_colors") or []),
                "low_data": bool(picked_card_info.get("low_data")) if picked_card_info is not None else False,
                "provisional": bool(provisional),
                "note": PICK_REVIEW_NOTE,
            }
            if include_pack:
                row_out["pack_ranked"] = ranked_cards
            out.append(row_out)

            if picked_item is not None:
                picked_so_far.append(picked_item)
            continue

        # Pick Two: compare both picks of the pack against the two best cards in the pack
        top_best = [c for c in ranked_cards if c.get("known") and c.get("value_pp") is not None][:2] if has_pack else []
        best_cards = [str(c["name"]) for c in top_best]
        best_vals = [float(c["value_pp"]) for c in top_best]
        best_scores = [float(c["rank_value_pp"]) for c in top_best]

        used_indices: set[int] = set()
        infos: list[dict[str, Any] | None] = []
        ranks: list[int | None] = []
        for p_item in pick_two_items:
            inf, rk = _resolve_picked_in_pack(
                sc, card_rows, p_item, picked_so_far, aid_map, order, has_pack, ranked_cards, pool_before, used_indices,
            )
            infos.append(inf)
            ranks.append(rk)

        picked_names = [str(inf["name"]) if inf is not None else None for inf in infos]
        picked_vals = [
            float(inf["value_pp"]) if (inf is not None and inf.get("value_pp") is not None) else None
            for inf in infos
        ]
        picked_scores = [
            float(inf["rank_value_pp"])
            if (inf is not None and inf.get("value_pp") is not None and inf.get("rank_value_pp") is not None)
            else None
            for inf in infos
        ]

        if len(best_scores) >= 2 and len(picked_scores) >= 2 and picked_scores[0] is not None and picked_scores[1] is not None:
            value_diff = round((picked_scores[0] + picked_scores[1]) - (best_scores[0] + best_scores[1]), 2)
        elif len(best_scores) == 1 and any(s is not None for s in picked_scores):
            value_diff = round(max(s for s in picked_scores if s is not None) - best_scores[0], 2)
        else:
            value_diff = None

        fits = [str(inf["color_fit"]) for inf in infos if inf is not None and inf.get("color_fit")]
        fit_text = fits[0] if (fits and len(set(fits)) == 1) else (" / ".join(fits) if fits else None)
        fit_details = [
            f"{nm}: {inf['color_fit_detail']}"
            for nm, inf in zip(picked_names, infos)
            if nm and inf is not None and inf.get("color_fit_detail")
        ]

        row_out = {
            "pack": pnum,
            "pick": knum,
            "time": ts,
            "picked": pick_two_items[0],
            "picked_all": list(pick_two_items),
            "pick_two": True,
            "picked_name": " + ".join(n for n in picked_names if n) or None,
            "picked_names": picked_names,
            "picked_value_pp": picked_vals[0] if picked_vals else None,
            "picked_values_pp": picked_vals,
            "best_card": " + ".join(best_cards) if best_cards else None,
            "best_cards": best_cards,
            "best_value_pp": best_vals[0] if best_vals else None,
            "best_values_pp": best_vals,
            "value_diff_pp": value_diff,
            "rank_in_pack": ranks[0] if ranks else None,
            "ranks_in_pack": ranks,
            "pack_size": len(pack_cards),
            "color_fit": fit_text,
            "color_fit_detail": "; ".join(fit_details),
            "top_colors_before": list(pool_before.get("top_colors") or []),
            "low_data": any(bool(inf.get("low_data")) for inf in infos if inf is not None),
            "provisional": bool(provisional),
            "note": PICK_REVIEW_NOTE,
        }
        if include_pack:
            row_out["pack_ranked"] = ranked_cards
        out.append(row_out)

        for p_item in pick_two_items:
            picked_so_far.append(p_item)

    return out


def _known_ids(rows: list[dict[str, Any]], arena_ids: dict[int, str], picks: list[dict[str, Any]]) -> dict[Any, bool]:
    """For every card of the picks (grpId or name): whether the model has a value for it (resolved once, as `rank_pack_from_rows` does)."""
    import polars as pl

    by_id = {int(r["card_id"]): r for r in rows}
    idx = NameIndex(pl.DataFrame({"card_id": [int(r["card_id"]) for r in rows], "name": [str(r["name"]) for r in rows],
                                  "is_basic": [bool(r.get("is_basic")) for r in rows]})) if rows else None

    def row_of(item: Any) -> dict[str, Any] | None:
        if isinstance(item, int) and not isinstance(item, bool):
            if item in arena_ids and idx is not None:
                m = idx.match(arena_ids[item])
                if m.ok and m.card_id in by_id:
                    return by_id[m.card_id]
            return by_id.get(item)
        q = _clean_card_query(str(item or "").strip())
        if idx is not None and q:
            m = idx.match(q)
            if m.ok and m.card_id in by_id:
                return by_id[m.card_id]
        return None

    out: dict[Any, bool] = {}
    for e in picks:
        extra = list(e.get("picked_all") or [])
        if e.get("pick_2") not in (None, ""):
            extra.append(e["pick_2"])
        for item in list(e.get("pack_cards") or []) + ([e["picked"]] if e.get("picked") is not None else []) + extra:
            if item in out:
                continue
            r = row_of(item)
            b = None if r is None else r.get("beta")
            out[item] = b is not None and math.isfinite(float(b))
    return out


def _pick_review_impl(
    set_code: str,
    fmt: str,
    picks: list[dict[str, Any]],
    names: dict[int, str] | None = None,
    *,
    include_pack: bool = False,
) -> list[dict[str, Any]]:
    if fmt not in ("bo1", "bo3", "dbo1", "dbo3"):
        raise ValueError(f"format must be 'bo1', 'bo3', 'dbo1' or 'dbo3', got {fmt!r}")
    used = fmt
    from_label = ("Draft " if fmt.startswith("d") else "Sealed ") + "Bo" + fmt[-1]
    try:
        sc, rows, is_prov, arena_ids = _load_model_rows(set_code, fmt)
    except ValueError:
        if not fmt.startswith("d"):
            raise
        used = fmt[1:]                                    # dbo1 -> bo1: still no model at all means this error is the one shown
        sc, rows, is_prov, arena_ids = _load_model_rows(set_code, used)
        from_label = f"Sealed Bo{fmt[-1]} (no draft model)"
    from sealed_lab import deck_help

    aid = dict(arena_ids)
    aid.update({int(k): str(v) for k, v in (names or {}).items() if v})
    known = _known_ids(rows, aid, picks)
    floor = land_rank_shift_pp(sc, used)
    help_map = None if is_prov else deck_help.read_cached(sc, used)
    out = pick_review_from_rows(sc, used, picks, rows, provisional=is_prov, arena_ids=aid,
                                land_shift_pp=LAND_SHIFT_SCALE * floor, floor_pp=floor, help_pp=help_map,
                                include_pack=include_pack, pair_rates=None if is_prov else _load_pair_rates(sc))
    for row, e in zip(out, picks):
        pack = list(e.get("pack_cards") or [])
        row["n_known"] = sum(1 for c in pack if known.get(c))
        row["n_unknown"] = len(pack) - row["n_known"]
        row["values_from"] = from_label
        row["values_fmt"] = used
    return out


def pick_review(set_code: str, fmt: str, picks: list[dict[str, Any]], names: dict[int, str] | None = None) -> list[dict[str, Any]]:
    """Review a draft's pick history (`picks` from `draft_picks`) for Bo1 or Bo3 against Live pick's default order.

    `fmt` may be "dbo1" / "dbo3": the draft model's values when the set's model has that format, else the Sealed twin's (bo1 / bo3);
    every row says which in `values_from` ("Draft Bo1", "Sealed Bo1 (no draft model)").  `names` ({grpId: name}) is merged into the
    Arena id -> name map (the journal knows names the id cache does not).  Each row also has `n_known` / `n_unknown`: the cards of its
    pack with / without a model value.  The model and the known-card lookup are built once per call.

    Reads `model/cards.parquet` and `model/meta.json` read-only. Keeps the honesty note (`PICK_REVIEW_NOTE`).
    """
    return _pick_review_impl(set_code, fmt, picks, names, include_pack=False)


def pick_review_with_packs(
    set_code: str, fmt: str, picks: list[dict[str, Any]], names: dict[int, str] | None = None
) -> list[dict[str, Any]]:
    """Same as `pick_review`, also attaching each pick's ranked pack (`pack_ranked`) for Deck Search's 'Show draft' view."""
    return _pick_review_impl(set_code, fmt, picks, names, include_pack=True)
