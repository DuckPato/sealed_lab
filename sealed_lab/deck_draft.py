"""Read a single player's pick-by-pick draft from a local 17Lands pick file for Deck Search ("Show draft").

Reads only registered local pick files (`draft_data_public.<SET>.<Event>.csv.gz`) found through `sets/<SET>/registry.json`
(including `PremierDraftCombined`, which is filed under `PremierDraft` and also holds `ContenderDraft`).
Uses `live_pick.pick_review` directly for "what Live pick would have taken" (no second scoring path).
Keeps the last 20 loaded drafts in memory; writes nothing to disk and makes no network requests.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import polars as pl

from sealed_lab import config, deck_help, draft_stats, live_pick
from sealed_lab.ingest import registry
from sealed_lab.types import Cancelled

log = logging.getLogger(__name__)

MAX_CACHE = 20
NO_PICK_FILE_REASON = "Needs the set's 17Lands draft file; you can get it on the Sets tab."
SEALED_REASON = "Only drafted decks have picks (this run is Sealed)."
NOT_FOUND_REASON = "This draft was not found in the set's 17Lands draft file."
DECK_DRAFT_DISCLAIMER = (
    "Shows one player's packs and picks from 17Lands public data; the other players at the table are not in the data. "
    "Agreeing with Live pick is not proof of a good pick."
)

_LOCK = threading.RLock()
_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()


def forget(set_code: str | None = None) -> None:
    """Clear the in-memory draft cache (one set or all sets)."""
    with _LOCK:
        if set_code is None:
            _CACHE.clear()
        else:
            sc = set_code.upper()
            for k in [k for k in _CACHE if k and k[0] == sc]:
                _CACHE.pop(k, None)


def is_sealed_event(event: str | None) -> bool:
    """True when `event` is a Sealed queue rather than a draft."""
    ev = str(event or "").strip()
    if not ev:
        return False
    if ev == config.EXTRA_SEALED_FMT:
        return True
    if config.event_format(ev) in ("bo1", "bo3"):
        return True
    return "sealed" in ev.lower()


def review_format(event: str | None) -> str:
    """Model format used to review picks for `event`: 'dbo3' for TradDraft, else 'dbo1'."""
    ev = str(event or "").strip()
    return "dbo3" if ev == "TradDraft" else "dbo1"


def pick_files_for_event(set_code: str, event: str) -> list:
    """Registered local pick files (`kind == 'draft'`) for `(set_code, event)`, from `registry.json` only.

    `PremierDraftCombined` is registered under `PremierDraft` and also holds `ContenderDraft`.
    Never guesses paths on disk and never downloads files.
    """
    sc = str(set_code or "").strip().upper()
    ev = str(event or "").strip()
    if not sc or not ev or is_sealed_event(ev):
        return []
    draft_files = [
        f for f in registry.files(sc, include_shared=False)
        if f.kind == "draft" and Path(f.path).is_file()
    ]
    if not draft_files:
        return []
    canon = config.canonical_event(ev) or ev
    exact = [f for f in draft_files if (config.canonical_event(f.event) or f.event) == canon]
    if exact:
        return sorted(exact, key=lambda f: f.path)
    # PremierDraftCombined is filed under PremierDraft and also holds ContenderDraft
    if canon == "ContenderDraft" or (
        config.is_extra_draft_event(canon) and canon not in ("PickTwoDraft", "PickTwoTradDraft", "QuickDraft")
    ):
        combined = [
            f for f in draft_files
            if (config.canonical_event(f.event) or f.event) == "PremierDraft" and config.is_combined_file(f.path)
        ]
        if combined:
            return sorted(combined, key=lambda f: f.path)
    return []


def availability(set_code: str, event: str) -> tuple[bool, str]:
    """Quick check (registry and event only, no file reads) of whether 'Show draft' can run."""
    sc = str(set_code or "").strip().upper()
    ev = str(event or "").strip()
    if not sc:
        return False, "No set selected."
    if not ev:
        return False, "The event of this deck is not known."
    if is_sealed_event(ev):
        return False, SEALED_REASON
    if not pick_files_for_event(sc, ev):
        return False, NO_PICK_FILE_REASON
    return True, ""


def _clean_card(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).replace('""', '"').strip()
    return s


def _safe_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return int(round(f)) if math.isfinite(f) else None


def _safe_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def format_rank(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    if s.islower():
        return s[:1].upper() + s[1:]
    return s


def format_win_rate_range(bucket: float | None) -> str:
    """Format a 17Lands 2%-wide `user_game_win_rate_bucket` (e.g. 0.58 -> '58–60%')."""
    if bucket is None or not math.isfinite(bucket) or bucket < 0.0 or bucket > 1.0:
        return ""
    lo = int(round(bucket * 100.0))
    hi = min(100, lo + 2)
    return f"{lo}\u2013{hi}%"


def _read_draft_from_file(path: Path, draft_id: str, *, cancel: threading.Event | None = None) -> dict[str, Any] | None:
    """Filter one `draft_id` from a 17Lands pick CSV(.gz) without loading unrelated drafts."""
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    hdr = pl.read_csv(path, n_rows=0, infer_schema_length=0).columns
    if not {"draft_id", "pack_number", "pick_number", "pick"}.issubset(hdr):
        return None
    pc = [c for c in hdr if c.startswith("pack_card_")]
    opt_cols = [
        c for c in (
            "pick_2",
            "rank",
            "event_match_wins",
            "event_match_losses",
            "user_game_win_rate_bucket",
            "user_win_rate_bucket",
            "draft_time",
            "event_type",
        )
        if c in hdr
    ]
    sel = ["draft_id", "pack_number", "pick_number", "pick"] + opt_cols + pc
    ov = {c: pl.Float32 for c in pc}
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    df = (
        pl.scan_csv(path, infer_schema_length=0, schema_overrides=ov, low_memory=False)
        .select(sel)
        .filter(pl.col("draft_id") == str(draft_id))
        .collect()
    )
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if df.height == 0:
        return None

    df = (
        df.with_columns(
            pl.col("pack_number").cast(pl.Int32, strict=False).alias("_pk"),
            pl.col("pick_number").cast(pl.Int32, strict=False).alias("_pi"),
        )
        .filter(pl.col("_pk").is_not_null() & pl.col("_pi").is_not_null())
        .sort("_pk", "_pi")
    )
    if df.height == 0:
        return None

    pc_names = [(c, draft_stats.normalize_header_card(c)) for c in pc]
    has_pick_2 = "pick_2" in opt_cols
    rank_val = ""
    wins_val: int | None = None
    losses_val: int | None = None
    wr_bucket: float | None = None
    ev_type = ""
    picks: list[dict[str, Any]] = []

    for row in df.iter_rows(named=True):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if not rank_val and row.get("rank"):
            rank_val = format_rank(row.get("rank"))
        if wins_val is None and "event_match_wins" in row:
            wins_val = _safe_int(row.get("event_match_wins"))
        if losses_val is None and "event_match_losses" in row:
            losses_val = _safe_int(row.get("event_match_losses"))
        if wr_bucket is None:
            wr_bucket = _safe_float(row.get("user_game_win_rate_bucket"))
            if wr_bucket is None and "user_win_rate_bucket" in row:
                wr_bucket = _safe_float(row.get("user_win_rate_bucket"))
        if not ev_type and row.get("event_type"):
            ev_type = str(row.get("event_type") or "").strip()

        pack_cards: list[str] = []
        for col, card_name in pc_names:
            val = row.get(col)
            if val is not None and val > 0:
                cnt = max(1, int(round(float(val))))
                pack_cards.extend([card_name] * cnt)

        p1 = _clean_card(row.get("pick"))
        p2 = _clean_card(row.get("pick_2")) if has_pick_2 else ""
        entry: dict[str, Any] = {
            "pack": int(row["_pk"]) + 1,
            "pick": int(row["_pi"]) + 1,
            "pack_cards": pack_cards,
            "picked": p1 or None,
            "time": str(row.get("draft_time") or ""),
        }
        if p2:
            entry["pick_2"] = p2
            entry["picked_all"] = [x for x in (p1, p2) if x]
        picks.append(entry)

    record = f"{wins_val}\u2013{losses_val}" if (wins_val is not None and losses_val is not None) else ""
    return {
        "picks": picks,
        "rank": rank_val,
        "wins": wins_val,
        "losses": losses_val,
        "record": record,
        "win_rate_bucket": wr_bucket,
        "win_rate_range": format_win_rate_range(wr_bucket),
        "event_type": ev_type,
    }


def _model_built_at(set_code: str) -> str:
    p = config.model_dir(set_code) / "meta.json"
    if not p.is_file():
        return ""
    try:
        return str(json.loads(p.read_text(encoding="utf-8")).get("built_at") or "")
    except (OSError, ValueError):
        return ""


def _deck_help_stamp(set_code: str) -> str:
    p = config.model_dir(set_code) / "deck_help.json"
    if not p.is_file():
        return ""
    try:
        st = p.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return ""


def _append_pack_basics(pack_cards: list[str], ranked_cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append basic lands from `pack_cards` (which `rank_pack_from_rows` skips) so the pack view shows every card."""
    out = list(ranked_cards)
    basics_cf = {k.casefold(): (k, v) for k, v in config.BASICS.items()}
    for nm in pack_cards:
        hit = basics_cf.get(str(nm).strip().casefold())
        if hit is not None:
            canon_name, prod = hit
            out.append(
                {
                    "rank": 0,
                    "card_id": None,
                    "name": canon_name,
                    "colors": prod,
                    "mana_value": 0.0,
                    "rarity": "basic",
                    "is_land": True,
                    "is_basic": True,
                    "value_pp": None,
                    "help_pp": 0.0,
                    "se_pp": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "ci_text": "—",
                    "exposure": 0.0,
                    "low_data": False,
                    "color_fit": "Colorless / Land",
                    "fit_score": 3,
                    "color_fit_detail": "Basic land",
                    "known": False,
                }
            )
    return out


def _empty_result(set_code: str, event: str, draft_id: str, reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "rows": [],
        "values_from": "",
        "values_fmt": "",
        "note": live_pick.PICK_REVIEW_NOTE,
        "disclaimer": DECK_DRAFT_DISCLAIMER,
        "set_code": set_code,
        "event": event,
        "draft_id": draft_id,
        "deck_help_pending": False,
        "rank": "",
        "wins": None,
        "losses": None,
        "record": "",
        "win_rate_bucket": None,
        "win_rate_range": "",
        "pick_two": False,
    }


def deck_draft(
    set_code: str,
    event: str,
    draft_id: str,
    *,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Load one drafted run's pick-by-pick history from local registered 17Lands pick files and review it with `live_pick.pick_review`.

    Returns the same core shape as `api.my_event_review` (`available, reason, rows, values_from, note, set_code,
    values_fmt, deck_help_pending`), plus `disclaimer`, `event`, `draft_id`, `rank`, `wins`, `losses`, `record`,
    `win_rate_bucket`, `win_rate_range`, `pick_two`, and on each row `pack_cards`, `picks`, and `pack_ranked`.
    """
    sc = str(set_code or "").strip().upper()
    ev = str(event or "").strip()
    did = str(draft_id or "").strip()

    ok, reason = availability(sc, ev)
    if not ok:
        return _empty_result(sc, ev, did, reason)
    if not did:
        return _empty_result(sc, ev, did, NOT_FOUND_REASON)

    pfiles = pick_files_for_event(sc, ev)
    fps = tuple(sorted(str(f.fingerprint or f.path) for f in pfiles))
    cache_key = (sc, ev, did, fps, _model_built_at(sc), _deck_help_stamp(sc))
    with _LOCK:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            _CACHE.move_to_end(cache_key)
            return copy.deepcopy(hit)

    raw: dict[str, Any] | None = None
    for f in pfiles:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        raw = _read_draft_from_file(Path(f.path), did, cancel=cancel)
        if raw is not None:
            break

    if raw is None or not raw["picks"]:
        return _empty_result(sc, ev, did, NOT_FOUND_REASON)

    if cancel is not None and cancel.is_set():
        raise Cancelled()

    fmt = review_format(ev)
    picks = raw["picks"]
    values_from_override = ""
    try:
        rows = live_pick.pick_review_with_packs(sc, fmt, picks)
    except ValueError as e:
        # Sets whose Bo1 Sealed was themed and left out (e.g. SOS/TDM/ECL without draft models) only have bo3
        alt = "bo3" if fmt in ("dbo1", "bo1") else "bo1"
        if "is not available for" in str(e):
            try:
                rows = live_pick.pick_review_with_packs(sc, alt, picks)
                values_from_override = f"Sealed Bo{alt[-1]} (no Bo{fmt[-1]} model)"
            except ValueError:
                out = _empty_result(sc, ev, did, str(e))
                out.update(
                    rank=raw["rank"],
                    wins=raw["wins"],
                    losses=raw["losses"],
                    record=raw["record"],
                    win_rate_bucket=raw["win_rate_bucket"],
                    win_rate_range=raw["win_rate_range"],
                )
                return out
        else:
            out = _empty_result(sc, ev, did, str(e))
            out.update(
                rank=raw["rank"],
                wins=raw["wins"],
                losses=raw["losses"],
                record=raw["record"],
                win_rate_bucket=raw["win_rate_bucket"],
                win_rate_range=raw["win_rate_range"],
            )
            return out

    if values_from_override:
        for row in rows:
            row["values_from"] = values_from_override

    for row, entry in zip(rows, picks):
        pack_cards = list(entry.get("pack_cards") or [])
        row["pack_cards"] = pack_cards
        if row.get("pick_two"):
            row["picks"] = [n for n in (row.get("picked_names") or []) if n]
        else:
            row["picks"] = [row["picked_name"]] if row.get("picked_name") else []
        row["pack_ranked"] = _append_pack_basics(pack_cards, list(row.get("pack_ranked") or []))

    used_fmt = rows[0].get("values_fmt", "") if rows else ""
    pending = bool(used_fmt and deck_help.needs_compute(sc, used_fmt))
    result: dict[str, Any] = {
        "available": True,
        "reason": "",
        "rows": rows,
        "values_from": rows[0].get("values_from", "") if rows else "",
        "values_fmt": used_fmt,
        "note": live_pick.PICK_REVIEW_NOTE,
        "disclaimer": DECK_DRAFT_DISCLAIMER,
        "set_code": sc,
        "event": ev,
        "draft_id": did,
        "deck_help_pending": pending,
        "rank": raw["rank"],
        "wins": raw["wins"],
        "losses": raw["losses"],
        "record": raw["record"],
        "win_rate_bucket": raw["win_rate_bucket"],
        "win_rate_range": raw["win_rate_range"],
        "pick_two": any(bool(r.get("pick_two")) for r in rows),
    }

    with _LOCK:
        _CACHE[cache_key] = copy.deepcopy(result)
        _CACHE.move_to_end(cache_key)
        while len(_CACHE) > MAX_CACHE:
            _CACHE.popitem(last=False)

    return result
