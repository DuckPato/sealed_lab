"""Set release dates, full names, and symbol SVGs from Scryfall's set list, cached in APP_HOME.

- `APP_HOME/scryfall_sets.json`: single all-sets request (`https://api.scryfall.com/sets`), storing release dates
  (`sets`) and per-set metadata (`meta`: `name`, `released_at`, `icon_svg_uri`).
- `APP_HOME/set_icons/<CODE>.svg`: downloaded set symbol SVGs, cached on disk like card images.

Offline-safe: without a network or a cached entry a set has no date/name/SVG and falls back cleanly.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from sealed_lab import config

log = logging.getLogger(__name__)

URL = "https://api.scryfall.com/sets"
REFETCH_AFTER = 24 * 3600      # an unknown set triggers at most one fetch per day
_LOCK = threading.Lock()
_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_-]{1,12}$")


def _cache_path() -> Path:
    return config.app_home() / "scryfall_sets.json"


def set_icons_dir() -> Path:
    return config.app_home() / "set_icons"


def set_icon_path(code: str) -> Path | None:
    sc = str(code or "").strip().upper()
    if not _SAFE_CODE_RE.fullmatch(sc):
        return None
    return set_icons_dir() / f"{sc}.svg"


def _load() -> dict:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _fetch_all() -> tuple[dict[str, str], dict[str, dict]] | None:
    """Fetch Scryfall's full set list in one request -> (dates, meta). Sends nothing about the user."""
    try:
        import requests

        from sealed_lab.config import user_agent

        r = requests.get(URL, timeout=10, headers={"User-Agent": user_agent(), "Accept": "application/json"})
        r.raise_for_status()
        dates: dict[str, str] = {}
        meta: dict[str, dict] = {}
        for s in r.json().get("data", []):
            code = str(s.get("code") or "").strip().upper()
            if not code:
                continue
            rel = str(s.get("released_at") or "").strip()
            name = str(s.get("name") or "").strip()
            svg_uri = str(s.get("icon_svg_uri") or "").strip()
            if rel:
                dates[code] = rel
            meta[code] = {"name": name, "released_at": rel, "icon_svg_uri": svg_uri}
        return dates, meta
    except Exception as e:  # noqa: BLE001 - offline-safe
        log.info("Scryfall set list not fetched: %s", e)
        return None


_LAST_META: dict[str, dict] = {}


def _fetch_default() -> dict[str, str] | None:
    """Default fetch returning {CODE: released_at} while stashing full metadata from the same single request."""
    got = _fetch_all()
    if got is None:
        return None
    dates, meta = got
    _LAST_META.clear()
    _LAST_META.update(meta)
    return dates


_fetch = _fetch_default


def _ensure_cache(codes: set[str], *, fetch: bool, need_meta: bool = False) -> dict:
    if not fetch:
        return _load()                             # (never waits for a download running on another thread: the GUI thread reads this way)
    with _LOCK:
        cache = _load()
        dates = cache.get("sets") or {}
        meta = cache.get("meta") or {}
        missing_dates = bool(codes - set(dates))
        missing_meta = need_meta and (not meta or bool(codes - set(meta)))
        stale = time.time() - float(cache.get("fetched_at") or 0) > REFETCH_AFTER
        if fetch and (missing_dates or missing_meta) and (stale or (need_meta and not meta)):
            if need_meta:
                got = _fetch_all()
                if got is not None:
                    new_dates, new_meta = got
                    cache = dict(fetched_at=time.time(), sets=new_dates, meta=new_meta)
                else:
                    cache = dict(fetched_at=time.time(), sets=dates, meta=meta)
            else:
                _LAST_META.clear()
                new_dates = _fetch()
                if new_dates is not None:
                    new_meta = dict(_LAST_META) if _LAST_META else meta
                    cache = dict(fetched_at=time.time(), sets=new_dates, meta=new_meta)
                else:
                    cache = dict(fetched_at=time.time(), sets=dates, meta=meta)
            _save_cache(cache)
        return cache


def release_dates(codes, fetch: bool = True) -> dict[str, str]:
    """{set code: 'YYYY-MM-DD'} for the codes with a known release date. With `fetch`, a code missing from the cache refreshes
    the cache from Scryfall (at most once per REFETCH_AFTER)."""
    want = {str(c).upper() for c in codes if c}
    cache = _ensure_cache(want, fetch=fetch, need_meta=False)
    dates = cache.get("sets") or {}
    return {c: dates[c] for c in want if c in dates}


def set_metadata(codes=None, fetch: bool = True) -> dict[str, dict]:
    """Return `{CODE: {"name", "released_at", "icon_svg_uri"}}` from the cached all-sets Scryfall list.

    If `codes` is None, returns all cached sets (refreshing once if `fetch` and cache lacks `meta`).
    """
    want = {str(c).upper() for c in (codes or ()) if c}
    cache = _ensure_cache(want, fetch=fetch, need_meta=True)
    meta = cache.get("meta") or {}
    if codes is None:
        return {str(k).upper(): dict(v) for k, v in meta.items() if isinstance(v, dict)}
    return {c: dict(meta[c]) for c in want if isinstance(meta.get(c), dict)}


def _fetch_svg(uri: str) -> bytes | None:
    """Download one Scryfall SVG symbol (sends no user data)."""
    try:
        import requests

        from sealed_lab.config import user_agent

        r = requests.get(uri, timeout=10, headers={"User-Agent": user_agent(), "Accept": "image/svg+xml,*/*"})
        r.raise_for_status()
        return r.content
    except Exception as e:  # noqa: BLE001 - offline-safe
        log.info("Scryfall set icon not fetched (%s): %s", uri, e)
        return None


def set_icon_svg(code: str, url: str = "", fetch: bool = True) -> bytes | None:
    """Return cached SVG bytes for `code`, fetching once into `APP_HOME/set_icons/<CODE>.svg` when `fetch=True`."""
    p = set_icon_path(code)
    if p is None:
        return None
    try:
        if p.exists():
            data = p.read_bytes()
            if b"<svg" in data.lower():
                return data
    except OSError:
        pass
    if not fetch:
        return None
    uri = str(url or "").strip()
    if not uri:
        info = set_metadata([code], fetch=False).get(str(code).upper()) or {}
        uri = str(info.get("icon_svg_uri") or "").strip()
    host = (urlsplit(uri).hostname or "").lower()
    if not uri.startswith("https://") or not (host.endswith(".scryfall.io") or host.endswith(".scryfall.com")):
        return None
    data = _fetch_svg(uri)
    if not data or b"<svg" not in data.lower():
        return None
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
    except OSError:
        pass
    return data


def order_sets(codes, dates: dict[str, str]) -> list[str]:
    """Newest release first; sets without a date last, alphabetical."""
    codes = list(dict.fromkeys(codes))
    dated = sorted((c for c in codes if c.upper() in dates), key=lambda c: (dates[c.upper()], c), reverse=True)
    return dated + sorted(c for c in codes if c.upper() not in dates)
