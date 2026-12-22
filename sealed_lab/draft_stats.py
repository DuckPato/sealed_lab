"""Descriptive PremierDraft pick statistics paired with model card values.

Streams registered PremierDraft pick files (`draft_data_public.<SET>.PremierDraft.csv.gz`) in a single pass per file
to compute per non-basic card:
  - ATA (mean 1-based pick position = `pick_number + 1`) and total `takes` / `seen`
  - Taken-when-seen (`tws`) overall and by pick band:
      * P1-5  (`pick_number` 0..4)
      * P6-9  (`pick_number` 5..8)
      * P10-14 (`pick_number` >= 9)
  - Wheel probability (`wheel_prob = min(1.0, seen_at_pick_9 / seen_at_pick_1)` with `n_opened` and `n_wheeled` counts)
  - Model card value (`value_pp`, `se_pp`, `exposure`) for `bo1` and `bo3` (when a model exists)
  - "Drafted later / earlier than value" flag (`pick_flag`: `"later"` | `"earlier"` | `""`, plus `expected_pp`, `resid_pp`),
    using `model/draft_sleepers.json` when present or a within-rarity decreasing isotonic curve (PAV, `rare+mythic` merged)
    directly on pick stats + model values (+ `draws.npz` odd/even bootstrap re-draw consistency when available).

All figures are descriptive/observed only; the deck builder never uses pick positions.
Cached per set at `sets/<SET>/model/draft_stats.json` with zero absolute paths so ready-made set bundles work
out of the box without local pick files.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sealed_lab import config

log = logging.getLogger(__name__)

DRAFT_STATS_VERSION = 3
CACHE_FILENAME = "draft_stats.json"
SLEEPERS_FILENAME = "draft_sleepers.json"
FORMATS = ("bo1", "bo3")
PP = 24.75  # percentage points per logit at ~55% deck win rate (same scale as scripts/draft_sleepers.py)
COMEBACK_PICKS = 6       # 0-based picks 0..5 (1-based picks 1..6) can come back 8 picks later in a 14-card pack
COMEBACK_MIN_SEEN = 200  # minimum sightings at a pick to report its comeback share

# Eligibility and flagging thresholds (matching scripts/draft_sleepers.py)
MIN_EXPO = 2000.0
MIN_TAKES = 500
MIN_RESID_PP = 1.0
MIN_Z = 2.0
MIN_GROUP_ELIG = 8
N_BOOT = 200

RARITY_GROUPS = {
    "common": "common",
    "uncommon": "uncommon",
    "rare": "rare+mythic",
    "mythic": "rare+mythic",
}

_LOCK = threading.RLock()
_MEM_CACHE: dict[str, tuple[str | None, dict]] = {}


def forget(set_code: str | None = None) -> None:
    """Drop in-memory cached draft stats for one set or all sets."""
    with _LOCK:
        if set_code is None:
            _MEM_CACHE.clear()
        else:
            _MEM_CACHE.pop(set_code.upper(), None)


def cache_path(set_code: str) -> Path:
    return config.model_dir(set_code.upper()) / CACHE_FILENAME


def normalize_header_card(col: str) -> str:
    """Strip `pack_card_` prefix and unescape doubled CSV header quotes (`""` -> `"`)."""
    name = col[len("pack_card_"):] if col.startswith("pack_card_") else col
    return name.replace('""', '"')


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ratio(num: int, den: int, *, cap: float | None = None) -> float | None:
    if den <= 0:
        return None
    val = float(num) / float(den)
    if cap is not None:
        val = min(cap, val)
    return val


# --------------------------------------------------------------------------- isotonic regression (PAV)

def pav_decreasing(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted isotonic regression of `y` on `x`, non-increasing.

    Returns a callable evaluating the step curve (linear interpolation between block centres, flat outside)
    at new `x` values. Matches `scripts/draft_sleepers.pav_decreasing`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(x, kind="stable")
    xs, ys, ws = x[order], y[order], w[order]
    ys_r, ws_r = ys[::-1], ws[::-1]
    vals: list[float] = []
    wts: list[float] = []
    cnt: list[int] = []
    for v, wt in zip(ys_r, ws_r):
        vals.append(float(v))
        wts.append(float(wt))
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw
            cnt[-2] += cnt[-1]
            vals.pop()
            wts.pop()
            cnt.pop()
    fit = np.repeat(vals, cnt)[::-1]
    centres: list[float] = []
    levels: list[float] = []
    i = 0
    n = len(fit)
    while i < n:
        j = i
        while j + 1 < n and fit[j + 1] == fit[i]:
            j += 1
        centres.append(float(np.average(xs[i:j + 1])))
        levels.append(float(fit[i]))
        i = j + 1
    c_arr = np.asarray(centres, dtype=float)
    l_arr = np.asarray(levels, dtype=float)

    def eval_fn(xn):
        return np.interp(np.asarray(xn, dtype=float), c_arr, l_arr)

    return eval_fn


def compute_isotonic_flags(
    cards_rows: list[dict],
    fmt_vals: dict[str, dict],
    half_betas: dict[str, tuple[float, float]] | None = None,
    *,
    min_takes: int = MIN_TAKES,
    min_expo: float = MIN_EXPO,
    min_resid_pp: float = MIN_RESID_PP,
    min_z: float = MIN_Z,
    min_group_elig: int = MIN_GROUP_ELIG,
    n_boot: int = N_BOOT,
    seed: int = 1,
) -> dict[str, dict]:
    """Compute within-rarity decreasing isotonic curve (value_pp vs ATA) and flag cards drafted later/earlier than value.

    Shared core function used by both `draft_stats` and `draft_provisional`.
    `fmt_vals`: `{card_name: {"value_pp": float, "se_pp": float, "exposure": float}}`.
    `half_betas`: optional `{card_name: (v_even_pp, v_odd_pp)}` from `draws.npz` odd/even bootstrap re-draws.
    Returns `{card_name: {"value_pp", "se_pp", "exposure", "expected_pp", "resid_pp", "gap_ci_lo", "gap_ci_hi", "z", "pick_flag"}}`.
    """
    out: dict[str, dict] = {}
    by_group: dict[str, list[dict]] = {}
    for row in cards_rows:
        name = row["name"]
        fv = fmt_vals.get(name)
        if fv is None:
            out[name] = dict(
                value_pp=None,
                se_pp=None,
                exposure=None,
                expected_pp=None,
                resid_pp=None,
                gap_ci_lo=None,
                gap_ci_hi=None,
                z=None,
                pick_flag="",
            )
            continue
        vpp = _safe_float(fv.get("value_pp"))
        sepp = _safe_float(fv.get("se_pp"))
        expo = _safe_float(fv.get("exposure"))
        out[name] = dict(
            value_pp=vpp,
            se_pp=sepp,
            exposure=expo,
            expected_pp=None,
            resid_pp=None,
            gap_ci_lo=None,
            gap_ci_hi=None,
            z=None,
            pick_flag="",
        )
        rg = RARITY_GROUPS.get(str(row.get("rarity") or "").lower())
        ata = _safe_float(row.get("ata"))
        if rg is None or ata is None or vpp is None:
            continue
        elig = (
            int(row.get("takes") or 0) >= int(min_takes)
            and (expo is not None and expo >= float(min_expo))
            and (sepp is not None and sepp > 0.0)
        )
        by_group.setdefault(rg, []).append(
            dict(name=name, ata=ata, value_pp=vpp, se_pp=sepp if (sepp is not None and sepp > 0.0) else 1.0, eligible=elig)
        )

    for gi, rg in enumerate(("common", "uncommon", "rare+mythic")):
        grp = by_group.get(rg) or []
        elig_rows = [r for r in grp if r["eligible"]]
        if len(elig_rows) < int(min_group_elig):
            continue
        x = np.array([r["ata"] for r in elig_rows], dtype=float)
        if len(np.unique(x)) < 3:
            continue
        y = np.array([r["value_pp"] for r in elig_rows], dtype=float)
        se = np.array([r["se_pp"] for r in elig_rows], dtype=float)
        w = 1.0 / np.maximum(se, 1e-4) ** 2
        f = pav_decreasing(x, y, w)

        xa = np.array([r["ata"] for r in grp], dtype=float)
        expected = f(xa)
        rng = np.random.default_rng(seed + 100 + gi)
        n_el = len(x)
        if n_boot > 0:
            draws = np.empty((n_boot, len(xa)), dtype=float)
            for b in range(n_boot):
                ix = rng.integers(0, n_el, n_el)
                if len(np.unique(x[ix])) >= 3:
                    draws[b] = pav_decreasing(x[ix], y[ix], w[ix])(xa)
                else:
                    draws[b] = expected
            exp_se = draws.std(axis=0)
        else:
            exp_se = np.zeros(len(xa), dtype=float)

        for r, exp_val, ese in zip(grp, expected, exp_se):
            name = r["name"]
            entry = out[name]
            exp_f = float(exp_val)
            resid = float(r["value_pp"]) - exp_f
            denom = math.sqrt(float(r["se_pp"]) ** 2 + float(ese) ** 2)
            ci_lo = resid - 1.96 * denom
            ci_hi = resid + 1.96 * denom
            z = (resid / denom) if denom > 0.0 else None
            flag = ""
            if r["eligible"] and z is not None and abs(resid) >= float(min_resid_pp) and abs(z) >= float(min_z):
                halves_ok = True
                if half_betas is not None and name in half_betas:
                    v_even, v_odd = half_betas[name]
                    r0 = v_even - exp_f
                    r1 = v_odd - exp_f
                    if resid > 0:
                        halves_ok = (r0 >= float(min_resid_pp)) and (r1 >= float(min_resid_pp))
                    else:
                        halves_ok = (r0 <= -float(min_resid_pp)) and (r1 <= -float(min_resid_pp))
                if halves_ok:
                    flag = "later" if resid > 0 else "earlier"
            entry["expected_pp"] = round(exp_f, 4)
            entry["resid_pp"] = round(resid, 4)
            entry["gap_ci_lo"] = round(ci_lo, 4)
            entry["gap_ci_hi"] = round(ci_hi, 4)
            entry["z"] = round(float(z), 4) if z is not None and math.isfinite(z) else None
            entry["pick_flag"] = flag
    return out


_compute_isotonic_flags = compute_isotonic_flags


# --------------------------------------------------------------------------- draft_sleepers.json integration

def _read_sleepers_file(model_dir: Path) -> tuple[dict | None, str]:
    """Read optional `model/draft_sleepers.json` and return `(parsed_dict, content_stamp)`."""
    p = model_dir / SLEEPERS_FILENAME
    if not p.is_file():
        return None, ""
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return None, ""
    if not isinstance(data, dict):
        return None, ""
    stamp = f"{len(raw)}:{hashlib.sha1(raw).hexdigest()[:12]}"
    return data, stamp


def _extract_id_name_set(items: Any) -> tuple[set[int], set[str], dict[str, dict]]:
    ids: set[int] = set()
    names: set[str] = set()
    meta: dict[str, dict] = {}
    if not isinstance(items, list):
        return ids, names, meta
    for it in items:
        if isinstance(it, int):
            ids.add(int(it))
        elif isinstance(it, str):
            names.add(it)
        elif isinstance(it, dict):
            cid = it.get("card_id", it.get("id"))
            nm = it.get("name")
            if cid is not None:
                try:
                    ids.add(int(cid))
                except (TypeError, ValueError):
                    pass
            if isinstance(nm, str) and nm:
                names.add(nm)
                meta[nm] = it
    return ids, names, meta


def _apply_sleepers_override(
    fmt_map: dict[str, dict],
    cards_rows: list[dict],
    sleepers_doc: dict | None,
    fmt: str,
) -> bool:
    """Overlay robust sleeper / overdrafted flags from `model/draft_sleepers.json` if present.

    Returns True when the file supplied sleeper/overdrafted classifications.
    """
    if not isinstance(sleepers_doc, dict):
        return False
    sub = None
    fmts = sleepers_doc.get("formats")
    if isinstance(fmts, dict) and isinstance(fmts.get(fmt), dict):
        sub = fmts[fmt]
    elif isinstance(sleepers_doc.get(fmt), dict):
        sub = sleepers_doc[fmt]
    else:
        sub = sleepers_doc

    if not isinstance(sub, dict):
        return False
    if sub.get("available") is False:
        return False
    has_keys = any(k in sub for k in ("sleepers", "overdrafted", "later", "earlier"))
    if not has_keys:
        return False

    sl_ids, sl_names, sl_meta = _extract_id_name_set(sub.get("sleepers", sub.get("later")))
    ov_ids, ov_names, ov_meta = _extract_id_name_set(sub.get("overdrafted", sub.get("earlier")))

    for row in cards_rows:
        name = row["name"]
        cid = row.get("card_id")
        entry = fmt_map.get(name)
        if entry is None:
            continue
        is_sl = (name in sl_names) or (cid is not None and int(cid) in sl_ids)
        is_ov = (name in ov_names) or (cid is not None and int(cid) in ov_ids)
        if is_sl:
            entry["pick_flag"] = "later"
            m = sl_meta.get(name) or {}
        elif is_ov:
            entry["pick_flag"] = "earlier"
            m = ov_meta.get(name) or {}
        else:
            entry["pick_flag"] = ""
            m = {}
        if m:
            exp = _safe_float(m.get("expected_pp", m.get("expected")))
            res = _safe_float(m.get("resid_pp", m.get("resid")))
            zv = _safe_float(m.get("z"))
            if exp is not None:
                entry["expected_pp"] = round(exp, 4)
            if res is not None:
                entry["resid_pp"] = round(res, 4)
            if zv is not None:
                entry["z"] = round(zv, 4)
    return True


# --------------------------------------------------------------------------- pick-file streaming

def _card_alias_map(cards_df: pl.DataFrame | None) -> tuple[dict[str, dict], dict[str, str], set[str]]:
    """Build `(card_meta_by_name, alias_to_name, basic_names)` from a `cards.parquet` DataFrame."""
    basic_names: set[str] = set(config.BASICS)
    meta_by_name: dict[str, dict] = {}
    alias: dict[str, str] = {}
    if cards_df is None or cards_df.height == 0:
        return meta_by_name, alias, basic_names

    has_front = "front_name" in cards_df.columns
    for r in cards_df.iter_rows(named=True):
        nm = str(r["name"])
        is_basic = bool(r.get("is_basic")) or (nm in basic_names)
        if is_basic:
            basic_names.add(nm)
            continue
        meta_by_name[nm] = dict(
            card_id=int(r["card_id"]) if r.get("card_id") is not None else None,
            name=nm,
            colors=str(r.get("colors") or ""),
            rarity=str(r.get("rarity") or "").lower(),
            mana_value=_safe_float(r.get("mana_value")),
            is_land=bool(r.get("is_land")),
            is_creature=bool(r.get("is_creature")),
            types=str(r.get("types") or ""),
        )
        alias.setdefault(nm, nm)
    if has_front:
        for r in cards_df.iter_rows(named=True):
            nm = str(r["name"])
            if nm not in meta_by_name:
                continue
            fn = r.get("front_name")
            if isinstance(fn, str) and fn:
                alias.setdefault(fn, nm)
    for nm in list(meta_by_name):
        if " // " in nm:
            alias.setdefault(nm.split(" // ")[0].strip(), nm)
    return meta_by_name, alias, basic_names


def aggregate_pick_files(
    paths: list[Path],
    cards_df: pl.DataFrame | None = None,
) -> dict:
    """Stream one or more PremierDraft pick CSV(.gz) files and aggregate per-card pick statistics.

    Pure computation (does not touch APP_HOME). Returns:
      `{n_picks, n_drafts, date_from, date_to, cards: [...]}`
    where each card dict carries ATA, takes, seen, overall & pick-band TWS (`p1_5`, `p6_9`, `p10_14`),
    and wheel counts/probability (`n_opened`, `n_wheeled`, `wheel_prob`).
    """
    meta_by_name, alias, basic_names = _card_alias_map(cards_df)

    def resolve(raw_name: str) -> str | None:
        if not raw_name:
            return None
        clean = raw_name.replace('""', '"')
        if clean in basic_names:
            return None
        if clean in alias:
            return alias[clean]
        if " // " in clean:
            front = clean.split(" // ")[0].strip()
            if front in basic_names:
                return None
            if front in alias:
                return alias[front]
        # Keep unknown non-basic card names if there is no cards table, or if they genuinely appear in picks
        return clean if not meta_by_name else None

    takes_pn: dict[str, dict[int, int]] = {}
    seen_pn: dict[str, dict[int, int]] = {}
    total_picks = 0
    total_drafts = 0
    date_min: str | None = None
    date_max: str | None = None

    for p in paths:
        path = Path(p)
        hdr = pl.read_csv(path, n_rows=0, infer_schema_length=0).columns
        if "pick_number" not in hdr or "pick" not in hdr:
            raise ValueError(f"{path.name}: missing required pick_number / pick columns")
        pc = [c for c in hdr if c.startswith("pack_card_")]
        has_did = "draft_id" in hdr
        has_dt = "draft_time" in hdr

        sel = ["pick_number", "pick"] + (["draft_id"] if has_did else []) + (["draft_time"] if has_dt else []) + pc
        ov = {c: pl.Float32 for c in pc}
        lf = (
            pl.scan_csv(path, infer_schema_length=0, schema_overrides=ov, low_memory=False)
            .select(sel)
            .with_columns(pl.col("pick_number").cast(pl.Int32, strict=False))
            .filter(pl.col("pick_number").is_not_null())
        )

        takes_lf = lf.group_by("pick", "pick_number").len().rename({"len": "n"})
        sees_lf = lf.group_by("pick_number").agg(
            [(pl.col(c) > 0).sum().cast(pl.Int64).alias(c) for c in pc] + [pl.len().cast(pl.Int64).alias("__rows")]
        )
        queries = [takes_lf, sees_lf]
        if has_did:
            queries.append(lf.select(pl.col("draft_id").n_unique().cast(pl.Int64).alias("n_drafts")))
        if has_dt:
            queries.append(
                lf.select(
                    pl.col("draft_time").str.slice(0, 10).min().alias("d0"),
                    pl.col("draft_time").str.slice(0, 10).max().alias("d1"),
                )
            )
        results = pl.collect_all(queries)
        takes_df, sees_df = results[0], results[1]
        idx = 2
        if has_did:
            total_drafts += int(results[idx]["n_drafts"][0] or 0)
            idx += 1
        if has_dt:
            d0 = results[idx]["d0"][0]
            d1 = results[idx]["d1"][0]
            if isinstance(d0, str) and d0:
                date_min = d0 if date_min is None or d0 < date_min else date_min
            if isinstance(d1, str) and d1:
                date_max = d1 if date_max is None or d1 > date_max else date_max

        # Accumulate takes by (canonical_name, pick_number)
        for pick_raw, pn, n in takes_df.iter_rows():
            if pick_raw is None or pn is None:
                continue
            cname = resolve(str(pick_raw))
            if cname is None:
                continue
            d = takes_pn.setdefault(cname, {})
            pni = int(pn)
            d[pni] = d.get(pni, 0) + int(n)

        # Accumulate seen by (canonical_name, pick_number)
        if sees_df.height > 0:
            total_picks += int(sees_df["__rows"].sum() or 0)
            pns = [int(x) for x in sees_df["pick_number"].to_list()]
            for col in pc:
                raw_nm = normalize_header_card(col)
                cname = resolve(raw_nm)
                if cname is None:
                    continue
                col_vals = sees_df[col].to_list()
                d = seen_pn.setdefault(cname, {})
                for pni, cnt in zip(pns, col_vals):
                    if cnt:
                        d[pni] = d.get(pni, 0) + int(cnt)

    # Assemble per-card rows
    all_names = sorted(set(takes_pn) | set(seen_pn))
    rows: list[dict] = []
    for name in all_names:
        tmap = takes_pn.get(name) or {}
        smap = seen_pn.get(name) or {}
        takes = sum(tmap.values())
        seen = sum(smap.values())
        if takes == 0 and seen == 0:
            continue
        psum = sum((pn + 1) * cnt for pn, cnt in tmap.items())
        ata = (float(psum) / float(takes)) if takes > 0 else None

        t_1_5 = sum(cnt for pn, cnt in tmap.items() if 0 <= pn <= 4)
        s_1_5 = sum(cnt for pn, cnt in smap.items() if 0 <= pn <= 4)
        t_6_9 = sum(cnt for pn, cnt in tmap.items() if 5 <= pn <= 8)
        s_6_9 = sum(cnt for pn, cnt in smap.items() if 5 <= pn <= 8)
        t_10_14 = sum(cnt for pn, cnt in tmap.items() if pn >= 9)
        s_10_14 = sum(cnt for pn, cnt in smap.items() if pn >= 9)

        n_opened = int(smap.get(0, 0))
        n_wheeled = int(smap.get(8, 0))
        wheel_prob = _ratio(n_wheeled, n_opened, cap=1.0)
        comeback: list[float | None] = []
        for k in range(COMEBACK_PICKS):
            seen_k = int(smap.get(k, 0))
            if seen_k < COMEBACK_MIN_SEEN:
                comeback.append(None)
            else:
                cb = _ratio(int(smap.get(k + 8, 0)), seen_k, cap=1.0)
                comeback.append(round(cb, 4) if cb is not None else None)

        meta = meta_by_name.get(name) or dict(
            card_id=None,
            name=name,
            colors="",
            rarity="",
            mana_value=None,
            is_land=False,
            is_creature=False,
            types="",
        )
        rows.append(
            dict(
                card_id=meta["card_id"],
                name=name,
                colors=meta["colors"],
                rarity=meta["rarity"],
                mana_value=meta["mana_value"],
                is_land=meta["is_land"],
                is_creature=meta["is_creature"],
                types=meta["types"],
                takes=int(takes),
                seen=int(seen),
                ata=round(ata, 4) if ata is not None else None,
                tws=round(_ratio(takes, seen, cap=1.0), 4) if seen > 0 else None,
                takes_p1_5=int(t_1_5),
                seen_p1_5=int(s_1_5),
                tws_p1_5=round(_ratio(t_1_5, s_1_5, cap=1.0), 4) if s_1_5 > 0 else None,
                takes_p6_9=int(t_6_9),
                seen_p6_9=int(s_6_9),
                tws_p6_9=round(_ratio(t_6_9, s_6_9, cap=1.0), 4) if s_6_9 > 0 else None,
                takes_p10_14=int(t_10_14),
                seen_p10_14=int(s_10_14),
                tws_p10_14=round(_ratio(t_10_14, s_10_14, cap=1.0), 4) if s_10_14 > 0 else None,
                n_opened=n_opened,
                n_wheeled=n_wheeled,
                wheel_prob=round(wheel_prob, 4) if wheel_prob is not None else None,
                comeback=comeback,
            )
        )

    return dict(
        n_picks=int(total_picks),
        n_drafts=int(total_drafts),
        date_from=date_min or "",
        date_to=date_max or "",
        cards=rows,
    )


# --------------------------------------------------------------------------- model values & halves

def _load_cards_table(set_code: str) -> tuple[pl.DataFrame | None, bool]:
    """Return `(cards_df, has_model_cards)` preferring `model/cards.parquet`, else `corpus/cards.parquet`."""
    mp = config.model_dir(set_code) / "cards.parquet"
    if mp.is_file():
        try:
            return pl.read_parquet(mp), True
        except Exception:  # noqa: BLE001
            log.debug("could not read model cards.parquet for %s", set_code, exc_info=True)
    cp = config.corpus_dir(set_code) / "cards.parquet"
    if cp.is_file():
        try:
            return pl.read_parquet(cp), False
        except Exception:  # noqa: BLE001
            log.debug("could not read corpus cards.parquet for %s", set_code, exc_info=True)
    return None, False


def _load_model_meta(set_code: str) -> dict:
    p = config.model_dir(set_code) / "meta.json"
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _extract_model_values(cards_df: pl.DataFrame | None, fmt: str) -> dict[str, dict]:
    """Read `{name: {value_pp, se_pp, exposure}}` from `model/cards.parquet` for `fmt`."""
    if cards_df is None or cards_df.height == 0:
        return {}
    bcol = f"beta_{fmt}"
    if bcol not in cards_df.columns:
        return {}
    scol = f"se_{fmt}" if f"se_{fmt}" in cards_df.columns else None
    ecol = f"exposure_{fmt}" if f"exposure_{fmt}" in cards_df.columns else None
    cols = ["name", bcol] + ([scol] if scol else []) + ([ecol] if ecol else [])
    out: dict[str, dict] = {}
    for r in cards_df.select(cols).iter_rows(named=True):
        b = _safe_float(r[bcol])
        if b is None:
            continue
        se = _safe_float(r[scol]) if scol else None
        ex = _safe_float(r[ecol]) if ecol else None
        out[str(r["name"])] = dict(
            value_pp=round(b * PP, 4),
            se_pp=round(se * PP, 4) if se is not None else None,
            exposure=round(ex, 1) if ex is not None else None,
        )
    return out


def extract_draw_halves(set_code: str, cards_df: pl.DataFrame | None, fmt: str) -> dict[str, tuple[float, float]] | None:
    """Compute `(v_even_pp, v_odd_pp)` per card name from `model/draws.npz` bootstrap draws (rows 1..B), indexed by `card_id`."""
    dp = config.model_dir(set_code) / "draws.npz"
    if cards_df is None or not dp.is_file() or "card_id" not in cards_df.columns:
        return None
    key = f"{fmt}__beta"
    try:
        with np.load(dp, allow_pickle=False) as z:
            if key not in z.files:
                return None
            mat = np.asarray(z[key], dtype=float)
    except Exception:  # noqa: BLE001
        log.warning("extract_draw_halves: failed, carrying on without it", exc_info=True)
        return None
    if mat.ndim != 2 or mat.shape[0] < 5:
        return None
    boot = mat[1:]  # rows 1..B are bootstrap draws; row 0 is the full fit
    odd_mean = boot[0::2].mean(axis=0) * PP
    even_mean = boot[1::2].mean(axis=0) * PP
    n_cols = mat.shape[1]
    out: dict[str, tuple[float, float]] = {}
    for cid, name in cards_df.select("card_id", "name").iter_rows():
        if cid is None:
            continue
        ci = int(cid)
        if 0 <= ci < n_cols:
            ve, vo = float(even_mean[ci]), float(odd_mean[ci])
            if math.isfinite(ve) and math.isfinite(vo):
                out[str(name)] = (ve, vo)
    return out if out else None


_extract_draw_halves = extract_draw_halves


# --------------------------------------------------------------------------- caching & public API

def _signature(pfiles: list, model_built_at: str, sleepers_stamp: str) -> str:
    return json.dumps(
        [
            DRAFT_STATS_VERSION,
            sorted(str(f.fingerprint) for f in pfiles),
            str(model_built_at or ""),
            str(sleepers_stamp or ""),
        ]
    )


def _read_cache(path: Path, expected_sig: str | None, *, allow_older: bool = False) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    ver = d.get("version")
    if allow_older:
        if not isinstance(ver, int) or isinstance(ver, bool) or not (1 <= ver <= DRAFT_STATS_VERSION):
            return None
    elif ver != DRAFT_STATS_VERSION:
        return None
    if expected_sig is not None and d.get("signature") != expected_sig:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _project_format(raw: dict, fmt: str) -> dict:
    """Project a stored multi-format `draft_stats` payload onto a single requested format (`bo1` / `bo3`)."""
    avail_fmts = list(raw.get("available_formats") or [])
    if fmt in avail_fmts:
        val_fmt: str | None = fmt
    elif avail_fmts:
        val_fmt = "bo1" if "bo1" in avail_fmts else avail_fmts[0]
    else:
        val_fmt = None

    cards_out: list[dict] = []
    n_later = 0
    n_earlier = 0
    for c in raw.get("cards") or []:
        fdict = (c.get("formats") or {}).get(val_fmt) if val_fmt else None
        row = {k: v for k, v in c.items() if k != "formats"}
        if isinstance(fdict, dict):
            row["value_pp"] = fdict.get("value_pp")
            row["se_pp"] = fdict.get("se_pp")
            row["exposure"] = fdict.get("exposure")
            row["expected_pp"] = fdict.get("expected_pp")
            row["resid_pp"] = fdict.get("resid_pp")
            row["z"] = fdict.get("z")
            row["pick_flag"] = str(fdict.get("pick_flag") or "")
        else:
            row["value_pp"] = None
            row["se_pp"] = None
            row["exposure"] = None
            row["expected_pp"] = None
            row["resid_pp"] = None
            row["z"] = None
            row["pick_flag"] = ""
        if row["pick_flag"] == "later":
            n_later += 1
        elif row["pick_flag"] == "earlier":
            n_earlier += 1
        cards_out.append(row)

    return dict(
        version=int(raw.get("version", DRAFT_STATS_VERSION)),
        available=bool(raw.get("available")),
        set_code=str(raw.get("set_code") or ""),
        fmt=fmt,
        value_fmt=val_fmt,
        available_formats=avail_fmts,
        provisional=bool(raw.get("provisional")),
        sleepers_source=str(raw.get("sleepers_source") or "none"),
        reason=str(raw.get("reason") or ""),
        n_picks=int(raw.get("n_picks") or 0),
        n_drafts=int(raw.get("n_drafts") or 0),
        date_from=str(raw.get("date_from") or ""),
        date_to=str(raw.get("date_to") or ""),
        n_cards=len(cards_out),
        n_later=n_later,
        n_earlier=n_earlier,
        cards=cards_out,
    )


def _unavailable(set_code: str, fmt: str, reason: str) -> dict:
    return dict(
        version=DRAFT_STATS_VERSION,
        available=False,
        set_code=set_code,
        fmt=fmt,
        value_fmt=None,
        available_formats=[],
        provisional=False,
        sleepers_source="none",
        reason=reason,
        n_picks=0,
        n_drafts=0,
        date_from="",
        date_to="",
        n_cards=0,
        n_later=0,
        n_earlier=0,
        cards=[],
    )


def draft_stats(
    set_code: str,
    fmt: str = "bo1",
    *,
    refresh: bool = False,
    write_dir: Path | None = None,
    read_only: bool = False,
) -> dict:
    """Return descriptive PremierDraft pick statistics and model values for `(set_code, fmt)`.

    Never raises for missing pick data: returns `{"available": False, "reason": ...}` when no PremierDraft pick
    file and no bundled `model/draft_stats.json` cache exist for the set.

    - `write_dir`: compute from local pick files and write `draft_stats.json` directly into `write_dir` without
      writing anything to `APP_HOME` (used by `tools/bundle_sets.py`).
    - `read_only`: never write cache files to disk.
    """
    from sealed_lab import provisional

    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")

    pfiles = [f for f in provisional.pick_files(sc) if Path(f.path).exists()]
    cpath = (Path(write_dir) / CACHE_FILENAME) if write_dir is not None else cache_path(sc)

    if not pfiles:
        if not refresh and write_dir is None:
            with _LOCK:
                mem = _MEM_CACHE.get(sc)
                if mem is not None and mem[0] is None and mem[1].get("available"):
                    return _project_format(mem[1], fmt)
            hit = _read_cache(cpath, expected_sig=None, allow_older=True)
            if hit is not None and hit.get("set_code") == sc and hit.get("available"):
                with _LOCK:
                    _MEM_CACHE[sc] = (None, hit)
                return _project_format(hit, fmt)
        return _unavailable(
            sc,
            fmt,
            f"No PremierDraft pick data is available for {sc}. Add a 17Lands PremierDraft draft pick file "
            f"(draft_data_public.{sc}.PremierDraft.csv.gz) to see pick statistics here.",
        )

    meta = _load_model_meta(sc)
    model_built_at = str(meta.get("built_at") or "")
    if write_dir is not None:
        sleepers_doc, sleepers_stamp = _read_sleepers_file(Path(write_dir))
    else:
        sleepers_doc, sleepers_stamp = _read_sleepers_file(config.model_dir(sc))
    sig = _signature(pfiles, model_built_at, sleepers_stamp)

    if not refresh and write_dir is None:
        with _LOCK:
            mem = _MEM_CACHE.get(sc)
            if mem is not None and mem[0] == sig:
                return _project_format(mem[1], fmt)
        hit = _read_cache(cpath, expected_sig=sig)
        if hit is not None:
            with _LOCK:
                _MEM_CACHE[sc] = (sig, hit)
            return _project_format(hit, fmt)

    cards_df, has_model_cards = _load_cards_table(sc)
    agg = aggregate_pick_files([Path(f.path) for f in pfiles], cards_df=cards_df)

    avail_fmts: list[str] = []
    per_fmt: dict[str, dict[str, dict]] = {}
    used_sleepers_file = False
    if has_model_cards and cards_df is not None:
        for f in FORMATS:
            fv = _extract_model_values(cards_df, f)
            if not fv:
                continue
            avail_fmts.append(f)
            halves = _extract_draw_halves(sc, cards_df, f)
            fmap = _compute_isotonic_flags(agg["cards"], fv, half_betas=halves)
            if sleepers_doc is not None and _apply_sleepers_override(fmap, agg["cards"], sleepers_doc, f):
                used_sleepers_file = True
            per_fmt[f] = fmap

    cards_stored: list[dict] = []
    for row in agg["cards"]:
        name = row["name"]
        entry = dict(row)
        entry["formats"] = {f: per_fmt[f][name] for f in avail_fmts if name in per_fmt[f]}
        cards_stored.append(entry)

    sleepers_source = "draft_sleepers.json" if used_sleepers_file else ("isotonic" if avail_fmts else "none")
    payload = dict(
        version=DRAFT_STATS_VERSION,
        signature=sig,
        available=len(cards_stored) > 0,
        set_code=sc,
        available_formats=avail_fmts,
        provisional=bool(meta.get("provisional")),
        sleepers_source=sleepers_source,
        reason="" if cards_stored else f"No non-basic picks were recorded in the PremierDraft pick file for {sc}.",
        n_picks=agg["n_picks"],
        n_drafts=agg["n_drafts"],
        date_from=agg["date_from"],
        date_to=agg["date_to"],
        cards=cards_stored,
    )

    if not read_only and payload["available"]:
        try:
            _write_cache(cpath, payload)
        except OSError:
            log.debug("could not write draft_stats cache for %s", sc, exc_info=True)
        if write_dir is None:
            with _LOCK:
                _MEM_CACHE[sc] = (sig, payload)
    return _project_format(payload, fmt)
