"""Descriptive PremierDraft pick insights for a new / pick-only set (and full sets with pick files).

Works in two clean stages for a pick-only set (plus seamlessly on sets with a full model):
  1. `picks_only` (`has_model=False`, `has_picks=True`):
     Streams registered 17Lands PremierDraft pick file(s) and computes purely descriptive pick statistics without
     needing any model: takes, seen, ATA (1-based mean pick position), overall taken-when-seen (TWS), bucketed TWS
     (picks 1-5, 6-9, 10-14), and wheel probability (`min(1.0, seen_at_pick_9 / seen_at_pick_1)`).
  2. `provisional_model` (`has_model=True`, `provisional=True`, e.g. TRK):
     Pairs those pick statistics with the provisional model's card values (`beta_bo1 * 24.75`, `se_bo1 * 24.75`,
     `exposure_bo1` from `model/cards.parquet` and odd/even bootstrap re-draws from `model/draws.npz` when present),
     fits a within-rarity decreasing isotonic curve (PAV, `rare+mythic` merged) of value on ATA, and flags cards
     clearly drafted later (`"later"`) or earlier (`"earlier"`) than their provisional values suggest.
  3. `full_model` (`has_model=True`, `provisional=False`):
     Same computation labelled with model values.

Cached per set in `sets/<SET>/cache/draft_provisional.json` (zero absolute paths; portable in ready-made bundles).
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import polars as pl

from sealed_lab import config, draft_stats as DS, provisional
from sealed_lab.ingest import scryfall as sf

log = logging.getLogger(__name__)

INSIGHTS_VERSION = 3
CACHE_NAME = "draft_provisional.json"
PP = DS.PP                      # percentage points per logit at a 55% deck (same scale as draft_sleepers.py)
MIN_EXPOSURE = DS.MIN_EXPO      # deck-game exposure floor for value-vs-pick flags (shared with draft_stats)
MIN_TAKES = DS.MIN_TAKES        # minimum draft picks taken for curve eligibility & flags (shared with draft_stats)
MIN_GAP_PP = DS.MIN_RESID_PP    # minimum residual magnitude (pp) to flag a card (shared with draft_stats)
MIN_Z = DS.MIN_Z                # minimum |z| to flag a card (shared with draft_stats)
MIN_GROUP_CARDS = DS.MIN_GROUP_ELIG  # minimum eligible cards in a rarity group to fit isotonic PAV curve
N_BOOT = DS.N_BOOT              # card-bootstrap replicates for PAV curve sampling uncertainty
RARITY_GROUPS = DS.RARITY_GROUPS

BANNER_PICKS_ONLY = (
    "Pick statistics from 17Lands PremierDraft picks (no model calculated yet — calculate the provisional model "
    "on the Sets tab to add provisional card values and value-vs-pick flags)."
)
BANNER_PROVISIONAL_MODEL = (
    "Provisional values — built from 17Lands pick data only (no game results yet). Card values are rougher than "
    "full-game models; flags compare provisional values against within-rarity expected value at each card's ATA."
)
BANNER_FULL_MODEL = (
    "Draft pick statistics from 17Lands PremierDraft picks paired with model card values and within-rarity "
    "expected value at each card's ATA."
)


# ---------------------------------------------------------------------------------------------
# pure statistical helpers
# ---------------------------------------------------------------------------------------------

def normalize_header_card(col: str) -> str:
    """Extract the card name from a `pack_card_<name>` header, unescaping doubled CSV quotes (`""` -> `"`)."""
    if col.startswith("pack_card_"):
        col = col[len("pack_card_"):]
    return col.replace('""', '"')


pav_decreasing = DS.pav_decreasing


def curve_fit_boot(
    x: np.ndarray,
    y: np.ndarray,
    se: np.ndarray,
    x_eval: np.ndarray | None = None,
    *,
    seed: int = 0,
    n_boot: int = N_BOOT,
) -> tuple[object, np.ndarray, np.ndarray]:
    """Fit weighted decreasing isotonic curve (weights `1 / se^2`) and estimate its card-bootstrap SD at `x_eval`."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    xa = x if x_eval is None else np.asarray(x_eval, dtype=float)
    w = 1.0 / np.maximum(se, 1e-4) ** 2
    f = pav_decreasing(x, y, w)
    base = f(xa)
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = np.empty((n_boot, len(xa)), dtype=float)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        if len(np.unique(x[ix])) < 3:
            draws[b] = base
        else:
            draws[b] = pav_decreasing(x[ix], y[ix], w[ix])(xa)
    return f, base, draws.std(axis=0)


def _r(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


# ---------------------------------------------------------------------------------------------
# pick-file streaming (one pass per file)
# ---------------------------------------------------------------------------------------------

def stream_pick_files(paths: list[Path]) -> dict:
    """Stream PremierDraft pick CSV / `.csv.gz` files and aggregate per-(card, pick_number) takes and pack appearances."""
    takes_by_card: dict[str, dict[int, int]] = {}
    seen_by_card: dict[str, dict[int, int]] = {}
    n_picks = 0
    n_drafts = 0
    d_min: str | None = None
    d_max: str | None = None

    for path in paths:
        hdr = pl.read_csv(path, n_rows=0, infer_schema_length=0).columns
        if "pick" not in hdr or "pick_number" not in hdr:
            raise ValueError(f"{path.name}: missing required 'pick' or 'pick_number' columns")
        pc = [c for c in hdr if c.startswith("pack_card_")]
        pc_names = [normalize_header_card(c) for c in pc]
        ov = {c: pl.Float32 for c in pc}
        sel = ["pick", "pick_number"]
        has_draft_id = "draft_id" in hdr
        has_draft_time = "draft_time" in hdr
        if has_draft_id:
            sel.append("draft_id")
        if has_draft_time:
            sel.append("draft_time")
        sel += pc

        lf = (
            pl.scan_csv(path, infer_schema_length=0, schema_overrides=ov, low_memory=False)
            .select(sel)
            .with_columns(pl.col("pick_number").cast(pl.Int32, strict=False))
        )
        takes_lf = (
            lf.filter(pl.col("pick").is_not_null() & pl.col("pick_number").is_not_null())
            .group_by("pick", "pick_number")
            .len()
        )
        sees_exprs = [(pl.col(c) > 0).sum().cast(pl.Int64).alias(f"__pc_{i}") for i, c in enumerate(pc)]
        sees_exprs.append(pl.len().cast(pl.Int64).alias("__rows"))
        sees_lf = lf.filter(pl.col("pick_number").is_not_null()).group_by("pick_number").agg(sees_exprs)

        meta_exprs = [pl.len().cast(pl.Int64).alias("__rows")]
        if has_draft_id:
            meta_exprs.append(pl.col("draft_id").n_unique().cast(pl.Int64).alias("__drafts"))
        if has_draft_time:
            meta_exprs += [
                pl.col("draft_time").str.slice(0, 10).min().alias("__dmin"),
                pl.col("draft_time").str.slice(0, 10).max().alias("__dmax"),
            ]
        meta_lf = lf.select(meta_exprs)

        takes_df, sees_df, meta_df = pl.collect_all([takes_lf, sees_lf, meta_lf])

        if meta_df.height:
            row = meta_df.row(0, named=True)
            n_picks += int(row.get("__rows") or 0)
            n_drafts += int(row.get("__drafts") or 0)
            if row.get("__dmin"):
                s = str(row["__dmin"])
                d_min = s if d_min is None or s < d_min else d_min
            if row.get("__dmax"):
                s = str(row["__dmax"])
                d_max = s if d_max is None or s > d_max else d_max

        for r in takes_df.iter_rows(named=True):
            nm = str(r["pick"]).replace('""', '"')
            pn = int(r["pick_number"])
            cnt = int(r["len"])
            d = takes_by_card.setdefault(nm, {})
            d[pn] = d.get(pn, 0) + cnt

        for r in sees_df.iter_rows(named=True):
            pn = int(r["pick_number"])
            for i, nm in enumerate(pc_names):
                cnt = int(r.get(f"__pc_{i}") or 0)
                if cnt > 0:
                    d = seen_by_card.setdefault(nm, {})
                    d[pn] = d.get(pn, 0) + cnt

    return dict(
        takes_by_card=takes_by_card,
        seen_by_card=seen_by_card,
        n_picks=n_picks,
        n_drafts=n_drafts,
        date_from=d_min or "",
        date_to=d_max or "",
    )


# ---------------------------------------------------------------------------------------------
# card metadata & model values (strictly read-only)
# ---------------------------------------------------------------------------------------------

def _extract_sf_colors(o: dict) -> str:
    cols = o.get("colors")
    if cols is None and o.get("card_faces"):
        bag: set[str] = set()
        for f in o["card_faces"]:
            bag.update(f.get("colors") or [])
        cols = list(bag)
    return "".join(c for c in "WUBRG" if c in (cols or []))


def _load_card_metadata(set_code: str) -> tuple[dict[str, dict], dict[str, str], int]:
    """Load local card metadata without network calls: `model/cards.parquet` -> `corpus/cards.parquet` -> `cache/scryfall.json`.

    Returns `(meta_by_canonical_name, alias_to_canonical_name, meta_count)`.
    """
    sc = set_code.upper()
    meta_by_name: dict[str, dict] = {}
    alias: dict[str, str] = {}

    for pq in (config.model_dir(sc) / "cards.parquet", config.corpus_dir(sc) / "cards.parquet"):
        if pq.exists():
            try:
                df = pl.read_parquet(pq)
                for r in df.iter_rows(named=True):
                    nm = str(r["name"])
                    front_nm = str(r.get("front_name") or "")
                    is_basic = bool(r.get("is_basic")) or (nm in config.BASICS)
                    mv = r.get("mana_value")
                    meta_by_name[nm] = dict(
                        card_id=int(r["card_id"]) if r.get("card_id") is not None else None,
                        name=nm,
                        rarity=str(r.get("rarity") or "").lower(),
                        colors=str(r.get("colors") or ""),
                        mana_value=float(mv) if mv is not None and math.isfinite(float(mv)) else None,
                        is_basic=is_basic,
                    )
                    alias.setdefault(nm, nm)
                    alias.setdefault("~" + sf.fold(nm), nm)
                    if front_nm:
                        alias.setdefault(front_nm, nm)
                        alias.setdefault("~" + sf.fold(front_nm), nm)
                    fr = sf.front(nm)
                    if fr and fr != nm:
                        alias.setdefault(fr, nm)
                        alias.setdefault("~" + sf.fold(fr), nm)
                return meta_by_name, alias, len(meta_by_name)
            except Exception:  # noqa: BLE001
                log.debug("could not read %s for draft_provisional metadata", pq, exc_info=True)

    sf_path = sf.cache_path(sc)
    if sf_path.exists():
        try:
            cache = sf.load_cache(sc)
            cards = cache.get("cards") or []
            for o in cards:
                nm = str(o.get("name") or "")
                if not nm:
                    continue
                cmc = o.get("cmc")
                tl = str(o.get("type_line") or "")
                is_basic = nm in config.BASICS or "Basic Land" in tl
                meta_by_name[nm] = dict(
                    name=nm,
                    rarity=str(o.get("rarity") or "").lower(),
                    colors=_extract_sf_colors(o),
                    mana_value=float(cmc) if cmc is not None and math.isfinite(float(cmc)) else None,
                    is_basic=is_basic,
                )
                for cand in (nm, sf.front(nm), o.get("printed_name") or ""):
                    if cand:
                        alias.setdefault(cand, nm)
                        alias.setdefault("~" + sf.fold(cand), nm)
                for face in o.get("card_faces") or []:
                    for fc in (face.get("name") or "", face.get("printed_name") or ""):
                        if fc:
                            alias.setdefault(fc, nm)
                            alias.setdefault("~" + sf.fold(fc), nm)
            return meta_by_name, alias, len(meta_by_name)
        except Exception:  # noqa: BLE001
            log.debug("could not read scryfall cache for %s", sc, exc_info=True)

    return meta_by_name, alias, 0


def _resolve_name(raw: str, alias: dict[str, str]) -> str:
    if raw in alias:
        return alias[raw]
    fr = sf.front(raw)
    if fr in alias:
        return alias[fr]
    fk = "~" + sf.fold(raw)
    if fk in alias:
        return alias[fk]
    fk2 = "~" + sf.fold(fr)
    if fk2 in alias:
        return alias[fk2]
    return raw


def _load_model_state(set_code: str) -> dict:
    """Read model metadata, card values (`beta_bo1`, `se_bo1`, `exposure_bo1`), and odd/even bootstrap re-draws (read-only)."""
    sc = set_code.upper()
    mdir = config.model_dir(sc)
    meta_p = mdir / "meta.json"
    cards_p = mdir / "cards.parquet"
    if not meta_p.exists() or not cards_p.exists():
        return dict(has_model=False, provisional=False, built_at="", values={}, has_halves=False, val_fmt="")
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        df = pl.read_parquet(cards_p).sort("card_id")
    except Exception:  # noqa: BLE001
        log.debug("could not read model files for %s", sc, exc_info=True)
        return dict(has_model=False, provisional=False, built_at="", values={}, has_halves=False, val_fmt="")

    val_fmt = "bo1" if "beta_bo1" in df.columns else ("bo3" if "beta_bo3" in df.columns else "")
    if not val_fmt:
        return dict(has_model=False, provisional=False, built_at="", values={}, has_halves=False, val_fmt="")

    b_col, se_col, ex_col = f"beta_{val_fmt}", f"se_{val_fmt}", f"exposure_{val_fmt}"
    half_betas = DS.extract_draw_halves(sc, df, val_fmt)
    has_halves = bool(half_betas)

    values: dict[str, dict] = {}
    for r in df.iter_rows(named=True):
        nm = str(r["name"])
        beta = r.get(b_col)
        se = r.get(se_col)
        expo = r.get(ex_col)
        if beta is None or not math.isfinite(float(beta)):
            continue
        se_val = float(se) * PP if se is not None and math.isfinite(float(se)) else None
        ex_val = float(expo) if expo is not None and math.isfinite(float(expo)) else 0.0
        hb = half_betas.get(nm) if half_betas else None
        entry = dict(
            value_pp=round(float(beta) * PP, 4),
            se_pp=round(se_val, 4) if se_val is not None else None,
            exposure=round(ex_val, 1),
            v_even_pp=float(hb[0]) if hb is not None else None,
            v_odd_pp=float(hb[1]) if hb is not None else None,
        )
        values[nm] = entry

    return dict(
        has_model=True,
        provisional=provisional.is_provisional_meta(meta),
        built_at=str(meta.get("built_at") or ""),
        values=values,
        half_betas=half_betas,
        has_halves=has_halves,
        val_fmt=val_fmt,
    )


# ---------------------------------------------------------------------------------------------
# assembling the full insights payload
# ---------------------------------------------------------------------------------------------

def build_insights(
    set_code: str,
    pick_agg: dict,
    meta_by_name: dict[str, dict],
    alias: dict[str, str],
    model_state: dict,
    *,
    sleepers_doc: dict | None = None,
    min_exposure: float = MIN_EXPOSURE,
    min_takes: int = MIN_TAKES,
    min_gap_pp: float = MIN_GAP_PP,
    min_group_cards: int = MIN_GROUP_CARDS,
    n_boot: int = N_BOOT,
) -> dict:
    """Combine streamed pick statistics with optional card metadata and model values into a JSON-serializable dict."""
    sc = set_code.upper()
    takes_canon: dict[str, dict[int, int]] = {}
    seen_canon: dict[str, dict[int, int]] = {}

    for raw_nm, by_pn in pick_agg["takes_by_card"].items():
        nm = _resolve_name(raw_nm, alias)
        dst = takes_canon.setdefault(nm, {})
        for pn, cnt in by_pn.items():
            dst[pn] = dst.get(pn, 0) + cnt

    for raw_nm, by_pn in pick_agg["seen_by_card"].items():
        nm = _resolve_name(raw_nm, alias)
        dst = seen_canon.setdefault(nm, {})
        for pn, cnt in by_pn.items():
            dst[pn] = dst.get(pn, 0) + cnt

    all_names = sorted(set(takes_canon) | set(seen_canon))
    has_model = bool(model_state.get("has_model"))
    is_prov_model = bool(model_state.get("provisional"))
    model_vals: dict[str, dict] = model_state.get("values") or {}
    has_halves = bool(model_state.get("has_halves"))

    rows: list[dict] = []
    for nm in all_names:
        md = meta_by_name.get(nm) or {}
        if md.get("is_basic") or nm in config.BASICS:
            continue
        tb = takes_canon.get(nm) or {}
        sb = seen_canon.get(nm) or {}
        takes = int(sum(tb.values()))
        seen = int(sum(sb.values()))
        if takes == 0 and seen == 0:
            continue
        ata = (sum((pn + 1) * cnt for pn, cnt in tb.items()) / float(takes)) if takes > 0 else None
        tws = min(1.0, float(takes) / float(seen)) if seen > 0 else None

        def _bucket(lo: int, hi: int | None) -> float | None:
            tk = sum(cnt for pn, cnt in tb.items() if pn >= lo and (hi is None or pn <= hi))
            sn = sum(cnt for pn, cnt in sb.items() if pn >= lo and (hi is None or pn <= hi))
            return min(1.0, float(tk) / float(sn)) if sn > 0 else None

        n_opened = int(sb.get(0, 0))
        n_wheeled = int(sb.get(8, 0))
        wheel_prob = min(1.0, float(n_wheeled) / float(n_opened)) if n_opened > 0 else None

        mv = model_vals.get(nm) if has_model else None
        rows.append(
            dict(
                card_id=md.get("card_id"),
                name=nm,
                rarity=str(md.get("rarity") or ""),
                colors=str(md.get("colors") or ""),
                mana_value=_r(md.get("mana_value"), 2),
                takes=takes,
                seen=seen,
                ata=_r(ata, 4),
                tws=_r(tws, 4),
                tws_p1_5=_r(_bucket(0, 4), 4),
                tws_p6_9=_r(_bucket(5, 8), 4),
                tws_p10_14=_r(_bucket(9, None), 4),
                wheel_prob=_r(wheel_prob, 4),
                n_opened=n_opened,
                n_wheeled=n_wheeled,
                value_pp=_r(mv["value_pp"], 4) if mv else None,
                se_pp=_r(mv["se_pp"], 4) if mv else None,
                exposure=_r(mv["exposure"], 1) if mv else None,
                expected_pp=None,
                resid_pp=None,
                gap_ci_lo=None,
                gap_ci_hi=None,
                pick_flag="",
            )
        )

    # Stage 2 / 3: within-rarity decreasing isotonic curve of value_pp on ATA + value-vs-pick flags
    # Delegates to the shared core `draft_stats.compute_isotonic_flags` so both modules agree identically.
    if has_model and rows:
        half_betas: dict[str, tuple[float, float]] | None = model_state.get("half_betas")
        if half_betas is None and has_halves:
            hb_map: dict[str, tuple[float, float]] = {}
            for nm, mv in model_vals.items():
                if mv.get("v_even_pp") is not None and mv.get("v_odd_pp") is not None:
                    hb_map[nm] = (float(mv["v_even_pp"]), float(mv["v_odd_pp"]))
            half_betas = hb_map or None
        flagged = DS.compute_isotonic_flags(
            rows,
            model_vals,
            half_betas=half_betas,
            min_takes=min_takes,
            min_expo=min_exposure,
            min_resid_pp=min_gap_pp,
            min_z=MIN_Z,
            min_group_elig=min_group_cards,
            n_boot=n_boot,
            seed=1,
        )
        val_fmt = str(model_state.get("val_fmt") or "bo1")
        if sleepers_doc is not None:
            DS._apply_sleepers_override(flagged, rows, sleepers_doc, val_fmt)
        for r in rows:
            fg = flagged.get(r["name"])
            if fg is None:
                continue
            r["expected_pp"] = _r(fg.get("expected_pp"), 3)
            r["resid_pp"] = _r(fg.get("resid_pp"), 3)
            r["gap_ci_lo"] = _r(fg.get("gap_ci_lo"), 3)
            r["gap_ci_hi"] = _r(fg.get("gap_ci_hi"), 3)
            r["pick_flag"] = str(fg.get("pick_flag") or "")

    rows.sort(key=lambda r: (r["ata"] is None, r["ata"] if r["ata"] is not None else 99.0, r["name"]))

    if not has_model:
        mode = "picks_only"
        values_available = False
        prov_flag = True
        value_label = ""
        banner = BANNER_PICKS_ONLY
    elif is_prov_model:
        mode = "provisional_model"
        values_available = True
        prov_flag = True
        value_label = "Provisional values"
        banner = BANNER_PROVISIONAL_MODEL
    else:
        mode = "full_model"
        values_available = True
        prov_flag = False
        value_label = "Model values"
        banner = BANNER_FULL_MODEL

    n_later = sum(1 for r in rows if r["pick_flag"] == "later")
    n_earlier = sum(1 for r in rows if r["pick_flag"] == "earlier")

    return dict(
        version=INSIGHTS_VERSION,
        available=bool(rows),
        set_code=sc,
        mode=mode,
        values_available=values_available,
        provisional=prov_flag,
        value_label=value_label,
        banner=banner,
        reason="" if rows else f"No PremierDraft pick data found for {sc}.",
        built_at=str(model_state.get("built_at") or ""),
        n_picks=int(pick_agg["n_picks"]),
        n_drafts=int(pick_agg["n_drafts"]),
        n_cards=len(rows),
        n_flagged_later=n_later,
        n_flagged_earlier=n_earlier,
        date_from=str(pick_agg.get("date_from") or ""),
        date_to=str(pick_agg.get("date_to") or ""),
        min_exposure=float(min_exposure),
        min_takes=int(min_takes),
        min_gap_pp=float(min_gap_pp),
        cards=rows,
    )


# ---------------------------------------------------------------------------------------------
# caching & public entry point
# ---------------------------------------------------------------------------------------------

def cache_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / CACHE_NAME


def _signature(pfiles: list, model_state: dict, meta_count: int, sleepers_stamp: str = "") -> str:
    return json.dumps([
        INSIGHTS_VERSION,
        sorted(f.fingerprint for f in pfiles),
        str(model_state.get("built_at") or ""),
        bool(model_state.get("has_model")),
        bool(model_state.get("provisional")),
        int(meta_count),
        str(sleepers_stamp or ""),
    ])


def _read_cache(path: Path, expected_sig: str | None) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("version") != INSIGHTS_VERSION:
        return None
    if expected_sig is not None and d.get("signature") != expected_sig:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def draft_provisional_insights(
    set_code: str,
    *,
    refresh: bool = False,
    write_dir: Path | None = None,
    sleepers_dir: Path | None = None,
    read_only: bool = False,
    min_exposure: float = MIN_EXPOSURE,
    min_takes: int = MIN_TAKES,
    min_gap_pp: float = MIN_GAP_PP,
    min_group_cards: int = MIN_GROUP_CARDS,
    n_boot: int = N_BOOT,
) -> dict:
    """Return provisional Draft insights for `set_code` (Stage 1 picks-only, Stage 2 provisional model, or Stage 3 full model).

    Never requires a calculated model if a PremierDraft pick file exists. Serves a precomputed bundled cache cleanly
    when no local pick files are present on disk. Never writes to disk when `read_only=True`.
    """
    sc = set_code.upper()
    cpath = (Path(write_dir) / CACHE_NAME) if write_dir is not None else cache_path(sc)
    model_state = _load_model_state(sc)
    pfiles = provisional.pick_files(sc)
    existing = [f for f in pfiles if Path(f.path).exists()]
    default_params = (
        min_exposure == MIN_EXPOSURE
        and min_takes == MIN_TAKES
        and min_gap_pp == MIN_GAP_PP
        and min_group_cards == MIN_GROUP_CARDS
        and n_boot == N_BOOT
    )

    # Bundled ready-made set without local pick files: serve precomputed cache if present
    if not existing:
        if not refresh and write_dir is None:
            hit = _read_cache(cpath, expected_sig=None)
            if hit is not None and hit.get("set_code") == sc and hit.get("available"):
                return hit
        return dict(
            version=INSIGHTS_VERSION,
            available=False,
            set_code=sc,
            mode="unavailable",
            values_available=False,
            provisional=bool(model_state.get("provisional") or not model_state.get("has_model")),
            value_label="",
            banner="",
            reason=f"No PremierDraft pick file is available for {sc}.",
            built_at=str(model_state.get("built_at") or ""),
            n_picks=0,
            n_drafts=0,
            n_cards=0,
            n_flagged_later=0,
            n_flagged_earlier=0,
            date_from="",
            date_to="",
            min_exposure=float(min_exposure),
            min_takes=int(min_takes),
            min_gap_pp=float(min_gap_pp),
            cards=[],
        )

    meta_by_name, alias, meta_count = _load_card_metadata(sc)
    if sleepers_dir is not None:
        sleepers_doc, sleepers_stamp = DS._read_sleepers_file(Path(sleepers_dir))
    elif write_dir is not None:
        # Never fall back to app-home sleepers when building a bundle into write_dir
        sleepers_doc, sleepers_stamp = DS._read_sleepers_file(Path(write_dir).parent / "model")
    else:
        sleepers_doc, sleepers_stamp = DS._read_sleepers_file(config.model_dir(sc))
    sig = _signature(existing, model_state, meta_count, sleepers_stamp)

    if not refresh and write_dir is None and default_params:
        hit = _read_cache(cpath, expected_sig=sig)
        if hit is not None:
            return hit

    pick_agg = stream_pick_files([Path(f.path) for f in existing])
    out = build_insights(
        sc,
        pick_agg,
        meta_by_name,
        alias,
        model_state,
        sleepers_doc=sleepers_doc,
        min_exposure=min_exposure,
        min_takes=min_takes,
        min_gap_pp=min_gap_pp,
        min_group_cards=min_group_cards,
        n_boot=n_boot,
    )
    out["signature"] = sig

    if not read_only and default_params:
        try:
            _write_cache(cpath, out)
        except OSError:
            log.debug("could not write draft_provisional cache for %s", sc, exc_info=True)
    return out
