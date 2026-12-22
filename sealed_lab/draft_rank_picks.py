"""Purely descriptive Diamond+ vs Bronze–Gold picking patterns from 17Lands PremierDraft pick files.

Measures how often Diamond–Mythic ("D+") drafters take a card when it appears in the pack compared with
Bronze–Gold ("low") drafters, using a Mantel-Haenszel odds ratio stratified by
`calendar_week x pack_number x pick_band` so format timing and shifting consensus are held fixed.

Scientific caveat (established in `docs/draft_insights/RESULT.md`):
    Diamond+ picking differences describe how higher-rank players draft, NOT which cards are undervalued:
    across 5 sets, Diamond+ preference had near-zero correlation (+0.04) with unexplained card value.

Purely descriptive: never modifies any model, card value, or deck builder choice.
Cached per set at `sets/<SET>/cache/draft_rank_picks.json` (keyed by pick-file fingerprints and model
`built_at`; zero absolute paths so ready-made set bundles remain portable).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import zlib
from pathlib import Path

import numpy as np
import polars as pl

from sealed_lab import config
from sealed_lab.ingest import detect, registry

log = logging.getLogger(__name__)

RANK_PICKS_VERSION = 1
CACHE_FILENAME = "draft_rank_picks.json"
EVENT = "PremierDraft"

RANK_GRP = {
    "bronze": 0,
    "silver": 0,
    "gold": 0,
    "platinum": 1,
    "diamond": 2,
    "mythic": 2,
}
RG_NAMES = ("low", "plat", "dp")
BANDS = np.array([0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6], dtype=np.int64)
NB = 7
N_PACKS = 3
COLORS = "WUBRG"

MIN_SEEN = 300
TOP_N = 15
MIN_REPLICATED_LOG_OR = 0.15
MIN_REPLICATED_Z = 2.0

DISCLAIMER = (
    "Diamond+ picking differences describe how higher-rank players draft, NOT which cards are undervalued: "
    "across 5 sets, Diamond+ preference had near-zero correlation (+0.04) with unexplained card value."
)

_REQUIRED_META = ("draft_id", "draft_time", "rank", "pack_number", "pick_number", "pick")
_OPTIONAL_META = ("pick_maindeck_rate",)
_REMOVAL_RE = re.compile(
    r"destroy target|exile target|deals? (\d+|x) damage to (any target|target|each)|fights? |"
    r"gets? -\d+/-\d+|-x/-x|deals damage equal|return target [^.]* to (its|their) owner's hand|"
    r"sacrifices? (a|an) "
)
_FIXING_RE = re.compile(r"search your library for (a|up to \w+) (basic )?land|any color|basic land card")


# ------------------------------------------------------------------------------------------------------ pure stats
def draft_half(draft_id: str) -> int:
    """Deterministic split-half assignment (0 or 1) from a draft's ID."""
    return zlib.crc32(draft_id.encode("utf-8")) & 1


def mantel_haenszel(
    a1: np.ndarray,
    n1: np.ndarray,
    a0: np.ndarray,
    n0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mantel-Haenszel log-OR and Robins-Breslow-Greenland SE for group A (`a1` of `n1`) vs B (`a0` of `n0`)
    over strata (last axis).

    Only strata where both groups have at least one observation (`n1 > 0` and `n0 > 0`) contribute.
    Returns `(log_or, se, n1_used, n0_used)`.
    """
    a1 = np.asarray(a1, dtype=np.float64)
    n1 = np.asarray(n1, dtype=np.float64)
    a0 = np.asarray(a0, dtype=np.float64)
    n0 = np.asarray(n0, dtype=np.float64)
    N = n1 + n0
    use = (n1 > 0) & (n0 > 0)
    Nn = np.where(use, N, 1.0)
    a, b, c, d = a1, n1 - a1, a0, n0 - a0
    P = (a + d) / Nn
    Q = (b + c) / Nn
    Rr = np.where(use, a * d / Nn, 0.0)
    Ss = np.where(use, b * c / Nn, 0.0)
    R = Rr.sum(-1)
    Sx = Ss.sum(-1)
    with np.errstate(all="ignore"):
        lor = np.log(R / Sx)
        var = (
            (P * Rr).sum(-1) / (2.0 * R ** 2)
            + (P * Ss + Q * Rr).sum(-1) / (2.0 * R * Sx)
            + (Q * Ss).sum(-1) / (2.0 * Sx ** 2)
        )
        se = np.sqrt(var)
    return lor, se, (n1 * use).sum(-1), (n0 * use).sum(-1)


def dl_mean(y: np.ndarray, se: np.ndarray) -> dict:
    """DerSimonian-Laird random-effects mean and 95% CI on log-ORs."""
    y = np.asarray(y, dtype=np.float64)
    v = np.asarray(se, dtype=np.float64) ** 2
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    if len(y) < 3:
        return dict(mean=None, lo=None, hi=None, or_mean=None, n=int(len(y)))
    w = 1.0 / v
    w_sum = float(w.sum())
    fe = float((w * y).sum() / w_sum)
    Q = float((w * (y - fe) ** 2).sum())
    denom = w_sum - float((w ** 2).sum()) / w_sum
    tau2 = max(0.0, (Q - (len(y) - 1)) / denom) if denom > 0 else 0.0
    w2 = 1.0 / (v + tau2)
    m = float((w2 * y).sum() / w2.sum())
    se_m = math.sqrt(1.0 / float(w2.sum()))
    lo, hi = m - 1.96 * se_m, m + 1.96 * se_m
    return dict(
        mean=round(m, 4),
        lo=round(lo, 4),
        hi=round(hi, 4),
        or_mean=round(math.exp(m), 3),
        n=int(len(y)),
    )


def split_half_inflation(
    lor0: np.ndarray,
    se0: np.ndarray,
    n1_0: np.ndarray,
    lor1: np.ndarray,
    se1: np.ndarray,
    n1_1: np.ndarray,
    n1_full: np.ndarray,
    n0_full: np.ndarray,
    *,
    min_seen: int = MIN_SEEN,
) -> tuple[float, int]:
    """Empirical SE inflation factor estimated from the z-scores of split-half log-OR differences."""
    min_half = max(1, min_seen // 3)
    with np.errstate(all="ignore"):
        zz = (lor0 - lor1) / np.sqrt(se0 ** 2 + se1 ** 2)
    ok = (
        np.isfinite(zz)
        & (n1_full >= min_seen)
        & (n0_full >= min_seen)
        & (n1_0 >= min_half)
        & (n1_1 >= min_half)
    )
    n_ok = int(ok.sum())
    if n_ok <= 10:
        return float("nan"), n_ok
    return float(np.sqrt(np.var(zz[ok]))), n_ok


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4:
        return float("nan")
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


# ------------------------------------------------------------------------------------------------------ metadata helpers
def _card_lookup(cards: pl.DataFrame | None) -> dict[str, dict]:
    """Map card full name / front_name -> row dict."""
    if cards is None or cards.height == 0:
        return {}
    by_name: dict[str, dict] = {}
    has_front = "front_name" in cards.columns
    for r in cards.iter_rows(named=True):
        nm = r.get("name")
        if nm:
            by_name.setdefault(str(nm), r)
            if " // " in str(nm):
                by_name.setdefault(str(nm).split(" // ")[0].strip(), r)
        if has_front and r.get("front_name"):
            by_name.setdefault(str(r["front_name"]), r)
    return by_name


def category_flags(cards: pl.DataFrame | None, names: list[str]) -> dict[str, np.ndarray]:
    """Rough card-type flags aligned with `names` (handles missing optional columns gracefully)."""
    keys = (
        "creature",
        "cheap_creature_mv<=2",
        "mid_creature_mv3-4",
        "big_creature_mv>=5",
        "noncreature_spell",
        "land",
        "removal_rough",
        "fixing_rough",
        "rare_or_mythic",
        "common",
        "multicolor",
        "colorless_nonland",
    )
    fl = {k: np.zeros(len(names), dtype=bool) for k in keys}
    if cards is None or cards.height == 0:
        return fl
    by_name = _card_lookup(cards)
    for k, n in enumerate(names):
        r = by_name.get(n)
        if r is None:
            continue
        txt = str(r.get("oracle_text") or "").lower()
        mv = float(r.get("mana_value") or 0.0)
        land = bool(r.get("is_land"))
        basic = bool(r.get("is_basic"))
        cre = bool(r.get("is_creature"))
        cols = str(r.get("colors") or "")
        rar = str(r.get("rarity") or "").lower()
        fl["land"][k] = land and not basic
        fl["creature"][k] = cre
        if not land:
            if txt and _REMOVAL_RE.search(txt) and "target" in txt:
                fl["removal_rough"][k] = True
            if cre:
                fl["cheap_creature_mv<=2"][k] = mv <= 2
                fl["mid_creature_mv3-4"][k] = 3 <= mv <= 4
                fl["big_creature_mv>=5"][k] = mv >= 5
            else:
                fl["noncreature_spell"][k] = True
            fl["multicolor"][k] = len(cols) >= 2
            fl["colorless_nonland"][k] = not cols
            if txt and _FIXING_RE.search(txt):
                fl["fixing_rough"][k] = True
        else:
            prod = str(r.get("produces") or "")
            fl["fixing_rough"][k] = (not basic) and len(prod) >= 2
        fl["rare_or_mythic"][k] = rar in ("rare", "mythic")
        fl["common"][k] = rar == "common"
    return fl


# ------------------------------------------------------------------------------------------------------ streaming CSV
def _parse_header_line(raw_line: bytes) -> list[str]:
    """Parse one CSV header line using Python's `csv.reader`, unescaping embedded quotes (`""` -> `"`)."""
    text = raw_line.decode("utf-8-sig").rstrip("\r\n")
    rows = list(csv.reader([text]))
    return rows[0] if rows else []


def _read_header(path: Path) -> tuple[bytes, list[str], list[str]]:
    """Read the raw header line (BOM stripped), its RFC-4180 parsed column names (`""` -> `"`), and Polars' column names."""
    with detect.open_binary(path) as stream:
        raw = stream.readline()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    csv_cols = _parse_header_line(raw)
    pl_cols = pl.read_csv(io.BytesIO(raw.rstrip(b"\r\n") + b"\n"), infer_schema_length=0).columns
    if len(pl_cols) != len(csv_cols):
        pl_cols = list(csv_cols)
    return raw, csv_cols, pl_cols


def _iter_csv_chunks(
    path: Path,
    columns: list[str],
    schema_overrides: dict,
    *,
    chunk_bytes: int = 24 << 20,
    max_rows: int | None = None,
):
    """Stream a `.csv` or `.csv.gz` pick file directly in binary chunks without decompressing to disk."""
    n_yielded = 0
    with detect.open_binary(path) as stream:
        head = stream.readline()
        if not head:
            return
        if head.startswith(b"\xef\xbb\xbf"):
            head = head[3:]
        if not head.endswith(b"\n"):
            head += b"\n"
        rest = b""
        while True:
            buf = stream.read(chunk_bytes)
            if not buf:
                if rest.strip():
                    df = pl.read_csv(
                        io.BytesIO(head + rest),
                        columns=columns,
                        schema_overrides=schema_overrides,
                        infer_schema_length=0,
                    )
                    if max_rows is not None and n_yielded + df.height > max_rows:
                        df = df.head(max_rows - n_yielded)
                    if df.height:
                        yield df
                return
            buf = rest + buf
            cut = buf.rfind(b"\n")
            if cut < 0:
                rest = buf
                continue
            rest = buf[cut + 1:]
            df = pl.read_csv(
                io.BytesIO(head + buf[: cut + 1]),
                columns=columns,
                schema_overrides=schema_overrides,
                infer_schema_length=0,
            )
            if max_rows is not None and n_yielded + df.height > max_rows:
                df = df.head(max_rows - n_yielded)
                if df.height:
                    yield df
                return
            if df.height:
                n_yielded += df.height
                yield df


def accumulate_pick_files(
    paths: list[Path],
    cards: pl.DataFrame | None = None,
    *,
    chunk_bytes: int = 24 << 20,
    max_rows: int | None = None,
) -> dict:
    """Stream one or more PremierDraft pick files and accumulate stratified seen/taken counts, ATA sums,
    and per-draft color counts.

    Handles `.csv` and `.csv.gz` directly without temp decompression, and properly unescapes embedded
    quotes (`""` -> `"`) in `pack_card_*` headers.
    """
    file_headers: list[tuple[Path, list[str], list[str], list[str]]] = []
    all_names_seen: dict[str, int] = {}
    names: list[str] = []

    for p in paths:
        _raw_head, csv_hdr, pl_hdr = _read_header(Path(p))
        missing_req = [c for c in _REQUIRED_META if c not in csv_hdr]
        if missing_req:
            return dict(
                ok=False,
                reason=f"Pick file {Path(p).name} is missing required column(s): {', '.join(missing_req)}.",
            )
        pcols_pl: list[str] = []
        pcol_names: list[str] = []
        for c_csv, c_pl in zip(csv_hdr, pl_hdr):
            if c_csv.startswith("pack_card_") and len(c_csv) > len("pack_card_"):
                nm = c_csv[len("pack_card_"):]
                pcols_pl.append(c_pl)
                pcol_names.append(nm)
                if nm not in all_names_seen:
                    all_names_seen[nm] = len(names)
                    names.append(nm)
        if not pcols_pl:
            return dict(ok=False, reason=f"Pick file {Path(p).name} has no pack_card_* columns.")
        file_headers.append((Path(p), csv_hdr, pcols_pl, pcol_names))

    C = len(names)
    by_name = _card_lookup(cards)
    colmask = np.zeros((C, 5), dtype=np.int8)
    colorless = np.zeros(C, dtype=np.int8)
    for i, nm in enumerate(names):
        r = by_name.get(nm)
        if r is None:
            continue
        cols = str(r.get("colors") or "")
        for j, ch in enumerate(COLORS):
            colmask[i, j] = 1 if ch in cols else 0
        colorless[i] = 1 if not cols else 0

    # Dynamic week axis: starts at 16 weeks, doubles if a set spans longer
    w_cap = 16
    week_map: dict[int, int] = {}
    seen = np.zeros((C, 3, w_cap, N_PACKS, NB, 2), dtype=np.int64)
    taken = np.zeros((C, 3, w_cap, N_PACKS, NB, 2), dtype=np.int64)
    pos_sum = np.zeros((C, 3, w_cap), dtype=np.float64)
    pos_cnt = np.zeros((C, 3, w_cap), dtype=np.int64)

    def _grow_weeks(need: int) -> None:
        nonlocal w_cap, seen, taken, pos_sum, pos_cnt
        new_cap = w_cap
        while new_cap < need:
            new_cap *= 2
        s_new = np.zeros((C, 3, new_cap, N_PACKS, NB, 2), dtype=np.int64)
        s_new[:, :, :w_cap] = seen
        seen = s_new
        t_new = np.zeros((C, 3, new_cap, N_PACKS, NB, 2), dtype=np.int64)
        t_new[:, :, :w_cap] = taken
        taken = t_new
        ps_new = np.zeros((C, 3, new_cap), dtype=np.float64)
        ps_new[:, :, :w_cap] = pos_sum
        pos_sum = ps_new
        pc_new = np.zeros((C, 3, new_cap), dtype=np.int64)
        pc_new[:, :, :w_cap] = pos_cnt
        pos_cnt = pc_new
        w_cap = new_cap

    # Per-draft accumulators (grown dynamically)
    d_cap = 1 << 14
    d_rank = np.full(d_cap, -1, dtype=np.int8)
    d_week = np.full(d_cap, -1, dtype=np.int32)
    d_early = np.zeros((d_cap, 6), dtype=np.int32)
    d_nearly = np.zeros(d_cap, dtype=np.int32)
    d_deck = np.zeros((d_cap, 5), dtype=np.int32)
    d_ndeck = np.zeros(d_cap, dtype=np.int32)
    id2code: dict[str, int] = {}
    id2half: dict[str, int] = {}

    def _grow_drafts(need: int) -> None:
        nonlocal d_cap, d_rank, d_week, d_early, d_nearly, d_deck, d_ndeck
        ncap = max(d_cap * 2, need + 1)

        def grow(a: np.ndarray, fill: int) -> np.ndarray:
            out = np.full((ncap,) + a.shape[1:], fill, dtype=a.dtype)
            out[:d_cap] = a
            return out

        d_rank = grow(d_rank, -1)
        d_week = grow(d_week, -1)
        d_early = grow(d_early, 0)
        d_nearly = grow(d_nearly, 0)
        d_deck = grow(d_deck, 0)
        d_ndeck = grow(d_ndeck, 0)
        d_cap = ncap

    n_rows = 0
    n_norank = 0
    remaining = max_rows

    for p, hdr, pcols, pcol_names in file_headers:
        if remaining is not None and remaining <= 0:
            break
        has_mdr = "pick_maindeck_rate" in hdr
        meta_cols = list(_REQUIRED_META) + (["pick_maindeck_rate"] if has_mdr else [])
        so: dict = {c: pl.Float32 for c in pcols}
        so.update(
            {
                "draft_id": pl.String,
                "draft_time": pl.String,
                "rank": pl.String,
                "pack_number": pl.Float64,
                "pick_number": pl.Float64,
                "pick": pl.String,
            }
        )
        if has_mdr:
            so["pick_maindeck_rate"] = pl.Float64
        local_to_global = np.array([all_names_seen[nm] for nm in pcol_names], dtype=np.int64)
        same_order = len(pcols) == C and np.array_equal(local_to_global, np.arange(C, dtype=np.int64))

        for b in _iter_csv_chunks(p, meta_cols + pcols, so, chunk_bytes=chunk_bytes, max_rows=remaining):
            nb = b.height
            n_rows += nb
            if remaining is not None:
                remaining -= nb

            rg = (
                b["rank"]
                .fill_null("")
                .str.strip_chars()
                .str.to_lowercase()
                .replace_strict(RANK_GRP, default=-1, return_dtype=pl.Int8)
                .to_numpy()
                .astype(np.int64)
            )
            day_s = b["draft_time"].fill_null("").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).cast(pl.Int32)
            day_arr = day_s.fill_null(-999999).to_numpy().astype(np.int64)
            day_ok = day_arr != -999999

            pk_raw = b["pick_number"].fill_null(-1.0).to_numpy()
            pack_raw = b["pack_number"].fill_null(-1.0).to_numpy()
            pk = np.where(np.isfinite(pk_raw), pk_raw, -1.0).astype(np.int64)
            pack = np.where(np.isfinite(pack_raw), pack_raw, -1.0).astype(np.int64)

            pickidx = (
                b["pick"]
                .fill_null("")
                .replace_strict(all_names_seen, default=-1, return_dtype=pl.Int32)
                .to_numpy()
                .astype(np.int64)
            )

            # Map draft_id -> (dense code, crc32 half)
            ids_col = b["draft_id"].fill_null("")
            u_ids = ids_col.unique().to_list()
            loc_code: dict[str, int] = {}
            loc_half: dict[str, int] = {}
            for d in u_ids:
                c_id = id2code.get(d)
                if c_id is None:
                    c_id = len(id2code)
                    id2code[d] = c_id
                    id2half[d] = draft_half(d)
                loc_code[d] = c_id
                loc_half[d] = id2half[d]
            code = ids_col.replace_strict(loc_code, return_dtype=pl.Int64).to_numpy()
            half = ids_col.replace_strict(loc_half, return_dtype=pl.Int64).to_numpy()

            mxc = int(code.max()) + 1 if nb else 0
            if mxc > d_cap:
                _grow_drafts(mxc)

            # Map absolute week index -> dense week index
            wk_abs = day_arr // 7
            u_wks = np.unique(wk_abs[day_ok])
            for wa in u_wks.tolist():
                if wa not in week_map:
                    week_map[wa] = len(week_map)
            if len(week_map) > w_cap:
                _grow_weeks(len(week_map))
            wk_idx = np.full(nb, -1, dtype=np.int64)
            if day_ok.any():
                # Fast vectorized map using small lookup
                for wa in u_wks.tolist():
                    wk_idx[day_ok & (wk_abs == wa)] = week_map[wa]

            okr = rg >= 0
            n_norank += int((~okr).sum())
            valid = okr & day_ok & (pack >= 0) & (pack < N_PACKS) & (pk >= 0)
            if not valid.any():
                continue

            v_code = code[valid]
            d_rank[v_code] = rg[valid].astype(np.int8)
            d_week[v_code] = wk_idx[valid].astype(np.int32)

            band = BANDS[np.minimum(pk, len(BANDS) - 1)]
            # Stratum index into (w_cap, N_PACKS, NB)
            S_cur = w_cap * N_PACKS * NB
            stratum = (wk_idx * N_PACKS + pack) * NB + band

            # Seen / taken counts
            X = b.select(pcols).to_numpy()
            if not valid.all():
                X = X.copy()
                X[~valid] = 0
            r_idx, c_loc = np.nonzero(X > 0)
            del X
            if len(r_idx):
                c_idx = c_loc.astype(np.int64) if same_order else local_to_global[c_loc]
                base = ((c_idx * 3 + rg[r_idx]) * S_cur + stratum[r_idx]) * 2 + half[r_idx]
                tk = c_idx == pickidx[r_idx]
                seen += np.bincount(base, minlength=seen.size).reshape(seen.shape)
                if tk.any():
                    taken += np.bincount(base[tk], minlength=taken.size).reshape(taken.shape)

            # Within-pack 1-based ATA (1..14) by week & rank group
            m_pick = valid & (pickidx >= 0)
            if m_pick.any():
                pos = (pk[m_pick] + 1).astype(np.float64)
                li = (pickidx[m_pick] * 3 + rg[m_pick]) * w_cap + wk_idx[m_pick]
                pos_sum += np.bincount(li, weights=pos, minlength=pos_sum.size).reshape(pos_sum.shape)
                pos_cnt += np.bincount(li, minlength=pos_cnt.size).reshape(pos_cnt.shape)

                # Early-pick colors (P1p1-p5)
                if cards is not None and cards.height > 0:
                    e = m_pick & (pack == 0) & (pk < 5)
                    if e.any():
                        ci = pickidx[e]
                        ce = code[e]
                        for j in range(5):
                            np.add.at(d_early[:, j], ce, colmask[ci, j])
                        np.add.at(d_early[:, 5], ce, colorless[ci])
                        np.add.at(d_nearly, ce, 1)
                    if has_mdr:
                        mdr = b["pick_maindeck_rate"].fill_null(0.0).to_numpy()
                        dm = m_pick & (mdr >= 0.5)
                        if dm.any():
                            ci = pickidx[dm]
                            cd = code[dm]
                            for j in range(5):
                                np.add.at(d_deck[:, j], cd, colmask[ci, j])
                            np.add.at(d_ndeck, cd, 1)

    n_weeks = len(week_map)
    nd = len(id2code)
    if n_weeks == 0 or nd == 0:
        return dict(ok=False, reason="No valid ranked picks found in PremierDraft pick data.")

    # Trim dynamic week & draft axes
    seen = seen[:, :, :n_weeks].reshape(C, 3, n_weeks * N_PACKS * NB, 2)
    taken = taken[:, :, :n_weeks].reshape(C, 3, n_weeks * N_PACKS * NB, 2)
    pos_sum = pos_sum[:, :, :n_weeks]
    pos_cnt = pos_cnt[:, :, :n_weeks]

    return dict(
        ok=True,
        names=names,
        seen=seen,
        taken=taken,
        pos_sum=pos_sum,
        pos_cnt=pos_cnt,
        d_rank=d_rank[:nd],
        d_week=d_week[:nd],
        d_early=d_early[:nd],
        d_nearly=d_nearly[:nd],
        d_deck=d_deck[:nd],
        d_ndeck=d_ndeck[:nd],
        n_rows=n_rows,
        n_norank=n_norank,
        n_weeks=n_weeks,
    )


# ------------------------------------------------------------------------------------------------------ analysis
def _std_diff(
    values: np.ndarray,
    valid: np.ndarray,
    d_rank: np.ndarray,
    d_week: np.ndarray,
    gA: int,
    gB: int,
    n_weeks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Week-standardised difference (A minus B, weighted to A's week mix) on per-draft values."""
    K = values.shape[1]
    wA = np.array([((d_rank == gA) & valid & (d_week == w)).sum() for w in range(n_weeks)], dtype=float)
    wB = np.array([((d_rank == gB) & valid & (d_week == w)).sum() for w in range(n_weeks)], dtype=float)
    use = (wA >= 5) & (wB >= 5)
    if not use.any():
        return None
    wts = np.where(use, wA, 0.0)
    wts = wts / float(wts.sum())
    mA = np.zeros(K)
    mB = np.zeros(K)
    vA = np.zeros(K)
    vB = np.zeros(K)
    for w in np.where(use)[0]:
        for g, m_, v_ in ((gA, mA, vA), (gB, mB, vB)):
            sel = (d_rank == g) & valid & (d_week == w)
            vals = values[sel]
            m_ += wts[w] * vals.mean(0)
            v_ += (wts[w] ** 2) * vals.var(0, ddof=1) / float(sel.sum())
    return mA, mB, mA - mB, np.sqrt(vA + vB)


def _compute_group_summary(
    names: list[str],
    seen: np.ndarray,
    taken: np.ndarray,
    lor: np.ndarray,
    se_adj: np.ndarray,
    elig: np.ndarray,
    d_rank: np.ndarray,
    d_week: np.ndarray,
    d_early: np.ndarray,
    d_nearly: np.ndarray,
    d_deck: np.ndarray,
    d_ndeck: np.ndarray,
    n_weeks: int,
    cards: pl.DataFrame | None,
) -> dict:
    """Card-type, rarity, and color-preference summary (strictly descriptive)."""
    if cards is None or cards.height == 0:
        return {}
    by_name = _card_lookup(cards)
    fl = category_flags(cards, names)

    # Stratified pick-share difference (D+ vs low, standardised to D+ stratum mix)
    tk_dp = taken[:, 2].sum(-1)    # (C, S)
    tk_lo = taken[:, 0].sum(-1)
    tot_dp = tk_dp.sum(0).astype(float)
    tot_lo = tk_lo.sum(0).astype(float)
    use_s = (tot_dp > 20) & (tot_lo > 20)

    card_types: dict[str, dict] = {}
    if use_s.any():
        wts = np.where(use_s, tot_dp, 0.0)
        wts = wts / float(wts.sum())
        for fname, mask in fl.items():
            if not mask.any():
                continue
            pA = np.where(use_s, tk_dp[mask].sum(0) / np.maximum(tot_dp, 1.0), 0.0)
            pB = np.where(use_s, tk_lo[mask].sum(0) / np.maximum(tot_lo, 1.0), 0.0)
            vA = np.where(use_s, pA * (1.0 - pA) / np.maximum(tot_dp, 1.0), 0.0)
            vB = np.where(use_s, pB * (1.0 - pB) / np.maximum(tot_lo, 1.0), 0.0)
            sA = float((wts * pA).sum())
            sB = float((wts * pB).sum())
            se_sh = math.sqrt(float(((wts ** 2) * (vA + vB)).sum()))
            re_or = dl_mean(lor[elig & mask], se_adj[elig & mask])
            card_types[fname] = dict(
                dp_share=round(sA, 4),
                low_share=round(sB, 4),
                diff_share=round(sA - sB, 4),
                se_share=round(se_sh, 4),
                n_cards=int(mask.sum()),
                mean_log_or=re_or["mean"],
                mean_or=re_or["or_mean"],
                ci_log_or=[re_or["lo"], re_or["hi"]] if re_or["mean"] is not None else None,
            )

    # Rarity random-effects mean log-OR
    rar_arr = np.array([str((by_name.get(n) or {}).get("rarity") or "").lower() for n in names])
    rarities = {}
    for rn in ("common", "uncommon", "rare", "mythic"):
        sel = elig & (rar_arr == rn)
        if sel.any():
            rarities[rn] = dl_mean(lor[sel], se_adj[sel])

    # Color shares (P1p1-p5 and main deck)
    colors_out: dict[str, dict] = {}
    ve = d_nearly >= 4
    if ve.any():
        with np.errstate(all="ignore"):
            early_share = d_early.astype(float) / np.maximum(d_nearly, 1)[:, None]
        sd = _std_diff(early_share, ve, d_rank, d_week, 2, 0, n_weeks)
        if sd is not None:
            mA, mB, df, se_c = sd
            colors_out["early_picks"] = {
                c: dict(
                    dp=round(float(mA[j]), 4),
                    low=round(float(mB[j]), 4),
                    diff=round(float(df[j]), 4),
                    ci95=[round(float(df[j] - 1.96 * se_c[j]), 4), round(float(df[j] + 1.96 * se_c[j]), 4)],
                )
                for j, c in enumerate(list(COLORS) + ["colorless"])
            }
    vd = d_ndeck >= 15
    if vd.any():
        deck_col_share = d_deck.astype(float) / np.maximum(d_deck.sum(1, keepdims=True), 1)
        sd = _std_diff(deck_col_share, vd, d_rank, d_week, 2, 0, n_weeks)
        if sd is not None:
            mA, mB, df, se_c = sd
            colors_out["maindeck"] = {
                c: dict(
                    dp=round(float(mA[j]), 4),
                    low=round(float(mB[j]), 4),
                    diff=round(float(df[j]), 4),
                    ci95=[round(float(df[j] - 1.96 * se_c[j]), 4), round(float(df[j] + 1.96 * se_c[j]), 4)],
                )
                for j, c in enumerate(COLORS)
            }

    # Short factual highlights
    highlights: list[str] = []
    cre = card_types.get("creature")
    ncs = card_types.get("noncreature_spell")
    if cre and ncs and abs(cre["diff_share"]) >= 0.005:
        direction = "fewer" if cre["diff_share"] < 0 else "more"
        highlights.append(
            f"Creatures vs non-creature spells: Diamond+ drafters take {direction} creatures "
            f"({cre['dp_share'] * 100:.1f}% vs {cre['low_share'] * 100:.1f}% of picks, {cre['diff_share'] * 100:+.1f} pp) "
            f"and {'more' if ncs['diff_share'] > 0 else 'fewer'} non-creature spells ({ncs['diff_share'] * 100:+.1f} pp)."
        )
    lnd = card_types.get("land")
    if lnd and abs(lnd["diff_share"]) >= 0.003:
        highlights.append(
            f"Nonbasic lands: {lnd['dp_share'] * 100:.1f}% of Diamond+ picks vs {lnd['low_share'] * 100:.1f}% "
            f"of Bronze–Gold picks ({lnd['diff_share'] * 100:+.1f} pp)."
        )
    ep = colors_out.get("early_picks") or {}
    u_info = ep.get("U")
    if u_info and abs(u_info["diff"]) >= 0.01:
        highlights.append(
            f"Early-pick (P1p1–p5) blue share: {u_info['dp'] * 100:.1f}% in Diamond+ vs {u_info['low'] * 100:.1f}% "
            f"in Bronze–Gold ({u_info['diff'] * 100:+.1f} pp, week-adjusted)."
        )

    return dict(card_types=card_types, rarities=rarities, colors=colors_out, highlights=highlights)


def compute_from_accumulators(
    acc: dict,
    cards: pl.DataFrame | None = None,
    *,
    min_seen: int = MIN_SEEN,
    top_n: int = TOP_N,
    min_replicated_log_or: float = MIN_REPLICATED_LOG_OR,
    min_replicated_z: float = MIN_REPLICATED_Z,
) -> dict:
    """Compute Mantel-Haenszel ORs, split-half replication, ATA comparisons, and group summaries from accumulators."""
    names: list[str] = acc["names"]
    seen: np.ndarray = acc["seen"]            # (C, 3, S, 2)
    taken: np.ndarray = acc["taken"]          # (C, 3, S, 2)
    pos_sum: np.ndarray = acc["pos_sum"]      # (C, 3, W)
    pos_cnt: np.ndarray = acc["pos_cnt"]      # (C, 3, W)
    d_rank: np.ndarray = acc["d_rank"]
    d_week: np.ndarray = acc["d_week"]
    n_weeks = int(acc["n_weeks"])
    C = len(names)

    by_name = _card_lookup(cards)
    basics_lower = {b.lower() for b in config.BASICS}
    is_basic = np.array(
        [
            bool((by_name.get(n) or {}).get("is_basic")) or n.strip().lower() in basics_lower
            for n in names
        ],
        dtype=bool,
    )

    # Full + split-half Mantel-Haenszel (D+ = 2 vs low = 0)
    sD_full, tD_full = seen[:, 2].sum(-1), taken[:, 2].sum(-1)
    sL_full, tL_full = seen[:, 0].sum(-1), taken[:, 0].sum(-1)
    lor, se_naive, n1_used, n0_used = mantel_haenszel(tD_full, sD_full, tL_full, sL_full)

    lor0, se0, n1_0, n0_0 = mantel_haenszel(taken[:, 2, :, 0], seen[:, 2, :, 0], taken[:, 0, :, 0], seen[:, 0, :, 0])
    lor1, se1, n1_1, n0_1 = mantel_haenszel(taken[:, 2, :, 1], seen[:, 2, :, 1], taken[:, 0, :, 1], seen[:, 0, :, 1])

    se_infl, _n_infl = split_half_inflation(lor0, se0, n1_0, lor1, se1, n1_1, n1_used, n0_used, min_seen=min_seen)
    f_adj = max(1.0, se_infl) if np.isfinite(se_infl) else 1.0
    se_adj = se_naive * f_adj

    elig = (
        (n1_used >= min_seen)
        & (n0_used >= min_seen)
        & np.isfinite(lor)
        & np.isfinite(se_adj)
        & (se_adj > 0)
        & ~is_basic
    )

    # Split-half correlation across eligible cards
    okh = elig & np.isfinite(lor0) & np.isfinite(lor1)
    half_corr = _pearson(lor0[okh], lor1[okh])

    # Raw sightings/takes and within-pack ATA (1..14)
    seen_dp_tot = sD_full.sum(-1)
    seen_low_tot = sL_full.sum(-1)
    taken_dp_tot = tD_full.sum(-1)
    taken_low_tot = tL_full.sum(-1)

    with np.errstate(all="ignore"):
        ata_dp_arr = pos_sum[:, 2].sum(-1) / pos_cnt[:, 2].sum(-1)
        ata_low_arr = pos_sum[:, 0].sum(-1) / pos_cnt[:, 0].sum(-1)
        # Week-standardised ATA gap (D+ minus low, weighted by D+ takes per week)
        a_w = pos_sum[:, 2] / pos_cnt[:, 2]
        b_w = pos_sum[:, 0] / pos_cnt[:, 0]
        w_w = np.where((pos_cnt[:, 2] > 0) & (pos_cnt[:, 0] > 0), pos_cnt[:, 2], 0).astype(float)
        d_ata_wk_arr = np.nansum(np.where(w_w > 0, (a_w - b_w) * w_w, 0.0), axis=-1) / w_w.sum(-1)

    rows: list[dict] = []
    for i in np.where(elig)[0].tolist():
        m = by_name.get(names[i]) or {}
        l_i = float(lor[i])
        se_i = float(se_adj[i])
        z_i = l_i / se_i
        l0_i = float(lor0[i]) if np.isfinite(lor0[i]) else None
        l1_i = float(lor1[i]) if np.isfinite(lor1[i]) else None
        rep_i = bool(
            l0_i is not None
            and l1_i is not None
            and (l0_i * l1_i > 0.0)
            and (l_i * l0_i > 0.0)
            and abs(l_i) >= min_replicated_log_or
            and abs(z_i) >= min_replicated_z
        )
        al = float(ata_low_arr[i]) if np.isfinite(ata_low_arr[i]) else None
        ad = float(ata_dp_arr[i]) if np.isfinite(ata_dp_arr[i]) else None
        da = round(ad - al, 2) if (al is not None and ad is not None) else None
        da_wk = round(float(d_ata_wk_arr[i]), 2) if np.isfinite(d_ata_wk_arr[i]) else None
        mv = m.get("mana_value")
        cid = m.get("card_id")
        rows.append(
            dict(
                name=names[i],
                card_id=int(cid) if cid is not None else None,
                rarity=str(m.get("rarity") or ""),
                colors=str(m.get("colors") or ""),
                mana_value=float(mv) if mv is not None else None,
                or_mh=round(math.exp(l_i), 4),
                log_or=round(l_i, 4),
                se=round(se_i, 4),
                se_naive=round(float(se_naive[i]), 4),
                ci_lo=round(math.exp(l_i - 1.96 * se_i), 4),
                ci_hi=round(math.exp(l_i + 1.96 * se_i), 4),
                z=round(z_i, 3),
                log_or_h0=None if l0_i is None else round(l0_i, 4),
                log_or_h1=None if l1_i is None else round(l1_i, 4),
                replicated=rep_i,
                seen_low=int(seen_low_tot[i]),
                seen_dp=int(seen_dp_tot[i]),
                seen_low_strat=int(n0_used[i]),
                seen_dp_strat=int(n1_used[i]),
                taken_low=int(taken_low_tot[i]),
                taken_dp=int(taken_dp_tot[i]),
                ata_low=None if al is None else round(al, 2),
                ata_dp=None if ad is None else round(ad, 2),
                d_ata=da,
                d_ata_week_adj=da_wk,
            )
        )

    rep_more = [r for r in rows if r["replicated"] and r["or_mh"] > 1.0]
    rep_less = [r for r in rows if r["replicated"] and r["or_mh"] < 1.0]
    more_readily = sorted(rep_more, key=lambda r: (-r["log_or"], -r["seen_dp"], r["name"]))[: int(top_n)]
    less_readily = sorted(rep_less, key=lambda r: (r["log_or"], -r["seen_dp"], r["name"]))[: int(top_n)]

    n_drafts = {
        "low": int((d_rank == 0).sum()),
        "plat": int((d_rank == 1).sum()),
        "dp": int((d_rank == 2).sum()),
    }

    group_summary = _compute_group_summary(
        names,
        seen,
        taken,
        lor,
        se_adj,
        elig,
        d_rank,
        d_week,
        acc["d_early"],
        acc["d_nearly"],
        acc["d_deck"],
        acc["d_ndeck"],
        n_weeks,
        cards,
    )

    return dict(
        disclaimer=DISCLAIMER,
        min_seen=int(min_seen),
        n_rows=int(acc["n_rows"]),
        n_drafts=n_drafts,
        n_weeks=n_weeks,
        n_eligible_cards=len(rows),
        n_replicated_more=len(rep_more),
        n_replicated_less=len(rep_less),
        half_corr=None if not np.isfinite(half_corr) else round(float(half_corr), 4),
        se_inflation=None if not np.isfinite(se_infl) else round(float(se_infl), 4),
        more_readily=more_readily,
        less_readily=less_readily,
        cards=sorted(rows, key=lambda r: (-abs(r["log_or"]), r["name"])),
        group_summary=group_summary,
    )


# ------------------------------------------------------------------------------------------------------ cache & entry point
def cache_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / CACHE_FILENAME


def _legacy_cache_path(set_code: str) -> Path:
    return config.model_dir(set_code.upper()) / CACHE_FILENAME


def _model_built_at(set_code: str) -> str:
    try:
        meta = json.loads((config.model_dir(set_code.upper()) / "meta.json").read_text(encoding="utf-8"))
        return str(meta.get("built_at") or "")
    except (OSError, ValueError):
        return ""


def _signature(set_code: str, pfiles: list) -> str:
    return json.dumps([RANK_PICKS_VERSION, sorted(f.fingerprint for f in pfiles), _model_built_at(set_code)])


def _read_cache(path: Path, expected_sig: str | None) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("version") != RANK_PICKS_VERSION:
        return None
    if expected_sig is not None and d.get("signature") != expected_sig:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_cards(set_code: str) -> pl.DataFrame | None:
    for p in (config.model_dir(set_code) / "cards.parquet", config.corpus_dir(set_code) / "cards.parquet"):
        if p.exists():
            try:
                return pl.read_parquet(p)
            except Exception:  # noqa: BLE001
                log.warning("_load_cards: failed, carrying on without it", exc_info=True)
                continue
    return None


def _pick_files(set_code: str) -> list:
    return sorted(
        (f for f in registry.files(set_code.upper(), include_shared=False) if f.kind == "draft" and f.event == EVENT),
        key=lambda f: f.fingerprint,
    )


def _unavailable(set_code: str, reason: str, *, min_seen: int = MIN_SEEN) -> dict:
    return dict(
        version=RANK_PICKS_VERSION,
        available=False,
        set_code=set_code.upper(),
        reason=reason,
        disclaimer=DISCLAIMER,
        min_seen=int(min_seen),
        n_rows=0,
        n_drafts=dict(low=0, plat=0, dp=0),
        n_weeks=0,
        n_eligible_cards=0,
        n_replicated_more=0,
        n_replicated_less=0,
        half_corr=None,
        se_inflation=None,
        more_readily=[],
        less_readily=[],
        cards=[],
        group_summary={},
    )


def draft_rank_picks(
    set_code: str,
    *,
    refresh: bool = False,
    min_seen: int = MIN_SEEN,
    top_n: int = TOP_N,
    write_dir: Path | None = None,
    read_only: bool = False,
    max_rows: int | None = None,
) -> dict:
    """Compute (or return cached) purely descriptive Diamond+ vs Bronze–Gold PremierDraft picking patterns.

    - Serves bundled precomputed `sets/<SET>/cache/draft_rank_picks.json` when no local pick file is registered.
    - Returns `{"available": False, "reason": ..., "disclaimer": ...}` cleanly when no PremierDraft pick file
      exists or when ranked sightings are insufficient.
    - Respects `write_dir` (for `tools/bundle_sets.py`) and `read_only=True` (never writes any file).
    """
    sc = set_code.upper()
    pfiles_all = _pick_files(sc)
    pfiles = [f for f in pfiles_all if Path(f.path).is_file()]
    cpath = (Path(write_dir) / CACHE_FILENAME) if write_dir is not None else cache_path(sc)
    default_params = (min_seen == MIN_SEEN and top_n == TOP_N and max_rows is None)

    if not pfiles:
        # Bundled ready-made sets ship a precomputed cache without local raw pick files
        if not refresh and write_dir is None and default_params:
            for cand in (cpath, _legacy_cache_path(sc)):
                hit = _read_cache(cand, expected_sig=None)
                if hit is not None and hit.get("set_code") == sc and hit.get("available"):
                    return hit
        if pfiles_all:
            reason = f"Registered PremierDraft pick file(s) for {sc} could not be found on disk."
        else:
            reason = f"No PremierDraft pick file is available for {sc}."
        return _unavailable(sc, reason, min_seen=min_seen)

    sig = _signature(sc, pfiles)
    if not refresh and write_dir is None and default_params:
        for cand in (cpath, _legacy_cache_path(sc)):
            hit = _read_cache(cand, expected_sig=sig)
            if hit is not None:
                return hit

    cards = _load_cards(sc)
    acc = accumulate_pick_files([Path(f.path) for f in pfiles], cards=cards, max_rows=max_rows)
    if not acc.get("ok"):
        return _unavailable(sc, str(acc.get("reason") or f"Could not read PremierDraft pick data for {sc}."), min_seen=min_seen)

    stats = compute_from_accumulators(acc, cards=cards, min_seen=min_seen, top_n=top_n)
    has_data = stats["n_eligible_cards"] > 0 and stats["n_drafts"]["dp"] > 0 and stats["n_drafts"]["low"] > 0
    if not has_data:
        reason = (
            f"Not enough Diamond+ and Bronze–Gold sightings in {sc} PremierDraft pick data "
            f"(minimum {min_seen} sightings per group within matched weeks and pick bands)."
        )
        out = dict(
            version=RANK_PICKS_VERSION,
            signature=sig,
            available=False,
            set_code=sc,
            reason=reason,
            **stats,
        )
    else:
        out = dict(
            version=RANK_PICKS_VERSION,
            signature=sig,
            available=True,
            set_code=sc,
            reason="",
            **stats,
        )

    if not read_only and default_params:
        if out["available"] or write_dir is None:
            try:
                _write_cache(cpath, out)
            except OSError:
                log.debug("could not write draft_rank_picks cache for %s", sc, exc_info=True)
    return out
