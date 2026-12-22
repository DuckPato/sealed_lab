"""Purely descriptive pip-weighted color commitment curve per set from PremierDraft pick files.

Reconstructs how quickly drafters converge onto two colors across picks 1..N (typically 1..42 in
Play Boosters, or 1..45 in 15-card Draft Boosters):

  - Pip vector per card (W, U, B, R, G): parsed from `mana_cost` (`{W}`=1, hybrid `{W/U}`=0.5 each),
    or from `cards.parquet` `pip_W..pip_G` + `hybrid`, falling back to 1.0 per color in `colors`.
    Lands and colorless cards contribute 0 colored pips.
  - Cumulative pip vector `P(t)` up to overall pick `t = pack_number * picks_per_pack + pick_number + 1`:
      * Top-2-color pip concentration `C(t) = sum(top 2 colors of P(t)) / sum(P(t))` in [0.40, 1.00]
        (`NaN` while `sum(P(t)) == 0`).
      * Final-pair lock-in `L(t)` = share of colored pips picked up to pick `t` belonging to the
        draft's final top-2 colors (`P(final)`).
  - Observed match-win contrast ("commit early" vs "stay open") at P1p8 (primary) and end of Pack 1:
      * Adjusted in a game-weighted logistic regression (`sealed_lab.model.glm`, cluster-robust SE by draft)
        for pilot skill (`user_game_win_rate_bucket` + missingness), early pick quality (mean model value
        `beta_bo1 * 24.75` of picks 1..checkpoint when available), and calendar week (`draft_time`).
      * Reports adjusted difference in percentage points, SE, 95% interval, z-score, certainty badge
        (`strong` / `likely` / `weak`), continuous slope per +0.10 commitment, deterministic split-half
        replication (`crc32(draft_id) & 1`), and plain verdict.

Strictly observed (never alters card values or the deck builder). Cached portably per set at
`sets/<SET>/cache/color_commitment.json` (keyed by pick-file fingerprints and model `built_at`,
containing zero absolute paths).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import expit

from sealed_lab import config, provisional
from sealed_lab.ingest import detect
from sealed_lab.ingest import scryfall as sf
from sealed_lab.model import glm

log = logging.getLogger(__name__)

COMMITMENT_VERSION = 2
CACHE_FILENAME = "color_commitment.json"
COLORS = "WUBRG"
BETA_TO_PP = 24.75
Z_STRONG = 3.0
Z_LIKELY = 2.0
MIN_CONTRAST_DRAFTS = 60
MIN_BAND_DRAFTS = 15

OBSERVED_NOTE = (
    "Observed in PremierDraft pick files only (adjusted for pilot skill and early pick quality); "
    "still reflects seat/pack dynamics and is not a causal rule."
)

_SYMBOL_RE = re.compile(r"\{([^}]+)\}")
_REQUIRED_PICK_COLS = ("draft_id", "pack_number", "pick_number", "pick")
_OPTIONAL_PICK_COLS = ("draft_time", "event_match_wins", "event_match_losses", "user_game_win_rate_bucket")
_ALL_PICK_COLS = _REQUIRED_PICK_COLS + _OPTIONAL_PICK_COLS


# ---------------------------------------------------------------------------------------------
# pip parsing & card metadata lookup
# ---------------------------------------------------------------------------------------------

def parse_mana_cost_pips(mana_cost: str | None) -> tuple[float, float, float, float, float]:
    """Return 5-color pip vector `(W, U, B, R, G)` parsed from a mana cost string.

    Standard colored symbols (`{W}`..`{G}`) add 1.0. Two-color hybrid symbols (`{W/U}`, `{U/R}`,
    etc.) add 0.5 to each color. Twobrid (`{2/W}`) adds 0.5; Phyrexian (`{W/P}`) adds 1.0.
    Generic (`{2}`, `{X}`), colorless (`{C}`), snow (`{S}`), and empty strings contribute 0.0.
    """
    if not mana_cost:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    pips = [0.0, 0.0, 0.0, 0.0, 0.0]
    for tok in _SYMBOL_RE.findall(str(mana_cost)):
        t = tok.strip().upper()
        if not t:
            continue
        if len(t) == 1 and t in COLORS:
            pips[COLORS.index(t)] += 1.0
        elif "/" in t:
            parts = [p.strip() for p in t.split("/") if p.strip()]
            cols = [p for p in parts if len(p) == 1 and p in COLORS]
            if len(cols) >= 2:
                wt = 1.0 / float(len(cols))
                for c in cols:
                    pips[COLORS.index(c)] += wt
            elif len(cols) == 1:
                wt = 0.5 if any(p.isdigit() for p in parts) else 1.0
                pips[COLORS.index(cols[0])] += wt
    return (pips[0], pips[1], pips[2], pips[3], pips[4])


def card_pip_vector(row: dict) -> tuple[float, float, float, float, float]:
    """Compute the 5-color pip vector `(W, U, B, R, G)` of one card table row.

    Priority:
      1. Lands / basics always contribute `(0, 0, 0, 0, 0)`.
      2. Explicit `mana_cost` string if present and non-empty.
      3. Pre-parsed `pip_W`..`pip_G` columns (scaled by 0.5 when `hybrid` is True and >= 2 colors
         have positive pips, matching `sealed_lab.provisional.color_symbols`).
      4. Fallback to 1.0 per color in `colors`.
    """
    if bool(row.get("is_land")) or bool(row.get("is_basic")):
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    mc = row.get("mana_cost")
    if isinstance(mc, str) and mc.strip():
        return parse_mana_cost_pips(mc)

    if all(f"pip_{c}" in row for c in COLORS):
        vals = [float(row.get(f"pip_{c}") or 0.0) for c in COLORS]
        if sum(vals) > 0.0:
            if bool(row.get("hybrid")) and sum(1 for x in vals if x > 0.0) > 1:
                vals = [0.5 * x for x in vals]
            return (vals[0], vals[1], vals[2], vals[3], vals[4])

    cols = str(row.get("colors") or "").upper()
    if cols:
        return tuple(1.0 if c in cols else 0.0 for c in COLORS)  # type: ignore[return-value]
    return (0.0, 0.0, 0.0, 0.0, 0.0)


def build_card_lookup(cards: pl.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Build `(pip_by_name, val_by_name)` from a `cards.parquet`-like DataFrame.

    `val_by_name` stores `beta_bo1 * 24.75` (falling back to `beta_bo3 * 24.75` if `beta_bo1` is
    absent) for cards with finite model betas, or `NaN` for basics / missing betas.
    """
    has_b1 = "beta_bo1" in cards.columns
    has_b3 = "beta_bo3" in cards.columns
    pip_exact: dict[str, np.ndarray] = {}
    val_exact: dict[str, float] = {}
    pip_alias: dict[str, np.ndarray] = {}
    val_alias: dict[str, float] = {}

    for r in cards.iter_rows(named=True):
        name = r.get("name")
        if not name:
            continue
        pvec = np.asarray(card_pip_vector(r), dtype=np.float64)
        is_basic = bool(r.get("is_basic"))
        b = r.get("beta_bo1") if has_b1 else (r.get("beta_bo3") if has_b3 else None)
        if is_basic or b is None or not math.isfinite(float(b)):
            vpp = float("nan")
        else:
            vpp = float(b) * BETA_TO_PP

        pip_exact[name] = pvec
        val_exact[name] = vpp

        aliases: list[str] = []
        front = r.get("front_name")
        if isinstance(front, str) and front:
            aliases.append(front)
        if " // " in name:
            aliases.append(name.split(" // ")[0].strip())
        for a in list(aliases) + [name]:
            folded = sf.fold(a)
            if folded:
                aliases.append(folded)
        for a in aliases:
            if a and a not in pip_alias:
                pip_alias[a] = pvec
                val_alias[a] = vpp

    pip_by_name = dict(pip_alias)
    pip_by_name.update(pip_exact)
    val_by_name = dict(val_alias)
    val_by_name.update(val_exact)
    return pip_by_name, val_by_name


# ---------------------------------------------------------------------------------------------
# pick-file reading
# ---------------------------------------------------------------------------------------------

def read_pick_columns(path: Path) -> pl.DataFrame:
    """Read only the columns needed for color commitment from a 17Lands PremierDraft pick CSV(.gz)."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    hdr = detect.read_head_rows(Path(path), 1)[0]
    missing = [c for c in _REQUIRED_PICK_COLS if c not in hdr]
    if missing:
        raise ValueError(f"{path}: required pick columns missing: {missing}")
    cols = [c for c in _ALL_PICK_COLS if c in hdr]
    strs = {"draft_id", "draft_time", "pick"}
    types = {c: (pa.string() if c in strs else pa.float64()) for c in cols}
    with detect.open_binary(Path(path)) as stream:
        tb = pacsv.read_csv(
            stream,
            read_options=pacsv.ReadOptions(block_size=24 << 20),
            convert_options=pacsv.ConvertOptions(include_columns=cols, column_types=types),
        )
    df = pl.from_arrow(tb)
    for opt in _OPTIONAL_PICK_COLS:
        if opt not in df.columns:
            dtype = pl.String if opt == "draft_time" else pl.Float64
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(opt))
    return df


# ---------------------------------------------------------------------------------------------
# statistical helpers & contrast regression
# ---------------------------------------------------------------------------------------------

def _badge_of(z: float | None) -> str:
    if z is None or not math.isfinite(z):
        return "weak"
    a = abs(z)
    return "strong" if a >= Z_STRONG else "likely" if a >= Z_LIKELY else "weak"


def _signed(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}"


def _range_text(eff: float, se: float) -> str:
    lo, hi = eff - 1.96 * se, eff + 1.96 * se
    return f"likely between {_signed(lo)} and {_signed(hi)} points"


def _py(x):
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return [_py(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    return x


def _build_covariate_matrix(
    skill: np.ndarray,
    early_quality: np.ndarray | None,
    week_idx: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Build dense covariate matrix `[intercept, skill, early_quality, week dummies]`.

    Returns `(Z, flags)` where `flags` records `skill_adjusted`, `quality_adjusted`, `week_adjusted`.
    """
    n = len(skill)
    cols = [np.ones(n, dtype=np.float64)]
    flags = dict(skill_adjusted=False, quality_adjusted=False, week_adjusted=False)

    # Pilot skill (linear + quadratic + missingness indicator)
    sk_fin = np.isfinite(skill)
    if sk_fin.sum() >= 10:
        sk_vals = skill[sk_fin]
        sk_sd = float(np.std(sk_vals))
        if sk_sd > 1e-9:
            sk_mu = float(np.mean(sk_vals))
            sk_z = np.where(sk_fin, (skill - sk_mu) / sk_sd, 0.0)
            cols.append(sk_z)
            cols.append(np.where(sk_fin, sk_z * sk_z, 0.0))
            flags["skill_adjusted"] = True
        if (~sk_fin).sum() >= 5 and sk_fin.sum() >= 5:
            cols.append((~sk_fin).astype(np.float64))

    # Early pick quality (mean model value of picks 1..checkpoint + missingness indicator)
    if early_quality is not None:
        eq_fin = np.isfinite(early_quality)
        if eq_fin.sum() >= 10:
            eq_vals = early_quality[eq_fin]
            eq_sd = float(np.std(eq_vals))
            if eq_sd > 1e-9:
                eq_mu = float(np.mean(eq_vals))
                eq_z = np.where(eq_fin, (early_quality - eq_mu) / eq_sd, 0.0)
                cols.append(eq_z)
                flags["quality_adjusted"] = True
            if (~eq_fin).sum() >= 5 and eq_fin.sum() >= 5:
                cols.append((~eq_fin).astype(np.float64))

    # Calendar week fixed effects (skip week 0 as reference; keep weeks with >= 10 drafts)
    if week_idx is not None:
        wk_fin = np.isfinite(week_idx)
        if wk_fin.sum() >= 20:
            wks, counts = np.unique(week_idx[wk_fin].astype(np.int64), return_counts=True)
            # Keep the most populated week as reference; add dummies for remaining weeks with >= 10 drafts
            if len(wks) >= 2:
                ref_wk = wks[int(np.argmax(counts))]
                added = 0
                for w_val, cnt in zip(wks.tolist(), counts.tolist()):
                    if w_val != ref_wk and cnt >= 10:
                        cols.append((wk_fin & (week_idx == w_val)).astype(np.float64))
                        added += 1
                if added > 0:
                    flags["week_adjusted"] = True

    return np.column_stack(cols), flags


def _fit_weighted_logit(
    X: np.ndarray,
    wins: np.ndarray,
    losses: np.ndarray,
    target_col: int,
    *,
    prior_sigma: float = 10.0,
) -> tuple[np.ndarray, float, float, float]:
    """Fit game-weighted logistic regression via `sealed_lab.model.glm` with cluster-robust SE by draft.

    Each draft `i` contributes up to 2 rows: `(y=1, w=wins_i)` and `(y=0, w=losses_i)`, sharing
    cluster id `i`. This yields the exact same log-likelihood, gradient, Hessian, and cluster-robust
    sandwich covariance as expanding every individual game row.

    Returns `(coef, se_rob_target, marginal_scale, avg_p_deriv)` where `se_rob_target` is the
    cluster-robust SE of `coef[target_col]`.
    """
    n_drafts = X.shape[0]
    p_cols = X.shape[1]
    pos_w = wins > 0
    pos_l = losses > 0
    idx_w = np.nonzero(pos_w)[0]
    idx_l = np.nonzero(pos_l)[0]

    row_idx = np.concatenate([idx_w, idx_l])
    y = np.concatenate([np.ones(len(idx_w), dtype=np.float64), np.zeros(len(idx_l), dtype=np.float64)])
    w = np.concatenate([wins[idx_w], losses[idx_l]]).astype(np.float64)
    grp = row_idx.astype(np.int64)

    C = sp.csr_matrix(X[row_idx])
    prob = glm.Problem(y=y, C=C)
    sig = np.full(p_cols, float(prior_sigma), dtype=np.float64)
    res = glm.fit(prob, np.zeros(p_cols, dtype=np.float64), sig, w=w, maxiter=400)
    L = np.zeros((1, p_cols), dtype=np.float64)
    L[0, target_col] = 1.0
    _lap, _rob, _cl, c_rob = glm.cluster_se(prob, res.coef, sig, grp, w=w, contrasts=L)

    # Game-weighted average derivative p*(1-p) across drafts
    ng = (wins + losses).astype(np.float64)
    eta = X @ res.coef
    pr = expit(eta)
    avg_deriv = float(np.dot(ng, pr * (1.0 - pr)) / max(float(ng.sum()), 1.0))
    return res.coef, float(c_rob[0]), float(res.coef[target_col]), avg_deriv


def _fit_band_diff_pp(
    Z: np.ndarray,
    is_middle: np.ndarray,
    is_early: np.ndarray,
    wins: np.ndarray,
    losses: np.ndarray,
) -> tuple[float, float]:
    """Fit adjusted band regression and return `(commit_early_minus_stay_open_pp, se_pp)`."""
    has_mid = bool(is_middle.any())
    if has_mid:
        X = np.column_stack([Z, is_middle.astype(np.float64), is_early.astype(np.float64)])
    else:
        X = np.column_stack([Z, is_early.astype(np.float64)])
    target_col = X.shape[1] - 1

    coef, se_rob, beta_c, _ = _fit_weighted_logit(X, wins, losses, target_col)
    eta_z = Z @ coef[: Z.shape[1]]
    p_open = expit(eta_z)
    p_early = expit(eta_z + beta_c)
    ng = (wins + losses).astype(np.float64)
    tot_g = max(float(ng.sum()), 1.0)
    diff_pp = float(100.0 * np.dot(ng, p_early - p_open) / tot_g)
    avg_deriv = float(np.dot(ng, 0.5 * (p_early * (1.0 - p_early) + p_open * (1.0 - p_open))) / tot_g)
    se_pp = float(100.0 * avg_deriv * se_rob)
    return diff_pp, se_pp


def _fit_commitment_contrast(
    checkpoint_label: str,
    checkpoint_pick: int,
    draft_ids: list[str],
    c_vals: np.ndarray,
    wins: np.ndarray,
    losses: np.ndarray,
    skill: np.ndarray,
    early_quality: np.ndarray | None,
    week_idx: np.ndarray | None,
    *,
    min_drafts: int = MIN_CONTRAST_DRAFTS,
) -> dict:
    """Compute adjusted 'commit early vs stay open' contrast + continuous slope + split-half check."""
    ng = wins + losses
    ok = np.isfinite(c_vals) & (ng > 0)
    n_ok = int(ok.sum())
    if n_ok < int(min_drafts):
        return dict(
            available=False,
            checkpoint=checkpoint_label,
            pick=int(checkpoint_pick),
            n_drafts=n_ok,
            n_games=int(ng[ok].sum()) if n_ok else 0,
            reason=f"Not enough drafts with match results at {checkpoint_label} ({n_ok}; need at least {min_drafts}).",
            verdict="no clear difference",
            badge="weak",
        )

    c = c_vals[ok]
    w = wins[ok].astype(np.float64)
    l = losses[ok].astype(np.float64)
    sk = skill[ok]
    eq = early_quality[ok] if early_quality is not None else None
    wk = week_idx[ok] if week_idx is not None else None
    dids = [d for d, keep in zip(draft_ids, ok.tolist()) if keep]

    # Terciles on C(checkpoint); fall back to two bands if ties collapse q33 == q67
    q33, q67 = [float(x) for x in np.percentile(c, [100.0 / 3.0, 200.0 / 3.0])]
    if q67 > q33 + 1e-12:
        stay_open = c <= q33
        commit_early = c >= q67
        middle = (~stay_open) & (~commit_early)
    else:
        stay_open = c < q67 - 1e-12
        commit_early = c >= q67 - 1e-12
        middle = np.zeros(len(c), dtype=bool)

    n_open = int(stay_open.sum())
    n_early = int(commit_early.sum())
    if n_open < MIN_BAND_DRAFTS or n_early < MIN_BAND_DRAFTS or float(np.std(c)) < 1e-9:
        return dict(
            available=False,
            checkpoint=checkpoint_label,
            pick=int(checkpoint_pick),
            n_drafts=n_ok,
            n_games=int((w + l).sum()),
            reason=f"Too little variation in color commitment at {checkpoint_label} to compare bands.",
            verdict="no clear difference",
            badge="weak",
        )

    Z, flags = _build_covariate_matrix(sk, eq, wk)

    # 1. Adjusted band contrast: committed early (top third) vs stayed open (bottom third)
    diff_pp, se_pp = _fit_band_diff_pp(Z, middle, commit_early, w, l)
    z_score = (diff_pp / se_pp) if se_pp > 0.0 else 0.0
    ci95_lo = diff_pp - 1.96 * se_pp
    ci95_hi = diff_pp + 1.96 * se_pp
    badge = _badge_of(z_score)

    # 2. Continuous adjusted slope per +0.10 commitment
    c_scaled = (c - float(np.mean(c))) / 0.10
    X_slope = np.column_stack([Z, c_scaled])
    _coef_s, se_rob_s, beta_s, avg_deriv_s = _fit_weighted_logit(X_slope, w, l, X_slope.shape[1] - 1)
    slope_pp = float(100.0 * avg_deriv_s * beta_s)
    slope_se = float(100.0 * avg_deriv_s * se_rob_s)
    slope_z = (slope_pp / slope_se) if slope_se > 0.0 else 0.0

    # 3. Deterministic split-half replication: crc32(draft_id) & 1
    half_bit = np.array([zlib.crc32(d.encode("utf-8")) & 1 for d in dids], dtype=np.int8)
    halves_pp: list[float | None] = []
    for h in (0, 1):
        m = half_bit == h
        if int((m & stay_open).sum()) < 5 or int((m & commit_early).sum()) < 5:
            halves_pp.append(None)
            continue
        Z_h, _ = _build_covariate_matrix(sk[m], eq[m] if eq is not None else None, wk[m] if wk is not None else None)
        d_h, _se_h = _fit_band_diff_pp(Z_h, middle[m], commit_early[m], w[m], l[m])
        halves_pp.append(float(d_h))

    replicated = (
        halves_pp[0] is not None
        and halves_pp[1] is not None
        and (halves_pp[0] * halves_pp[1] > 0.0)
        and (halves_pp[0] * diff_pp > 0.0)
    )
    if badge in ("strong", "likely") and replicated:
        verdict = (
            "higher win rate observed with early commitment"
            if diff_pp > 0.0
            else "higher win rate observed with staying open"
        )
    else:
        verdict = "no clear difference"

    # Raw (unadjusted) band win rates for transparent reference
    g_open = float((w[stay_open] + l[stay_open]).sum())
    g_early = float((w[commit_early] + l[commit_early]).sum())
    raw_open_wr = float(w[stay_open].sum() / max(g_open, 1.0))
    raw_early_wr = float(w[commit_early].sum() / max(g_early, 1.0))

    return dict(
        available=True,
        checkpoint=checkpoint_label,
        pick=int(checkpoint_pick),
        n_drafts=n_ok,
        n_games=int((w + l).sum()),
        n_commit_early=n_early,
        n_stay_open=n_open,
        cut_low=q33,
        cut_high=q67,
        mean_c_stay_open=float(np.mean(c[stay_open])),
        mean_c_commit_early=float(np.mean(c[commit_early])),
        raw_stay_open_wr=raw_open_wr,
        raw_commit_early_wr=raw_early_wr,
        raw_diff_pp=100.0 * (raw_early_wr - raw_open_wr),
        commit_early_minus_stay_open_pp=diff_pp,
        se_pp=se_pp,
        ci95_lo=ci95_lo,
        ci95_hi=ci95_hi,
        z=z_score,
        badge=badge,
        range=_range_text(diff_pp, se_pp),
        slope_pp_per_10pct=slope_pp,
        slope_se_pp=slope_se,
        slope_z=slope_z,
        slope_badge=_badge_of(slope_z),
        halves_pp=halves_pp,
        replicated=bool(replicated),
        verdict=verdict,
        verdict_note="Observed only — not a causal rule.",
        skill_adjusted=flags["skill_adjusted"],
        quality_adjusted=flags["quality_adjusted"],
        week_adjusted=flags["week_adjusted"],
    )


# ---------------------------------------------------------------------------------------------
# core computation from tables
# ---------------------------------------------------------------------------------------------

def _clean_count(arr: np.ndarray) -> np.ndarray:
    out = np.where(np.isfinite(arr), np.rint(arr), 0.0)
    return np.maximum(out, 0.0)


def compute_from_picks(
    picks: pl.DataFrame,
    cards: pl.DataFrame,
    *,
    min_contrast_drafts: int = MIN_CONTRAST_DRAFTS,
    provisional_model: bool = False,
) -> dict:
    """Compute the pip-weighted commitment curve `C(1..N)`, lock-in `L(1..N)`, and adjusted win-rate contrast.

    Pure in-memory function operating on DataFrames (no filesystem I/O).
    """
    if picks.height == 0 or cards.height == 0:
        return dict(
            available=False,
            reason="No complete PremierDraft drafts found.",
            observed_note=OBSERVED_NOTE,
            n_drafts=0,
            n_total_drafts=0,
            n_picks=0,
            picks_per_pack=0,
            curve=[],
            checkpoints=[],
            contrast=None,
            contrasts={},
        )

    df = picks.filter(
        pl.col("draft_id").is_not_null()
        & pl.col("pack_number").is_not_null()
        & pl.col("pick_number").is_not_null()
        & pl.col("pack_number").is_finite()
        & pl.col("pick_number").is_finite()
    ).with_columns(
        pl.col("pack_number").round(0).cast(pl.Int32).alias("_pack"),
        pl.col("pick_number").round(0).cast(pl.Int32).alias("_pick"),
    ).filter((pl.col("_pack") >= 0) & (pl.col("_pack") <= 2) & (pl.col("_pick") >= 0))

    if df.height == 0:
        return dict(
            available=False,
            reason="No valid pack/pick rows found in PremierDraft pick data.",
            observed_note=OBSERVED_NOTE,
            n_drafts=0,
            n_total_drafts=0,
            n_picks=0,
            picks_per_pack=0,
            curve=[],
            checkpoints=[],
            contrast=None,
            contrasts={},
        )

    n_total_drafts = int(df["draft_id"].n_unique())
    n_packs = 3 if int(df["_pack"].max()) >= 2 else int(df["_pack"].max()) + 1
    # Use the modal picks per pack (not max(pick_number) + 1) so one odd row or mixed pack sizes
    # never eliminate all complete drafts.
    pack_sizes = df.group_by("draft_id", "_pack").agg(pl.col("_pick").n_unique().alias("_pk_n"))
    mode_df = pack_sizes.group_by("_pk_n").len().sort(["len", "_pk_n"], descending=[True, True])
    picks_per_pack = int(mode_df["_pk_n"][0]) if mode_df.height > 0 else (int(df["_pick"].max()) + 1)
    n_picks = n_packs * picks_per_pack

    df = df.filter(pl.col("_pick") < picks_per_pack).with_columns(
        (pl.col("_pack") * picks_per_pack + pl.col("_pick")).alias("_slot")
    )
    # Deduplicate (draft_id, slot) in case overlapping pick files were registered
    df = df.unique(subset=["draft_id", "_slot"], keep="first")

    # Some of 17Lands' files lack the very first pick of (nearly) every draft: TLA and TMT of all, ECL of all but one.  Then the picks from
    # P1p2 on are used, instead of the few drafts that happen to be whole.
    counts = df.group_by("draft_id").agg(pl.len().alias("_n"), (pl.col("_slot") > 0).sum().alias("_n_later"))
    whole = pl.col("_n") == n_picks
    all_later = pl.col("_n_later") == n_picks - 1
    skip = int(counts.select((all_later & ~whole).sum()).item() > counts.select(whole.sum()).item())       # picks missing at the start
    if skip:
        df = df.filter(pl.col("_slot") > 0)
    complete_ids = counts.filter(all_later if skip else whole).select("draft_id")
    if complete_ids.height == 0:
        return dict(
            available=False,
            reason=f"No complete {n_picks}-pick PremierDraft drafts found.",
            observed_note=OBSERVED_NOTE,
            n_drafts=0,
            n_total_drafts=n_total_drafts,
            n_picks=n_picks,
            picks_per_pack=picks_per_pack,
            curve=[],
            checkpoints=[],
            contrast=None,
            contrasts={},
        )

    df = df.join(complete_ids, on="draft_id", how="semi").sort(["draft_id", "_slot"])
    n_picks -= skip                                               # picks per draft in the arrays; column i is pick number i + 1 + skip
    n_drafts = df.height // n_picks

    # Map pick names -> card pip vectors & model values
    pip_by_name, val_by_name = build_card_lookup(cards)
    uniq_picks = df["pick"].drop_nulls().unique().to_list()
    name_to_idx: dict[str, int] = {}
    pip_rows: list[np.ndarray] = []
    val_rows: list[float] = []
    matched_names = 0
    for nm in uniq_picks:
        pv = pip_by_name.get(nm)
        vv = val_by_name.get(nm, float("nan"))
        if pv is None:
            fn = sf.fold(nm)
            pv = pip_by_name.get(fn)
            vv = val_by_name.get(fn, float("nan"))
        if pv is None and " // " in nm:
            fhalf = nm.split(" // ")[0].strip()
            pv = pip_by_name.get(fhalf) or pip_by_name.get(sf.fold(fhalf))
            vv = val_by_name.get(fhalf, val_by_name.get(sf.fold(fhalf), float("nan")))
        if pv is not None:
            matched_names += 1
            name_to_idx[nm] = len(pip_rows)
            pip_rows.append(pv)
            val_rows.append(float(vv))

    miss_idx = len(pip_rows)
    pip_table = np.vstack(pip_rows + [np.zeros(5, dtype=np.float64)]) if pip_rows else np.zeros((1, 5), dtype=np.float64)
    val_table = np.asarray(val_rows + [float("nan")], dtype=np.float64)

    cidx = df["pick"].replace_strict(name_to_idx, default=miss_idx, return_dtype=pl.Int32).to_numpy()
    pick_pips = pip_table[cidx].reshape(n_drafts, n_picks, 5)
    pick_vals = val_table[cidx].reshape(n_drafts, n_picks)

    # Cumulative colored pips P(t), top-2 concentration C(t), final-pair lock-in L(t)
    P = np.cumsum(pick_pips, axis=1)                              # (N, n_picks, 5)
    tot = P.sum(axis=2)                                           # (N, n_picks)
    P_sorted = np.sort(P, axis=2)
    top2 = P_sorted[:, :, -1] + P_sorted[:, :, -2]
    safe_tot = np.where(tot > 0.0, tot, 1.0)
    C = np.where(tot > 0.0, top2 / safe_tot, np.nan)

    P_final = P[:, -1, :]                                         # (N, 5)
    final_tot = P_final.sum(axis=1)                               # (N,)
    top2_idx = np.argsort(-P_final, axis=1, kind="stable")[:, :2] # (N, 2)
    final_mask = np.zeros((n_drafts, 5), dtype=np.float64)
    rows_n = np.arange(n_drafts)
    final_mask[rows_n, top2_idx[:, 0]] = 1.0
    final_mask[rows_n, top2_idx[:, 1]] = 1.0
    in_final = (P * final_mask[:, None, :]).sum(axis=2)
    has_final = (final_tot > 0.0)[:, None]
    L = np.where((tot > 0.0) & has_final, in_final / safe_tot, np.nan)

    # Per-pick summary curve
    curve: list[dict] = []
    for i in range(n_picks):
        pack = (i + skip) // picks_per_pack + 1
        pip_in = (i + skip) % picks_per_pack + 1
        cv = C[:, i]
        cv = cv[np.isfinite(cv)]
        lv = L[:, i]
        lv = lv[np.isfinite(lv)]
        if len(cv):
            cq = np.percentile(cv, [25.0, 50.0, 75.0])
            c_mean, c_p25, c_p50, c_p75 = float(np.mean(cv)), float(cq[0]), float(cq[1]), float(cq[2])
        else:
            c_mean = c_p25 = c_p50 = c_p75 = None
        if len(lv):
            lq = np.percentile(lv, [25.0, 50.0, 75.0])
            l_mean, l_p25, l_p50, l_p75 = float(np.mean(lv)), float(lq[0]), float(lq[1]), float(lq[2])
        else:
            l_mean = l_p25 = l_p50 = l_p75 = None
        curve.append(
            dict(
                pick=i + 1 + skip,
                pack=pack,
                pick_in_pack=pip_in,
                label=f"P{pack}p{pip_in}",
                n_valid=int(len(cv)),
                c_mean=c_mean,
                c_p25=c_p25,
                c_p50=c_p50,
                c_p75=c_p75,
                l_mean=l_mean,
                l_p25=l_p25,
                l_p50=l_p50,
                l_p75=l_p75,
            )
        )

    # Pack-by-pack summary checkpoints: P1p5, P1p8, P1p14, P2p7, P2p14, P3p14 (scaled if picks_per_pack != 14)
    cp_picks_raw = [
        5,
        8,
        picks_per_pack,
        picks_per_pack + picks_per_pack // 2,
        2 * picks_per_pack,
        n_picks + skip,
    ]
    cp_picks: list[int] = []
    for pk in cp_picks_raw:
        if 1 + skip <= pk <= n_picks + skip and pk not in cp_picks:
            cp_picks.append(pk)
    checkpoints = [dict(curve[pk - 1 - skip]) for pk in cp_picks]

    # Per-draft metadata (one row per complete draft, taking slot 0 of the sorted frame)
    first_rows = df.gather_every(n_picks)
    draft_ids = first_rows["draft_id"].to_list()
    wins = _clean_count(
        first_rows["event_match_wins"].cast(pl.Float64).to_numpy()
        if "event_match_wins" in first_rows.columns
        else np.zeros(n_drafts)
    )
    losses = _clean_count(
        first_rows["event_match_losses"].cast(pl.Float64).to_numpy()
        if "event_match_losses" in first_rows.columns
        else np.zeros(n_drafts)
    )
    skill = (
        first_rows["user_game_win_rate_bucket"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        if "user_game_win_rate_bucket" in first_rows.columns
        else np.full(n_drafts, np.nan)
    )

    week_idx: np.ndarray | None = None
    if "draft_time" in first_rows.columns:
        dt_col = first_rows["draft_time"]
        if dt_col.dtype == pl.String:
            dt_col = dt_col.str.to_datetime(strict=False, time_unit="us")
        if dt_col.null_count() < n_drafts:
            ts = dt_col.dt.epoch("s").cast(pl.Float64).fill_null(float("nan")).to_numpy()
            fin_ts = ts[np.isfinite(ts)]
            if len(fin_ts):
                t0 = float(np.min(fin_ts))
                week_idx = np.where(np.isfinite(ts), np.floor((ts - t0) / (7.0 * 86400.0)), np.nan)

    # Observed match-win contrasts at P1p8 (primary) and end of Pack 1 (P1p14)
    has_model_vals = bool(np.isfinite(pick_vals).any())
    use_early_quality = has_model_vals and (not provisional_model)
    if provisional_model:
        quality_adjustment_note = (
            "Early pick quality adjustment skipped: provisional model card values come from the same drafts."
        )
    elif use_early_quality:
        quality_adjustment_note = (
            "Early pick quality adjustment kept: card values come from the full-game Sealed model, not these draft picks."
        )
    else:
        quality_adjustment_note = "Early pick quality adjustment unavailable: no model card values for this set."

    contrasts: dict[str, dict] = {}
    contrast_targets: list[tuple[str, int]] = []
    if n_picks + skip >= 8:
        contrast_targets.append(("P1p8", 8))
    if picks_per_pack >= 1 and picks_per_pack <= n_picks and picks_per_pack != 8:
        contrast_targets.append((f"P1p{picks_per_pack}", picks_per_pack))

    for lbl, cp in contrast_targets:
        eq: np.ndarray | None = None
        if use_early_quality:
            sub_v = pick_vals[:, :cp - skip]
            cnt_v = np.isfinite(sub_v).sum(axis=1)
            sum_v = np.where(np.isfinite(sub_v), sub_v, 0.0).sum(axis=1)
            eq = np.where(cnt_v > 0, sum_v / np.where(cnt_v > 0, cnt_v, 1.0), np.nan)
        con = _fit_commitment_contrast(
            lbl,
            cp,
            draft_ids,
            C[:, cp - 1 - skip],
            wins,
            losses,
            skill,
            eq,
            week_idx,
            min_drafts=min_contrast_drafts,
        )
        con["provisional_model"] = bool(provisional_model)
        con["quality_adjustment_note"] = quality_adjustment_note
        contrasts[lbl] = con

    primary_contrast = contrasts.get("P1p8") or (next(iter(contrasts.values())) if contrasts else None)

    return _py(
        dict(
            available=True,
            reason="",
            observed_note=OBSERVED_NOTE,
            provisional_model=bool(provisional_model),
            quality_adjustment_note=quality_adjustment_note,
            n_drafts=n_drafts,
            n_total_drafts=n_total_drafts,
            n_picks=n_picks,
            first_pick=1 + skip,
            picks_per_pack=picks_per_pack,
            matched_card_names=matched_names,
            curve=curve,
            checkpoints=checkpoints,
            contrast=primary_contrast,
            contrasts=contrasts,
        )
    )


# ---------------------------------------------------------------------------------------------
# portable caching & set-level entrypoint
# ---------------------------------------------------------------------------------------------

def cache_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / CACHE_FILENAME


def _legacy_cache_path(set_code: str) -> Path:
    return config.model_dir(set_code.upper()) / CACHE_FILENAME


def _model_meta(set_code: str) -> dict:
    try:
        meta = json.loads((config.model_dir(set_code.upper()) / "meta.json").read_text(encoding="utf-8"))
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        return {}


def _model_built_at(set_code: str) -> str:
    return str(_model_meta(set_code).get("built_at") or "")


def _is_provisional_model(set_code: str) -> bool:
    return provisional.is_provisional_meta(_model_meta(set_code))


def _signature(set_code: str, pick_files: list) -> str:
    fps = sorted(str(f.fingerprint) for f in pick_files)
    return json.dumps([COMMITMENT_VERSION, fps, _model_built_at(set_code)])


def _read_cache(path: Path, expected_sig: str | None) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("version") != COMMITMENT_VERSION:
        return None
    if expected_sig is not None and d.get("signature") != expected_sig:
        return None
    if expected_sig is not None and "layout" not in d and int(d.get("n_total_drafts") or 0) > 2 * int(d.get("n_drafts") or 0):
        return None                        # up to 1.0.1 a set whose files lack the first pick lost (nearly) all its drafts: make it again
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_cards(set_code: str) -> pl.DataFrame | None:
    sc = set_code.upper()
    for p in (config.model_dir(sc) / "cards.parquet", config.corpus_dir(sc) / "cards.parquet"):
        if p.exists():
            try:
                return pl.read_parquet(p)
            except Exception:  # noqa: BLE001
                log.warning("_load_cards: failed, carrying on without it", exc_info=True)
                continue
    return None


def _unavailable(set_code: str, reason: str) -> dict:
    return dict(
        version=COMMITMENT_VERSION,
        available=False,
        set_code=set_code.upper(),
        reason=reason,
        observed_note=OBSERVED_NOTE,
        n_drafts=0,
        n_total_drafts=0,
        n_picks=0,
        picks_per_pack=0,
        curve=[],
        checkpoints=[],
        contrast=None,
        contrasts={},
    )


def color_commitment(
    set_code: str,
    *,
    refresh: bool = False,
    write_dir: Path | None = None,
    read_only: bool = False,
    min_contrast_drafts: int = MIN_CONTRAST_DRAFTS,
) -> dict:
    """Return the pip-weighted color commitment curve and observed contrast for `set_code`.

    - Reads registered PremierDraft pick files (`provisional.pick_files(set_code)`).
    - Caches portably in `sets/<SET>/cache/color_commitment.json` (zero absolute paths).
    - Supports `write_dir` (for `tools/bundle_sets.py` without writing to `APP_HOME`), `read_only=True`,
      and serving precomputed caches inside bundled ready-made sets when no local pick file exists.
    - Returns `available=False` with a clear plain message when no PremierDraft pick file exists.
    """
    sc = set_code.upper()
    pfiles = [f for f in provisional.pick_files(sc) if Path(f.path).exists()]
    cpath = (Path(write_dir) / CACHE_FILENAME) if write_dir is not None else cache_path(sc)

    if not pfiles:
        if not refresh and write_dir is None:
            for cand in (cpath, _legacy_cache_path(sc)):
                hit = _read_cache(cand, expected_sig=None)
                if hit is not None and hit.get("set_code") == sc and hit.get("available"):
                    return hit
        return _unavailable(sc, f"No PremierDraft pick file is registered for {sc}.")

    sig = _signature(sc, pfiles)
    if not refresh and write_dir is None and min_contrast_drafts == MIN_CONTRAST_DRAFTS:
        for cand in (cpath, _legacy_cache_path(sc)):
            hit = _read_cache(cand, expected_sig=sig)
            if hit is not None:
                return hit

    cards = _load_cards(sc)
    if cards is None:
        return _unavailable(sc, f"Card metadata is not available for {sc} yet.")

    paths = [Path(f.path) for f in pfiles]
    try:
        frames = [read_pick_columns(p) for p in paths]
    except (OSError, ValueError) as exc:
        return _unavailable(sc, str(exc))
    picks = pl.concat(frames, how="vertical_relaxed") if len(frames) > 1 else frames[0]

    is_prov = _is_provisional_model(sc)
    stats = compute_from_picks(
        picks,
        cards,
        min_contrast_drafts=min_contrast_drafts,
        provisional_model=is_prov,
    )
    out = dict(
        version=COMMITMENT_VERSION,
        signature=sig,
        set_code=sc,
        n_pick_files=len(paths),
        layout=1,
        **stats,
    )
    if not read_only and min_contrast_drafts == MIN_CONTRAST_DRAFTS:
        if write_dir is not None:
            if out.get("available"):
                _write_cache(cpath, out)
        else:
            try:
                _write_cache(cpath, out)
            except OSError:
                log.debug("could not write color commitment cache for %s", sc, exc_info=True)
    return out
