"""Observed splash economics by fixer count per set and Sealed format.

Purely descriptive analysis of real 17Lands Sealed games (read-only on corpus & model):
  - Restricts to 40-card Sealed decks with a 2-color main pair (`design.PAIRS`).
  - Splits splash decks by splash-fixer count using `sealed_lab.model.mana_sources`:
      `0-2` fixers, `3` fixers, and `4+` fixers.
  - Controls for confounders:
      1. Pilot skill + game covariates (`design.CovEncoder`: skill bins/linear, on-play, mulligans, event, time, opp colors).
      2. Main color pair fixed effects.
      3. Non-splash deck quality: sum of the set model's `beta_<fmt>` over the deck's non-splash, non-basic cards
         (excluding splashed spells so a splashed bomb does not bias the baseline match).
  - Standard errors are clustered by `draft_id` (`glm.cluster_se`) so games of one event sharing a pilot and pool are
    accounted for honestly.
  - Per-fixer-card breakdown is split-half gated (split by event via `crc32(draft_id) & 1`; the same players can be in
    both halves): each fixer card is compared against other splash decks (excluding the tested fixer's own beta from
    non-splash deck quality) and is listed ONLY when both halves agree in sign, clear the half-sample magnitude floor,
    and the full-sample estimate is Likely or Strong (`|z| >= 2.0`).

Cached per set & format at `sets/<SET>/cache/splash_economics_<fmt>.json` (portable stamp, zero absolute paths).
"""
from __future__ import annotations

import json
import logging
import os
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import config
from sealed_lab import report as R
from sealed_lab.model import design, glm
from sealed_lab.model import mana_sources as ms

log = logging.getLogger(__name__)

SPLASH_ECON_VERSION = 3
FORMATS = ("bo1", "bo3")
PT = R.PT                               # 25.0: logit -> percentage points of win rate near 50%
MIN_GAMES = 300                         # minimum 2-color games in format to estimate
MIN_BAND_DECKS = 30                     # minimum splash decks in a fixer band before showing an estimate
MIN_FIXER_DECKS = 40                    # minimum splash decks with a fixer card overall to test it
MIN_FIXER_GAMES = 100                   # minimum splash games with a fixer card overall to test it
MIN_FIXER_HALF_DECKS = 15               # minimum splash decks in EACH event-split half
MIN_FIXER_HALF_GAMES = 30               # minimum splash games in EACH event-split half
HALF_MIN_PP = 0.5                       # minimum absolute effect (pp) in EACH event-split half
Z_LIKELY = R.Z_LIKELY                   # 2.0
HALVES_NOTE = "Split by event (the same players can be in both halves)."

BAND_SPECS: tuple[tuple[str, str], ...] = (
    ("0_2", "0–2 fixers"),
    ("3", "3 fixers"),
    ("4_plus", "4+ fixers"),
)

OBSERVED_NOTE = (
    "Observed in 17Lands Sealed games only; fixers are non-basic lands and in-color spells that produce "
    "at least two colors or fetch lands (shared with the main report's fixer definition). "
    "The builder handles splashes through its mana model and does not use these figures."
)

_COLORS = ms.COLORS
_BIT = ms.BIT


# ---------------------------------------------------------------------------------------------
# helpers: color masks, event halves, fixer classification
# ---------------------------------------------------------------------------------------------

def color_mask(colors: str | None) -> int:
    m = 0
    for c in (colors or ""):
        if c in _BIT:
            m |= _BIT[c]
    return m


def event_half(draft_id: str) -> int:
    """Deterministic split of events into half 0 or half 1 via crc32 (the same players can be in both halves)."""
    return zlib.crc32(str(draft_id).encode("utf-8")) & 1


def fixer_band(n_fixers: int) -> str:
    if n_fixers <= 2:
        return "0_2"
    if n_fixers == 3:
        return "3"
    return "4_plus"


def _build_card_lookup(cards: pl.DataFrame) -> dict[int, dict]:
    """Per-card metadata and `mana_sources.SourceDesc` used to classify splashes and fixers."""
    cols = set(cards.columns)
    has_pips = all(f"pip_{c}" in cols for c in _COLORS)
    has_hybrid = "hybrid" in cols
    out: dict[int, dict] = {}
    for r in cards.iter_rows(named=True):
        cid = int(r["card_id"])
        name = str(r.get("name") or "")
        is_land = bool(r.get("is_land"))
        is_basic = bool(r.get("is_basic"))
        types = str(r.get("types") or "")
        text = str(r.get("oracle_text") or "")
        produces = str(r.get("produces") or "")
        mv = float(r.get("mana_value") or 0.0)
        cmask = color_mask(r.get("colors"))
        if has_pips:
            pmask = 0
            for c in _COLORS:
                if int(r.get(f"pip_{c}") or 0) > 0:
                    pmask |= _BIT[c]
            # Fall back to `colors` if pips are all zero on a colored non-land card (e.g. minimal table)
            cast_mask = pmask if pmask else cmask
        else:
            cast_mask = cmask
        hybrid = bool(r.get("hybrid")) if has_hybrid else False
        desc = ms.describe_card(name, types, text, produces, is_land, is_basic, mv)
        # Share the canonical mana-fixer classification with `sealed_lab.report.is_fixer_source`
        can_fix = bool(not is_basic and R.is_fixer_source(desc))
        land_can_fix = bool(can_fix and desc is not None and desc.land)
        spell_can_fix = bool(can_fix and desc is not None and not desc.land)
        out[cid] = dict(
            card_id=cid,
            name=name,
            is_land=is_land,
            is_basic=is_basic,
            cast_mask=cast_mask,
            hybrid=hybrid,
            desc=desc,
            land_can_fix=land_can_fix,
            spell_can_fix=spell_can_fix,
        )
    return out


def _card_needs_splash(info: dict, main_mask: int) -> bool:
    """True when a non-land card requires a color outside `main_mask` (respecting hybrid pips when available)."""
    if info["is_land"]:
        return False
    cm = info["cast_mask"]
    off = cm & (~main_mask)
    if off == 0:
        return False
    if info["hybrid"] and (cm & main_mask) != 0:
        return False
    return True


def _card_fixes_splash(info: dict, main_mask: int, splash_mask: int, basic_mask: int) -> bool:
    """True when this card is a splash fixer for a deck with `(main_mask, splash_mask, basic_mask)`."""
    if splash_mask == 0 or info["is_basic"]:
        return False
    desc = info["desc"]
    if desc is None:
        return False
    if info["is_land"]:
        if not info["land_can_fix"]:
            return False
    else:
        if not info["spell_can_fix"]:
            return False
        # A fixing spell that itself requires a splash color cannot fix the splash
        if _card_needs_splash(info, main_mask):
            return False
    prod = ms.static_colors(desc, basic_mask)
    return bool(prod & splash_mask)


# ---------------------------------------------------------------------------------------------
# deck-level features (fixer counts, fixer card presence, non-splash deck quality)
# ---------------------------------------------------------------------------------------------

def _deck_features(
    games: pl.DataFrame,
    deck_cards: pl.DataFrame,
    card_lookup: dict[int, dict],
    beta_map: dict[int, float],
    *,
    return_ns_contrib: bool = False,
):
    """Compute per-deck `(main_pair, is_splash, n_fixers, band, ns_quality)` for every 2-color deck in `games`.

    Returns:
      - `deck_df`: Polars DataFrame with columns `draft_id`, `deck_key`, `main_pair`, `is_splash`, `n_fixers`,
                   `band`, `ns_quality`
      - `fixer_decks`: `{card_id: {deck_key: copies}}` for cards acting as a splash fixer in splash decks
      - `deck_fixer_ids`: `{deck_key: [fixer card_ids]}` (not needed externally, kept for clarity)
    """
    # One row per (draft_id, deck_key) with its normalized 2-color main pair and splash colors
    decks = (
        games.group_by("draft_id", "deck_key")
        .agg(
            pl.col("main_colors").first().alias("main_colors"),
            pl.col("splash_colors").first().alias("splash_colors"),
        )
        .with_columns(
            pl.col("main_colors").map_elements(R.pair_group, return_dtype=pl.String).alias("main_pair"),
        )
        .filter(pl.col("main_pair").is_in(design.PAIRS))
    )
    if decks.height == 0:
        empty = pl.DataFrame(
            schema={
                "draft_id": pl.String,
                "deck_key": pl.Int64,
                "main_pair": pl.String,
                "is_splash": pl.Boolean,
                "n_fixers": pl.Int64,
                "band": pl.String,
                "ns_quality": pl.Float64,
            }
        )
        return empty, {}, {}

    dk_keys = decks.select(pl.col("deck_key").cast(pl.Int64)).unique()
    dc = (
        deck_cards.select(
            pl.col("deck_key").cast(pl.Int64),
            pl.col("card_id").cast(pl.Int64),
            pl.col("n").cast(pl.Int64),
        )
        .join(dk_keys, on="deck_key", how="semi")
    )

    # Group deck_cards into Python dict[deck_key -> list[(card_id, n)]]
    cards_by_deck: dict[int, list[tuple[int, int]]] = {}
    for dk, cid, n in dc.iter_rows():
        ni = int(n)
        if ni > 0:
            cards_by_deck.setdefault(int(dk), []).append((int(cid), ni))

    # Compute per-deck metrics once per unique (deck_key, main_pair, splash_colors)
    rows_out: list[dict] = []
    fixer_decks: dict[int, dict[int, int]] = {}
    deck_fixer_ids: dict[int, list[int]] = {}
    ns_card_contrib: dict[int, dict[tuple[int, str], float]] = {}
    memo: dict[tuple[int, str, str], tuple[bool, int, str, float, list[tuple[int, int]], list[tuple[int, float]]]] = {}

    for draft_id, dk_raw, main_pair, splash_raw in decks.select(
        "draft_id", "deck_key", "main_pair", "splash_colors"
    ).iter_rows():
        dk = int(dk_raw)
        sp_str = str(splash_raw or "")
        mkey = (dk, main_pair, sp_str)
        cached = memo.get(mkey)
        if cached is None:
            main_mask = color_mask(main_pair)
            splash_mask = color_mask(sp_str) & (~main_mask)
            is_splash = bool(splash_mask != 0)
            clist = cards_by_deck.get(dk, [])

            # Basic land colors present in the deck (for basic-land fetchers)
            basic_mask = 0
            for cid, _n in clist:
                info = card_lookup.get(cid)
                if info is not None and info["is_basic"] and info["desc"] is not None:
                    basic_mask |= info["desc"].basic_col

            # Non-splash deck quality (sum of beta over non-basic, non-splash cards) + fixer count
            ns_q = 0.0
            n_fix = 0
            f_used: list[tuple[int, int]] = []
            ns_fix_terms: list[tuple[int, float]] = []
            for cid, copies in clist:
                info = card_lookup.get(cid)
                if info is None:
                    continue
                if not info["is_basic"] and not _card_needs_splash(info, main_mask):
                    term = copies * beta_map.get(cid, 0.0)
                    ns_q += term
                    if info["desc"] is not None and term != 0.0:
                        ns_fix_terms.append((cid, float(term)))
                if is_splash and _card_fixes_splash(info, main_mask, splash_mask, basic_mask):
                    n_fix += copies
                    f_used.append((cid, copies))

            band = fixer_band(n_fix) if is_splash else "no_splash"
            cached = (is_splash, n_fix, band, ns_q, f_used, ns_fix_terms)
            memo[mkey] = cached

        is_splash, n_fix, band, ns_q, f_used, ns_fix_terms = cached
        if ns_fix_terms:
            dk_mp = (dk, main_pair)
            for cid, term in ns_fix_terms:
                ns_card_contrib.setdefault(cid, {})[dk_mp] = term
        if is_splash and f_used:
            deck_fixer_ids[dk] = [cid for cid, _ in f_used]
            for cid, copies in f_used:
                fixer_decks.setdefault(cid, {})[dk] = copies
        rows_out.append(
            dict(
                draft_id=str(draft_id),
                deck_key=dk,
                main_pair=main_pair,
                is_splash=is_splash,
                n_fixers=n_fix,
                band=band,
                ns_quality=ns_q,
            )
        )

    deck_df = pl.DataFrame(
        rows_out,
        schema={
            "draft_id": pl.String,
            "deck_key": pl.Int64,
            "main_pair": pl.String,
            "is_splash": pl.Boolean,
            "n_fixers": pl.Int64,
            "band": pl.String,
            "ns_quality": pl.Float64,
        },
    )
    if return_ns_contrib:
        return deck_df, fixer_decks, deck_fixer_ids, ns_card_contrib
    return deck_df, fixer_decks, deck_fixer_ids


# ---------------------------------------------------------------------------------------------
# confounder-adjusted logistic regression (skill + main pair + non-splash deck quality)
# ---------------------------------------------------------------------------------------------

def _build_fixed_design(g: pl.DataFrame) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build `[CovEncoder | main_pair dummies]` matrix, prior sigmas, targets, and cluster groups."""
    enc = design.CovEncoder.fit(g)
    C_cov = sp.csr_matrix(enc.transform(g))
    sig_parts = [enc.sigma]
    blocks: list[sp.csr_matrix] = [C_cov]

    # Main color pair fixed effects (most common pair as reference level)
    pairs = g["main_pair"].to_numpy()
    uniq_pairs, cnts = np.unique(pairs, return_counts=True)
    order = np.argsort(-cnts)
    ordered_pairs = uniq_pairs[order].tolist()
    others = ordered_pairs[1:]
    if others:
        ix = {p: i for i, p in enumerate(others)}
        r_idx = np.nonzero(np.isin(pairs, others))[0]
        c_idx = np.array([ix[p] for p in pairs[r_idx]], dtype=np.int64)
        D_pair = sp.csr_matrix((np.ones(len(r_idx)), (r_idx, c_idx)), shape=(g.height, len(others)))
        blocks.append(D_pair)
        sig_parts.append(np.full(len(others), 10.0))

    C_fixed = sp.hstack(blocks, format="csr")
    sig_fixed = np.concatenate(sig_parts)
    y = g["won"].cast(pl.Float64).to_numpy()
    grp = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1].astype(np.int64)
    return C_fixed, sig_fixed, y, grp


def _build_quality_cols(q: np.ndarray) -> tuple[sp.csr_matrix | None, np.ndarray]:
    """Standardized linear term + 2 tertile hinge knots for non-splash deck quality."""
    q = np.asarray(q, dtype=float)
    q_sd = float(np.std(q))
    if np.isfinite(q_sd) and q_sd > 1e-8:
        qz = np.clip((q - float(np.mean(q))) / q_sd, -5.0, 5.0)
        k1, k2 = float(np.percentile(qz, 100.0 / 3.0)), float(np.percentile(qz, 200.0 / 3.0))
        q_cols = [qz]
        q_sigs = [10.0]
        if k2 > k1 + 1e-6:
            q_cols.append(np.maximum(qz - k1, 0.0))
            q_cols.append(np.maximum(qz - k2, 0.0))
            q_sigs += [5.0, 5.0]
        return sp.csr_matrix(np.column_stack(q_cols)), np.array(q_sigs, dtype=float)
    return None, np.zeros(0, dtype=float)


def _assemble_base(
    C_fixed: sp.csr_matrix, sig_fixed: np.ndarray, q: np.ndarray
) -> tuple[sp.csr_matrix, np.ndarray]:
    Q_mat, q_sigs = _build_quality_cols(q)
    if Q_mat is None:
        return C_fixed, sig_fixed
    return sp.hstack([C_fixed, Q_mat], format="csr"), np.concatenate([sig_fixed, q_sigs])


def _build_base_design(g: pl.DataFrame) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build `[CovEncoder | main_pair dummies | non-splash deck quality spline]` matrix and cluster groups."""
    C_fixed, sig_fixed, y, grp = _build_fixed_design(g)
    C_base, sig_base = _assemble_base(C_fixed, sig_fixed, g["ns_quality"].to_numpy().astype(float))
    return C_base, sig_base, y, grp


def _fit_contrasts(
    C_base: sp.csr_matrix,
    sig_base: np.ndarray,
    y: np.ndarray,
    grp: np.ndarray,
    extra: sp.csr_matrix,
    extra_sigma: np.ndarray,
    L: np.ndarray,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit penalised logistic regression with `extra` columns and compute cluster-robust SEs for contrast matrix `L`."""
    C = sp.hstack([C_base, extra], format="csr")
    sig = np.concatenate([sig_base, extra_sigma])
    prob = glm.Problem(y=y, C=C)
    init = None
    if x0 is not None and len(x0) == len(sig_base):
        init = np.concatenate([x0, np.zeros(len(extra_sigma))])
    res = glm.fit(prob, np.zeros(len(sig)), sig, x0=init, maxiter=500)
    _lap, _rob, _cl, c_rob = glm.cluster_se(prob, res.coef, sig, grp, contrasts=L)
    est = L @ res.coef
    return est, c_rob, res.coef


def _effect_dict(eff_pp: float, se_pp: float) -> dict:
    z = eff_pp / se_pp if se_pp > 0 else None
    return dict(
        effect_pp=float(eff_pp),
        se_pp=float(se_pp),
        ci_lo=float(eff_pp - 1.96 * se_pp),
        ci_hi=float(eff_pp + 1.96 * se_pp),
        z=float(z) if z is not None else None,
        badge=R.badge_of(z),
        range=R.range_text(eff_pp, se_pp),
    )


# ---------------------------------------------------------------------------------------------
# core pure computation
# ---------------------------------------------------------------------------------------------

def compute_from_tables(
    cards: pl.DataFrame,
    games: pl.DataFrame,
    deck_cards: pl.DataFrame,
    beta_by_card_id: dict[int, float],
    *,
    min_games: int = MIN_GAMES,
    min_band_decks: int = MIN_BAND_DECKS,
    min_fixer_decks: int = MIN_FIXER_DECKS,
    min_fixer_games: int = MIN_FIXER_GAMES,
    min_fixer_half_decks: int = MIN_FIXER_HALF_DECKS,
    min_fixer_half_games: int = MIN_FIXER_HALF_GAMES,
    half_min_pp: float = HALF_MIN_PP,
) -> dict:
    """Compute splash economics by fixer count and split-half-gated per-fixer-card breakdown from raw tables.

    All inputs are read-only Polars DataFrames + `{card_id: beta}` mapping for the target format.
    """
    card_lookup = _build_card_lookup(cards)
    g0 = games.with_columns(
        pl.col("draft_id").cast(pl.String),
        pl.col("deck_key").cast(pl.Int64),
        pl.col("main_colors").fill_null(""),
        pl.col("splash_colors").fill_null(""),
    )
    deck_df, fixer_decks, _, ns_card_contrib = _deck_features(
        g0, deck_cards, card_lookup, beta_by_card_id, return_ns_contrib=True
    )
    if deck_df.height == 0:
        return dict(
            available=False,
            too_few=True,
            reason="Not enough 2-color Sealed decks in this format.",
            n_decks=0,
            n_games=0,
            n_splash_decks=0,
            n_splash_games=0,
            n_no_splash_decks=0,
            n_no_splash_games=0,
            overall_splash=None,
            bands=[],
            fixer_cards=[],
            n_fixers_tested=0,
            n_fixers_replicated=0,
            fixer_halves_ran=False,
            fixer_halves_skipped_reason="",
            halves_note=HALVES_NOTE,
            min_band_decks=int(min_band_decks),
            min_fixer_decks=int(min_fixer_decks),
            min_fixer_half_decks=int(min_fixer_half_decks),
            half_min_pp=float(half_min_pp),
            note=OBSERVED_NOTE,
        )

    g = g0.join(deck_df, on=["draft_id", "deck_key"], how="inner")
    n_games = g.height
    n_decks = deck_df.height
    no_sp_decks = deck_df.filter(~pl.col("is_splash"))
    sp_decks = deck_df.filter(pl.col("is_splash"))
    n_no_sp_decks = no_sp_decks.height
    n_sp_decks = sp_decks.height
    n_no_sp_games = int(g.filter(~pl.col("is_splash")).height)
    n_sp_games = int(g.filter(pl.col("is_splash")).height)

    if n_games < int(min_games) or n_no_sp_decks < 10 or n_sp_decks < 10:
        return dict(
            available=False,
            too_few=True,
            reason="Not enough 2-color Sealed games in this format for splash economics.",
            n_decks=n_decks,
            n_games=n_games,
            n_splash_decks=n_sp_decks,
            n_splash_games=n_sp_games,
            n_no_splash_decks=n_no_sp_decks,
            n_no_splash_games=n_no_sp_games,
            overall_splash=None,
            bands=[],
            fixer_cards=[],
            n_fixers_tested=0,
            n_fixers_replicated=0,
            fixer_halves_ran=False,
            fixer_halves_skipped_reason="",
            halves_note=HALVES_NOTE,
            min_band_decks=int(min_band_decks),
            min_fixer_decks=int(min_fixer_decks),
            min_fixer_half_decks=int(min_fixer_half_decks),
            half_min_pp=float(half_min_pp),
            note=OBSERVED_NOTE,
        )

    # --- 1. Main fixer-band regression (0-2, 3, 4+ fixers vs matched no-splash decks)
    C_fixed, sig_fixed, y, grp = _build_fixed_design(g)
    q_full = g["ns_quality"].to_numpy().astype(float)
    C_base, sig_base = _assemble_base(C_fixed, sig_fixed, q_full)
    k_base = C_base.shape[1]
    band_arr = g["band"].to_numpy()
    won_arr = y

    band_counts_decks = {
        b: int(sp_decks.filter(pl.col("band") == b).height) for b, _ in BAND_SPECS
    }
    band_counts_games = {
        b: int((band_arr == b).sum()) for b, _ in BAND_SPECS
    }
    active_bands = [b for b, _ in BAND_SPECS if band_counts_games[b] > 0]

    # Fit base-only model once to warm-start per-fixer regressions
    base_prob = glm.Problem(y=y, C=C_base)
    base_coef = glm.fit(base_prob, np.zeros(k_base), sig_base, maxiter=400).coef

    band_cols = np.column_stack([(band_arr == b).astype(float) for b in active_bands])
    extra_bands = sp.csr_matrix(band_cols)
    ncol_b = k_base + len(active_bands)

    # Contrasts: one row per active band + one final row for game-weighted overall splash effect
    L = np.zeros((len(active_bands) + 1, ncol_b))
    tot_active_games = sum(band_counts_games[b] for b in active_bands)
    for i, b in enumerate(active_bands):
        L[i, k_base + i] = 1.0
        if tot_active_games > 0:
            L[len(active_bands), k_base + i] = float(band_counts_games[b]) / float(tot_active_games)

    est_b, se_b, _ = _fit_contrasts(
        C_base, sig_base, y, grp, extra_bands, np.full(len(active_bands), 10.0), L, x0=base_coef
    )
    band_idx = {b: i for i, b in enumerate(active_bands)}

    no_sp_mask = ~g["is_splash"].to_numpy()
    no_sp_raw_wr = float(won_arr[no_sp_mask].mean()) if no_sp_mask.any() else None
    no_sp_mean_q = float(no_sp_decks["ns_quality"].mean()) if n_no_sp_decks else None

    bands_out: list[dict] = []
    for key, label in BAND_SPECS:
        nd = band_counts_decks[key]
        ng = band_counts_games[key]
        sh = float(nd) / float(n_sp_decks) if n_sp_decks > 0 else 0.0
        b_mask = band_arr == key
        raw_wr = float(won_arr[b_mask].mean()) if ng > 0 else None
        b_decks = sp_decks.filter(pl.col("band") == key)
        mean_q = float(b_decks["ns_quality"].mean()) if nd > 0 else None
        hidden = nd < int(min_band_decks) or key not in band_idx
        row: dict = dict(
            key=key,
            label=label,
            n_decks=nd,
            n_games=ng,
            share_of_splash=sh,
            raw_wr=raw_wr,
            mean_ns_quality=mean_q,
            hidden=hidden,
        )
        if not hidden:
            i = band_idx[key]
            row.update(_effect_dict(PT * float(est_b[i]), PT * float(se_b[i])))
        else:
            row.update(effect_pp=None, se_pp=None, ci_lo=None, ci_hi=None, z=None, badge="weak", range="")
        bands_out.append(row)

    overall_splash = dict(
        n_decks=n_sp_decks,
        n_games=n_sp_games,
        share_of_decks=float(n_sp_decks) / float(n_decks),
        **_effect_dict(PT * float(est_b[len(active_bands)]), PT * float(se_b[len(active_bands)])),
    )

    # --- 2. Per-fixer-card breakdown (split-half gated on crc32(draft_id) & 1)
    draft_ids_g = g["draft_id"].to_list()
    halves_g = np.array([event_half(d) for d in draft_ids_g], dtype=np.int8)
    g_h0 = g.filter(pl.Series("_h", halves_g == 0))
    g_h1 = g.filter(pl.Series("_h", halves_g == 1))

    # Map each (draft_id, deck_key) splash deck to its half for fast candidate floor filtering
    sp_dids = sp_decks["draft_id"].to_list()
    sp_dks = sp_decks["deck_key"].to_list()
    sp_halves = [event_half(d) for d in sp_dids]
    dk_to_sp_rows: dict[int, list[int]] = {}
    for idx_r, dk in enumerate(sp_dks):
        dk_to_sp_rows.setdefault(int(dk), []).append(idx_r)

    g_is_sp = g["is_splash"].to_numpy()
    g_dk = g["deck_key"].to_numpy()

    # Pre-filter candidate fixer cards that meet full & per-half deck and game floors
    candidates: list[tuple[int, int, int, int, int, int, int]] = []
    for cid, dmap in fixer_decks.items():
        dk_set = set(dmap.keys())
        nd_h0 = nd_h1 = 0
        for dk in dk_set:
            for r_i in dk_to_sp_rows.get(dk, ()):
                if sp_halves[r_i] == 0:
                    nd_h0 += 1
                else:
                    nd_h1 += 1
        nd_tot = nd_h0 + nd_h1
        if nd_tot < int(min_fixer_decks) or nd_h0 < int(min_fixer_half_decks) or nd_h1 < int(min_fixer_half_decks):
            continue
        in_fix = g_is_sp & np.isin(g_dk, list(dk_set))
        ng_tot = int(in_fix.sum())
        ng_h0 = int((in_fix & (halves_g == 0)).sum())
        ng_h1 = int((in_fix & (halves_g == 1)).sum())
        if ng_tot < int(min_fixer_games) or ng_h0 < int(min_fixer_half_games) or ng_h1 < int(min_fixer_half_games):
            continue
        candidates.append((cid, nd_tot, ng_tot, nd_h0, nd_h1, ng_h0, ng_h1))

    fixer_cards: list[dict] = []
    n_fixers_tested = 0
    fixer_halves_ran = bool(candidates and g_h0.height >= 60 and g_h1.height >= 60)
    fixer_halves_skipped_reason = ""
    if candidates and not fixer_halves_ran:
        fixer_halves_skipped_reason = (
            f"Split-half fixer check did not run because a half had fewer than 60 games "
            f"({g_h0.height} and {g_h1.height} games)."
        )
    if fixer_halves_ran:
        C_fix_h0, sig_fix_h0, y_h0, grp_h0 = _build_fixed_design(g_h0)
        C_fix_h1, sig_fix_h1, y_h1, grp_h1 = _build_fixed_design(g_h1)
        q_h0 = g_h0["ns_quality"].to_numpy().astype(float)
        q_h1 = g_h1["ns_quality"].to_numpy().astype(float)
        C_h0, sig_h0 = _assemble_base(C_fix_h0, sig_fix_h0, q_h0)
        C_h1, sig_h1 = _assemble_base(C_fix_h1, sig_fix_h1, q_h1)
        coef_h0 = glm.fit(glm.Problem(y=y_h0, C=C_h0), np.zeros(C_h0.shape[1]), sig_h0, maxiter=400).coef
        coef_h1 = glm.fit(glm.Problem(y=y_h1, C=C_h1), np.zeros(C_h1.shape[1]), sig_h1, maxiter=400).coef
        sp_h0 = g_h0["is_splash"].to_numpy()
        dk_h0 = g_h0["deck_key"].to_numpy()
        sp_h1 = g_h1["is_splash"].to_numpy()
        dk_h1 = g_h1["deck_key"].to_numpy()
        dk_mp_full = list(zip(g_dk.tolist(), g["main_pair"].to_list()))
        dk_mp_h0 = list(zip(dk_h0.tolist(), g_h0["main_pair"].to_list()))
        dk_mp_h1 = list(zip(dk_h1.tolist(), g_h1["main_pair"].to_list()))

        def _fit_one(
            C_fix,
            sig_fix,
            q_vec,
            dk_mp_list,
            y_b,
            grp_b,
            sp_b,
            dk_b,
            dk_arr,
            contrib_map,
            x0_b,
        ) -> tuple[float, float] | None:
            has_f = sp_b & np.isin(dk_b, dk_arr)
            other_sp = sp_b & (~has_f)
            if not has_f.any() or not other_sp.any():
                return None
            if contrib_map:
                sub = np.fromiter((contrib_map.get(k_dm, 0.0) for k_dm in dk_mp_list), dtype=float, count=len(dk_mp_list))
                q_adj = q_vec - sub
            else:
                q_adj = q_vec
            C_b, sig_b = _assemble_base(C_fix, sig_fix, q_adj)
            k_b = C_b.shape[1]
            ex = sp.csr_matrix(np.column_stack([has_f.astype(float), other_sp.astype(float)]))
            Lf = np.zeros((1, k_b + 2))
            Lf[0, k_b] = 1.0
            Lf[0, k_b + 1] = -1.0
            x0_use = x0_b if (x0_b is not None and len(x0_b) == k_b) else None
            est, se, _ = _fit_contrasts(C_b, sig_b, y_b, grp_b, ex, np.full(2, 10.0), Lf, x0=x0_use)
            return PT * float(est[0]), PT * float(se[0])

        for cid, nd_tot, ng_tot, nd_h0, nd_h1, ng_h0, ng_h1 in candidates:
            dk_arr = np.fromiter(fixer_decks[cid].keys(), dtype=np.int64)
            cmap = ns_card_contrib.get(cid)
            try:
                r_full = _fit_one(C_fixed, sig_fixed, q_full, dk_mp_full, y, grp, g_is_sp, g_dk, dk_arr, cmap, base_coef)
                r_h0 = _fit_one(C_fix_h0, sig_fix_h0, q_h0, dk_mp_h0, y_h0, grp_h0, sp_h0, dk_h0, dk_arr, cmap, coef_h0)
                r_h1 = _fit_one(C_fix_h1, sig_fix_h1, q_h1, dk_mp_h1, y_h1, grp_h1, sp_h1, dk_h1, dk_arr, cmap, coef_h1)
            except Exception:  # noqa: BLE001 - one candidate fit never fails the whole report
                log.debug("fixer card fit failed for card_id=%s", cid, exc_info=True)
                continue
            if r_full is None or r_h0 is None or r_h1 is None:
                continue
            n_fixers_tested += 1
            eff_full, se_full = r_full
            eff_h0, se_h0 = r_h0
            eff_h1, se_h1 = r_h1

            z_full = eff_full / se_full if se_full > 0 else 0.0
            same_sign = (eff_h0 * eff_full > 0.0) and (eff_h1 * eff_full > 0.0)
            both_floor = (abs(eff_h0) >= float(half_min_pp)) and (abs(eff_h1) >= float(half_min_pp))
            if abs(z_full) >= Z_LIKELY and same_sign and both_floor:
                info = card_lookup[cid]
                fixer_cards.append(
                    dict(
                        card_id=int(cid),
                        name=info["name"],
                        category=info["desc"].cat if info["desc"] is not None else "",
                        is_land=bool(info["is_land"]),
                        n_decks=nd_tot,
                        n_games=ng_tot,
                        n_decks_h0=nd_h0,
                        n_decks_h1=nd_h1,
                        n_games_h0=ng_h0,
                        n_games_h1=ng_h1,
                        halves_pp=[round(eff_h0, 2), round(eff_h1, 2)],
                        halves_se_pp=[round(se_h0, 2), round(se_h1, 2)],
                        **_effect_dict(eff_full, se_full),
                    )
                )

    fixer_cards.sort(key=lambda r: (-r["effect_pp"], r["name"]))

    return R._py(
        dict(
            available=True,
            too_few=False,
            reason="",
            n_decks=n_decks,
            n_games=n_games,
            n_splash_decks=n_sp_decks,
            n_splash_games=n_sp_games,
            n_no_splash_decks=n_no_sp_decks,
            n_no_splash_games=n_no_sp_games,
            no_splash_raw_wr=no_sp_raw_wr,
            no_splash_mean_ns_quality=no_sp_mean_q,
            overall_splash=overall_splash,
            bands=bands_out,
            fixer_cards=fixer_cards,
            n_fixers_tested=n_fixers_tested,
            n_fixers_replicated=len(fixer_cards),
            fixer_halves_ran=fixer_halves_ran,
            fixer_halves_skipped_reason=fixer_halves_skipped_reason,
            halves_note=HALVES_NOTE,
            min_band_decks=int(min_band_decks),
            min_fixer_decks=int(min_fixer_decks),
            min_fixer_half_decks=int(min_fixer_half_decks),
            half_min_pp=float(half_min_pp),
            note=OBSERVED_NOTE,
        )
    )


# ---------------------------------------------------------------------------------------------
# portable caching & set entry point
# ---------------------------------------------------------------------------------------------

def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"splash_economics_{fmt}.json"


def _read_json(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _corpus_stamp(set_code: str) -> str:
    man = _read_json(config.corpus_dir(set_code.upper()) / "manifest.json")
    return str(man.get("built_at") or "") if man else ""


def make_stamp(set_code: str, fmt: str, model_meta: dict | None) -> str | None:
    """Portable stamp keyed by model `built_at` + corpus manifest `built_at` + format + version (zero paths)."""
    if not model_meta:
        return None
    m_built = str(model_meta.get("built_at") or "")
    c_built = _corpus_stamp(set_code)
    if not m_built and not c_built:
        return None
    return f"{m_built}|c{c_built}|v{SPLASH_ECON_VERSION}|{fmt}"


def _read_cache(path: Path, set_code: str, fmt: str, expected_stamp: str | None) -> dict | None:
    d = _read_json(path)
    if d is None:
        return None
    if d.get("version") != SPLASH_ECON_VERSION:
        return None
    if d.get("set_code") != set_code.upper() or d.get("fmt") != fmt:
        return None
    if expected_stamp is not None and d.get("stamp") != expected_stamp:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_model_betas(set_code: str, fmt: str, corpus_cards: pl.DataFrame, model=None) -> dict[int, float] | None:
    """Map `{corpus_card_id: beta_<fmt>}` aligned by card name when model and corpus ids differ."""
    col = f"beta_{fmt}"
    if model is not None:
        mcards = model.cards
        if fmt not in model.formats:
            return None
        if col in mcards.columns:
            betas = mcards[col].to_numpy().astype(float)
            ids = mcards["card_id"].to_numpy().astype(int)
            names = mcards["name"].to_list()
        else:
            mcards_s = mcards.sort("card_id")
            betas = model.card_beta(fmt).astype(float)
            ids = mcards_s["card_id"].to_numpy().astype(int)
            names = mcards_s["name"].to_list()
    else:
        mp = config.model_dir(set_code.upper()) / "cards.parquet"
        if not mp.exists():
            return None
        mcards = pl.read_parquet(mp)
        if col not in mcards.columns:
            return None
        betas = mcards[col].to_numpy().astype(float)
        ids = mcards["card_id"].to_numpy().astype(int)
        names = mcards["name"].to_list()

    name_to_beta = {
        str(nm): float(b) for nm, b in zip(names, betas) if np.isfinite(b)
    }
    id_to_beta = {
        int(cid): float(b) for cid, b in zip(ids, betas) if np.isfinite(b)
    }
    out: dict[int, float] = {}
    for cid, nm in corpus_cards.select("card_id", "name").iter_rows():
        c = int(cid)
        s = str(nm)
        if s in name_to_beta:
            out[c] = name_to_beta[s]
        elif c in id_to_beta:
            out[c] = id_to_beta[c]
    return out


def _unavailable(sc: str, fmt: str, reason: str, stamp: str | None = None) -> dict:
    return dict(
        version=SPLASH_ECON_VERSION,
        stamp=stamp,
        available=False,
        too_few=True,
        set_code=sc,
        fmt=fmt,
        reason=reason,
        n_decks=0,
        n_games=0,
        n_splash_decks=0,
        n_splash_games=0,
        n_no_splash_decks=0,
        n_no_splash_games=0,
        overall_splash=None,
        bands=[],
        fixer_cards=[],
        n_fixers_tested=0,
        n_fixers_replicated=0,
        min_band_decks=MIN_BAND_DECKS,
        min_fixer_decks=MIN_FIXER_DECKS,
        min_fixer_half_decks=MIN_FIXER_HALF_DECKS,
        half_min_pp=HALF_MIN_PP,
        note=OBSERVED_NOTE,
        cached=False,
    )


def splash_economics(
    set_code: str,
    fmt: str = "bo3",
    *,
    refresh: bool = False,
    write_dir: Path | None = None,
    read_only: bool = False,
    model=None,
) -> dict:
    """Return observed splash economics by fixer count for `(set_code, fmt)`.

    Supports:
      - portable disk cache at `sets/<SET>/cache/splash_economics_<fmt>.json`
      - `write_dir`: write directly into `write_dir` without touching `APP_HOME` (used by `tools/bundle_sets.py`)
      - `read_only=True`: never writes any file to disk
      - bundled ready-made sets: serves precomputed cache if corpus tables are absent
    """
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")

    cpath = (Path(write_dir) / f"splash_economics_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    meta = getattr(model, "meta", None) if model is not None else _read_json(config.model_dir(sc) / "meta.json")
    stamp = make_stamp(sc, fmt, meta)

    cd = config.corpus_dir(sc)
    req_corpus = [cd / fn for fn in ("cards.parquet", "games.parquet", "decks.parquet", "deck_cards.parquet")]
    has_corpus = all(p.exists() for p in req_corpus)

    # Serve cache when not refreshing (accept bundled cache without stamp verification if corpus is absent)
    if not refresh and write_dir is None:
        hit = _read_cache(cpath, sc, fmt, expected_stamp=stamp if has_corpus else None)
        if hit is not None:
            hit["cached"] = True
            return hit

    if not has_corpus:
        return _unavailable(sc, fmt, f"No corpus game data is available for {sc}.", stamp=stamp)

    if meta is None or fmt not in (meta.get("formats") or []):
        return _unavailable(sc, fmt, f"No {fmt.upper()} model is available for {sc}.", stamp=stamp)

    cards = pl.read_parquet(cd / "cards.parquet")
    beta_map = _load_model_betas(sc, fmt, cards, model=model)
    if beta_map is None:
        return _unavailable(sc, fmt, f"Model card values for {sc} ({fmt.upper()}) are not available.", stamp=stamp)

    games = R.load_games(sc, fmt)
    deck_cards = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])

    stats = compute_from_tables(cards, games, deck_cards, beta_map)
    out = dict(
        version=SPLASH_ECON_VERSION,
        stamp=stamp,
        set_code=sc,
        fmt=fmt,
        **stats,
    )
    if not read_only:
        try:
            _write_cache(cpath, out)
        except OSError:
            log.debug("could not write splash economics cache for %s %s", sc, fmt, exc_info=True)
    out["cached"] = False
    return out
