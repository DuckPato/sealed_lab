"""Purely descriptive "How each archetype wins" summary per set and Sealed format, computed from replay shards.

Reads per-game replay tables (`sets/<SET>/cache/replay/<fp>/games.parquet`) produced by `sealed_lab.ingest.replay`.
For each canonical 2-color pair (WU, WB, WR, WG, UB, UR, UG, BR, BG, RG) and named 3-color triad (WUB/Esper, WUR/Jeskai,
WUG/Bant, WBR/Mardu, WBG/Abzan, WRG/Naya, UBR/Grixis, UBG/Sultai, URG/Temur, BRG/Jund) meeting `MIN_GAMES` (200) replay
games, reports:
  - Short-game (<= 7 turns) and long-game (>= 11 turns) win rates, adjusted for pilot skill (and game covariates via
    `sealed_lab.model.design.CovEncoder` + penalised logistic regression `glm.fit` + draft-clustered delta-method SEs),
    with 95% confidence intervals and raw sample counts (`n_short`, `n_long`),
  - Mean winning turn (`num_turns` in won games, with SE, 95% CI, and `n_wins`),
  - Mana spent on own turns 1-4 (`mana_1..mana_4`, total and per-turn) vs own turns 5+ (`mana_5..mana_10`, total and per
    completed turn),
  - Creatures cast by turn 4 (`cre_1..cre_4` across games completing own turn 4).

Observed in replay games only; the builder does not use these figures.
Cached per set & format in `sets/<SET>/cache/archetype_wins_<fmt>.json` (portable across ready-made set bundles).
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import expit

from sealed_lab import config
from sealed_lab.ingest import replay
from sealed_lab.model import design, glm

log = logging.getLogger(__name__)

SUMMARY_VERSION = 1
SHORT_MAX_TURNS = 7
LONG_MIN_TURNS = 11
MIN_GAMES = 200
MIN_REGIME_GAMES = 30
FORMATS = ("bo1", "bo3")
EVENTS_FOR_FMT = {"bo1": ("Sealed",), "bo3": ("TradSealed",)}
COLORS = "WUBRG"
COLOR_NAMES = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
PAIRS = ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG")
TRIAD_NAMES = {
    "WUB": "Esper",
    "WUR": "Jeskai",
    "WUG": "Bant",
    "WBR": "Mardu",
    "WBG": "Abzan",
    "WRG": "Naya",
    "UBR": "Grixis",
    "UBG": "Sultai",
    "URG": "Temur",
    "BRG": "Jund",
}
OBSERVED_NOTE = "Observed in replay games only; the builder does not use these figures."
SHORT_LONG_DIFF_NOTE = "Short-minus-long difference CI is approximate, treats the regimes as independent."

_BASE_COLS = (
    "gid",
    "draft_id",
    "game_number",
    "game_time",
    "on_play",
    "won",
    "num_turns",
    "num_mulligans",
    "opp_num_mulligans",
    "main_colors",
    "opp_colors",
    "skill",
    "turns_done",
)
_MANA_EARLY = tuple(f"mana_{k}" for k in range(1, 5))
_MANA_LATE = tuple(f"mana_{k}" for k in range(5, replay.K_WIDE + 1))
_CRE_EARLY = tuple(f"cre_{k}" for k in range(1, 5))


def normalize_group(main_colors: str | None) -> str | None:
    """Canonical WUBRG key for 2-color pairs and 3-color triads; None for mono, 4+ colors, or empty."""
    if not main_colors:
        return None
    s = str(main_colors).upper()
    k = "".join(c for c in COLORS if c in s)
    return k if len(k) in (2, 3) else None


def group_label(key: str) -> str:
    """Human-readable label: 'White-Blue' for pairs, 'Blue-Black-Green (Sultai)' for named 3-color triads."""
    colors = "-".join(COLOR_NAMES[c] for c in key)
    triad = TRIAD_NAMES.get(key)
    return f"{colors} ({triad})" if triad else colors


def _ensure_covariate_cols(df: pl.DataFrame) -> pl.DataFrame:
    """Ensure every column required by `design.CovEncoder` is present with safe defaults."""
    exprs: list[pl.Expr] = []
    cols = set(df.columns)
    if "event" not in cols:
        exprs.append(pl.lit("Sealed").alias("event"))
    if "game_time" not in cols:
        exprs.append(pl.lit(None, dtype=pl.Datetime("us")).alias("game_time"))
    if "game_number" not in cols:
        exprs.append(pl.lit(1, dtype=pl.Int16).alias("game_number"))
    if "on_play" not in cols:
        exprs.append(pl.lit(False).alias("on_play"))
    if "num_mulligans" not in cols:
        exprs.append(pl.lit(0, dtype=pl.Int8).alias("num_mulligans"))
    if "opp_num_mulligans" not in cols:
        exprs.append(pl.lit(0, dtype=pl.Int8).alias("opp_num_mulligans"))
    if "opp_colors" not in cols:
        exprs.append(pl.lit("").alias("opp_colors"))
    if "skill" not in cols:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("skill"))
    if "draft_id" not in cols:
        if "gid" in cols:
            exprs.append(pl.col("gid").cast(pl.String).alias("draft_id"))
        else:
            exprs.append(pl.int_range(pl.len()).cast(pl.String).alias("draft_id"))
    if exprs:
        df = df.with_columns(exprs)
    return df.with_columns(
        pl.col("draft_id").fill_null("").cast(pl.String),
        pl.col("opp_colors").fill_null("").cast(pl.String),
        pl.col("event").fill_null("Sealed").cast(pl.String),
    )


def _logit_ci(p: float, se_p: float, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a probability via logit-scale delta method (strictly inside [0, 1])."""
    p_clip = min(max(float(p), 1e-6), 1.0 - 1e-6)
    logit_p = math.log(p_clip / (1.0 - p_clip))
    se_logit = max(float(se_p), 0.0) / (p_clip * (1.0 - p_clip))
    return (float(expit(logit_p - z * se_logit)), float(expit(logit_p + z * se_logit)))


def _regime_win_rates(
    sub: pl.DataFrame,
    qualifying: list[str],
    min_regime_games: int,
) -> dict[str, dict]:
    """Skill-adjusted marginal win rate and draft-clustered 95% CI per qualifying archetype in one game-length regime.

    Fits `won ~ CovEncoder(pilot skill, on_play, mulligans, opponent colors, event, time) + archetype indicators` on all
    games in `sub` (non-qualifying color groups pooled into `_other`), then evaluates each archetype's marginal win rate
    standardized to the regime's covariate distribution, with delta-method SEs clustered by `draft_id`.
    """
    if sub.height == 0 or not qualifying:
        return {}
    sub = _ensure_covariate_cols(sub)
    qual_set = set(qualifying)
    grp_arr = np.array([g if g in qual_set else "_other" for g in sub["_arch"].to_list()], dtype=object)
    vals, cnts = np.unique(grp_arr, return_counts=True)
    counts = {str(v): int(c) for v, c in zip(vals, cnts)}
    elig = [k for k in qualifying if counts.get(k, 0) >= int(min_regime_games)]
    if not elig:
        return {}

    # Reference level = most common group in this regime
    ref = max(counts, key=lambda k: (counts[k], k))
    others = sorted(k for k in counts if k != ref)
    ix = {k: i for i, k in enumerate(others)}

    enc = design.CovEncoder.fit(sub)
    C_cov = sp.csr_matrix(enc.transform(sub))
    k_cov = enc.k
    n = sub.height

    if others:
        rows_i = np.nonzero(np.isin(grp_arr, others))[0]
        cols_i = np.array([ix[str(v)] for v in grp_arr[rows_i]], dtype=np.int64)
        D = sp.csr_matrix((np.ones(len(rows_i), dtype=float), (rows_i, cols_i)), shape=(n, len(others)))
        X = sp.hstack([C_cov, D], format="csr")
        sig = np.concatenate([enc.sigma, np.full(len(others), 10.0)])
    else:
        X = C_cov
        sig = enc.sigma

    y = sub["won"].cast(pl.Float64).to_numpy()
    prob = glm.Problem(y=y, C=X)
    res = glm.fit(prob, np.zeros(len(sig)), sig, maxiter=500)
    coef = res.coef
    gamma = coef[:k_cov]
    beta = coef[k_cov:]
    eta_base = np.asarray(C_cov @ gamma).ravel()

    # Build delta-method contrast rows: d(mean_i expit(eta_base_i + beta_a)) / d(gamma, beta)
    L = np.zeros((len(elig), len(sig)), dtype=float)
    p_hat: list[float] = []
    for row_i, key in enumerate(elig):
        b_a = 0.0 if key == ref else float(beta[ix[key]])
        pi = expit(eta_base + b_a)
        p_hat.append(float(pi.mean()))
        w = (pi * (1.0 - pi)) / float(n)
        L[row_i, :k_cov] = np.asarray(C_cov.T @ w).ravel()
        if key != ref:
            L[row_i, k_cov + ix[key]] = float(w.sum())

    cluster_ids = np.unique(sub["draft_id"].to_numpy(), return_inverse=True)[1].astype(np.int64)
    n_clusters = int(cluster_ids.max()) + 1 if n else 0
    _sl, _sr, c_lap, c_rob = glm.cluster_se(prob, coef, sig, cluster_ids, contrasts=L)

    out: dict[str, dict] = {}
    for row_i, key in enumerate(elig):
        p = p_hat[row_i]
        se = float(c_rob[row_i]) if n_clusters >= 5 else float(max(c_rob[row_i], c_lap[row_i]))
        lo, hi = _logit_ci(p, se)
        out[key] = dict(wr=p, se=se, lo=lo, hi=hi, n=counts[key])
    return out


def _mean_se_ci(s: pl.Series) -> tuple[float | None, float | None, float | None, float | None, int]:
    """(mean, se, lo95, hi95, n) for a numeric Series after dropping nulls."""
    v = s.drop_nulls().cast(pl.Float64)
    n = int(v.len())
    if n == 0:
        return (None, None, None, None, 0)
    m = float(v.mean())
    if n == 1:
        return (m, 0.0, m, m, 1)
    sd = float(v.std(ddof=1) or 0.0)
    se = sd / math.sqrt(float(n))
    return (m, se, m - 1.96 * se, m + 1.96 * se, n)


def _turn_metrics(part: pl.DataFrame) -> dict:
    """Compute mean winning turn, mana T1-4 vs T5+, and creatures cast by T4 on a replay games slice."""
    cols = set(part.columns)
    # 1. Mean winning turn (won games)
    won_turns = part.filter(pl.col("won").cast(pl.Boolean).fill_null(False))["num_turns"] if "num_turns" in cols else pl.Series([], dtype=pl.Float64)
    mwt, mwt_se, mwt_lo, mwt_hi, n_wins = _mean_se_ci(won_turns)

    # 2. Mana spent T1-4 (total and per turn across games completing own turns 1-4)
    mana_t1_4 = mana_t1_4_se = mana_t1_4_pt = None
    n_t4 = 0
    if all(c in cols for c in _MANA_EARLY):
        t4_cond = pl.all_horizontal([pl.col(c).is_not_null() for c in _MANA_EARLY])
        if "turns_done" in cols:
            t4_cond = t4_cond & (pl.col("turns_done").fill_null(0) >= 4)
        p4 = part.filter(t4_cond)
        if p4.height:
            m14 = p4.select(pl.sum_horizontal([pl.col(c).cast(pl.Float64) for c in _MANA_EARLY]).alias("m"))["m"]
            mana_t1_4, mana_t1_4_se, _, _, n_t4 = _mean_se_ci(m14)
            if mana_t1_4 is not None:
                mana_t1_4_pt = mana_t1_4 / 4.0

    # 3. Mana spent T5+ (turns 5..K_WIDE recorded in shard; total across T5-10 and per completed T5+ turn)
    mana_t5_plus = mana_t5_plus_pt = mana_t5_plus_pt_se = None
    n_t5 = 0
    late_cols = [c for c in _MANA_LATE if c in cols]
    if late_cols:
        cnt_expr = pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int32) for c in late_cols])
        tot_expr = pl.sum_horizontal([pl.col(c).fill_null(0).cast(pl.Float64) for c in late_cols])
        p5 = part.select(cnt_expr.alias("cnt"), tot_expr.alias("tot")).filter(pl.col("cnt") >= 1)
        if p5.height:
            mana_t5_plus, _, _, _, n_t5 = _mean_se_ci(p5["tot"])
            mana_t5_plus_pt, mana_t5_plus_pt_se, _, _, _ = _mean_se_ci(p5["tot"] / p5["cnt"].cast(pl.Float64))

    # 4. Creatures cast by turn 4 (own turns 1-4)
    cre_t4 = cre_t4_se = None
    n_cre_t4 = 0
    if all(c in cols for c in _CRE_EARLY):
        c4_cond = pl.all_horizontal([pl.col(c).is_not_null() for c in _CRE_EARLY])
        if "turns_done" in cols:
            c4_cond = c4_cond & (pl.col("turns_done").fill_null(0) >= 4)
        pc4 = part.filter(c4_cond)
        if pc4.height:
            c14 = pc4.select(pl.sum_horizontal([pl.col(c).cast(pl.Float64) for c in _CRE_EARLY]).alias("c"))["c"]
            cre_t4, cre_t4_se, _, _, n_cre_t4 = _mean_se_ci(c14)

    return dict(
        n_wins=n_wins,
        mean_win_turn=mwt,
        mean_win_turn_se=mwt_se,
        mean_win_turn_lo=mwt_lo,
        mean_win_turn_hi=mwt_hi,
        mana_t1_4=mana_t1_4,
        mana_t1_4_se=mana_t1_4_se,
        mana_t1_4_per_turn=mana_t1_4_pt,
        n_t4=n_t4,
        mana_t5_plus=mana_t5_plus,
        mana_t5_plus_per_turn=mana_t5_plus_pt,
        mana_t5_plus_per_turn_se=mana_t5_plus_pt_se,
        n_t5=n_t5,
        creatures_by_t4=cre_t4,
        creatures_by_t4_se=cre_t4_se,
        n_cre_t4=n_cre_t4,
    )


def compute_from_games(
    games: pl.DataFrame,
    *,
    min_games: int = MIN_GAMES,
    min_regime_games: int = MIN_REGIME_GAMES,
) -> dict:
    """Compute purely descriptive archetype win-profile metrics from a replay `games` DataFrame."""
    if games.height == 0 or "won" not in games.columns or "num_turns" not in games.columns or "main_colors" not in games.columns:
        return dict(
            n_games=0,
            n_short=0,
            n_long=0,
            min_games=int(min_games),
            min_regime_games=int(min_regime_games),
            short_max_turns=SHORT_MAX_TURNS,
            long_min_turns=LONG_MIN_TURNS,
            overall={},
            rows=[],
        )

    df = games.filter(pl.col("won").is_not_null() & pl.col("num_turns").is_not_null())
    if "gid" in df.columns:
        df = df.unique(subset=["gid"], keep="first")
    if df.height == 0:
        return dict(
            n_games=0,
            n_short=0,
            n_long=0,
            min_games=int(min_games),
            min_regime_games=int(min_regime_games),
            short_max_turns=SHORT_MAX_TURNS,
            long_min_turns=LONG_MIN_TURNS,
            overall={},
            rows=[],
        )

    df = df.with_columns(
        pl.col("main_colors").map_elements(normalize_group, return_dtype=pl.String).alias("_arch")
    )
    g_short = df.filter(pl.col("num_turns") <= SHORT_MAX_TURNS)
    g_long = df.filter(pl.col("num_turns") >= LONG_MIN_TURNS)

    n_games = int(df.height)
    n_short = int(g_short.height)
    n_long = int(g_long.height)
    overall = dict(
        n_games=n_games,
        n_short=n_short,
        n_long=n_long,
        short_wr_raw=float(g_short["won"].mean()) if n_short else None,
        long_wr_raw=float(g_long["won"].mean()) if n_long else None,
        **_turn_metrics(df),
    )

    counts_df = (
        df.filter(pl.col("_arch").is_not_null())
        .group_by("_arch")
        .len()
        .filter(pl.col("len") >= int(min_games))
        .sort(["len", "_arch"], descending=[True, False])
    )
    qualifying = counts_df["_arch"].to_list()
    if not qualifying:
        return dict(
            n_games=n_games,
            n_short=n_short,
            n_long=n_long,
            min_games=int(min_games),
            min_regime_games=int(min_regime_games),
            short_max_turns=SHORT_MAX_TURNS,
            long_min_turns=LONG_MIN_TURNS,
            short_minus_long_note=SHORT_LONG_DIFF_NOTE,
            overall=overall,
            rows=[],
        )

    short_stats = _regime_win_rates(g_short, qualifying, min_regime_games=min_regime_games)
    long_stats = _regime_win_rates(g_long, qualifying, min_regime_games=min_regime_games)

    rows: list[dict] = []
    for key in qualifying:
        part = df.filter(pl.col("_arch") == key)
        ps = part.filter(pl.col("num_turns") <= SHORT_MAX_TURNS)
        pl_ = part.filter(pl.col("num_turns") >= LONG_MIN_TURNS)
        ss = short_stats.get(key)
        ls = long_stats.get(key)
        tm = _turn_metrics(part)

        diff_pp = diff_se_pp = diff_lo_pp = diff_hi_pp = None
        if ss is not None and ls is not None:
            diff_pp = 100.0 * (ss["wr"] - ls["wr"])
            diff_se_pp = 100.0 * math.hypot(ss["se"], ls["se"])
            diff_lo_pp = diff_pp - 1.96 * diff_se_pp
            diff_hi_pp = diff_pp + 1.96 * diff_se_pp

        rows.append(
            dict(
                key=key,
                colors=key,
                kind="pair" if len(key) == 2 else "triad",
                triad=TRIAD_NAMES.get(key, ""),
                label=group_label(key),
                n_games=int(part.height),
                share=float(part.height) / float(n_games),
                n_short=int(ps.height),
                short_wr=ss["wr"] if ss else None,
                short_se=ss["se"] if ss else None,
                short_lo=ss["lo"] if ss else None,
                short_hi=ss["hi"] if ss else None,
                short_wr_raw=float(ps["won"].mean()) if ps.height else None,
                n_long=int(pl_.height),
                long_wr=ls["wr"] if ls else None,
                long_se=ls["se"] if ls else None,
                long_lo=ls["lo"] if ls else None,
                long_hi=ls["hi"] if ls else None,
                long_wr_raw=float(pl_["won"].mean()) if pl_.height else None,
                short_minus_long_pp=diff_pp,
                short_minus_long_se_pp=diff_se_pp,
                short_minus_long_lo_pp=diff_lo_pp,
                short_minus_long_hi_pp=diff_hi_pp,
                **tm,
            )
        )

    # Sort fastest-winning archetypes first (mean winning turn ascending, ties by games desc)
    rows.sort(key=lambda r: (r["mean_win_turn"] is None, r["mean_win_turn"] if r["mean_win_turn"] is not None else 999.0, -r["n_games"], r["key"]))
    return dict(
        n_games=n_games,
        n_short=n_short,
        n_long=n_long,
        min_games=int(min_games),
        min_regime_games=int(min_regime_games),
        short_max_turns=SHORT_MAX_TURNS,
        long_min_turns=LONG_MIN_TURNS,
        short_minus_long_note=SHORT_LONG_DIFF_NOTE,
        overall=overall,
        rows=rows,
    )


def _find_shards(set_code: str, events: tuple[str, ...] | None) -> list[dict]:
    """Return replay shard metadata dicts for `set_code` and `events`.

    Uses `replay._shards` first (registered replay files), and falls back to scanning valid shard folders inside
    `cache/replay/` so pre-ingested shards still work if the raw CSVs were moved."""
    ms = replay._shards(set_code, list(events) if events is not None else None)
    if ms:
        return ms
    rdir = replay.replay_dir(set_code)
    if not rdir.is_dir():
        return []
    out: list[dict] = []
    for p in sorted(rdir.iterdir()):
        if not p.is_dir():
            continue
        m = replay.shard_meta(set_code, p.name)
        if not m:
            continue
        if events is not None and m.get("event") not in events:
            continue
        if (p / "games.parquet").exists():
            out.append(m)
    return out


def _signature(set_code: str, fmt: str, shards: list[dict]) -> str:
    try:
        man = json.loads((config.corpus_dir(set_code) / "manifest.json").read_text(encoding="utf-8"))
        csig = str(man.get("built_at") or "")
    except (OSError, ValueError):
        csig = ""
    return json.dumps([SUMMARY_VERSION, replay.REPLAY_VERSION, fmt, sorted(m["fingerprint"] for m in shards), csig])


def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"archetype_wins_{fmt}.json"


def _read_cache(path: Path, expected_sig: str | None) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("version") != SUMMARY_VERSION:
        return None
    if expected_sig is not None and d.get("signature") != expected_sig:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_shard_games(set_code: str, shards: list[dict]) -> pl.DataFrame:
    """Load only the required columns from `games.parquet` across `shards`, attaching `event`."""
    want = list(_BASE_COLS) + list(_MANA_EARLY) + list(_MANA_LATE) + list(_CRE_EARLY)
    frames: list[pl.DataFrame] = []
    for m in shards:
        gp = replay.shard_path(set_code, m["fingerprint"]) / "games.parquet"
        schema_names = set(pl.read_parquet_schema(gp).keys())
        cols = [c for c in want if c in schema_names]
        df = pl.read_parquet(gp, columns=cols).with_columns(pl.lit(str(m.get("event") or "Sealed")).alias("event"))
        frames.append(df)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def archetype_wins(
    set_code: str,
    fmt: str = "bo3",
    *,
    refresh: bool = False,
    min_games: int = MIN_GAMES,
    min_regime_games: int = MIN_REGIME_GAMES,
    write_dir: Path | None = None,
    read_only: bool = False,
) -> dict:
    """Return the purely descriptive 'How each archetype wins' summary for `(set_code, fmt)`.

    Never raises for missing replay data: returns `{"available": False, "reason": ...}` when the set or format has no
    replay shards (e.g. ECL, FRA)."""
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    events = EVENTS_FOR_FMT[fmt]
    shards = _find_shards(sc, events)
    cpath = (Path(write_dir) / f"archetype_wins_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    default_params = (min_games == MIN_GAMES and min_regime_games == MIN_REGIME_GAMES)

    # If no local replay shards exist (e.g. ready-made bundled set), serve a bundled precomputed cache if present
    if not shards:
        if not refresh and write_dir is None and default_params:
            bundled_hit = _read_cache(cpath, expected_sig=None)
            if bundled_hit is not None and bundled_hit.get("set_code") == sc and bundled_hit.get("fmt") == fmt:
                return bundled_hit
        any_shards = _find_shards(sc, None) or replay.replay_files(sc)
        fmt_label = "Best of 1" if fmt == "bo1" else "Best of 3"
        reason = (
            f"No replay data is available for {sc} in {fmt_label}."
            if any_shards
            else f"No replay data is available for {sc}."
        )
        return dict(
            version=SUMMARY_VERSION,
            available=False,
            set_code=sc,
            fmt=fmt,
            reason=reason,
            note=OBSERVED_NOTE,
            min_games=int(min_games),
            min_regime_games=int(min_regime_games),
            short_max_turns=SHORT_MAX_TURNS,
            long_min_turns=LONG_MIN_TURNS,
            n_games=0,
            n_short=0,
            n_long=0,
            overall={},
            rows=[],
        )

    sig = _signature(sc, fmt, shards)
    if not refresh and write_dir is None and default_params:
        hit = _read_cache(cpath, expected_sig=sig)
        if hit is not None:
            return hit

    games_df = _read_shard_games(sc, shards)
    stats = compute_from_games(games_df, min_games=min_games, min_regime_games=min_regime_games)
    out = dict(
        version=SUMMARY_VERSION,
        signature=sig,
        available=stats["n_games"] > 0,
        set_code=sc,
        fmt=fmt,
        reason="" if stats["n_games"] > 0 else f"No replay games recorded for {sc} ({fmt.upper()}).",
        note=OBSERVED_NOTE,
        **stats,
    )
    if not read_only and default_params:
        try:
            _write_cache(cpath, out)
        except OSError:
            log.debug("could not write archetype_wins cache for %s %s", sc, fmt, exc_info=True)
    return out


__all__ = [
    "SUMMARY_VERSION",
    "SHORT_MAX_TURNS",
    "LONG_MIN_TURNS",
    "MIN_GAMES",
    "MIN_REGIME_GAMES",
    "FORMATS",
    "EVENTS_FOR_FMT",
    "PAIRS",
    "TRIAD_NAMES",
    "OBSERVED_NOTE",
    "normalize_group",
    "group_label",
    "compute_from_games",
    "cache_path",
    "archetype_wins",
]
