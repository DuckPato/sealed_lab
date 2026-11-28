"""Per-archetype HTML dossier (standalone, printable, lightweight).

Builds a self-contained single-file HTML dossier with one tab per qualifying 2-color pair (and top named 3-color triads
when enough decks exist). Every tab contains six purely descriptive, observed sections:
  1. Overview (share, games, skill-adjusted WR vs average deck + 95% CI & badge, typical shape, style spectrum / sub-styles)
  2. How it wins (short <=7 vs long >=11 turn skill-adjusted WR + 95% CI, mean winning turn, optional replay early board/mana pace)
  3. Core cards (top-performing cards in the archetype: model value, play rate, signature lift vs other decks)
  4. Frequently played, clearly negative value (cards in >=15% of the archetype's decks with clearly negative model value)
  5. Winning vs losing build (event-cluster bootstrapped differences by draft_id; explicitly observed, not causal)
  6. Bo3 G1 -> G2+ shift (when Bo3 data exists: WR, play/draw, length, mulligans, and real sideboarding card shifts)

Read-only on the corpus, model, and replay shards (never writes to app data or modifies model/builder logic).
"""
from __future__ import annotations

import logging
import random
from datetime import datetime
from html import escape
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import expit

from sealed_lab import config, report as R, report_arch as RA
from sealed_lab.attribution import credit_html
from sealed_lab.ingest import replay
from sealed_lab.model import design, glm

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# constants & naming
# ---------------------------------------------------------------------------------------------

MIN_PAIR_DECKS = R.MIN_PAIR_DECKS       # 40 decks for a 2-color pair tab
MIN_TRIAD_DECKS = 80                    # 80 decks before a 3-color triad gets its own tab
MAX_TRIADS = 5                          # at most 5 top triads (keeps tabs focused & HTML lightweight)
SHORT_MAX_TURNS = 7                     # short game <= 7 turns
LONG_MIN_TURNS = 11                     # long game >= 11 turns
MIN_BUCKET_GAMES = 30                   # minimum games in short/long bucket to show an estimate
MIN_REPLAY_GAMES = 30                   # minimum linked replay games for pace metrics
MIN_BOOT_GROUP = 15                     # minimum strong & weak builds for winning-vs-losing comparison
MIN_BOOT_CLUSTERS = 10                  # minimum distinct draft_id clusters
MIN_BO3_GAMES = 30                      # minimum G1 & G2+ games for Bo3 shift section
N_BOOT = 400                            # event-cluster bootstrap replicates
CORE_N = 8                              # top positive-value cards shown per archetype
AVOID_N = 6                             # clearly negative frequently played cards shown per archetype
SIG_N = 4                               # signature cards shown
DIFF_CARDS_N = 5                        # top differing cards in winning vs losing builds (each direction)
SB_CARDS_N = 4                          # top cards boarded in / out in Bo3 G1 -> G2

EVENTS_FOR_FMT = {"bo1": ("Sealed",), "bo3": ("TradSealed",)}
FMT_NAME = {"bo1": "Best of 1", "bo3": "Best of 3"}
BADGE_TEXT = {"strong": "Strong", "likely": "Likely", "weak": "Weak"}

TRIAD_NAMES = {
    "WUB": "Esper",
    "UBR": "Grixis",
    "BRG": "Jund",
    "WRG": "Naya",
    "WUG": "Bant",
    "WBG": "Abzan",
    "WUR": "Jeskai",
    "UBG": "Sultai",
    "WBR": "Mardu",
    "URG": "Temur",
}

DISCLAIMER = (
    "Everything here is observed in 17Lands data; the deck builder does not use archetypes.  "
    "Overall and turn-bucket win rates are adjusted for pilot skill and given in points (1 point = 1 percentage point of game win rate).  "
    "Winning-vs-losing build comparisons and Game 1 -> Game 2+ shifts are purely observational, not causal."
)
BADGE_LEGEND = (
    "Strong: clear (|z| >= 3).  Likely: probably real (|z| >= 2).  Weak: could easily be chance."
)


def arch_key_of(main_colors: str | None) -> str:
    """Canonical WUBRG color key of `main_colors` (e.g. 'WU', 'UBG', or '')."""
    return R.color_key(main_colors)


def arch_label(key: str) -> str:
    """Human-readable name for a 2-color pair or 3-color triad."""
    base = R.group_label(key)
    if len(key) == 3 and key in TRIAD_NAMES:
        return f"{base} ({TRIAD_NAMES[key]})"
    return base


def _py(x: Any) -> Any:
    return R._py(x)


# ---------------------------------------------------------------------------------------------
# pure statistical computations
# ---------------------------------------------------------------------------------------------

def _fit_arch_effects(g: pl.DataFrame, arch_col: np.ndarray, target_keys: list[str]) -> dict[str, dict]:
    """Fit ONE skill-adjusted logistic regression of `won` on covariates + archetype indicators (+ splash).

    Returns `{key: {effect_pp, se_pp, z, badge, range, ci_lo, ci_hi, wr, wr_lo, wr_hi, n_games}}`
    for every key in `target_keys` present in `arch_col` (using event-clustered SEs by `draft_id`).
    """
    n = g.height
    if n < 120 or not target_keys:
        return {}
    tset = set(target_keys)
    grp = np.array([k if k in tset else "__other__" for k in arch_col.tolist()], dtype=object)
    uniq, cnt = np.unique(grp, return_counts=True)
    if len(uniq) < 2:
        return {}
    order = np.argsort(-cnt, kind="stable")
    keys = uniq[order].tolist()
    ref, others = keys[0], keys[1:]
    ix = {k: i for i, k in enumerate(others)}
    w = {k: float(c) / n for k, c in zip(uniq.tolist(), cnt.tolist())}
    rows_i = np.nonzero(grp != ref)[0]
    D = sp.csr_matrix((np.ones(len(rows_i)), (rows_i, [ix[k] for k in grp[rows_i]])), shape=(n, len(others)))
    spl = sp.csr_matrix((g["splash_colors"].fill_null("").str.len_chars() > 0).cast(pl.Float64).to_numpy()[:, None])
    extra = sp.hstack([D, spl], format="csr")
    eval_keys = [k for k in target_keys if k in w]
    if not eval_keys:
        return {}

    # Fit ONE model (covariates + archetype indicators + splash) and compute BOTH:
    #   - vs-average effects (b[k] - mean_b) in percentage points, and
    #   - skill-and-splash-adjusted marginal win rate + logit-scale delta-method 95% CI
    # from the exact same fitted model on this game corpus (event-clustered SEs by `draft_id`).
    from sealed_lab import archetype_wins as AW

    enc = design.CovEncoder.fit(g)
    C_cov = sp.csr_matrix(enc.transform(g))
    k0 = enc.k
    X = sp.hstack([C_cov, extra], format="csr")
    sig = np.concatenate([enc.sigma, np.full(len(others) + 1, 10.0)])
    y = g["won"].cast(pl.Float64).to_numpy()
    prob = glm.Problem(y=y, C=X)
    res = glm.fit(prob, np.zeros(len(sig)), sig, maxiter=500)
    coef = res.coef
    ncol = len(sig)

    b = {ref: 0.0, **{key: float(coef[k0 + ix[key]]) for key in others}}
    mean_b = sum(w[key] * b[key] for key in keys)
    cnt_map = {k: int(c) for k, c in zip(uniq.tolist(), cnt.tolist())}

    m = len(eval_keys)
    # Rows 0..m-1: vs-average effect contrasts (b[key] - mean_b)
    L_eff = np.zeros((m, ncol), dtype=float)
    for r_, key in enumerate(eval_keys):
        if key != ref:
            L_eff[r_, k0 + ix[key]] += 1.0
        for h in others:
            L_eff[r_, k0 + ix[h]] -= w[h]

    # Rows m..2m-1: full delta-method gradient of marginal WR wrt (CovEncoder, archetype, splash)
    spl_arr = (g["splash_colors"].fill_null("").str.len_chars() > 0).cast(pl.Float64).to_numpy()
    eta_base = np.asarray(C_cov @ coef[:k0]).ravel() + float(coef[k0 + len(others)]) * spl_arr
    L_wr = np.zeros((m, ncol), dtype=float)
    p_hats: list[float] = []
    for r_, key in enumerate(eval_keys):
        pi = expit(eta_base + b[key])
        p_hats.append(float(pi.mean()))
        wt = (pi * (1.0 - pi)) / float(n)
        L_wr[r_, :k0] = np.asarray(C_cov.T @ wt).ravel()
        if key != ref:
            L_wr[r_, k0 + ix[key]] = float(wt.sum())
        L_wr[r_, k0 + len(others)] = float(spl_arr @ wt)

    cluster_ids = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1].astype(np.int64)
    n_clusters = int(cluster_ids.max()) + 1 if n else 0
    _sl, _sr, c_lap, c_rob = glm.cluster_se(prob, coef, sig, cluster_ids, contrasts=np.vstack([L_eff, L_wr]))

    out: dict[str, dict] = {}
    for r_, key in enumerate(eval_keys):
        eff = R.PT * (b[key] - mean_b)
        se = R.PT * float(c_rob[r_])
        z = eff / se if se > 0 else None
        wr = p_hats[r_]
        se_wr = float(c_rob[m + r_]) if n_clusters >= 5 else float(max(c_rob[m + r_], c_lap[m + r_]))
        wr_lo, wr_hi = AW._logit_ci(wr, se_wr)
        out[key] = dict(
            n_games=cnt_map[key],
            effect_pp=eff,
            se_pp=se,
            z=z,
            badge=R.badge_of(z),
            range=R.range_text(eff, se),
            ci_lo=eff - 1.96 * se,
            ci_hi=eff + 1.96 * se,
            wr=wr,
            wr_lo=wr_lo,
            wr_hi=wr_hi,
        )
    return out


def compute_how_it_wins(
    g: pl.DataFrame,
    arch_keys: list[str],
    replay_games: pl.DataFrame | None = None,
    *,
    short_max: int = SHORT_MAX_TURNS,
    long_min: int = LONG_MIN_TURNS,
    min_bucket_games: int = MIN_BUCKET_GAMES,
    min_replay_games: int = MIN_REPLAY_GAMES,
) -> dict[str, dict]:
    """Compute 'How it wins' metrics for every archetype in `arch_keys`.

    - Short (<= `short_max` turns) and Long (>= `long_min` turns) skill-adjusted WR + 95% CI (event-clustered by `draft_id`).
    - Mean winning turn and median game turns.
    - When `replay_games` is provided (from replay shard `games.parquet`), early board/mana pace over turns 1–4.
    """
    if g.height == 0 or not arch_keys:
        return {}
    arch_arr = np.array([arch_key_of(s) for s in g["main_colors"].fill_null("").to_list()], dtype=object)
    turns = g["num_turns"].to_numpy()
    valid_turns = g["num_turns"].is_not_null().to_numpy()

    short_mask = valid_turns & (turns <= short_max)
    long_mask = valid_turns & (turns >= long_min)
    g_short = g.filter(pl.Series(short_mask))
    g_long = g.filter(pl.Series(long_mask))

    short_fit = _fit_arch_effects(g_short, arch_arr[short_mask], arch_keys) if g_short.height >= 120 else {}
    long_fit = _fit_arch_effects(g_long, arch_arr[long_mask], arch_keys) if g_long.height >= 120 else {}

    # Optional replay pace (read-only join on draft_id, match_number, game_number)
    replay_by_arch: dict[str, dict] = {}
    replay_base: dict | None = None
    has_replay = replay_games is not None and replay_games.height > 0
    if has_replay:
        replay_by_arch, replay_base = _compute_replay_pace(g, arch_arr, replay_games, arch_keys, min_replay_games)

    won_arr = g["won"].fill_null(False).to_numpy().astype(bool)
    out: dict[str, dict] = {}
    for k in arch_keys:
        m = arch_arr == k
        n_g = int(m.sum())
        mt = m & valid_turns
        n_t = int(mt.sum())
        mw = mt & won_arr
        mean_win_turn = float(turns[mw].mean()) if mw.any() else None
        med_turns = float(np.median(turns[mt])) if n_t else None
        mean_turns = float(turns[mt].mean()) if n_t else None
        n_short = int((m & short_mask).sum())
        n_long = int((m & long_mask).sum())

        sf = short_fit.get(k)
        if sf is not None and sf["n_games"] < min_bucket_games:
            sf = None
        lf = long_fit.get(k)
        if lf is not None and lf["n_games"] < min_bucket_games:
            lf = None

        out[k] = dict(
            n_games=n_g,
            short_max=int(short_max),
            long_min=int(long_min),
            short_share=float(n_short / n_t) if n_t else None,
            long_share=float(n_long / n_t) if n_t else None,
            n_short=n_short,
            n_long=n_long,
            short=sf,
            long=lf,
            mean_win_turn=mean_win_turn,
            median_turns=med_turns,
            mean_turns=mean_turns,
            replay_available=bool(has_replay),
            replay=replay_by_arch.get(k),
            replay_baseline=replay_base,
        )
    return out


def _compute_replay_pace(
    g: pl.DataFrame,
    arch_arr: np.ndarray,
    rg: pl.DataFrame,
    arch_keys: list[str],
    min_games: int,
) -> tuple[dict[str, dict], dict | None]:
    """Join replay `games.parquet` to corpus games and summarise turns 1–4 mana/board pace per archetype."""
    needed = {"draft_id", "match_number", "game_number", "turns_done", "lands_4", "mana_1", "mana_2", "mana_3", "mana_4",
              "cre_1", "cre_2", "cre_3", "cre_4"}
    if not needed.issubset(set(rg.columns)):
        return {}, None
    extra_cols = [c for c in ("ncre_2", "inst_2", "hand_4", "drawn_1", "drawn_2", "drawn_3", "drawn_4", "game_time") if c in rg.columns]
    rsub = rg.select(list(needed) + extra_cols)
    k3 = ["draft_id", "match_number", "game_number"]
    g_key = g.select("draft_id", "match_number", "game_number", pl.Series("_arch", arch_arr.tolist())).unique(subset=k3)
    joined = rsub.join(g_key, on=k3, how="inner")
    if joined.height == 0:
        return {}, None

    def _agg_one(df: pl.DataFrame) -> dict | None:
        if df.height < min_games:
            return None
        t2 = df.filter(pl.col("turns_done") >= 2)
        t4 = df.filter(pl.col("turns_done") >= 4)
        t2_cre = float((t2["cre_2"].fill_null(0) > 0).mean()) if t2.height else None
        if t2.height and "ncre_2" in t2.columns and "inst_2" in t2.columns:
            t2_spell = float(((t2["cre_2"].fill_null(0) + t2["ncre_2"].fill_null(0) + t2["inst_2"].fill_null(0)) > 0).mean())
        else:
            t2_spell = float((t2["mana_2"].fill_null(0) > 0).mean()) if t2.height else None
        mana_14 = float((t4["mana_1"].fill_null(0) + t4["mana_2"].fill_null(0) + t4["mana_3"].fill_null(0) + t4["mana_4"].fill_null(0)).mean()) if t4.height else None
        cre_14 = float((t4["cre_1"].fill_null(0) + t4["cre_2"].fill_null(0) + t4["cre_3"].fill_null(0) + t4["cre_4"].fill_null(0)).mean()) if t4.height else None
        lands_4 = float(t4["lands_4"].drop_nulls().mean()) if t4.height and t4["lands_4"].null_count() < t4.height else None
        hand_4 = float(t4["hand_4"].drop_nulls().mean()) if t4.height and "hand_4" in t4.columns and t4["hand_4"].null_count() < t4.height else None
        return dict(
            n_games=int(df.height),
            n_t4=int(t4.height),
            mana_t1_4=mana_14,
            cre_t1_4=cre_14,
            t2_cre_rate=t2_cre,
            t2_spell_rate=t2_spell,
            lands_t4=lands_4,
            hand_t4=hand_4,
        )

    baseline = _agg_one(joined)
    by_arch: dict[str, dict] = {}
    for k in arch_keys:
        sub = joined.filter(pl.col("_arch") == k)
        st = _agg_one(sub)
        if st is not None:
            by_arch[k] = st
    return by_arch, baseline


def cluster_bootstrap_diff(
    draft_ids: np.ndarray,
    is_strong: np.ndarray,
    is_weak: np.ndarray,
    metrics: dict[str, np.ndarray],
    card_bin: sp.csr_matrix | None = None,
    card_names: list[str] | None = None,
    card_mask: np.ndarray | None = None,
    *,
    strong_def: str = "",
    weak_def: str = "",
    n_boot: int = N_BOOT,
    seed: int = 0,
    min_group: int = MIN_BOOT_GROUP,
    min_clusters: int = MIN_BOOT_CLUSTERS,
    top_cards_n: int = DIFF_CARDS_N,
) -> dict:
    """Compare strong vs weak builds within ONE archetype using event-cluster bootstrap (`draft_id` clusters).

    Pure function (numpy/scipy only). Computes point estimates and 95% percentile CIs by resampling entire `draft_id`
    clusters with replacement `n_boot` times. Explicitly observed, not causal.
    """
    is_strong = np.asarray(is_strong, dtype=bool)
    is_weak = np.asarray(is_weak, dtype=bool)
    keep = is_strong | is_weak
    n_s = int(is_strong.sum())
    n_w = int(is_weak.sum())
    if n_s < min_group or n_w < min_group:
        return dict(
            available=False,
            reason=f"Too few builds to compare ({n_s} strong, {n_w} weak; at least {min_group} each needed).",
            n_strong=n_s,
            n_weak=n_w,
            n_clusters=0,
            n_cards_tested=0,
            strong_def=strong_def,
            weak_def=weak_def,
            shape=[],
            cards_more=[],
            cards_less=[],
        )

    dids = np.asarray(draft_ids)[keep]
    s_m = is_strong[keep]
    w_m = is_weak[keep]
    _, cl_idx = np.unique(dids, return_inverse=True)
    n_cl = int(cl_idx.max()) + 1
    if n_cl < min_clusters:
        return dict(
            available=False,
            reason=f"Too few distinct events ({n_cl}; at least {min_clusters} needed for event-cluster bootstrap).",
            n_strong=n_s,
            n_weak=n_w,
            n_clusters=n_cl,
            n_cards_tested=0,
            strong_def=strong_def,
            weak_def=weak_def,
            shape=[],
            cards_more=[],
            cards_less=[],
        )

    metric_specs = [
        ("lands", "Lands", False),
        ("creatures", "Creatures", False),
        ("two_drops", "2-drops", False),
        ("avg_mv", "Average mana value", False),
        ("splash", "Splash rate", True),
    ]
    present_specs = [(k, lbl, is_pct) for k, lbl, is_pct in metric_specs if k in metrics]
    M_shape = np.column_stack([np.asarray(metrics[k], dtype=float)[keep] for k, _, _ in present_specs])

    # Candidate cards for play-rate difference: non-basic spells played in >= max(6, 8%) of strong+weak builds
    cand_ids: np.ndarray = np.zeros(0, dtype=np.int64)
    M_cards = np.zeros((int(keep.sum()), 0), dtype=float)
    if card_bin is not None and card_names is not None:
        B_sub = card_bin[keep]
        cnts = np.asarray(B_sub.sum(axis=0)).ravel()
        min_c = max(6.0, 0.08 * keep.sum())
        ok_c = (cnts >= min_c) & (cnts <= 0.96 * keep.sum())
        if card_mask is not None:
            ok_c = ok_c & np.asarray(card_mask, dtype=bool)
        cand_ids = np.nonzero(ok_c)[0]
        if len(cand_ids):
            M_cards = B_sub[:, cand_ids].toarray().astype(float)

    M_all = np.hstack([M_shape, M_cards]) if M_cards.shape[1] else M_shape
    n_feat = M_all.shape[1]

    # Cluster-level sufficient statistics
    n_s_cl = np.bincount(cl_idx, weights=s_m.astype(float), minlength=n_cl)
    n_w_cl = np.bincount(cl_idx, weights=w_m.astype(float), minlength=n_cl)
    sum_s_cl = np.zeros((n_cl, n_feat), dtype=float)
    sum_w_cl = np.zeros((n_cl, n_feat), dtype=float)
    np.add.at(sum_s_cl, cl_idx[s_m], M_all[s_m])
    np.add.at(sum_w_cl, cl_idx[w_m], M_all[w_m])

    mean_s = sum_s_cl.sum(axis=0) / max(n_s_cl.sum(), 1.0)
    mean_w = sum_w_cl.sum(axis=0) / max(n_w_cl.sum(), 1.0)
    point_diff = mean_s - mean_w

    # Vectorised cluster bootstrap
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=int(n_boot)).astype(float)  # (B, n_cl)
    ns_b = W @ n_s_cl
    nw_b = W @ n_w_cl
    valid_b = (ns_b > 0) & (nw_b > 0)
    if valid_b.sum() < 20:
        ci_lo = np.full(n_feat, np.nan)
        ci_hi = np.full(n_feat, np.nan)
    else:
        Wv = W[valid_b]
        diff_b = (Wv @ sum_s_cl) / ns_b[valid_b, None] - (Wv @ sum_w_cl) / nw_b[valid_b, None]
        ci_lo, ci_hi = np.percentile(diff_b, [2.5, 97.5], axis=0)

    shape_rows = []
    for j, (k, lbl, is_pct) in enumerate(present_specs):
        scale = 100.0 if is_pct else 1.0
        lo = float(ci_lo[j] * scale) if np.isfinite(ci_lo[j]) else None
        hi = float(ci_hi[j] * scale) if np.isfinite(ci_hi[j]) else None
        clear = bool(lo is not None and hi is not None and (lo > 0.0 or hi < 0.0))
        shape_rows.append(dict(
            key=k,
            label=lbl,
            is_pct=is_pct,
            strong_mean=float(mean_s[j] * scale),
            weak_mean=float(mean_w[j] * scale),
            diff=float(point_diff[j] * scale),
            ci_lo=lo,
            ci_hi=hi,
            clear=clear,
        ))

    cards_more: list[dict] = []
    cards_less: list[dict] = []
    if len(cand_ids):
        off = M_shape.shape[1]
        c_rows = []
        for idx_c, cid in enumerate(cand_ids.tolist()):
            j = off + idx_c
            d_pp = float(point_diff[j] * 100.0)
            lo = float(ci_lo[j] * 100.0) if np.isfinite(ci_lo[j]) else None
            hi = float(ci_hi[j] * 100.0) if np.isfinite(ci_hi[j]) else None
            clear = bool(lo is not None and hi is not None and (lo > 0.0 or hi < 0.0))
            c_rows.append(dict(
                card_id=int(cid),
                name=card_names[cid],
                strong_rate=float(mean_s[j]),
                weak_rate=float(mean_w[j]),
                diff_pp=d_pp,
                ci_lo=lo,
                ci_hi=hi,
                clear=clear,
            ))
        pos = sorted((r for r in c_rows if r["diff_pp"] > 0.5), key=lambda r: (not r["clear"], -r["diff_pp"]))
        neg = sorted((r for r in c_rows if r["diff_pp"] < -0.5), key=lambda r: (not r["clear"], r["diff_pp"]))
        cards_more = pos[:top_cards_n]
        cards_less = neg[:top_cards_n]

    return dict(
        available=True,
        reason="",
        n_strong=n_s,
        n_weak=n_w,
        n_clusters=n_cl,
        n_boot=int(n_boot),
        n_cards_tested=int(len(cand_ids)),
        strong_def=strong_def,
        weak_def=weak_def,
        shape=shape_rows,
        cards_more=cards_more,
        cards_less=cards_less,
    )


def _cluster_boot_scalar_diff(
    draft_ids: np.ndarray,
    is_b: np.ndarray,
    vals: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> tuple[float, float | None, float | None]:
    """Point difference mean(vals[is_b]) - mean(vals[~is_b]) and event-cluster bootstrapped 95% CI."""
    is_b = np.asarray(is_b, dtype=bool)
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    draft_ids, is_b, vals = np.asarray(draft_ids)[ok], is_b[ok], vals[ok]
    if is_b.sum() == 0 or (~is_b).sum() == 0:
        return 0.0, None, None
    diff = float(vals[is_b].mean() - vals[~is_b].mean())
    _, cl = np.unique(draft_ids, return_inverse=True)
    n_cl = int(cl.max()) + 1
    if n_cl < MIN_BOOT_CLUSTERS:
        return diff, None, None
    na = np.bincount(cl, weights=(~is_b).astype(float), minlength=n_cl)
    nb = np.bincount(cl, weights=is_b.astype(float), minlength=n_cl)
    sa = np.bincount(cl, weights=np.where(~is_b, vals, 0.0), minlength=n_cl)
    sb = np.bincount(cl, weights=np.where(is_b, vals, 0.0), minlength=n_cl)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=int(n_boot)).astype(float)
    na_b, nb_b = W @ na, W @ nb
    v = (na_b > 0) & (nb_b > 0)
    if v.sum() < 20:
        return diff, None, None
    db = (W[v] @ sb) / nb_b[v] - (W[v] @ sa) / na_b[v]
    lo, hi = np.percentile(db, [2.5, 97.5])
    return diff, float(lo), float(hi)


def compute_bo3_shift(
    g_bo3: pl.DataFrame | None,
    arch_keys: list[str],
    deck_cards: pl.DataFrame | None = None,
    cards: pl.DataFrame | None = None,
    *,
    min_games: int = MIN_BO3_GAMES,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, dict]:
    """Compute Bo3 Game 1 -> Game 2+ shifts per archetype strictly from real corpus columns.

    Metrics per archetype:
      - Win rate G1 vs G2+ (with cluster-bootstrapped 95% CI on G2+ - G1)
      - On-play rate & on-play / on-draw WR in G1 vs G2+
      - Mean & median game length (num_turns) G1 vs G2+ (+ 95% CI on mean shift)
      - Mulligan rate G1 vs G2+ (+ 95% CI on shift)
      - Sideboarding rate (fraction of multi-game matches with `deck_key` change between G1 and G2+),
        average cards swapped, shape delta (lands, creatures, avg MV), and top cards boarded IN / OUT.
    """
    if g_bo3 is None or g_bo3.height == 0 or not arch_keys or "game_number" not in g_bo3.columns:
        return {k: dict(available=False, reason="No Best-of-3 game data available for this set.") for k in arch_keys}

    # Assign each Bo3 match to its Game 1 archetype (fallback to the game's own main_colors)
    g1_arch = (
        g_bo3.filter(pl.col("game_number") == 1)
        .group_by("draft_id", "match_number")
        .agg(pl.col("main_colors").first().alias("_g1_mc"), pl.col("deck_key").first().alias("_dk1"))
    )
    gb = (
        g_bo3.join(g1_arch, on=["draft_id", "match_number"], how="left")
        .with_columns(
            pl.coalesce("_g1_mc", "main_colors").fill_null("").map_elements(arch_key_of, return_dtype=pl.String).alias("_arch"),
            (pl.col("game_number").fill_null(1) >= 2).alias("_is_g2"),
        )
    )

    # Pre-build deck card dictionaries & card metadata for sideboarding diffs
    dk_map: dict[int, dict[int, int]] = {}
    card_meta: dict[int, dict] = {}
    if deck_cards is not None and cards is not None and deck_cards.height > 0 and cards.height > 0:
        # Only load deck_keys that actually appear in multi-game matches
        g2_matches = (
            gb.filter(pl.col("_is_g2") & pl.col("_dk1").is_not_null())
            .sort("game_number")
            .group_by("draft_id", "match_number")
            .agg(pl.col("_arch").first(), pl.col("_dk1").first().alias("dk1"), pl.col("deck_key").first().alias("dk2"))
        )
        need_dks = set(g2_matches["dk1"].to_list()) | set(g2_matches["dk2"].to_list())
        if need_dks:
            dc_sub = deck_cards.filter(pl.col("deck_key").is_in(list(need_dks))).select("deck_key", "card_id", "n")
            for dk, cid, n in dc_sub.iter_rows():
                dk_map.setdefault(int(dk), {})[int(cid)] = int(n)
            for r in cards.select("card_id", "name", "is_land", "is_basic", "is_creature", "mana_value").iter_rows(named=True):
                card_meta[int(r["card_id"])] = dict(
                    name=str(r["name"]).split(" // ")[0],
                    is_land=bool(r["is_land"]),
                    is_basic=bool(r["is_basic"]),
                    is_creature=bool(r["is_creature"]) and not bool(r["is_land"]),
                    mv=float(r["mana_value"] or 0.0),
                )
    else:
        g2_matches = None

    def _deck_metrics(counts: dict[int, int]) -> tuple[float, float, float]:
        lands = cre = spells = mv_sum = 0.0
        for cid, n in counts.items():
            m = card_meta.get(cid)
            if not m:
                continue
            if m["is_land"]:
                lands += n
            else:
                spells += n
                mv_sum += n * m["mv"]
                if m["is_creature"]:
                    cre += n
        return lands, cre, (mv_sum / spells if spells > 0 else 0.0)

    out: dict[str, dict] = {}
    for idx_k, k in enumerate(arch_keys):
        sub = gb.filter(pl.col("_arch") == k)
        g1 = sub.filter(~pl.col("_is_g2"))
        g2 = sub.filter(pl.col("_is_g2"))
        if g1.height < min_games or g2.height < min_games:
            out[k] = dict(
                available=False,
                reason=f"Too few Best-of-3 games for Game 1 -> Game 2+ shift ({g1.height} G1, {g2.height} G2+; at least {min_games} each needed).",
                n_g1=int(g1.height),
                n_g2=int(g2.height),
            )
            continue

        dids = sub["draft_id"].to_numpy()
        is_g2 = sub["_is_g2"].to_numpy()
        won = sub["won"].cast(pl.Float64).to_numpy()
        turns = sub["num_turns"].cast(pl.Float64).to_numpy()
        mull = (sub["num_mulligans"].fill_null(0) > 0).cast(pl.Float64).to_numpy()

        wr_diff, wr_lo, wr_hi = _cluster_boot_scalar_diff(dids, is_g2, won * 100.0, n_boot=n_boot, seed=seed + 3 * idx_k)
        tu_diff, tu_lo, tu_hi = _cluster_boot_scalar_diff(dids, is_g2, turns, n_boot=n_boot, seed=seed + 3 * idx_k + 1)
        mu_diff, mu_lo, mu_hi = _cluster_boot_scalar_diff(dids, is_g2, mull * 100.0, n_boot=n_boot, seed=seed + 3 * idx_k + 2)

        def _pd(df: pl.DataFrame) -> tuple[float, float | None, float | None]:
            op = df["on_play"].fill_null(False).to_numpy().astype(bool)
            w_ = df["won"].cast(pl.Float64).to_numpy()
            return (
                float(op.mean()),
                float(w_[op].mean()) if op.any() else None,
                float(w_[~op].mean()) if (~op).any() else None,
            )

        op1, wr_p1, wr_d1 = _pd(g1)
        op2, wr_p2, wr_d2 = _pd(g2)

        # Sideboarding card shifts
        sb_info: dict | None = None
        if g2_matches is not None and dk_map:
            ms = g2_matches.filter(pl.col("_arch") == k)
            n_post = int(ms.height)
            if n_post > 0:
                boarded = ms.filter(pl.col("dk1") != pl.col("dk2"))
                n_board = int(boarded.height)
                in_counts: dict[int, int] = {}
                out_counts: dict[int, int] = {}
                swaps_list: list[float] = []
                dl_list: list[float] = []
                dc_list: list[float] = []
                dmv_list: list[float] = []
                for dk1, dk2 in boarded.select("dk1", "dk2").iter_rows():
                    c1 = dk_map.get(int(dk1))
                    c2 = dk_map.get(int(dk2))
                    if not c1 or not c2:
                        continue
                    all_cids = set(c1) | set(c2)
                    n_in_m = 0
                    for cid in all_cids:
                        d = c2.get(cid, 0) - c1.get(cid, 0)
                        if d > 0:
                            n_in_m += d
                            m = card_meta.get(cid)
                            if m and not m["is_basic"]:
                                in_counts[cid] = in_counts.get(cid, 0) + 1
                        elif d < 0:
                            m = card_meta.get(cid)
                            if m and not m["is_basic"]:
                                out_counts[cid] = out_counts.get(cid, 0) + 1
                    swaps_list.append(float(n_in_m))
                    l1, cr1, mv1 = _deck_metrics(c1)
                    l2, cr2, mv2 = _deck_metrics(c2)
                    dl_list.append(l2 - l1)
                    dc_list.append(cr2 - cr1)
                    dmv_list.append(mv2 - mv1)

                denom = max(len(swaps_list), 1)
                top_in = [
                    dict(card_id=cid, name=card_meta[cid]["name"], count=cnt, rate=float(cnt / denom))
                    for cid, cnt in sorted(in_counts.items(), key=lambda kv: (-kv[1], card_meta[kv[0]]["name"]))[:SB_CARDS_N]
                ]
                top_out = [
                    dict(card_id=cid, name=card_meta[cid]["name"], count=cnt, rate=float(cnt / denom))
                    for cid, cnt in sorted(out_counts.items(), key=lambda kv: (-kv[1], card_meta[kv[0]]["name"]))[:SB_CARDS_N]
                ]
                sb_info = dict(
                    n_post=n_post,
                    n_boarded=n_board,
                    board_rate=float(n_board / n_post),
                    avg_swapped=float(np.mean(swaps_list)) if swaps_list else 0.0,
                    delta_lands=float(np.mean(dl_list)) if dl_list else 0.0,
                    delta_creatures=float(np.mean(dc_list)) if dc_list else 0.0,
                    delta_avg_mv=float(np.mean(dmv_list)) if dmv_list else 0.0,
                    top_in=top_in,
                    top_out=top_out,
                )

        t1 = g1["num_turns"].drop_nulls().to_numpy().astype(float)
        t2 = g2["num_turns"].drop_nulls().to_numpy().astype(float)
        out[k] = dict(
            available=True,
            reason="",
            n_g1=int(g1.height),
            n_g2=int(g2.height),
            wr_g1=float(g1["won"].mean()),
            wr_g2=float(g2["won"].mean()),
            wr_diff_pp=wr_diff,
            wr_lo=wr_lo,
            wr_hi=wr_hi,
            on_play_rate_g1=op1,
            on_play_rate_g2=op2,
            wr_play_g1=wr_p1,
            wr_draw_g1=wr_d1,
            wr_play_g2=wr_p2,
            wr_draw_g2=wr_d2,
            turns_mean_g1=float(t1.mean()) if len(t1) else None,
            turns_mean_g2=float(t2.mean()) if len(t2) else None,
            turns_med_g1=float(np.median(t1)) if len(t1) else None,
            turns_med_g2=float(np.median(t2)) if len(t2) else None,
            turns_diff=tu_diff,
            turns_lo=tu_lo,
            turns_hi=tu_hi,
            mull_g1=float((g1["num_mulligans"].fill_null(0) > 0).mean()),
            mull_g2=float((g2["num_mulligans"].fill_null(0) > 0).mean()),
            mull_diff_pp=mu_diff,
            mull_lo=mu_lo,
            mull_hi=mu_hi,
            sideboard=sb_info,
        )
    return out


# ---------------------------------------------------------------------------------------------
# corpus + model assembly (strictly read-only)
# ---------------------------------------------------------------------------------------------

def _find_replay_shards_readonly(set_code: str, events: tuple[str, ...]) -> list[dict]:
    """Read-only discovery of valid replay shards for `(set_code, events)` (never ingests or writes)."""
    ms = replay._shards(set_code, list(events))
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
        if m and m.get("event") in events and (p / "games.parquet").exists():
            out.append(m)
    return out


def _load_replay_games_readonly(set_code: str, fmt: str) -> pl.DataFrame | None:
    """Load wide per-game replay columns read-only for `fmt`, or None if no replay shards exist."""
    events = EVENTS_FOR_FMT.get(fmt, ())
    shards = _find_replay_shards_readonly(set_code, events)
    if not shards:
        return None
    cols = ["draft_id", "match_number", "game_number", "turns_done",
            "lands_4", "mana_1", "mana_2", "mana_3", "mana_4",
            "cre_1", "cre_2", "cre_3", "cre_4", "ncre_2", "inst_2", "hand_4"]
    frames = []
    for m in shards:
        p = replay.shard_path(set_code, m["fingerprint"]) / "games.parquet"
        try:
            schema = pl.scan_parquet(p).collect_schema()
            keep = [c for c in cols if c in schema]
            frames.append(pl.read_parquet(p, columns=keep))
        except Exception:  # noqa: BLE001
            log.debug("could not read replay shard %s", p, exc_info=True)
    return pl.concat(frames) if frames else None


def _card_value_table(set_code: str, fmt: str, g: pl.DataFrame, model) -> dict[int, dict]:
    """{card_id: {name, rarity, colors, group, value_pp, se_pp, z, badge, range, thin}} matching report.py."""
    cards = model.cards.sort("card_id")
    stats = R.card_play_stats(set_code, fmt, g, cards)
    tab = cards.select("card_id", "name", "rarity", "colors", "is_land", "is_basic").with_columns(
        pl.Series("beta", model.card_beta(fmt).astype(float)),
        pl.Series("se", model.card_se(fmt).astype(float)),
        pl.Series("exposure", cards[f"exposure_{fmt}"].to_numpy().astype(float)),
    ).join(stats, on="card_id")
    s = tab.filter(~pl.col("is_basic")).with_columns(
        pl.struct("colors", "is_land").map_elements(
            lambda r: R.card_group(r["colors"], bool(r["is_land"])), return_dtype=pl.String
        ).alias("grp")
    )
    ref = R._group_refs(s, "beta", "copies")
    out: dict[int, dict] = {}
    for r in s.iter_rows(named=True):
        if r["exposure"] < R.MIN_EXPOSURE or not np.isfinite(r["beta"]) or not (r["se"] > 0):
            continue
        vpp = float((r["beta"] - ref.get(r["grp"], 0.0)) * R.PT)
        se_pp = float(r["se"] * R.PT)
        z = vpp / se_pp if se_pp > 0 else 0.0
        out[int(r["card_id"])] = dict(
            card_id=int(r["card_id"]),
            name=str(r["name"]).split(" // ")[0],
            rarity=str(r["rarity"] or ""),
            colors=str(r["colors"] or ""),
            group=str(r["grp"]),
            value_pp=vpp,
            se_pp=se_pp,
            z=z,
            badge=R.badge_of(z),
            range=R.range_text(vpp, se_pp),
            thin=bool(r["exposure"] < R.THIN_EXPOSURE),
        )
    return out


def compute_dossier_data(
    set_code: str,
    fmt: str = "bo3",
    *,
    model=None,
    rep: dict | None = None,
    n_boot: int = N_BOOT,
) -> dict:
    """Compute all archetype dossier data strictly read-only from corpus, model, cached report, and replay shards."""
    sc = set_code.upper()
    if fmt not in R.FORMATS:
        raise ValueError(f"format must be one of {R.FORMATS}")
    if model is None:
        from sealed_lab.model.artifact import SetModel

        model = SetModel.load(sc)
    if fmt not in model.formats:
        raise ValueError(f"{sc} has no {fmt} model")
    R.check_corpus_matches(sc, model)

    g = R.load_games(sc, fmt)
    if g.height < 300:
        raise ValueError(f"not enough {fmt} games of {sc} for an archetype dossier")

    # Read cached report if present (read-only; never writes cache)
    if rep is None:
        rep = R.read_cached(sc, fmt, R.model_stamp(model))

    cards = model.cards.sort("card_id")
    cv = RA.CardVectors.from_cards(cards)
    cd = config.corpus_dir(sc)
    dc_all = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])

    # Deck-level table (one row per (draft_id, deck_key); in Bo3 also attach run-level match_wins and G1 flag)
    decks = (
        g.group_by("draft_id", "deck_key", maintain_order=False)
        .agg(
            pl.col("main_colors").first(),
            pl.col("splash_colors").first(),
            pl.len().alias("games"),
            pl.col("won").cast(pl.Int32).sum().alias("wins"),
            (pl.col("game_number").fill_null(1) == 1).any().alias("has_g1"),
        )
        .sort("draft_id", "deck_key")
        .with_columns(
            pl.col("main_colors").map_elements(arch_key_of, return_dtype=pl.String).alias("akey"),
            pl.col("main_colors").map_elements(RA.colour_mask, return_dtype=pl.Int64).alias("mmask"),
        )
        .filter(pl.col("akey").str.len_chars() > 0)
        .with_row_index("row")
    )

    if fmt == "bo3":
        mw_run = (
            g.group_by("draft_id", "match_number")
            .agg((pl.col("won").cast(pl.Int32).sum() * 2 > pl.len()).alias("mw"))
            .group_by("draft_id")
            .agg(pl.col("mw").sum().alias("match_wins"))
        )
        decks = decks.join(mw_run, on="draft_id", how="left").with_columns(pl.col("match_wins").fill_null(0))
    else:
        decks = decks.with_columns(pl.lit(0).alias("match_wins"))

    dc_join = dc_all.join(decks.select("row", "deck_key"), on="deck_key")
    n_cards = int(cards["card_id"].max()) + 1
    X = sp.csr_matrix(
        (dc_join["n"].to_numpy().astype(float), (dc_join["row"].to_numpy().astype(np.int64), dc_join["card_id"].to_numpy().astype(np.int64))),
        shape=(decks.height, n_cards),
    )
    B = (X > 0).tocsr()
    sh = RA.deck_shape(X, cv, decks["mmask"].to_numpy())
    splash_deck = (decks["splash_colors"].fill_null("").str.len_chars() > 0).to_numpy()

    # Select qualifying 2-color pairs and top 3-color triads
    ak_counts = decks.group_by("akey").len().sort("len", descending=True)
    counts_map = {str(k): int(n) for k, n in ak_counts.iter_rows()}
    pair_keys = [p for p in design.PAIRS if counts_map.get(p, 0) >= MIN_PAIR_DECKS]
    triad_keys = [
        k for k, n in ak_counts.iter_rows()
        if len(str(k)) == 3 and str(k) in TRIAD_NAMES and int(n) >= MIN_TRIAD_DECKS
    ][:MAX_TRIADS]
    arch_keys = pair_keys + triad_keys
    if not arch_keys:
        raise ValueError(f"no color pair or triad has at least {MIN_PAIR_DECKS} decks in {sc} ({fmt})")

    # Overall skill-adjusted WR vs average deck
    g_arch_arr = np.array([arch_key_of(s) for s in g["main_colors"].fill_null("").to_list()], dtype=object)
    fit_all = _fit_arch_effects(g, g_arch_arr, arch_keys)
    rep_pairs_by_key = {r["key"]: r for r in ((rep or {}).get("pairs") or {}).get("rows", []) if len(r.get("key", "")) == 2}
    rep_arch_by_key = {a["key"]: a for a in ((rep or {}).get("archetypes") or {}).get("pairs", [])}

    # Section 2: How it wins (+ read-only replay pace)
    rg = _load_replay_games_readonly(sc, fmt)
    how_map = compute_how_it_wins(g, arch_keys, replay_games=rg)

    # Section 3 & 4: Card values
    card_vals = _card_value_table(sc, fmt, g, model)

    # Section 6: Bo3 G1 -> G2+ shift
    g_bo3 = g if fmt == "bo3" else (R.load_games(sc, "bo3") if "bo3" in model.formats else None)
    bo3_map = compute_bo3_shift(g_bo3, arch_keys, deck_cards=dc_all, cards=cards, n_boot=n_boot)

    # Build per-archetype structured dossier entries
    ak_arr = decks["akey"].to_numpy()
    n_decks_total = int(decks.height)
    dids_arr = decks["draft_id"].to_numpy()
    spl_arr = decks["splash_colors"].fill_null("").to_numpy()
    nonland_nonbasic = (~cv.land) & (~cv.basic)

    if fmt == "bo1":
        strong_all = decks["wins"].to_numpy() >= 5
        weak_all = decks["wins"].to_numpy() <= 2
        strong_def, weak_def = "5+ wins", "0–2 wins"
        build_filter = np.ones(n_decks_total, dtype=bool)
    else:
        strong_all = decks["match_wins"].to_numpy() >= 2
        weak_all = decks["match_wins"].to_numpy() <= 0
        strong_def, weak_def = "2+ match wins", "0 match wins"
        # Use Game 1 builds in Bo3 so sideboarded G2/G3 decks don't duplicate a run's maindeck
        build_filter = decks["has_g1"].to_numpy().astype(bool)

    archetypes: list[dict] = []
    for idx_k, k in enumerate(arch_keys):
        m = ak_arr == k
        nm = int(m.sum())
        ra = rep_arch_by_key.get(k) or {}
        rp = rep_pairs_by_key.get(k)
        fa = fit_all.get(k) or {}

        # Prefer Report tab's exact pair estimate for 2c pairs when available
        if rp is not None and not rp.get("hidden"):
            eff_pp = float(rp["effect_pp"])
            se_pp = float(rp["se_pp"])
            z = rp.get("z")
            bd = rp["badge"]
            rng_txt = rp["range"]
            ci_lo, ci_hi = eff_pp - 1.96 * se_pp, eff_pp + 1.96 * se_pp
            n_games_k = int(rp["n_games"])
        else:
            eff_pp = float(fa.get("effect_pp", 0.0))
            se_pp = float(fa.get("se_pp", 0.0))
            z = fa.get("z")
            bd = fa.get("badge", "weak")
            rng_txt = fa.get("range", "")
            ci_lo = float(fa.get("ci_lo", eff_pp))
            ci_hi = float(fa.get("ci_hi", eff_pp))
            n_games_k = int(fa.get("n_games", int((g_arch_arr == k).sum())))

        # Splash breakdown
        splashers = m & splash_deck
        sp_counts = {c: sum(1 for s in spl_arr[splashers] if c in s) for c in R.COLORS if c not in k}
        sp_cols = RA.splash_colors_of(k, sp_counts, nm) if len(k) == 2 else []
        code = ra.get("code") or (RA.code_of(k, sp_cols) if len(k) == 2 else k)

        shape_med = RA.shape_summary(sh, m, splash_deck)

        # Core cards, signature cards, and overdrafted / avoid cards
        cnt_in = np.asarray(B[m].sum(axis=0)).ravel()
        cnt_out = np.asarray(B[~m].sum(axis=0)).ravel()
        n_out = max(int((~m).sum()), 1)
        rate_in = cnt_in / max(nm, 1)
        rate_out = cnt_out / n_out

        # Signature cards (spells only)
        sig_score = rate_in * np.log2((rate_in + 0.02) / (rate_out + 0.02))
        sig_ok = (cnt_in >= max(10, 0.15 * nm)) & (rate_in >= 0.15) & (sig_score > 0) & nonland_nonbasic
        sig_ids = [int(c) for c in np.argsort(-sig_score) if sig_ok[c]][:SIG_N]
        sig_cards = [
            dict(
                card_id=c,
                name=cv.names[c],
                rate=float(rate_in[c]),
                ref_rate=float(rate_out[c]),
                lift=float(rate_in[c] / max(rate_out[c], 0.005)),
            )
            for c in sig_ids
        ]

        # Core cards (positive model value, played meaningfully in this archetype)
        core_min = max(10, 0.08 * nm)
        core_cands = []
        for cid, cv_r in card_vals.items():
            if cid >= len(cnt_in) or cv.basic[cid] or cv_r["value_pp"] <= 0:
                continue
            if cnt_in[cid] >= core_min:
                r_in = float(rate_in[cid])
                r_out = float(rate_out[cid])
                core_cands.append(dict(
                    card_id=cid,
                    name=cv_r["name"],
                    rarity=cv_r["rarity"],
                    value_pp=cv_r["value_pp"],
                    badge=cv_r["badge"],
                    range=cv_r["range"],
                    thin=cv_r["thin"],
                    play_rate=r_in,
                    ref_rate=r_out,
                    lift=float(r_in / max(r_out, 0.005)),
                ))
        if len(core_cands) < 4:
            # Relax threshold slightly for small archetypes
            core_min2 = max(5, 0.05 * nm)
            seen_ids = {c["card_id"] for c in core_cands}
            for cid, cv_r in card_vals.items():
                if cid in seen_ids or cid >= len(cnt_in) or cv.basic[cid] or cv_r["value_pp"] <= 0:
                    continue
                if cnt_in[cid] >= core_min2:
                    r_in, r_out = float(rate_in[cid]), float(rate_out[cid])
                    core_cands.append(dict(
                        card_id=cid, name=cv_r["name"], rarity=cv_r["rarity"], value_pp=cv_r["value_pp"],
                        badge=cv_r["badge"], range=cv_r["range"], thin=cv_r["thin"],
                        play_rate=r_in, ref_rate=r_out, lift=float(r_in / max(r_out, 0.005)),
                    ))
        core_cands.sort(key=lambda r: (-r["value_pp"], -r["play_rate"]))
        core_cards = core_cands[:CORE_N]

        # Overdrafted / avoid cards (frequently played in this archetype, clearly negative model value)
        avoid_min = max(8, 0.15 * nm)
        avoid_cands = []
        for cid, cv_r in card_vals.items():
            if cid >= len(cnt_in) or cv.basic[cid]:
                continue
            if cnt_in[cid] >= avoid_min and cv_r["value_pp"] < 0 and cv_r["z"] <= -R.Z_LIKELY:
                avoid_cands.append(dict(
                    card_id=cid,
                    name=cv_r["name"],
                    rarity=cv_r["rarity"],
                    value_pp=cv_r["value_pp"],
                    badge=cv_r["badge"],
                    range=cv_r["range"],
                    thin=cv_r["thin"],
                    play_rate=float(rate_in[cid]),
                ))
        avoid_cands.sort(key=lambda r: (r["value_pp"], -r["play_rate"]))
        avoid_cards = avoid_cands[:AVOID_N]

        # Section 5: Winning vs losing build (event-cluster bootstrap by draft_id)
        mb = m & build_filter
        wvl = cluster_bootstrap_diff(
            dids_arr[mb],
            strong_all[mb],
            weak_all[mb],
            dict(
                lands=sh["lands"][mb],
                creatures=sh["creatures"][mb],
                two_drops=sh["two_drops"][mb],
                avg_mv=sh["avg_mv"][mb],
                splash=splash_deck[mb].astype(float),
            ),
            card_bin=B[mb],
            card_names=cv.names,
            card_mask=nonland_nonbasic,
            strong_def=strong_def,
            weak_def=weak_def,
            n_boot=n_boot,
            seed=100 + idx_k,
        )

        archetypes.append(dict(
            key=k,
            kind="pair" if len(k) == 2 else "triad",
            code=code,
            label=arch_label(k),
            n_decks=nm,
            share=float(nm / max(n_decks_total, 1)),
            n_games=n_games_k,
            effect_pp=eff_pp,
            se_pp=se_pp,
            z=z,
            badge=bd,
            range=rng_txt,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            shape=shape_med,
            splash_cols=sp_cols,
            spectrum=ra.get("spectrum") if (ra.get("spectrum") or {}).get("shown") else None,
            subs=ra.get("subs") or [],
            matchups=ra.get("matchups") or {},
            how=how_map.get(k) or {},
            signature=sig_cards,
            core_cards=core_cards,
            avoid_cards=avoid_cards,
            win_vs_loss=wvl,
            bo3_shift=bo3_map.get(k) or dict(available=False, reason="No Best-of-3 data available."),
        ))

    # Order: 2-color pairs first (best effect_pp first), then 3-color triads (best effect_pp first)
    archetypes.sort(key=lambda a: (0 if a["kind"] == "pair" else 1, -a["effect_pp"], -a["n_decks"]))

    gt = g["game_time"].drop_nulls()
    date_from = str(gt.min())[:10] if gt.len() else ""
    date_to = str(gt.max())[:10] if gt.len() else ""
    return _py(dict(
        set_code=sc,
        fmt=fmt,
        n_decks=n_decks_total,
        n_games=int(g.height),
        n_drafts=int(g["draft_id"].n_unique()),
        date_from=date_from,
        date_to=date_to,
        built_at=str(model.meta.get("built_at") or ""),
        replay_available=rg is not None and rg.height > 0,
        bo3_available=g_bo3 is not None and g_bo3.height > 0,
        archetypes=archetypes,
    ))


# ---------------------------------------------------------------------------------------------
# synthetic dossier data (for fake_api & GUI tests)
# ---------------------------------------------------------------------------------------------

def synthetic_dossier_data(set_code: str, fmt: str, rep: dict, card_info: dict[int, dict]) -> dict:
    """Build plausible synthetic dossier data from `fake_api.set_report` for GUI development and tests."""
    sc = set_code.upper()
    rng = random.Random(f"dossier_{sc}_{fmt}")
    gl = rep.get("glance") or {}
    dn = rep.get("data_notes") or {}
    pairs = (rep.get("archetypes") or {}).get("pairs") or []
    cs = rep.get("cards") or {}
    over_by = cs.get("overrated_by") or {}
    has_replay = sc not in ("ECL", "FRA")

    def _make_entry(key: str, kind: str, code: str, label: str, n_decks: int, share: float, eff: float, se: float,
                    bd: str, rng_txt: str, shape: dict, sig: list[dict], best: list[dict],
                    spectrum: dict | None, subs: list[dict], matchups: dict) -> dict:
        cols = set(key)
        cands = [d for d in card_info.values() if not d.get("is_land") and not d.get("is_basic") and set(d.get("colors") or "") <= cols]
        c_names = [d["name"] for d in cands] or ["Dawn Knight", "Tide Drake", "Ember Bolt", "Thorn Elf"]
        core = [
            dict(
                card_id=c["card_id"], name=c["name"], rarity=c.get("rarity", "common"),
                value_pp=c["value_pp"], badge=c["badge"], range=c["range"], thin=bool(c.get("thin")),
                play_rate=c.get("play_rate", 0.55), ref_rate=0.11, lift=5.0,
            )
            for c in best[:CORE_N]
        ]
        avoid = []
        for col_c in list(key) + ["gold", "colorless"]:
            for r in over_by.get(col_c, []):
                if r["value_pp"] < 0 and r["badge"] in ("likely", "strong"):
                    avoid.append(dict(
                        card_id=r["card_id"], name=r["name"], rarity=r.get("rarity", "common"),
                        value_pp=r["value_pp"], badge=r["badge"], range=r["range"], thin=bool(r.get("thin")),
                        play_rate=r["play_rate"],
                    ))
        avoid = avoid[:AVOID_N]
        sh_eff = eff + rng.uniform(-1.5, 1.5)
        lg_eff = eff + rng.uniform(-1.5, 1.5)
        how = dict(
            n_games=n_decks * 4,
            short_max=SHORT_MAX_TURNS,
            long_min=LONG_MIN_TURNS,
            short_share=0.28,
            long_share=0.24,
            n_short=int(n_decks * 1.1),
            n_long=int(n_decks * 0.95),
            short=dict(n_games=int(n_decks * 1.1), effect_pp=sh_eff, se_pp=1.1, z=sh_eff / 1.1,
                       badge=R.badge_of(sh_eff / 1.1), range=R.range_text(sh_eff, 1.1),
                       ci_lo=sh_eff - 2.15, ci_hi=sh_eff + 2.15, wr=0.55 + sh_eff / 100.0,
                       wr_lo=0.52 + sh_eff / 100.0, wr_hi=0.58 + sh_eff / 100.0),
            long=dict(n_games=int(n_decks * 0.95), effect_pp=lg_eff, se_pp=1.2, z=lg_eff / 1.2,
                      badge=R.badge_of(lg_eff / 1.2), range=R.range_text(lg_eff, 1.2),
                      ci_lo=lg_eff - 2.35, ci_hi=lg_eff + 2.35, wr=0.55 + lg_eff / 100.0,
                      wr_lo=0.52 + lg_eff / 100.0, wr_hi=0.58 + lg_eff / 100.0),
            mean_win_turn=round(8.6 + rng.uniform(-0.8, 0.9), 1),
            median_turns=9.0,
            mean_turns=9.2,
            replay_available=has_replay,
            replay=dict(n_games=n_decks * 3, n_t4=int(n_decks * 2.8), mana_t1_4=6.3, cre_t1_4=1.9,
                        t2_cre_rate=0.46, t2_spell_rate=0.61, lands_t4=3.8, hand_4=4.1) if has_replay else None,
            replay_baseline=dict(n_games=12000, n_t4=11200, mana_t1_4=6.1, cre_t1_4=1.8,
                                 t2_cre_rate=0.44, t2_spell_rate=0.58, lands_t4=3.8, hand_4=4.2) if has_replay else None,
        )
        wvl = dict(
            available=True, reason="", n_strong=max(40, n_decks // 3), n_weak=max(35, n_decks // 4),
            n_clusters=max(60, n_decks // 2), n_boot=N_BOOT,
            strong_def="5+ wins" if fmt == "bo1" else "2+ match wins",
            weak_def="0–2 wins" if fmt == "bo1" else "0 match wins",
            shape=[
                dict(key="lands", label="Lands", is_pct=False, strong_mean=16.8, weak_mean=17.0, diff=-0.2, ci_lo=-0.4, ci_hi=0.0, clear=False),
                dict(key="creatures", label="Creatures", is_pct=False, strong_mean=15.3, weak_mean=14.6, diff=0.7, ci_lo=0.2, ci_hi=1.2, clear=True),
                dict(key="two_drops", label="2-drops", is_pct=False, strong_mean=4.4, weak_mean=3.8, diff=0.6, ci_lo=0.1, ci_hi=1.1, clear=True),
                dict(key="avg_mv", label="Average mana value", is_pct=False, strong_mean=2.88, weak_mean=3.04, diff=-0.16, ci_lo=-0.24, ci_hi=-0.08, clear=True),
                dict(key="splash", label="Splash rate", is_pct=True, strong_mean=34.0, weak_mean=41.0, diff=-7.0, ci_lo=-14.0, ci_hi=0.0, clear=False),
            ],
            cards_more=[dict(card_id=0, name=c_names[0], strong_rate=0.62, weak_rate=0.44, diff_pp=18.0, ci_lo=6.0, ci_hi=30.0, clear=True)],
            cards_less=[dict(card_id=1, name=c_names[-1], strong_rate=0.21, weak_rate=0.38, diff_pp=-17.0, ci_lo=-28.0, ci_hi=-5.0, clear=True)],
        )
        bo3 = dict(
            available=True, reason="", n_g1=max(120, n_decks), n_g2=max(160, int(n_decks * 1.4)),
            wr_g1=0.54, wr_g2=0.56, wr_diff_pp=2.0, wr_lo=-1.2, wr_hi=5.2,
            on_play_rate_g1=0.50, on_play_rate_g2=0.47, wr_play_g1=0.57, wr_draw_g1=0.51, wr_play_g2=0.58, wr_draw_g2=0.54,
            turns_mean_g1=9.1, turns_mean_g2=9.5, turns_med_g1=9.0, turns_med_g2=9.0, turns_diff=0.4, turns_lo=0.0, turns_hi=0.8,
            mull_g1=0.20, mull_g2=0.18, mull_diff_pp=-2.0, mull_lo=-5.0, mull_hi=1.0,
            sideboard=dict(
                n_post=max(110, n_decks), n_boarded=max(50, n_decks // 2), board_rate=0.48,
                avg_swapped=2.1, delta_lands=-0.05, delta_creatures=-0.2, delta_avg_mv=-0.04,
                top_in=[dict(card_id=0, name=c_names[0], count=18, rate=0.22)],
                top_out=[dict(card_id=1, name=c_names[-1], count=15, rate=0.19)],
            ),
        )
        return dict(
            key=key, kind=kind, code=code, label=label, n_decks=n_decks, share=share, n_games=n_decks * 4,
            effect_pp=eff, se_pp=se, z=eff / se if se else 0.0, badge=bd, range=rng_txt,
            ci_lo=eff - 1.96 * se, ci_hi=eff + 1.96 * se, shape=shape, splash_cols=[],
            spectrum=spectrum if (spectrum or {}).get("shown") else None, subs=subs, matchups=matchups,
            how=how, signature=[dict(c, lift=4.2) for c in sig[:SIG_N]], core_cards=core, avoid_cards=avoid,
            win_vs_loss=wvl, bo3_shift=bo3,
        )

    archs: list[dict] = []
    for a in pairs:
        archs.append(_make_entry(
            a["key"], "pair", a["code"], a["label"], a["n_decks"], a["share"],
            a["effect_pp"], a["se_pp"], a["badge"], a["range"], a["shape"],
            a.get("signature") or [], a.get("best_cards") or [],
            a.get("spectrum"), a.get("subs") or [], a.get("matchups") or {},
        ))
    # Add one synthetic 3-color triad tab so GUI & tests exercise triad rendering too
    if pairs:
        p0 = pairs[0]
        archs.append(_make_entry(
            "UBG", "triad", "UBG", arch_label("UBG"), 240, 0.08, 0.9, 1.0, "weak", R.range_text(0.9, 1.0),
            dict(lands=17.0, creatures=14.0, two_drops=3.0, avg_mv=3.1, splash_cards=0.0, splash_share=0.12),
            p0.get("signature") or [], p0.get("best_cards") or [], None, [], {},
        ))

    return dict(
        set_code=sc,
        fmt=fmt,
        n_decks=int(gl.get("n_decks") or 2900),
        n_games=int(gl.get("n_games") or 7500),
        n_drafts=int(gl.get("n_drafts") or 900),
        date_from=str(dn.get("date_from") or "2026-06-23"),
        date_to=str(dn.get("date_to") or "2026-07-21"),
        built_at=str(rep.get("built_at") or "2026-10-20 18:42"),
        replay_available=has_replay,
        bo3_available=True,
        archetypes=archs,
    )


# ---------------------------------------------------------------------------------------------
# lightweight, standalone, printable HTML renderer
# ---------------------------------------------------------------------------------------------

CSS = (
    ":root{--fg:#1d2330;--mut:#5b6475;--ln:#d6dbe4;--bg:#fff;--soft:#f6f7fa;--acc:#2b5cb0;--good:#197638;--bad:#b3261e}"
    "*{box-sizing:border-box}"
    "body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 'Segoe UI',system-ui,-apple-system,Arial,sans-serif;"
    "-webkit-print-color-adjust:exact;print-color-adjust:exact}"
    "main{max-width:960px;margin:0 auto;padding:16px 14px 40px}"
    "h1{font-size:23px;margin:0 0 4px}h2{font-size:18px;margin:0 0 8px}h3{font-size:14px;margin:14px 0 5px;padding-bottom:2px;border-bottom:1px solid var(--ln)}"
    "p{margin:5px 0}.mut{color:var(--mut)}.sm{font-size:12.5px}.good{color:var(--good)}.bad{color:var(--bad)}.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}"
    ".meta{color:var(--mut);font-size:12.5px;margin:3px 0}.note{color:var(--mut);font-size:12px;margin:6px 0}"
    ".tabs{display:flex;flex-wrap:wrap;gap:5px;margin:12px 0 14px;padding-bottom:8px;border-bottom:2px solid var(--ln)}"
    ".tab{display:inline-flex;align-items:center;gap:4px;border:1px solid var(--ln);border-radius:6px;background:var(--soft);color:var(--fg);"
    "padding:4px 8px;font:600 12.5px/1.2 inherit;cursor:pointer}"
    ".tab:hover{border-color:var(--acc)}.tab.active{background:var(--acc);color:#fff;border-color:var(--acc)}"
    ".tab .tv{font-weight:500;opacity:.85}.tab.tri{border-style:dashed}"
    ".pip{display:inline-block;width:15px;height:15px;border-radius:50%;text-align:center;font:700 10px/15px inherit;color:#111;border:1px solid rgba(0,0,0,.35)}"
    ".pip.W{background:#f6efc4}.pip.U{background:#a9d4f2}.pip.B{background:#beb6ae}.pip.R{background:#f2a68d}.pip.G{background:#a6d6a0}"
    ".bd{display:inline-block;border:1px solid var(--ln);border-radius:8px;padding:0 6px;font-size:11.5px;line-height:17px;white-space:nowrap}"
    ".bd.strong{background:#cfdcf5;border-color:var(--acc)}.bd.likely{background:#e7eefb;border-color:#8fa9d8}.bd.weak{color:var(--mut)}"
    ".chip{display:inline-block;border:1px solid var(--ln);border-radius:8px;padding:1px 7px;font-size:12px;margin:0 4px 4px 0;background:var(--soft)}"
    ".kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin:8px 0}"
    ".kpi{border:1px solid var(--ln);border-radius:6px;padding:6px 9px;background:var(--soft)}"
    ".kpi b{display:block;font-size:16px}.kpi span{font-size:11.5px;color:var(--mut)}"
    ".g2{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}"
    ".box{border:1px solid var(--ln);border-radius:6px;padding:8px 10px;break-inside:avoid}"
    "table{border-collapse:collapse;width:100%;margin:4px 0;font-size:13px}"
    "th,td{padding:3px 6px;border-bottom:1px solid var(--ln);text-align:left;vertical-align:top}"
    "th{font-weight:600;font-size:12px;color:var(--mut)}th.num,td.num{text-align:right}tr{break-inside:avoid}"
    ".phead{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:6px}"
    ".js .panel{display:none}.js .panel.active{display:block}"
    ".panel{margin-bottom:20px}"
    ".foot{margin-top:20px;padding-top:8px;border-top:1px solid var(--ln);font-size:12px;color:var(--mut)}"
    "@media (max-width:680px){.g2{grid-template-columns:1fr}}"
    "@media print{body{font-size:11px}main{max-width:none;padding:0}.tabs{display:none}"
    ".js .panel,.panel{display:block!important;break-after:page;page-break-after:always;margin-bottom:0}"
    ".panel:last-of-type{break-after:auto;page-break-after:auto}"
    "h2,h3{break-after:avoid}.box,.kpi{break-inside:avoid}thead{display:table-header-group}a{color:inherit}}"
)

SCRIPT = (
    "(function(){var d=document.documentElement;d.className='js';"
    "var ts=[].slice.call(document.querySelectorAll('[role=tab]')),ps=[].slice.call(document.querySelectorAll('[role=tabpanel]'));"
    "function go(id){ts.forEach(function(t){var on=t.dataset.tab===id;t.classList.toggle('active',on);t.setAttribute('aria-selected',on?'true':'false');});"
    "ps.forEach(function(p){p.classList.toggle('active',p.id===id);});}"
    "ts.forEach(function(t,i){t.addEventListener('click',function(){go(t.dataset.tab);if(history.replaceState)history.replaceState(null,'','#'+t.dataset.tab);});"
    "t.addEventListener('keydown',function(e){if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();"
    "var j=(i+(e.key==='ArrowRight'?1:-1)+ts.length)%ts.length;ts[j].focus();ts[j].click();}});});"
    "var h=location.hash.slice(1);go(ps.some(function(p){return p.id===h;})?h:(ps[0]?ps[0].id:''));})();"
)


def _e(x: Any) -> str:
    return escape("" if x is None else str(x), quote=True)


def _pts(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "–"
    return f"{x:+.{digits}f}".replace("-", "−")


def _val(x: float | None, digits: int = 1, suffix: str = "") -> str:
    if x is None:
        return "–"
    cls = "good" if x >= 0 else "bad"
    return f'<span class="{cls}"><b>{_e(_pts(x, digits))}{_e(suffix)}</b></span>'


def _ci(lo: float | None, hi: float | None, digits: int = 1, suffix: str = "") -> str:
    if lo is None or hi is None:
        return "–"
    a = f"{lo:+.{digits}f}".replace("-", "−")
    b = f"{hi:+.{digits}f}".replace("-", "−")
    return f"[{a}, {b}]{suffix}"


def _badge(level: str | None) -> str:
    lv = level if level in ("strong", "likely") else "weak"
    return f'<span class="bd {lv}">{BADGE_TEXT[lv]}</span>'


def _pips(colors: str) -> str:
    return "".join(f'<span class="pip {c}">{c}</span>' for c in colors if c in R.COLORS)


def _tbl(heads: list[str], rows: list[list[str]], right: tuple[int, ...] = ()) -> str:
    th = "".join(f'<th{" class=num" if i in right else ""}>{_e(h)}</th>' for i, h in enumerate(heads))
    tb = "".join(
        "<tr>" + "".join(f'<td{" class=num" if i in right else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>"


def _render_overview(a: dict) -> str:
    sh = a.get("shape") or {}
    kpis = (
        '<div class="kpis">'
        f'<div class="kpi"><span>Deck share</span><b>{a["share"] * 100:.1f}%</b><span>{a["n_decks"]:,} decks · {a["n_games"]:,} games</span></div>'
        f'<div class="kpi"><span>Skill-adjusted WR vs avg</span><b>{_val(a["effect_pp"], 1, " pts")} {_badge(a["badge"])}</b>'
        f'<span>95% CI {_e(_ci(a.get("ci_lo"), a.get("ci_hi"), 1, " pts"))}</span></div>'
        f'<div class="kpi"><span>Typical curve</span><b>{sh.get("avg_mv", 0.0):.2f} avg MV</b>'
        f'<span>{sh.get("lands", 0):.0f} lands · {sh.get("creatures", 0):.0f} cre · {sh.get("two_drops", 0):.0f} 2-drops</span></div>'
        f'<div class="kpi"><span>Splash rate</span><b>{sh.get("splash_share", 0.0) * 100:.0f}%</b>'
        f'<span>median {sh.get("splash_cards", 0):.0f} off-color spells</span></div>'
        "</div>"
    )
    extra = []
    sp_ = a.get("spectrum")
    if sp_ and sp_.get("shown"):
        win = sp_.get("win") or {}
        extra.append(
            f'<div class="box"><p><b>Style spectrum:</b> {_e(sp_["a"]["label"])} ↔ {_e(sp_["b"]["label"])}.  '
            f'{_e(sp_["text"][1] if len(sp_.get("text") or []) > 1 else "")} '
            f'{_badge(win.get("badge") if win.get("finding") else "weak")}</p></div>'
        )
    subs = a.get("subs") or []
    if subs:
        srows = [
            [
                f'<b>{_e(s["name"])}</b>',
                f'{s["share_of_pair"] * 100:.0f}%',
                _val(s.get("effect_pp"), 1, " pts") if s.get("effect_pp") is not None else "–",
                _badge(s.get("badge")) if s.get("effect_pp") is not None else "",
                _e(", ".join(s.get("words") or []) or "–"),
            ]
            for s in subs
        ]
        extra.append("<h3>Replicated sub-styles</h3>" + _tbl(["Style", "Share of pair", "WR vs avg", "Certainty", "Shape vs pair"], srows, right=(1, 2)))
    mu = a.get("matchups") or {}
    m_parts = []
    if mu.get("best"):
        b = mu["best"]
        m_parts.append(f'Best matchup: vs <b>{_e(b["vs_label"])}</b> ({_e(_pts(b["effect_pp"]))} pts, {_e(BADGE_TEXT.get(b["badge"], "Weak"))})')
    if mu.get("worst"):
        w = mu["worst"]
        m_parts.append(f'Worst matchup: vs <b>{_e(w["vs_label"])}</b> ({_e(_pts(w["effect_pp"]))} pts, {_e(BADGE_TEXT.get(w["badge"], "Weak"))})')
    if m_parts:
        extra.append('<p class="sm">' + " · ".join(m_parts) + ".</p>")
    return "<h3>1. Overview</h3>" + kpis + "".join(extra)


def _render_how(a: dict, set_code: str, fmt: str) -> str:
    h = a.get("how") or {}
    s_max, l_min = h.get("short_max", SHORT_MAX_TURNS), h.get("long_min", LONG_MIN_TURNS)
    rows = []
    for label, blk, share, ng in (
        (f"Short games (≤{s_max} turns)", h.get("short"), h.get("short_share"), h.get("n_short", 0)),
        (f"Long games (≥{l_min} turns)", h.get("long"), h.get("long_share"), h.get("n_long", 0)),
    ):
        if blk:
            wr_s = f'{blk["wr"] * 100:.1f}% <span class="mut sm">[{blk["wr_lo"] * 100:.1f}–{blk["wr_hi"] * 100:.1f}%]</span>'
            rows.append([
                f"<b>{_e(label)}</b>",
                f'{ng:,}' + (f' ({share * 100:.0f}%)' if share is not None else ""),
                wr_s,
                _val(blk["effect_pp"], 1, " pts"),
                _e(_ci(blk["ci_lo"], blk["ci_hi"], 1)),
                _badge(blk["badge"]),
            ])
        else:
            rows.append([f"<b>{_e(label)}</b>", f"{ng:,}", '<span class="mut">too few games</span>', "–", "–", ""])
    tbl = _tbl(["Game length", "Games", "Skill-adj WR (95% CI)", "vs avg", "95% CI (pts)", "Certainty"], rows, right=(1, 2, 3, 4))
    mwt = h.get("mean_win_turn")
    med = h.get("median_turns")
    summary_bits = []
    if mwt is not None:
        summary_bits.append(f"Mean winning turn: <b>{mwt:.1f}</b>")
    if med is not None:
        summary_bits.append(f"Median game length: <b>{med:.0f} turns</b>")
    summ = f'<p class="sm">{" · ".join(summary_bits)}.</p>' if summary_bits else ""

    # Replay pace
    if not h.get("replay_available"):
        rp_html = (
            f'<p class="note">No replay data available for {_e(set_code)} ({_e(FMT_NAME.get(fmt, fmt))}): '
            "early board and mana pace require 17Lands replay files.</p>"
        )
    elif h.get("replay"):
        rp = h["replay"]
        rb = h.get("replay_baseline") or {}

        def _vs(v: float | None, b: float | None, fmt_s: str, pct: bool = False) -> str:
            if v is None:
                return "–"
            s = f"{v * 100:.0f}%" if pct else format(v, fmt_s)
            if b is None:
                return s
            bs = f"{b * 100:.0f}%" if pct else format(b, fmt_s)
            return f'{s} <span class="mut sm">(avg {bs})</span>'

        r_rows = [
            ["Mana spent (turns 1–4)", _vs(rp.get("mana_t1_4"), rb.get("mana_t1_4"), ".2f")],
            ["Creatures cast (turns 1–4)", _vs(rp.get("cre_t1_4"), rb.get("cre_t1_4"), ".2f")],
            ["Turn-2 creature cast rate", _vs(rp.get("t2_cre_rate"), rb.get("t2_cre_rate"), ".0%", pct=True)],
            ["Turn-2 any spell cast rate", _vs(rp.get("t2_spell_rate"), rb.get("t2_spell_rate"), ".0%", pct=True)],
            ["Lands in play at end of turn 4", _vs(rp.get("lands_t4"), rb.get("lands_t4"), ".2f")],
            ["Cards in hand at end of turn 4", _vs(rp.get("hand_t4"), rb.get("hand_t4"), ".2f")],
        ]
        rp_html = (
            f'<div class="box"><p class="sm"><b>Early board &amp; mana pace</b> ({rp["n_games"]:,} linked replay games; '
            "turns 1–4 over completed turns, descriptive):</p>"
            + _tbl(["Replay pace metric", "Archetype (format avg)"], r_rows, right=(1,))
            + "</div>"
        )
    else:
        rp_html = '<p class="note">Too few linked replay games for this archetype to summarise early board/mana pace.</p>'

    return "<h3>2. How it wins</h3>" + summ + tbl + rp_html


def _render_cards(a: dict) -> str:
    sig = a.get("signature") or []
    sig_html = ""
    if sig:
        chips = "".join(
            f'<span class="chip" title="{_e(f"In {c["rate"] * 100:.0f}% of {a["code"]} vs {c["ref_rate"] * 100:.0f}% of other decks ({c["lift"]:.1f}x)")}">'
            f'{_e(c["name"])} <span class="mut">{c["rate"] * 100:.0f}%</span></span>'
            for c in sig
        )
        sig_html = f'<p class="sm"><span class="mut">Signature cards: </span>{chips}</p>'

    core = a.get("core_cards") or []
    if core:
        crows = [
            [
                f'<b>{_e(c["name"])}</b>' + (' <span class="mut sm">*</span>' if c.get("thin") else ""),
                _e(c.get("rarity", "")[:1].upper()),
                _val(c["value_pp"], 1),
                _badge(c["badge"]),
                f'{c["play_rate"] * 100:.0f}%',
                f'{c["lift"]:.1f}× <span class="mut sm">({c["ref_rate"] * 100:.0f}%)</span>',
            ]
            for c in core
        ]
        core_html = _tbl(["Card", "R", "Value", "Sure?", "Play %", "Lift (other %)"], crows, right=(2, 4, 5))
    else:
        core_html = '<p class="mut sm">No positive-value cards with enough data in this archetype.</p>'

    avoid = a.get("avoid_cards") or []
    if avoid:
        arows = [
            [
                f'<b>{_e(c["name"])}</b>' + (' <span class="mut sm">*</span>' if c.get("thin") else ""),
                _e(c.get("rarity", "")[:1].upper()),
                _val(c["value_pp"], 1),
                _badge(c["badge"]),
                f'{c["play_rate"] * 100:.0f}%',
            ]
            for c in avoid
        ]
        avoid_html = _tbl(["Card", "R", "Value", "Sure?", "Play %"], arows, right=(2, 4))
    else:
        avoid_html = '<p class="mut sm">No frequently played card in this archetype is clearly negative.</p>'

    return (
        '<div class="g2">'
        f'<div class="box"><h3>3. Core cards</h3>{sig_html}{core_html}'
        '<p class="note">Model value = pts/copy vs average played card of its color (* = limited data). Lift = play rate here / other decks.</p></div>'
        f'<div class="box"><h3>4. Frequently played, clearly negative value</h3>{avoid_html}'
        '<p class="note">Played in ≥15% of this archetype\'s decks with a clearly negative model value (Likely or Strong).</p></div>'
        "</div>"
    )


def _render_wvl(a: dict) -> str:
    w = a.get("win_vs_loss") or {}
    head = "<h3>5. Winning vs losing build (observed, not causal)</h3>"
    if not w.get("available"):
        return head + f'<p class="note">{_e(w.get("reason") or "Too few builds to compare.")}</p>'

    srows = []
    for r in w.get("shape") or []:
        dg = 2 if r["key"] == "avg_mv" else (1 if not r["is_pct"] else 1)
        suf = "%" if r["is_pct"] else ""
        dsuf = " pp" if r["is_pct"] else ""
        diff_cell = _val(r["diff"], dg, dsuf) if r["clear"] else f'{_e(_pts(r["diff"], dg))}{dsuf}'
        srows.append([
            f'<b>{_e(r["label"])}</b>',
            f'{r["strong_mean"]:.{dg}f}{suf}',
            f'{r["weak_mean"]:.{dg}f}{suf}',
            diff_cell,
            _e(_ci(r["ci_lo"], r["ci_hi"], dg)),
        ])
    shape_tbl = _tbl(
        ["Metric", f'Strong ({w["strong_def"]})', f'Weak ({w["weak_def"]})', "Diff", "95% CI"],
        srows,
        right=(1, 2, 3, 4),
    )

    def _card_diff_tbl(title: str, items: list[dict]) -> str:
        if not items:
            return f'<p class="mut sm">{_e(title)}: none clear.</p>'
        rows = [
            [
                f'<b>{_e(c["name"])}</b>',
                f'{c["strong_rate"] * 100:.0f}%',
                f'{c["weak_rate"] * 100:.0f}%',
                _val(c["diff_pp"], 0, " pp") if c["clear"] else f'{_e(_pts(c["diff_pp"], 0))} pp',
                _e(_ci(c["ci_lo"], c["ci_hi"], 0)),
            ]
            for c in items
        ]
        return f'<p class="sm"><b>{_e(title)}</b></p>' + _tbl(["Card", "Strong", "Weak", "Diff", "95% CI"], rows, right=(1, 2, 3, 4))

    n_tested = int(w.get("n_cards_tested") or 0)
    tested_note = (
        f'<p class="sm">Tested <b>{n_tested:,}</b> non-basic cards (played in 8%–96% of builds, at least 6 builds) '
        "for winning vs losing build differences.</p>"
    )
    cards_html = (
        tested_note
        + '<div class="g2">'
        f'<div>{_card_diff_tbl("More common in winning builds", w.get("cards_more") or [])}</div>'
        f'<div>{_card_diff_tbl("More common in losing builds", w.get("cards_less") or [])}</div>'
        "</div>"
    )
    meta = (
        f'<p class="sm">Comparing <b>{w["n_strong"]:,}</b> strong ({_e(w["strong_def"])}) vs '
        f'<b>{w["n_weak"]:,}</b> weak ({_e(w["weak_def"])}) builds across {w["n_clusters"]:,} events '
        f'(event-cluster bootstrap by <code>draft_id</code>, {w.get("n_boot", N_BOOT)} draws).</p>'
    )
    disc = (
        '<p class="note">Observed build differences only (not causal): winning builds often reflect stronger opened pools '
        "or more experienced pilots rather than deckbuilding choices alone.</p>"
    )
    return head + meta + shape_tbl + cards_html + disc


def _render_bo3(a: dict) -> str:
    b = a.get("bo3_shift") or {}
    head = "<h3>6. Best-of-3 Game 1 → Game 2+ shift</h3>"
    if not b.get("available"):
        return head + f'<p class="note">{_e(b.get("reason") or "No Best-of-3 game data available.")}</p>'

    def _pct(x: float | None) -> str:
        return "–" if x is None else f"{x * 100:.1f}%"

    mrows = [
        ["<b>Win rate</b>", _pct(b.get("wr_g1")), _pct(b.get("wr_g2")), _val(b.get("wr_diff_pp"), 1, " pp"), _e(_ci(b.get("wr_lo"), b.get("wr_hi"), 1))],
        ["<b>On the play WR</b>", _pct(b.get("wr_play_g1")), _pct(b.get("wr_play_g2")),
         _e(_pts((b["wr_play_g2"] - b["wr_play_g1"]) * 100.0, 1) + " pp") if b.get("wr_play_g1") is not None and b.get("wr_play_g2") is not None else "–",
         f'<span class="mut sm">play share {_pct(b.get("on_play_rate_g1"))} → {_pct(b.get("on_play_rate_g2"))}</span>'],
        ["<b>On the draw WR</b>", _pct(b.get("wr_draw_g1")), _pct(b.get("wr_draw_g2")),
         _e(_pts((b["wr_draw_g2"] - b["wr_draw_g1"]) * 100.0, 1) + " pp") if b.get("wr_draw_g1") is not None and b.get("wr_draw_g2") is not None else "–", ""],
        ["<b>Game length (turns)</b>", f'{b["turns_mean_g1"]:.1f}' if b.get("turns_mean_g1") is not None else "–",
         f'{b["turns_mean_g2"]:.1f}' if b.get("turns_mean_g2") is not None else "–",
         _e(_pts(b.get("turns_diff"), 2)), _e(_ci(b.get("turns_lo"), b.get("turns_hi"), 2))],
        ["<b>Mulligan rate</b>", _pct(b.get("mull_g1")), _pct(b.get("mull_g2")),
         _e(_pts(b.get("mull_diff_pp"), 1) + " pp"), _e(_ci(b.get("mull_lo"), b.get("mull_hi"), 1))],
    ]
    tbl = _tbl([f'Metric ({b["n_g1"]:,} G1 / {b["n_g2"]:,} G2+)', "Game 1", "Game 2+", "Shift", "95% CI / note"], mrows, right=(1, 2, 3, 4))

    sb_html = ""
    sb = b.get("sideboard")
    if sb:
        in_str = ", ".join(f'{_e(c["name"])} ({c["rate"] * 100:.0f}%)' for c in sb.get("top_in") or []) or "none"
        out_str = ", ".join(f'{_e(c["name"])} ({c["rate"] * 100:.0f}%)' for c in sb.get("top_out") or []) or "none"
        sb_html = (
            f'<div class="box"><p class="sm"><b>Sideboarding ({sb["n_boarded"]:,} of {sb["n_post"]:,} post-board matches, '
            f'{sb["board_rate"] * 100:.0f}%):</b> avg <b>{sb["avg_swapped"]:.1f}</b> cards swapped · '
            f'shape shift {_e(_pts(sb["delta_lands"], 2))} lands, {_e(_pts(sb["delta_creatures"], 2))} creatures, '
            f'{_e(_pts(sb["delta_avg_mv"], 2))} avg MV.</p>'
            f'<p class="sm"><b>Most often boarded IN:</b> {in_str}.<br>'
            f'<b>Most often boarded OUT:</b> {out_str}.</p></div>'
        )
    note = (
        '<p class="note">Observed Bo3 shifts (95% CIs cluster-bootstrapped by draft_id). '
        "In Game 2+ the previous game's loser chooses play/draw, so on-play/draw splits reflect game state as well as archetype.</p>"
    )
    return head + tbl + sb_html + note


def render_dossier_html(data: dict, generated_at: datetime | None = None) -> str:
    """Render structured dossier data into ONE standalone, printable, lightweight HTML file."""
    sc = str(data.get("set_code") or "").upper()
    fmt = str(data.get("fmt") or "bo3")
    fmt_lbl = FMT_NAME.get(fmt, fmt)
    archs = data.get("archetypes") or []
    gen = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")

    meta_bits = [f"Format: {fmt_lbl}", f"{data.get('n_decks', 0):,} decks ({data.get('n_games', 0):,} games)"]
    if data.get("date_from") and data.get("date_to"):
        meta_bits.append(f"Data: {data['date_from']} to {data['date_to']}")
    if data.get("built_at"):
        meta_bits.append(f"Model: {data['built_at']}")
    meta_bits.append(f"Generated: {gen}")

    tab_btns = []
    panels = []
    for i, a in enumerate(archs):
        tid = f"tab-{a['key']}"
        tri_cls = " tri" if a.get("kind") == "triad" else ""
        act = " active" if i == 0 else ""
        sel = "true" if i == 0 else "false"
        tab_btns.append(
            f'<button type="button" class="tab{tri_cls}{act}" role="tab" aria-selected="{sel}" aria-controls="{_e(tid)}" data-tab="{_e(tid)}">'
            f'{_pips(a["key"])}<span>{_e(a["code"])}</span><span class="tv">{_e(_pts(a["effect_pp"]))}</span></button>'
        )
        phead = (
            f'<div class="phead">{_pips(a["key"])}<h2>{_e(a["code"])} — {_e(a["label"])}</h2>'
            f'{_badge(a["badge"])} <span class="mut sm">{a["n_decks"]:,} decks ({a["share"] * 100:.1f}%)</span></div>'
        )
        panels.append(
            f'<section class="panel{act}" id="{_e(tid)}" role="tabpanel">'
            + phead
            + _render_overview(a)
            + _render_how(a, sc, fmt)
            + _render_cards(a)
            + _render_wvl(a)
            + _render_bo3(a)
            + "</section>"
        )

    nav = f'<nav class="tabs" role="tablist" aria-label="Archetypes">{"".join(tab_btns)}</nav>' if tab_btns else ""
    body = (
        f"<header><h1>{_e(sc)} Sealed archetype dossier — {_e(fmt_lbl)}</h1>"
        f'<p class="meta">{" · ".join(_e(m) for m in meta_bits)}</p>'
        f'<p class="meta">{_e(DISCLAIMER)}</p>'
        f'<p class="meta"><b>How sure?</b> {_e(BADGE_LEGEND)}  <span class="mut">Print / Save as PDF expands every archetype tab automatically.</span></p>'
        "</header>"
        + nav
        + "".join(panels)
        + f'<footer class="foot">{credit_html()}  Generated {_e(gen)} by sealed_lab.</footer>'
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(sc)} Sealed archetype dossier ({_e(fmt_lbl)})</title>"
        f"<style>{CSS}</style></head><body><main>{body}</main><script>{SCRIPT}</script></body></html>\n"
    )


def export_archetype_dossier(
    set_code: str,
    fmt: str = "bo3",
    *,
    model=None,
    rep: dict | None = None,
    n_boot: int = N_BOOT,
    generated_at: datetime | None = None,
) -> str:
    """Compute and render the standalone, printable per-archetype HTML dossier for `(set_code, fmt)`."""
    data = compute_dossier_data(set_code, fmt, model=model, rep=rep, n_boot=n_boot)
    return render_dossier_html(data, generated_at=generated_at)
