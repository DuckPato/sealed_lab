"""Pre-registered "play rate as a card-value prior for pick-only (provisional) sets" test (docs/pick_play_prior/RULE.md).

For each of FRA, HOB, MSH, SOS, TMT (Bo1 and Bo3): the first 12 days of the PremierDraft pick file are rebuilt into Draft runs
(`pick_maindeck_rate >= 0.5`, 20-26 nonbasics). Play rate when in the rebuilt deck's main colors (`z_c = logit((k_c+1)/(n_c+2))`,
nonland nonbasic cards with `n_c >= 30`) is mapped onto `Pk`'s own Draft card values by exposure-weighted least squares:
  Pk   zero card prior mean (the shipped provisional method, reference)
  PkP  per-rarity intercepts + one common slope on z_c (pickprior.map_signal_to_betas)
  PkR  per-rarity intercepts + one slope per rarity (C, U, R, M; rarities with < 15 signal cards use the common slope)

The Draft stage is refitted with that prior mean (re-selecting Draft sigma by 5-fold CV); lambda-bar and all transferred non-card
terms are identical to Pk's. Reads the app home and raw files strictly read-only (SEALED_LAB_HOME must point at a byte-copy
scratch home); writes only to OUT.

    python scripts/pick_play_prior_check.py OUT [--sets ...] [--jobs N] [--parallel K] [--selfcheck] [--no-builder] [--no-trk]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(HERE))

from sealed_lab import config  # noqa: E402
from sealed_lab import provisional as prov  # noqa: E402
from sealed_lab.model import cardvalue, design, glm, manasim, pickprior, pooling, validate  # noqa: E402
import cold_start_check as csc  # noqa: E402
import pick_model_check as pmc  # noqa: E402
import plat_draft_check as pdc  # noqa: E402
import play_prior_check as ppc  # noqa: E402

DEFAULT_SETS = list(pmc.DEFAULT_SETS)
ARMS = ("PkP", "PkR")
ALL_MODELS = ("Pk", "PkP", "PkR")
RARITIES = ("C", "U", "R", "M")
RARITY_MAP = {"common": "C", "uncommon": "U", "rare": "R", "mythic": "M"}
WINDOW_DAYS = pmc.WINDOW_DAYS
MIN_RUNS = ppc.MIN_RUNS                     # 30 eligible runs for a signal
MIN_SIGNAL_CARDS = pickprior.MIN_SIGNAL_CARDS  # 15 signal cards
MIN_GROUP = pickprior.MIN_GROUP             # 6 covered cards for own intercept group
TRAP_MIN_N = ppc.TRAP_MIN_N                 # 50 eligible runs
TRAP_RATE = ppc.TRAP_RATE                   # < 15% play rate
RARE_PLAY_RATE = 0.15
HIGH_PLAY_RATE = 0.90
MIN_GAIN = ppc.MIN_GAIN
SE_FLOOR = ppc.SE_FLOOR
N_REP = ppc.N_REP
PP = pmc.PP                                 # 24.75 (logit -> pp at 55% deck)
TRK_CARDS = ("Combadge", "Red Alert!", "Stable Wormhole", "U.S.S. Enterprise-A")
PICK_MODEL_REF = ROOT_DIR / "docs" / "pick_model" / "pick_model_results.json"

check_home_not_real = ppc.check_home_not_real
check_out_not_home = ppc.check_out_not_home
_json_default = ppc._json_default


# ------------------------------------------------------------------------------------------------------ signal from rebuilt runs
def play_counts_from_rebuilt(picks: pl.DataFrame, ctx: prov.Ctx, rb: prov.Rebuilt, cards: pl.DataFrame) -> pl.DataFrame:
    """Per-card `(card_id, name, rarity, colors, k, n, rate)` on the rebuilt runs in `rb`.

    - Eligible run for card c: c is in the run's drafted pool (any pick of that rebuilt run in the window), c is nonland & nonbasic,
      and c's colors are a subset of the rebuilt deck's `main_colors` (colorless cards: every rebuilt run that drafted them).
    - Played: c is in the rebuilt main deck (`rb.nonbasic[draft_id]`).
    - Multiple copies in a single run count as 1 eligible run (and 1 played run if >= 1 copy is in the rebuilt main deck).
    """
    schema = dict(card_id=pl.Int64, name=pl.String, rarity=pl.String, colors=pl.String, k=pl.Int64, n=pl.Int64, rate=pl.Float64)
    if rb.runs.height == 0 or picks.height == 0 or cards.height == 0:
        return pl.DataFrame(schema=schema)

    days = rb.info.get("window_days") if isinstance(rb.info, dict) else None
    src = prov.window_filter(picks, days)[0] if (days is not None and "draft_time" in picks.columns) else picks

    runs = (rb.runs.select(pl.col("draft_id").cast(pl.String), pl.col("main_colors").cast(pl.String))
            .filter(pl.col("main_colors").is_not_null() & (pl.col("main_colors") != "")))
    if runs.height == 0:
        return pl.DataFrame(schema=schema)

    ids = runs["draft_id"].to_list()
    alias_df = pl.DataFrame(dict(pick=list(ctx.alias), card_id=pl.Series(list(ctx.alias.values()), dtype=pl.Int64)))
    if alias_df.height == 0:
        return pl.DataFrame(schema=schema)

    nonland = (cards.filter(~pl.col("is_land").fill_null(False) & ~pl.col("is_basic").fill_null(False))
               .select(pl.col("card_id").cast(pl.Int64), pl.col("name").cast(pl.String),
                       pl.col("rarity").fill_null("").cast(pl.String),
                       pl.col("colors").fill_null("").cast(pl.String)))
    if nonland.height == 0:
        return pl.DataFrame(schema=schema)

    pool_pairs = (src.filter(pl.col("draft_id").is_in(ids) & pl.col("pick").is_not_null())
                  .select(pl.col("draft_id").cast(pl.String), pl.col("pick").cast(pl.String))
                  .join(alias_df, on="pick", how="inner")
                  .select("draft_id", "card_id")
                  .unique())
    if pool_pairs.height == 0:
        return pl.DataFrame(schema=schema)

    d = pool_pairs.join(runs, on="draft_id", how="inner").join(nonland, on="card_id", how="inner")
    if d.height == 0:
        return pl.DataFrame(schema=schema)

    pairs = d.select("colors", "main_colors").unique()
    elig_flags = [set(c or "") <= set(m or "") for c, m in zip(pairs["colors"].to_list(), pairs["main_colors"].to_list())]
    pairs = pairs.with_columns(pl.Series("_elig", elig_flags, dtype=pl.Boolean))
    d = d.join(pairs, on=["colors", "main_colors"], how="left").filter(pl.col("_elig"))
    if d.height == 0:
        return pl.DataFrame(schema=schema)

    played_rows = [(did, int(cid)) for did in ids for cid, cnt in (rb.nonbasic.get(did) or {}).items() if cnt > 0]
    if played_rows:
        played_df = pl.DataFrame(played_rows, schema=dict(draft_id=pl.String, card_id=pl.Int64), orient="row").with_columns(
            pl.lit(True).alias("_played"))
        d = d.join(played_df, on=["draft_id", "card_id"], how="left").with_columns(pl.col("_played").fill_null(False))
    else:
        d = d.with_columns(pl.lit(False).alias("_played"))

    return (d.group_by("card_id", "name", "rarity", "colors")
            .agg(pl.col("_played").sum().cast(pl.Int64).alias("k"), pl.len().cast(pl.Int64).alias("n"))
            .with_columns((pl.col("k").cast(pl.Float64) / pl.col("n").cast(pl.Float64)).alias("rate"))
            .sort("name"))


# ------------------------------------------------------------------------------------------------------ signal mapping (PkP / PkR)
def _rarity_labels(csort: pl.DataFrame) -> np.ndarray:
    rar_list = []
    for r, il, ib in zip(csort["rarity"].to_list(), csort["is_land"].to_list(), csort["is_basic"].to_list()):
        rar_list.append("basic" if ib else ("land" if il else RARITY_MAP.get(str(r), "rest")))
    return np.array(rar_list, dtype=object)


def map_play_signal(cards: pl.DataFrame, space: design.DeckSpace, exposure: np.ndarray, beta_zero: np.ndarray,
                    names: list[str], k: np.ndarray, n: np.ndarray, *, per_rarity: bool = False,
                    min_runs: int = MIN_RUNS, zero: bool = False) -> tuple[np.ndarray, dict]:
    """Exposure-weighted WLS mapping of `z_c = logit((k_c+1)/(n_c+2))` onto `beta_zero`.

    - `per_rarity=False` (`PkP`): delegates directly to `pickprior.map_signal_to_betas` (per-rarity intercepts + one common slope).
    - `per_rarity=True` (`PkR`): same intercept groups and standardization, with one slope per rarity (`C`, `U`, `R`, `M`). Any
      rarity with fewer than `MIN_SIGNAL_CARDS` (15) covered signal cards uses the common slope from `PkP` (with its own rarity
      intercept fitted conditional on that common slope). Cards without a signal (`n < min_runs` or lands) receive their rarity
      intercept.
    - `zero=True`: returns an all-zero prior vector (implementation check: arm == Pk exactly).
    """
    if zero:
        return np.zeros(space.n_card, dtype=float), dict(
            covered=0, eligible=int((np.asarray(exposure) > 0).sum()), r2=0.0, slope=0.0,
            slopes={r: 0.0 for r in RARITIES}, common_slope=0.0, own_rarities=[], fallback_rarities=list(RARITIES),
            n_by_rarity={r: 0 for r in RARITIES}, per_rarity=bool(per_rarity), zeroed=True,
        )

    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)
    z_raw = ppc.signal_z(k_arr, n_arr)

    # Align signal to card_id order exactly as pickprior.map_signal_to_betas does
    sig_names = np.where(n_arr >= min_runs, z_raw, np.nan)
    csort = cards.sort("card_id")
    cnames = csort["name"].to_list()
    cid_of = {nm: i for i, nm in enumerate(cnames)}
    for nm, i in list(cid_of.items()):
        if " // " in nm:
            cid_of.setdefault(nm.split(" // ")[0].strip(), i)
    sig_full = np.full(csort.height, np.nan)
    for idx_n, nm in enumerate(names):
        c_i = cid_of.get(nm, -1)
        if c_i >= 0:
            sig_full[c_i] = sig_names[idx_n]

    rarity = _rarity_labels(csort)
    nonbasic = rarity != "basic"
    expo_full = np.zeros(csort.height)
    expo_full[space.nb_ids] = exposure
    beta_full = np.zeros(csort.height)
    beta_full[space.nb_ids] = beta_zero

    elig = nonbasic & (expo_full > 0)
    ok = np.isfinite(sig_full) & elig
    if ok.sum() >= 2 and np.std(sig_full[ok]) > 0:
        z = np.where(ok, (sig_full - sig_full[ok].mean()) / sig_full[ok].std(), 0.0)
    else:
        z = np.zeros_like(sig_full)
        ok = np.zeros(len(sig_full), dtype=bool)
    cov = ok & elig
    n_by_rarity = {r: int(((rarity == r) & cov).sum()) for r in RARITIES}

    prior_p, info_p = pickprior.map_signal_to_betas(cards, space, exposure, beta_zero, z_raw, n_arr, names, min_taken=min_runs)
    if not per_rarity:
        return prior_p, dict(
            **info_p, per_rarity=False, common_slope=float(info_p["slope"]),
            n_by_rarity=n_by_rarity,
        )

    groups = rarity.copy()
    for g in set(groups.tolist()):
        if int(((groups == g) & cov).sum()) < MIN_GROUP:
            groups[groups == g] = "rest"
    gl = sorted(set(groups[nonbasic].tolist()), key=str) or ["rest"]
    G = np.stack([(groups == g).astype(float) for g in gl], axis=1)
    use_sig = int(cov.sum()) >= MIN_SIGNAL_CARDS
    m = (cov if use_sig else elig) & (expo_full > 0) & np.isfinite(beta_full)

    if (not use_sig) or int(m.sum()) < 2:
        return prior_p, dict(
            **info_p, per_rarity=True, common_slope=float(info_p["slope"]),
            slopes={r: 0.0 for r in RARITIES}, own_rarities=[], fallback_rarities=list(RARITIES),
            n_by_rarity=n_by_rarity,
        )

    # Exact unrounded common slope from the same WLS system as PkP
    sw = np.sqrt(expo_full[m])
    X_common = np.hstack([G, z[:, None]])
    Ac = X_common[m] * sw[:, None]
    yc = beta_full[m] * sw
    coef_c = np.linalg.solve(Ac.T @ Ac + 1e-8 * np.eye(X_common.shape[1]), Ac.T @ yc)
    b_common = float(coef_c[-1])

    own = [r for r in RARITIES if n_by_rarity[r] >= MIN_SIGNAL_CARDS]
    fallback = [r for r in RARITIES if r not in own]
    fb_mask = cov & (~np.isin(rarity, own))

    if own:
        S_cols = [np.where(cov & (rarity == r), z, 0.0)[:, None] for r in own]
        X = np.hstack([G] + S_cols)
    else:
        X = G

    fb_offset = b_common * np.where(fb_mask, z, 0.0)
    y_eff = beta_full - fb_offset
    A = X[m] * sw[:, None]
    y_w = y_eff[m] * sw
    coef = np.linalg.solve(A.T @ A + 1e-8 * np.eye(X.shape[1]), A.T @ y_w)
    pred = np.where(nonbasic, X @ coef + fb_offset, 0.0)

    wm = expo_full[m]
    ybar = float((wm * beta_full[m]).sum() / wm.sum())
    sst = float((wm * (beta_full[m] - ybar) ** 2).sum())
    sse = float((wm * (beta_full[m] - pred[m]) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else 0.0

    slopes: dict[str, float] = {}
    for r in RARITIES:
        if r in own:
            slopes[r] = round(float(coef[len(gl) + own.index(r)]), 5)
        else:
            slopes[r] = round(float(b_common), 5)

    return pred[space.nb_ids], dict(
        covered=int(cov.sum()),
        eligible=int(elig.sum()),
        r2=round(float(r2), 4),
        slope=round(float(b_common), 5),
        common_slope=round(float(b_common), 5),
        slopes=slopes,
        own_rarities=own,
        fallback_rarities=fallback,
        n_by_rarity=n_by_rarity,
        per_rarity=True,
    )


# ------------------------------------------------------------------------------------------------------ draft refit
def fit_draft_with_prior(stage: design.StageData, space: design.DeckSpace, prior_cards: np.ndarray | None,
                         tmp: Path, n_jobs: int, seed: int = 7) -> cardvalue.StageFit:
    """`provisional.draft_chain` with an optional card prior mean (`draft_prior`), re-selecting Draft sigma by 5-fold CV."""
    tmp.mkdir(parents=True, exist_ok=True)
    fits = cardvalue.run_chain({"draft": stage}, space.n_card, space.n_feat, str(tmp), n_jobs, seed=seed,
                               prior_ok=set(), opts=cardvalue.ChainOpts(), draft_prior=prior_cards)
    cardvalue.cleanup(str(tmp))
    return fits["draft"]


# ------------------------------------------------------------------------------------------------------ card value stats
def card_value_report(cards: pl.DataFrame, space: design.DeckSpace, exposure: np.ndarray,
                      counts: pl.DataFrame, vals_pk: np.ndarray, vals_arms: dict[str, np.ndarray],
                      b_m1: np.ndarray | None) -> dict:
    """Card-value correlations with M (Bo1), top 10 movers vs Pk, and group moves (rarely played <15%, high-play R/M >=90%)."""
    csort = cards.sort("card_id")
    name_of_id = dict(zip(csort["card_id"].to_list(), csort["name"].to_list()))
    rar_of_id = dict(zip(csort["card_id"].to_list(), csort["rarity"].fill_null("").to_list()))
    nb_ids = [int(i) for i in space.nb_ids]
    names_by_col = [name_of_id[i] for i in nb_ids]
    rar_by_col = [rar_of_id[i] for i in nb_ids]
    seen = np.asarray(exposure) > 0

    cnt_by_id = {int(r["card_id"]): (int(r["k"]), int(r["n"]), float(r["rate"])) for r in counts.iter_rows(named=True)}
    k_col = np.array([cnt_by_id[i][0] if i in cnt_by_id else 0 for i in nb_ids], dtype=int)
    n_col = np.array([cnt_by_id[i][1] if i in cnt_by_id else 0 for i in nb_ids], dtype=int)
    rate_col = np.array([cnt_by_id[i][2] if i in cnt_by_id else np.nan for i in nb_ids], dtype=float)

    corrs = {}
    for nm, v in [("Pk", vals_pk)] + list(vals_arms.items()):
        corrs[nm] = dict(
            vs_M_bo1=None if b_m1 is None else pmc.corr(v, b_m1),
            vs_M_bo1_seen=None if b_m1 is None else pmc.corr(v, b_m1, seen),
        )

    def _group_stats(mask: np.ndarray, v_arm: np.ndarray) -> dict:
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return dict(n_cards=0, mean_delta_logit=None, mean_delta_pp=None, median_delta_pp=None)
        d = v_arm[idx] - vals_pk[idx]
        rec = dict(
            n_cards=int(len(idx)),
            mean_delta_logit=float(d.mean()),
            mean_delta_pp=float(d.mean() * PP),
            median_delta_pp=float(np.median(d) * PP),
        )
        if b_m1 is not None:
            e_pk = np.abs(vals_pk[idx] - b_m1[idx])
            e_arm = np.abs(v_arm[idx] - b_m1[idx])
            rec["mae_vs_M_pk_pp"] = float(e_pk.mean() * PP)
            rec["mae_vs_M_arm_pp"] = float(e_arm.mean() * PP)
            rec["mae_change_pp"] = float((e_arm.mean() - e_pk.mean()) * PP)
        return rec

    rare30 = (n_col >= MIN_RUNS) & np.isfinite(rate_col) & (rate_col < RARE_PLAY_RATE)
    rare50 = (n_col >= TRAP_MIN_N) & np.isfinite(rate_col) & (rate_col < RARE_PLAY_RATE)
    high_rm = (n_col >= MIN_RUNS) & np.isfinite(rate_col) & (rate_col >= HIGH_PLAY_RATE) & np.isin(rar_by_col, ["rare", "mythic"])

    per_arm = {}
    for arm, v_arm in vals_arms.items():
        diff = np.abs(v_arm - vals_pk)
        top_idx = np.argsort(-diff)[:10]
        movers = []
        for j in top_idx:
            movers.append(dict(
                name=names_by_col[j], rarity=rar_by_col[j],
                k=int(k_col[j]), n=int(n_col[j]),
                play_rate=None if not math.isfinite(rate_col[j]) else round(float(rate_col[j]), 4),
                beta_M=None if b_m1 is None else float(b_m1[j]),
                beta_Pk=float(vals_pk[j]), beta_arm=float(v_arm[j]),
                delta_vs_Pk=float(v_arm[j] - vals_pk[j]),
                delta_vs_Pk_pp=float((v_arm[j] - vals_pk[j]) * PP),
            ))
        per_arm[arm] = dict(
            top10_movers_vs_Pk=movers,
            rarely_played_n30=_group_stats(rare30, v_arm),
            rarely_played_n50=_group_stats(rare50, v_arm),
            high_play_rare_mythic=_group_stats(high_rm, v_arm),
        )
    return dict(n_cards=int(space.n_card), n_seen=int(seen.sum()), corr=corrs, arms=per_arm)


# ------------------------------------------------------------------------------------------------------ builder check (reported)
def builder_compare_arms(sc: str, fmt: str, inp, space, enc, g_tr, arr_s, tr,
                         vals_by_model: dict[str, np.ndarray], n_jobs: int, n_pools: int = 10) -> dict:
    """Decks built with Pk, PkP, PkR, and M on the held-out pools of search_check.json, all scored under M."""
    mdir = config.model_dir(sc)
    meta_model = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    cards_model = pl.read_parquet(mdir / "cards.parquet")
    prob_tr, _, _ = design.make_problem(g_tr, enc, space)
    ref_row = enc.set_reference(prob_tr.C)
    names = list(enc.names)
    coef_m = arr_s[f"coef_{fmt}"]
    k, nc, nf = len(names), space.n_card, space.n_feat

    specs = {"M": pmc.make_spec(sc, fmt, cards_model, meta_model, space, coef_m[:k], names, ref_row,
                                coef_m[k:k + nc], coef_m[k + nc:k + nc + nf])}
    for nm, vals in vals_by_model.items():
        specs[nm] = pmc.make_spec(sc, fmt, cards_model, meta_model, space, tr["cov"], names, ref_row, vals, tr["theta"])

    entries = [e for e in json.loads((ROOT_DIR / "docs" / "builder_scoreboard" / "search_check.json").read_text(encoding="utf-8"))["pools"]
               if e["set"] == sc and e["fmt"] == fmt][:n_pools]
    want = {e["draft_id"] for e in entries}
    pools = pl.read_parquet(config.corpus_dir(sc) / "pools.parquet").filter(pl.col("draft_id").is_in(list(want)))
    pool_of: dict[str, dict[int, int]] = {}
    for did, c, n in zip(pools["draft_id"].to_list(), pools["card_id"].to_list(), pools["n"].to_list()):
        pool_of.setdefault(did, {})[int(c)] = int(n)
    ids = [e["draft_id"] for e in entries if e["draft_id"] in pool_of]
    variants = list(vals_by_model.keys()) + ["M"]
    if not ids:
        return dict(status="skipped", n_pools=0)

    ctx_mp = multiprocessing.get_context("spawn")
    t0 = time.time()
    tasks = [dict(variant=v, draft_id=d, fmt=fmt, pool=pool_of[d]) for d in ids for v in variants]
    with cf.ProcessPoolExecutor(max_workers=max(1, min(n_jobs, len(tasks))), mp_context=ctx_mp,
                                initializer=pmc._worker_init, initargs=(specs,)) as ex:
        built = list(ex.map(pmc._build_task, tasks, chunksize=1))
        by = {(r["variant"], r["draft_id"]): r for r in built}
        score_tasks = [dict(variant="M", fmt=fmt, items=[(d, by[(v, d)]["deck"]) for d in ids]) for v in variants]
        scored = list(ex.map(pmc._score_task, score_tasks))
    scores = {v: dict(scored[i]["scores"]) for i, v in enumerate(variants)}

    csa = manasim.card_arrays(inp.cards)
    nonbasic_of = {(v, d): {c: n for c, n in by[(v, d)]["deck"].items() if not csa.is_basic[c]} for v in variants for d in ids}

    m_scores = {}
    for v in variants:
        sv = np.array([scores[v][d] for d in ids], dtype=float)
        sm = np.array([scores["M"][d] for d in ids], dtype=float)
        spk = np.array([scores["Pk"][d] for d in ids], dtype=float)
        m_scores[v] = dict(
            mean_m_logit=float(sv.mean()),
            mean_m_minus_M_logit=float((sv - sm).mean()),
            mean_m_minus_M_pp=float((sv - sm).mean() * PP),
            mean_m_minus_Pk_logit=float((sv - spk).mean()),
            mean_m_minus_Pk_pp=float((sv - spk).mean() * PP),
        )

    vs_pk = {}
    for arm in ARMS:
        rows = []
        for d in ids:
            dp, da = by[("Pk", d)]["deck"], by[(arm, d)]["deck"]
            nbp, nba = nonbasic_of[("Pk", d)], nonbasic_of[(arm, d)]
            rows.append(dict(
                draft_id=d,
                identical=dp == da,
                same_nonbasic=nbp == nba,
                same_colors=by[("Pk", d)]["colors"] == by[(arm, d)]["colors"],
                cards_changed=int(pmc.deck_diff(nbp, nba)),
                m_score_arm_minus_pk_logit=float(scores[arm][d] - scores["Pk"][d]),
                m_score_arm_minus_pk_pp=float((scores[arm][d] - scores["Pk"][d]) * PP),
            ))
        vs_pk[arm] = dict(
            identical_share=float(np.mean([r["identical"] for r in rows])),
            same_nonbasic_share=float(np.mean([r["same_nonbasic"] for r in rows])),
            same_colors_share=float(np.mean([r["same_colors"] for r in rows])),
            mean_cards_changed=float(np.mean([r["cards_changed"] for r in rows])),
            mean_m_score_gain_vs_pk_logit=float(np.mean([r["m_score_arm_minus_pk_logit"] for r in rows])),
            mean_m_score_gain_vs_pk_pp=float(np.mean([r["m_score_arm_minus_pk_pp"] for r in rows])),
            rows=rows,
        )

    return dict(status="ok", n_pools=len(ids), seconds=round(time.time() - t0, 1), m_scores=m_scores, vs_Pk=vs_pk)


# ------------------------------------------------------------------------------------------------------ one set
def run_set(sc: str, out: Path, n_jobs: int, sets: list[str], ms: dict, *,
            build_pools: int | None = 10, zero_only: bool = False) -> dict:
    t0 = time.time()
    inp, space, formats, ed_applied = pdc.prepare_set(sc, n_jobs)
    games = inp.games
    pf = pmc.pick_file_of(sc)
    if pf is None:
        raise FileNotFoundError(f"{sc}: no PremierDraft pick file found")

    picks = pmc.read_pick_file(pf)
    ctx = pmc.make_ctx(inp.cards)
    rb = pmc.build_runs(picks, ctx)
    phi = pmc.phi_for_decks(rb.decks, inp.cards, n_jobs, out / f"phi_rebuilt_{sc}.npz")
    space_pk, keys_new = pmc.extend_space(space, rb.decks, phi)
    g_pk = pmc.runs_to_games(rb, keys_new)
    st_pk = design.build_stage("draft", g_pk, space_pk)

    fit_pk = pmc.draft_chain(st_pk, space, out / "tmp" / f"{sc}_pk", n_jobs, 7)
    beta_pk = fit_pk.beta_total
    counts = play_counts_from_rebuilt(picks, ctx, rb, inp.cards)

    names_sig = counts["name"].to_list()
    k_sig = counts["k"].to_numpy().astype(float)
    n_sig = counts["n"].to_numpy().astype(float)

    arm_fits: dict[str, cardvalue.StageFit] = {}
    arm_betas: dict[str, np.ndarray] = {}
    arm_maps: dict[str, dict] = {}
    for arm, per_rar in (("PkP", False), ("PkR", True)):
        prior_cards, map_info = map_play_signal(
            inp.cards, space, st_pk.exposure, fit_pk.u, names_sig, k_sig, n_sig,
            per_rarity=per_rar, min_runs=MIN_RUNS, zero=zero_only,
        )
        fit_a = fit_draft_with_prior(st_pk, space, prior_cards, out / "tmp" / f"{sc}_{arm}", n_jobs, seed=7)
        arm_fits[arm] = fit_a
        arm_betas[arm] = fit_a.beta_total
        arm_maps[arm] = map_info

    # Trap cards from the 12-day rebuilt runs (n >= 50, play rate < 15%)
    rare_df = counts.filter((pl.col("n") >= TRAP_MIN_N) & (pl.col("rate") < TRAP_RATE))
    rare_ids = [int(x) for x in rare_df["card_id"].to_list()]
    trap_deck_keys = (inp.deck_cards.filter(pl.col("card_id").is_in(rare_ids))["deck_key"].unique()
                      if rare_ids else pl.Series("deck_key", [], dtype=pl.Int64))

    meta_s, arr_s = ms[sc]
    b_m1 = arr_s["beta_bo1"] if "beta_bo1" in arr_s else None

    # Card-value stats (Bo1 scale uses Bo1 lam_bar, which is the same across Bo1 and Bo3)
    tr_bo1 = pmc.transfer_terms(sc, "bo1", list(meta_s["formats"]["bo1"]["names"]), ms, sets)
    lam_bar_set = float(tr_bo1["lam_bar"])
    vals_pk_set = lam_bar_set * beta_pk
    vals_arms_set = {arm: lam_bar_set * arm_betas[arm] for arm in ARMS}
    cv_report = card_value_report(inp.cards, space, st_pk.exposure, counts, vals_pk_set, vals_arms_set, b_m1)

    set_info = dict(
        pick_file=pf.name,
        window_start=rb.info["window_start"],
        rebuilt=rb.info,
        signal=dict(
            n_cards_counted=int(counts.height),
            n_cards_n30=int((n_sig >= MIN_RUNS).sum()),
            n_trap_cards=int(len(rare_ids)),
            PkP=arm_maps["PkP"],
            PkR=arm_maps["PkR"],
        ),
        draft_stage=dict(
            games=int(st_pk.n_games),
            events=int(st_pk.n_groups),
            sigma=dict(Pk=float(fit_pk.sigma), PkP=float(arm_fits["PkP"].sigma), PkR=float(arm_fits["PkR"].sigma)),
        ),
        lam_bar=lam_bar_set,
        card_values=cv_report,
        beta_diff_vs_Pk_max={arm: float(np.max(np.abs(arm_betas[arm] - beta_pk))) for arm in ARMS},
    )

    fmt_res: dict[str, dict] = {}
    for i, fmt in enumerate(formats):
        seed_f = i
        mf = meta_s["formats"].get(fmt)
        if not mf or mf.get("status") != "ok":
            fmt_res[fmt] = dict(status="skipped", reason=(mf or {}).get("reason", "no M fit"))
            continue
        gT = games.filter(pl.col("fmt") == fmt)
        split = validate._holdout_split(gT)
        hold_ids, t_cut, _n, _h = split
        g_tr = gT.filter(~pl.col("draft_id").is_in(hold_ids))
        g_ho = gT.filter(pl.col("draft_id").is_in(hold_ids))
        enc = design.CovEncoder.fit(g_tr)
        if list(enc.names) != list(mf["names"]):
            raise RuntimeError(f"{sc} {fmt}: encoder names differ from cached M fit")
        prob_ho, _, _ = design.make_problem(g_ho, enc, space, clamp_time=True)
        y = prob_ho.y
        groups = np.unique(g_ho["draft_id"].to_numpy(), return_inverse=True)[1]
        is_first = validate.half_masks(g_ho)
        tr = pmc.transfer_terms(sc, fmt, list(enc.names), ms, sets)
        lam_bar = float(tr["lam_bar"])

        p_m = expit(prob_ho.eta(arr_s[f"coef_{fmt}"]))
        p_pk = pmc.predict_arm(prob_ho, tr["cov"], lam_bar * beta_pk, tr["theta"])
        p_arms = {arm: pmc.predict_arm(prob_ho, tr["cov"], lam_bar * arm_betas[arm], tr["theta"]) for arm in ARMS}

        # Primary gains: loss(Pk) - loss(arm)
        arms_metrics = {arm: csc.paired_gain_metrics(y, p_pk, p_arms[arm], groups, is_first, n_rep=N_REP, seed=seed_f)
                        for arm in ARMS}
        # Direct arm comparison: loss(PkP) - loss(PkR)
        r_vs_p = csc.paired_gain_metrics(y, p_arms["PkP"], p_arms["PkR"], groups, is_first, n_rep=N_REP, seed=seed_f)
        # Distance to M: loss(model) - loss(M)
        vs_m = {
            "Pk": csc.paired_gain_metrics(y, p_pk, p_m, groups, is_first, n_rep=N_REP, seed=seed_f),
            "PkP": csc.paired_gain_metrics(y, p_arms["PkP"], p_m, groups, is_first, n_rep=N_REP, seed=seed_f),
            "PkR": csc.paired_gain_metrics(y, p_arms["PkR"], p_m, groups, is_first, n_rep=N_REP, seed=seed_f),
        }
        calib = {
            "Pk": ppc.mean_resid_ci(y, p_pk, groups, N_REP, seed_f + 11),
            "PkP": ppc.mean_resid_ci(y, p_arms["PkP"], groups, N_REP, seed_f + 11),
            "PkR": ppc.mean_resid_ci(y, p_arms["PkR"], groups, N_REP, seed_f + 11),
            "M": ppc.mean_resid_ci(y, p_m, groups, N_REP, seed_f + 11),
        }

        # Trap check
        if rare_ids:
            mask = g_ho["deck_key"].is_in(trap_deck_keys.implode()).to_numpy()
            if int(mask.sum()) >= 2:
                trap = dict(
                    n_rare_cards=int(len(rare_ids)), n_games=int(mask.sum()),
                    Pk=ppc.mean_resid_ci(y[mask], p_pk[mask], groups[mask], N_REP, seed_f + 11),
                    PkP=ppc.mean_resid_ci(y[mask], p_arms["PkP"][mask], groups[mask], N_REP, seed_f + 11),
                    PkR=ppc.mean_resid_ci(y[mask], p_arms["PkR"][mask], groups[mask], N_REP, seed_f + 11),
                    M=ppc.mean_resid_ci(y[mask], p_m[mask], groups[mask], N_REP, seed_f + 11),
                )
            else:
                trap = dict(n_rare_cards=int(len(rare_ids)), n_games=int(mask.sum()), note="too few hold-out games")
        else:
            trap = dict(n_rare_cards=0, n_games=0, note="no rare-play card")

        fmt_res[fmt] = dict(
            status="ok",
            n_holdout_games=int(len(y)),
            n_holdout_events=int(groups.max()) + 1,
            t_cut=str(t_cut),
            lam_bar=lam_bar,
            lam_by_set=tr["lam_by_set"],
            arms=arms_metrics,
            PkR_vs_PkP=r_vs_p,
            vs_M=vs_m,
            calibration=calib,
            trap=trap,
            loss=dict(Pk=pmc.loss_of(y, p_pk), PkP=pmc.loss_of(y, p_arms["PkP"]),
                      PkR=pmc.loss_of(y, p_arms["PkR"]), M=pmc.loss_of(y, p_m)),
            pred_max_diff_vs_Pk={arm: float(np.max(np.abs(p_arms[arm] - p_pk))) for arm in ARMS},
            pred_exact_equals_Pk={arm: bool(np.array_equal(p_arms[arm], p_pk)) for arm in ARMS},
        )
        ap = arms_metrics["PkP"]
        ar = arms_metrics["PkR"]
        print(f"[{sc} {fmt}] ho={len(y):5d} | PkP={ap['gain']*1e4:+6.2f} [{ap['lo']*1e4:+6.2f},{ap['hi']*1e4:+6.2f}] | "
              f"PkR={ar['gain']*1e4:+6.2f} [{ar['lo']*1e4:+6.2f},{ar['hi']*1e4:+6.2f}] | "
              f"sig={arm_maps['PkP']['covered']} r2={arm_maps['PkP']['r2']:.2f}/{arm_maps['PkR']['r2']:.2f} "
              f"s={fit_pk.sigma:.3f}/{arm_fits['PkP'].sigma:.3f}/{arm_fits['PkR'].sigma:.3f}", flush=True)

        if build_pools and not zero_only:
            vals_models = {"Pk": lam_bar * beta_pk, "PkP": lam_bar * arm_betas["PkP"], "PkR": lam_bar * arm_betas["PkR"]}
            try:
                fmt_res[fmt]["builder"] = builder_compare_arms(sc, fmt, inp, space, enc, g_tr, arr_s, tr, vals_models, n_jobs, build_pools)
            except Exception as e:  # noqa: BLE001 - reported-only part
                import traceback

                fmt_res[fmt]["builder"] = dict(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
                print(f"[{sc} {fmt}] builder failed: {e}", flush=True)

    return dict(set=sc, seconds=round(time.time() - t0, 1), extra_draft_applied=ed_applied, set_info=set_info, formats=fmt_res)


# ------------------------------------------------------------------------------------------------------ TRK descriptive
def run_trk_descriptive(out: Path, n_jobs: int) -> dict:
    """TRK descriptive table using ALL of TRK's runs as the app does (no 12-day window, shipped transfer lam_bar)."""
    t0 = time.time()
    sc = "TRK"
    pfiles = prov.pick_files(sc)
    if not pfiles:
        raise FileNotFoundError("TRK: no registered PremierDraft pick file found")
    paths = [Path(f.path) for f in pfiles]
    picks = pl.concat([prov.read_pick_file(p) for p in paths]) if len(paths) > 1 else prov.read_pick_file(paths[0])

    cards_path = config.model_dir(sc) / "cards.parquet"
    cards = pl.read_parquet(cards_path)
    shipped_col = "beta_bo1" if "beta_bo1" in cards.columns else None
    ctx = prov.make_ctx(cards)
    rb = prov.build_runs(picks, ctx, None)
    phi = prov.phi_for_decks(rb.decks, cards, n_jobs, out / "phi_rebuilt_TRK.npz")

    n_dk = len(rb.decks)
    keys = np.arange(n_dk, dtype=np.int64)
    dk_rows = [(i, c, n) for i, d in enumerate(rb.decks) for c, n in d.items()]
    deck_cards = pl.DataFrame(dk_rows, schema=dict(deck_key=pl.Int64, card_id=pl.Int32, n=pl.Int8), orient="row")
    r = rb.runs
    games_per_deck = np.bincount(r["deck_idx"].to_numpy(), weights=(r["wins"] + r["losses"]).to_numpy().astype(float), minlength=n_dk)
    space = design.build_deck_space(keys, phi, deck_cards, cards, weights=np.maximum(games_per_deck, 1e-9))
    g_pk = prov.runs_to_games(rb, keys)
    st_pk = design.build_stage("draft", g_pk, space)

    fit_pk = pmc.draft_chain(st_pk, space, out / "tmp" / "TRK_pk", n_jobs, 7)
    counts = play_counts_from_rebuilt(picks, ctx, rb, cards)
    names_sig = counts["name"].to_list()
    k_sig = counts["k"].to_numpy().astype(float)
    n_sig = counts["n"].to_numpy().astype(float)

    tr = prov.load_transfer()
    lam = float(tr["lam_bar"])

    fits_arm: dict[str, cardvalue.StageFit] = {}
    maps_arm: dict[str, dict] = {}
    for arm, per_rar in (("PkP", False), ("PkR", True)):
        prior_cards, map_info = map_play_signal(
            cards, space, st_pk.exposure, fit_pk.u, names_sig, k_sig, n_sig,
            per_rarity=per_rar, min_runs=MIN_RUNS,
        )
        fits_arm[arm] = fit_draft_with_prior(st_pk, space, prior_cards, out / "tmp" / f"TRK_{arm}", n_jobs, seed=7)
        maps_arm[arm] = map_info

    csort = cards.sort("card_id")
    shipped_nb = csort[shipped_col].to_numpy()[space.nb_ids].astype(float) if shipped_col else None
    vals_pk = lam * fit_pk.beta_total
    vals_arms = {arm: lam * fits_arm[arm].beta_total for arm in ARMS}
    nb_ids = [int(i) for i in space.nb_ids]
    name_of_id = dict(zip(csort["card_id"].to_list(), csort["name"].to_list()))
    rar_of_id = dict(zip(csort["card_id"].to_list(), csort["rarity"].fill_null("").to_list()))
    col_of_name = {name_of_id[cid]: j for j, cid in enumerate(nb_ids)}
    cnt_by_name = {r["name"]: (int(r["k"]), int(r["n"]), float(r["rate"])) for r in counts.iter_rows(named=True)}

    named = {}
    for nm in TRK_CARDS:
        j = col_of_name.get(nm)
        full_nm = nm
        if j is None:
            hits = [k for k in col_of_name if k.startswith(nm + ",") or k.startswith(nm + " //")]
            if hits:
                full_nm = sorted(hits)[0]
                j = col_of_name[full_nm]
        if j is None:
            continue
        k_c, n_c, rt = cnt_by_name.get(full_nm, (0, 0, float("nan")))
        named[full_nm] = dict(
            query=nm,
            rarity=rar_of_id[nb_ids[j]],
            k=k_c, n=n_c, play_rate=None if not math.isfinite(rt) else round(rt, 4),
            shipped_logit=None if shipped_nb is None else float(shipped_nb[j]),
            shipped_pp=None if shipped_nb is None else float(shipped_nb[j] * PP),
            Pk_logit=float(vals_pk[j]), Pk_pp=float(vals_pk[j] * PP),
            PkP_logit=float(vals_arms["PkP"][j]), PkP_pp=float(vals_arms["PkP"][j] * PP),
            PkR_logit=float(vals_arms["PkR"][j]), PkR_pp=float(vals_arms["PkR"][j] * PP),
        )

    cv = card_value_report(cards, space, st_pk.exposure, counts, vals_pk, vals_arms, shipped_nb)
    shipped_diff = None if shipped_nb is None else float(np.max(np.abs(vals_pk - shipped_nb)))
    print(f"[TRK] runs={rb.info['runs_rebuilt']} games={rb.info['games']} lam_bar={lam:.4f} "
          f"sigma={fit_pk.sigma:.3f}/{fits_arm['PkP'].sigma:.3f}/{fits_arm['PkR'].sigma:.3f} "
          f"max|Pk-shipped|={shipped_diff}", flush=True)
    return dict(
        set=sc, seconds=round(time.time() - t0, 1),
        pick_files=[p.name for p in paths],
        rebuilt=rb.info,
        lam_bar=lam,
        max_abs_diff_Pk_vs_shipped=shipped_diff,
        draft_stage=dict(
            games=int(st_pk.n_games), events=int(st_pk.n_groups),
            sigma=dict(Pk=float(fit_pk.sigma), PkP=float(fits_arm["PkP"].sigma), PkR=float(fits_arm["PkR"].sigma)),
        ),
        signal=dict(n_cards_counted=int(counts.height), n_cards_n30=int((n_sig >= MIN_RUNS).sum()),
                    PkP=maps_arm["PkP"], PkR=maps_arm["PkR"]),
        named_cards=named,
        card_values=cv,
    )


# ------------------------------------------------------------------------------------------------------ pooling & decision
def arm_passes(sm: dict) -> bool:
    """RULE.md: pooled-better in >= 1 format, pooled-worse in none, and raw & SE-floored must agree."""
    if not sm.get("passes_rule"):
        return False
    fmts = [fv for fv in (sm.get("formats") or {}).values() if fv.get("n_sets")]
    if not fmts:
        return False
    return all(fv["raw"]["verdict"]["label"] == fv["se_floored"]["verdict"]["label"] for fv in fmts)


def decide(pooled_arms: dict[str, dict], pooled_r_vs_p: dict) -> dict:
    p_ok = arm_passes(pooled_arms["PkP"])
    r_ok = arm_passes(pooled_arms["PkR"])
    r_beats_p = arm_passes(pooled_r_vs_p)
    passing = [a for a, ok in (("PkP", p_ok), ("PkR", r_ok)) if ok]
    if not passing:
        chosen, why = None, "no arm passes the rule"
    elif len(passing) == 1:
        chosen, why = passing[0], f"only {passing[0]} passes the rule"
    else:
        if r_beats_p:
            chosen, why = "PkR", "both arms pass and PkR is pooled-better than PkP by the same bar (raw and floored)"
        else:
            chosen, why = "PkP", "both arms pass; PkR is not pooled-better than PkP by the same bar, so PkP ships (fewer parameters)"
    return dict(PkP_passes=p_ok, PkR_passes=r_ok, PkR_beats_PkP=r_beats_p, passing=passing, chosen=chosen, why=why)


def pooled_trap(per_set: dict[str, dict]) -> dict:
    out = {}
    for fmt in ("bo1", "bo3"):
        res = {}
        for who in ("Pk", "PkP", "PkR", "M"):
            items = {sc: r["formats"][fmt]["trap"][who] for sc, r in per_set.items()
                     if r["formats"].get(fmt, {}).get("status") == "ok" and (r["formats"][fmt].get("trap") or {}).get(who)}
            pm = ppc.pool_means(items) if items else None
            if pm:
                res[who] = pm
        out[fmt] = res
    return out


def aggregate_builder(per_set: dict[str, dict]) -> dict:
    """Aggregate builder comparison across the 100 pools (per format and overall)."""
    out = {}
    for scope, fmts in (("bo1", ("bo1",)), ("bo3", ("bo3",)), ("overall", ("bo1", "bo3"))):
        cells = [r["formats"][f]["builder"] for r in per_set.values() for f in fmts
                 if r["formats"].get(f, {}).get("status") == "ok"
                 and (r["formats"][f].get("builder") or {}).get("status") == "ok"]
        if not cells:
            continue
        tot_pools = sum(c["n_pools"] for c in cells)
        m_scores = {}
        for v in ("Pk", "PkP", "PkR", "M"):
            m_scores[v] = dict(
                mean_m_minus_M_pp=float(sum(c["m_scores"][v]["mean_m_minus_M_pp"] * c["n_pools"] for c in cells) / tot_pools),
                mean_m_minus_Pk_pp=float(sum(c["m_scores"][v]["mean_m_minus_Pk_pp"] * c["n_pools"] for c in cells) / tot_pools),
            )
        vs_pk = {}
        for arm in ARMS:
            rows = [row for c in cells for row in c["vs_Pk"][arm]["rows"]]
            vs_pk[arm] = dict(
                identical_share=float(np.mean([r["identical"] for r in rows])),
                same_nonbasic_share=float(np.mean([r["same_nonbasic"] for r in rows])),
                same_colors_share=float(np.mean([r["same_colors"] for r in rows])),
                mean_cards_changed=float(np.mean([r["cards_changed"] for r in rows])),
                mean_m_score_gain_vs_pk_pp=float(np.mean([r["m_score_arm_minus_pk_pp"] for r in rows])),
            )
        out[scope] = dict(n_pools=int(tot_pools), m_scores=m_scores, vs_Pk=vs_pk)
    return out


# ------------------------------------------------------------------------------------------------------ snapshot sanitization
def snapshot_all(sets: list[str], include_trk: bool = True) -> dict[str, dict]:
    all_s = list(sets) + (["TRK"] if include_trk and "TRK" not in sets else [])
    snap = pmc.snapshot_all(all_s)
    # Also ensure TRK pick files are covered in pick_files
    if include_trk:
        for f in prov.pick_files("TRK"):
            p = Path(f.path)
            if p.exists():
                s = p.stat()
                snap["pick_files"][str(p)] = (s.st_size, s.st_mtime_ns)
    return snap


def sanitize_cmp(cmp: dict) -> dict:
    """Replace any local absolute path in snapshot diffs with a short relative path or filename (never leak local paths)."""
    home_r = config.app_home().resolve()
    out = {}
    for k, v in cmp.items():
        clean = []
        for p in v["changed"]:
            pp = Path(p)
            try:
                clean.append(str(pp.resolve().relative_to(home_r)).replace("\\", "/"))
            except ValueError:
                clean.append(pp.name)
        out[k] = dict(n_files=int(v["n_files"]), n_changed=int(v["n_changed"]), changed=clean)
    return out


# ------------------------------------------------------------------------------------------------------ selfcheck
def selfcheck(set_c: str, sets: list[str], n_jobs: int, out: Path) -> int:
    """RULE.md implementation checks:
    (a) With slope(s) and intercepts set to zero, PkP and PkR predictions equal Pk's exactly (max |diff| == 0).
    (b) Pk reproduces docs/pick_model/pick_model_results.json for `set_c` (same window, same seed).
    (c) Real app home, raw game files, and pick files are untouched (before/after timestamp check).
    """
    before = snapshot_all(sets, include_trk=True)
    print("snapshot before: " + ", ".join(f"{k}={len(v)} files" for k, v in before.items()), flush=True)

    with glm.shared_pool(n_jobs):
        for sc in sets:
            pmc.fit_m(sc, out, n_jobs)
            cardvalue.cleanup(str(out / "tmp"))
        ms = {sc: pmc.load_m(out, sc) for sc in sets}
        res_z = run_set(set_c, out, n_jobs, sets, ms, build_pools=None, zero_only=True)

    # (a) Zero prior == Pk exactly
    ok_a = True
    for arm in ARMS:
        bd = res_z["set_info"]["beta_diff_vs_Pk_max"][arm]
        ok_a = ok_a and (bd == 0.0)
    for fmt, fr in res_z["formats"].items():
        if fr.get("status") != "ok":
            continue
        for arm in ARMS:
            eq = fr["pred_exact_equals_Pk"][arm]
            md = fr["pred_max_diff_vs_Pk"][arm]
            print(f"(a) {set_c} {fmt} zero-{arm} == Pk exact={eq} max|dp|={md:.3e} "
                  f"max|dbeta|={res_z['set_info']['beta_diff_vs_Pk_max'][arm]:.3e}", flush=True)
            ok_a = ok_a and eq and (md == 0.0)

    # (b) Reproduce docs/pick_model/pick_model_results.json for set_c
    ok_b = True
    repro: dict = {}
    if not PICK_MODEL_REF.exists():
        print(f"(b) FAIL: reference file missing: {PICK_MODEL_REF}", flush=True)
        ok_b = False
    else:
        ref = json.loads(PICK_MODEL_REF.read_text(encoding="utf-8"))["per_set"][set_c]
        rb_cur = res_z["set_info"]["rebuilt"]
        rb_ref = ref["set_info"]["rebuilt"]
        same_runs = (rb_cur["runs_rebuilt"] == rb_ref["runs_rebuilt"] and rb_cur["games"] == rb_ref["games"])
        sig_diff = abs(res_z["set_info"]["draft_stage"]["sigma"]["Pk"] - ref["set_info"]["pk_stage"]["sigma"])
        repro["runs_rebuilt"] = (rb_cur["runs_rebuilt"], rb_ref["runs_rebuilt"])
        repro["games"] = (rb_cur["games"], rb_ref["games"])
        repro["sigma_pk_diff"] = sig_diff
        ok_b = ok_b and same_runs and (sig_diff <= 1e-9)
        for fmt, fr in res_z["formats"].items():
            if fr.get("status") != "ok":
                continue
            rfr = ref["formats"][fmt]
            d_lam = abs(fr["lam_bar"] - rfr["lam_bar"])
            d_loss_pk = abs(fr["loss"]["Pk"] - rfr["loss"]["Pk"])
            d_loss_m = abs(fr["loss"]["M"] - rfr["loss"]["M"])
            d_gain = abs(fr["vs_M"]["Pk"]["gain"] - rfr["diffs"]["Pk_vs_M"]["gain"])
            d_corr = abs(res_z["set_info"]["card_values"]["corr"]["Pk"]["vs_M_bo1"] - rfr["corr"]["pk_vs_M_bo1"])
            repro[fmt] = dict(d_lam=d_lam, d_loss_pk=d_loss_pk, d_loss_m=d_loss_m, d_pk_vs_m_gain=d_gain, d_corr_bo1=d_corr)
            tol = 1e-6
            ok_f = max(d_lam, d_loss_pk, d_loss_m, d_gain, d_corr) <= tol
            ok_b = ok_b and ok_f
            print(f"(b) {set_c} {fmt} vs pick_model_results.json: runs={repro['runs_rebuilt']} sigma_diff={sig_diff:.2e} "
                  f"d_lam={d_lam:.2e} d_loss_Pk={d_loss_pk:.2e} d_loss_M={d_loss_m:.2e} d_Pk_vs_M={d_gain:.2e} d_corr={d_corr:.2e} "
                  f"{'OK' if ok_f else 'FAIL'}", flush=True)

    # (c) Untouched check
    after = snapshot_all(sets, include_trk=True)
    cmp = sanitize_cmp(pdc.compare_snapshots(before, after))
    print("(c) untouched check: " + "; ".join(f"{k}: {v['n_files']} files, {v['n_changed']} changed" for k, v in cmp.items()), flush=True)
    ok_c = all(cmp[k]["n_changed"] == 0 for k in ("real_home", "raw_files", "pick_files"))

    report = dict(set=set_c, zero_prior_exact=ok_a, reproduces_pick_model=ok_b, untouched=ok_c, repro=repro, home_untouched=cmp)
    (out / "selfcheck_report.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nselfcheck summary: (a) zero-prior==Pk {'OK' if ok_a else 'FAIL'}; "
          f"(b) reproduces pick_model {'OK' if ok_b else 'FAIL'}; (c) untouched {'OK' if ok_c else 'FAIL'}", flush=True)
    return 0 if (ok_a and ok_b and ok_c) else 1


# ------------------------------------------------------------------------------------------------------ parallel set worker
def _run_worker_subprocess(mode: str, sc: str, out: Path, jobs: int, sets: list[str], build_pools: int | None) -> tuple[str, float]:
    t0 = time.time()
    cmd = [sys.executable, str(Path(__file__).resolve()), str(out), "--jobs", str(jobs),
           "--worker-mode", mode, "--worker-set", sc, "--sets", *sets]
    if build_pools is None:
        cmd.append("--no-builder")
    else:
        cmd += ["--builder-pools", str(build_pools)]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"worker {mode} {sc} failed with exit code {proc.returncode}")
    return sc, round(time.time() - t0, 1)


# ------------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, nargs="?", default=Path(tempfile.gettempdir()) / "sealed_lab_pick_play_prior")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--parallel", type=int, default=2, help="sets to run in parallel (default 2)")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--selfcheck-set", default="TMT")
    ap.add_argument("--no-builder", action="store_true")
    ap.add_argument("--builder-pools", type=int, default=10)
    ap.add_argument("--no-trk", action="store_true")
    ap.add_argument("--worker-mode", choices=("fit_m", "run_set"), default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-set", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    check_home_not_real()
    out = a.out.resolve()
    check_out_not_home(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [s.upper() for s in a.sets]
    build_pools = None if a.no_builder else a.builder_pools

    if a.worker_mode == "fit_m":
        sc = a.worker_set.upper()
        with glm.shared_pool(a.jobs):
            pmc.fit_m(sc, out, a.jobs)
        return 0
    if a.worker_mode == "run_set":
        sc = a.worker_set.upper()
        ms = {s: pmc.load_m(out, s) for s in DEFAULT_SETS}
        with glm.shared_pool(a.jobs):
            res = run_set(sc, out, a.jobs, DEFAULT_SETS, ms, build_pools=build_pools)
        (out / f"per_set_{sc}.json").write_text(json.dumps(res, indent=1, default=_json_default), encoding="utf-8")
        return 0

    if a.selfcheck:
        return selfcheck(a.selfcheck_set.upper(), DEFAULT_SETS, a.jobs, out)

    t_all = time.time()
    before = snapshot_all(DEFAULT_SETS, include_trk=not a.no_trk)
    print("snapshot before: " + ", ".join(f"{k}={len(v)} files" for k, v in before.items()), flush=True)

    # 1. Fit M for all 5 sets (needed for cross-set transfer)
    todo_m = [sc for sc in DEFAULT_SETS if not all(p.exists() for p in pmc.m_cache_paths(out, sc))]
    if todo_m:
        par = max(1, min(a.parallel, len(todo_m)))
        if par == 1:
            with glm.shared_pool(a.jobs):
                for sc in todo_m:
                    print(f"[M {sc}] fitting", flush=True)
                    pmc.fit_m(sc, out, a.jobs)
                    cardvalue.cleanup(str(out / "tmp"))
        else:
            wj = max(1, a.jobs // par)
            print(f"[M] fitting {todo_m} in parallel (parallel={par}, jobs/worker={wj})", flush=True)
            with cf.ThreadPoolExecutor(max_workers=par) as ex:
                futs = [ex.submit(_run_worker_subprocess, "fit_m", sc, out, wj, DEFAULT_SETS, build_pools) for sc in todo_m]
                for f in cf.as_completed(futs):
                    sc_done, sec = f.result()
                    print(f"[M {sc_done}] done in {sec:.1f}s", flush=True)

    # 2. Run Pk, PkP, PkR + trap + card values + builder for each test set
    per_set: dict[str, dict] = {}
    todo_sets = []
    for sc in sets:
        done = out / f"per_set_{sc}.json"
        if done.exists():
            per_set[sc] = json.loads(done.read_text(encoding="utf-8"))
            print(f"[{sc}] reused {done.name}", flush=True)
        else:
            todo_sets.append(sc)

    if todo_sets:
        par = max(1, min(a.parallel, len(todo_sets)))
        if par == 1:
            ms = {s: pmc.load_m(out, s) for s in DEFAULT_SETS}
            with glm.shared_pool(a.jobs):
                for sc in todo_sets:
                    per_set[sc] = run_set(sc, out, a.jobs, DEFAULT_SETS, ms, build_pools=build_pools)
                    (out / f"per_set_{sc}.json").write_text(json.dumps(per_set[sc], indent=1, default=_json_default), encoding="utf-8")
                    cardvalue.cleanup(str(out / "tmp"))
        else:
            wj = max(1, a.jobs // par)
            print(f"[sets] running {todo_sets} in parallel (parallel={par}, jobs/worker={wj})", flush=True)
            with cf.ThreadPoolExecutor(max_workers=par) as ex:
                futs = [ex.submit(_run_worker_subprocess, "run_set", sc, out, wj, DEFAULT_SETS, build_pools) for sc in todo_sets]
                for f in cf.as_completed(futs):
                    sc_done, sec = f.result()
                    per_set[sc_done] = json.loads((out / f"per_set_{sc_done}.json").read_text(encoding="utf-8"))
                    print(f"[{sc_done}] finished in {sec:.1f}s", flush=True)

    # Preserve canonical set order
    per_set = {sc: per_set[sc] for sc in sets if sc in per_set}

    # 3. TRK descriptive table (all runs as the app does)
    trk = None
    if not a.no_trk:
        with glm.shared_pool(a.jobs):
            trk = run_trk_descriptive(out, a.jobs)
            cardvalue.cleanup(str(out / "tmp"))

    after = snapshot_all(DEFAULT_SETS, include_trk=not a.no_trk)
    untouched = sanitize_cmp(pdc.compare_snapshots(before, after))

    pooled_arms = {arm: ppc.summarize(per_set, lambda fr, arm=arm: (fr.get("arms") or {}).get(arm)) for arm in ARMS}
    for arm in ARMS:
        pooled_arms[arm]["passes_rule_strict"] = arm_passes(pooled_arms[arm])
    pooled_r_vs_p = ppc.summarize(per_set, lambda fr: fr.get("PkR_vs_PkP"))
    pooled_r_vs_p["passes_rule_strict"] = arm_passes(pooled_r_vs_p)
    pooled_vs_m = {m: ppc.summarize(per_set, lambda fr, m=m: (fr.get("vs_M") or {}).get(m)) for m in ALL_MODELS}

    choice = decide(pooled_arms, pooled_r_vs_p)
    summary = dict(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_seconds=round(time.time() - t_all, 1),
        se_floor=SE_FLOOR, min_gain=MIN_GAIN, min_runs=MIN_RUNS,
        min_signal_cards=MIN_SIGNAL_CARDS, trap_min_n=TRAP_MIN_N, trap_rate=TRAP_RATE,
        n_rep=N_REP, sets=sets, window_days=WINDOW_DAYS,
        home_untouched=untouched,
        pooled_arms=pooled_arms,
        pooled_PkR_vs_PkP=pooled_r_vs_p,
        pooled_vs_M=pooled_vs_m,
        pooled_trap=pooled_trap(per_set),
        builder_summary=aggregate_builder(per_set),
        choice=choice,
        per_set=per_set,
        trk=trk,
    )
    out_json = out / "pick_play_prior_results.json"
    out_json.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nWrote {out_json} in {summary['total_seconds']:.1f}s", flush=True)
    for arm in ARMS:
        for line in ppc.fmt_pool_line(f"{arm}: loss(Pk) - loss({arm})", pooled_arms[arm]):
            print(line, flush=True)
    for line in ppc.fmt_pool_line("PkR vs PkP: loss(PkP) - loss(PkR)", pooled_r_vs_p):
        print(line, flush=True)
    print("choice:", choice, flush=True)
    print("untouched:", {k: (v["n_files"], v["n_changed"]) for k, v in untouched.items()}, flush=True)
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
