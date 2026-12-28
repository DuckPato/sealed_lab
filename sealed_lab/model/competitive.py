"""The model format `bo1c`: Best-of-one Sealed in Arena's competitive events (Arena Direct, Qualifier Play-In).

docs/competitive_sealed/RESULT_2.md: a model trained on those games alone predicts them better than the Bo1 Sealed model does, also by its
card values alone.  Its games never enter another model, and the other models are not changed by it: `extend` runs after everything
else is fitted, on a deck table of its own, and only ADDS a format to the finished model.

    stage "draft"  <- the draft events the Sealed chain uses (the prior)
    stage "bo1"    <- the competitive Bo1 games = the `bo1c` format

It is the plain chain on the feature columns the Sealed model deploys (mana simulator, castability).  No other component: none was
tested on these games.  Differences to Bo1 Sealed that matter here:
  * hands are dealt like in Premier Draft, not like in the Sealed queue (`config.event_regime`);
  * 17Lands' opening hands of these games are not stored, so there is no card-win-rate baseline (B1) on the hold-out;
  * the runs end after other numbers of wins and losses, so nothing here is about runs.
"""
from __future__ import annotations

import contextlib
import logging
import os
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import config

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]

FMT = config.COMPETITIVE_FMT
MIN_GAMES = 20_000          # fewer competitive games: no model of their own (it was tested with 70,000 and 184,000)


def _wanted() -> pl.Expr:
    return (pl.col("fmt") == config.EXTRA_SEALED_FMT) & pl.col("event").is_in(list(config.COMPETITIVE_BO1_EVENTS))


def n_games(set_code: str) -> int:
    """Competitive Bo1 games in the set's corpus."""
    from sealed_lab.ingest import corpus

    if not corpus.has_extra_events(set_code):
        return 0
    return int(corpus.load_corpus(set_code, extra_events=True)["games"].filter(_wanted()).select(pl.len()).collect().item())


def load_inputs(set_code: str):
    """`pipeline.Inputs` with the draft games and the competitive games, the latter as fmt "bo1" (their slot in the chain); the regular
    Sealed games are not in it."""
    from sealed_lab.ingest import corpus
    from sealed_lab.model import pipeline

    c = corpus.load_corpus(set_code, extra_events=True)
    slot = pl.when(pl.col("fmt") == config.EXTRA_SEALED_FMT).then(pl.lit("bo1")).otherwise(pl.col("fmt")).alias("fmt")
    keep = (pl.col("fmt") == "draft") | _wanted()
    games = c["games"].select(pipeline.GAME_COLS).filter(keep).with_columns(slot).collect()
    used = games.select("deck_key").unique()
    return pipeline.Inputs(set_code=set_code, cards=c["cards"], games=games, decks=c["decks"].join(used, on="deck_key", how="semi"),
                           deck_cards=c["deck_cards"].collect().join(used, on="deck_key", how="semi"),
                           builds=c["builds"].filter(keep).with_columns(slot), manifest=corpus.read_manifest(set_code) or {}, lazy=c)


def with_scale(space, mu: np.ndarray, sd: np.ndarray):
    """`space` standardised with another space's `mu` / `sd` (the finished model stores one scale for all of its formats)."""
    mu, sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
    if len(mu) != space.n_feat:
        raise ValueError(f"the model has {len(mu)} structure features, the deck table {space.n_feat}")
    nc = space.n_card
    D = sp.hstack([space.D[:, :nc], sp.csr_matrix((space.phi - mu) / sd), space.D[:, nc + space.n_feat:]], format="csr")
    return replace(space, mu=mu, sd=sd, D=D)


@contextlib.contextmanager
def _own_cache(set_code: str, tmp: str):
    """A copy of the set's deck caches to work on.  Writing to the set's own would drop its Sealed decks from them (a cache holds the
    decks of the last table it was used with)."""
    d = Path(tmp) / "deck_cache"
    d.mkdir(parents=True, exist_ok=True)
    src = config.cache_dir(set_code)
    for p in [*src.glob("phi_cache*.npz"), *src.glob("cast_cache*.npz")]:
        with contextlib.suppress(OSError):
            shutil.copyfile(p, d / p.name)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def spaces(inp, meta: dict, n_jobs: int, cache: Path, cancel=None, progress: Progress | None = None) -> dict:
    """The deck tables of the competitive games: `plain` (what the hold-out compares with) and `base` (the feature columns and the scale of
    the finished model `meta`), and the castability tables."""
    from sealed_lab.model import pipeline
    from sealed_lab.model.manasim import SimRegime

    prog = progress or (lambda f, m: None)
    regimes = {r: SimRegime.make(r, k) for r, k in ((meta.get("manasim") or {}).get("keep") or {}).items()}
    games = inp.games
    keys, table = pipeline.phi_for_corpus(inp, n_jobs, cancel, lambda f, m: prog(0.4 * f, m), cache)
    plain, wts = pipeline.plain_space(inp, keys, table)
    base, tabs = plain, {}
    if int((meta.get("manasim") or {}).get("version", 1)) == 2:
        base, tabs = pipeline.v2_space(inp, games, keys, table, wts, n_jobs, cancel, lambda f, m: prog(0.4 + 0.3 * f, m), cache, regimes=regimes)
    cast_tabs: dict = {}
    if (meta.get("castability") or {}).get("applied"):
        masks = pipeline.regime_masks(games, keys)
        for i, (r, m_) in enumerate(masks.items()):
            cast_tabs[r] = pipeline.cast_for_corpus(inp, regimes.get(r, r), n_jobs, cancel,
                                                    lambda f, m, i=i: prog(0.7 + 0.3 * (i + f) / len(masks), m), cache, need=m_)
        base = pipeline.cast_space(inp, games, keys, tabs or {r: table for r in cast_tabs}, cast_tabs)
    return dict(keys=keys, plain=plain, base=with_scale(base, meta["phi_mean"], meta["phi_sd"]), cast_tabs=cast_tabs, regimes=regimes)


def extend(set_code: str, meta: dict, cards: pl.DataFrame, draws: dict, reference: dict, n_jobs: int | None = None, n_boot: int = 16,
           seed: int = 0, n_rep: int | None = None, opts=None, cancel: threading.Event | None = None, progress: Progress | None = None,
           ) -> tuple[dict, pl.DataFrame, dict, dict] | None:
    """The finished model (`meta`, `cards`, `draws`, `reference`, as `artifact.save_artifact` takes them) with the format `bo1c` added; None
    when the set has fewer than `MIN_GAMES` competitive games.  The arguments are not modified, and nothing is written."""
    from scipy.special import expit

    from sealed_lab.model import cardvalue, castability as cast_mod, draftfmt, glm, handcheck, manasim, memory, parallel, pipeline, reference as ref_mod, validate
    from sealed_lab.model.pipeline import _check, _draws, _full

    set_code = set_code.upper()
    n = n_games(set_code)
    if n < MIN_GAMES:
        if n:
            log.info("%s: %d Arena Direct / Qualifier games, under the %d their own model needs", set_code, n, MIN_GAMES)
        return None
    prog = progress or (lambda f, m: None)
    n_jobs = int(n_jobs or os.cpu_count() or 1)
    if opts is None:
        ps = meta.get("prior_strength") or {}
        opts = cardvalue.ChainOpts(sigma_cv=ps.get("sigma_cv", "time"), stack=bool(ps.get("stack", True)), leak_free=bool(ps.get("leak_free", False)),
                                   theta_sigma=ps.get("theta_sigma", "rule"))
    prog(0.0, "Arena Direct / Qualifier: loading the games")
    inp = load_inputs(set_code)
    inp.cards = cast_mod.with_cost_groups(inp.cards, set_code)
    if not (meta.get("extra_draft") or {}).get("applied"):
        inp = pipeline.without_extra_draft(inp)
    if inp.cards.sort("card_id")["name"].to_list() != cards.sort("card_id")["name"].to_list():
        raise RuntimeError(f"{set_code}: the model was made from another card list than the data tables hold")
    games = inp.games
    _check(cancel)
    tmp = cardvalue.make_tmpdir(config.cache_dir(set_code))
    try:
        with _own_cache(set_code, tmp) as cache:
            S = spaces(inp, meta, n_jobs, cache, cancel, lambda f, m: prog(0.25 * f, "Arena Direct / Qualifier: " + m))
        plain, base = S["plain"], S["base"]
        comps = [k for k in ("manasim", "castability") if (meta.get(k) or {}).get("applied")]
        with (memory.budget() if n_jobs > 1 else contextlib.nullcontext()), (glm.shared_pool(n_jobs) if n_jobs > 1 else contextlib.nullcontext()), \
                (parallel.Runner(cancel, max_active=8) if n_jobs > 1 else parallel.InlineRunner(cancel)) as rn:
            keep: dict = {}
            rep = n_rep or validate.N_REP
            vc = pipeline.val_cache(set_code, games, inp.cards, prefix="c")
            fut_val = rn.spawn(validate.run_validation, "bo1", games, plain, inp.cards, inp.lazy["hands"], tmp, n_jobs, seed=seed, n_rep=rep, cancel=rn.cancel,
                               progress=lambda f, m: prog(0.25 + 0.35 * f, "Arena Direct / Qualifier: " + m), cache=vc, runner=rn, keep=keep, opts=opts)
            fut_fit = rn.spawn(draftfmt.fit_final, set_code, games, [FMT], base, tmp, n_jobs, seed, int(n_boot), rn.cancel, opts,
                               lambda f, m: prog(0.25 + 0.6 * f, "Arena Direct / Qualifier: " + m.replace(" (draft)", "").replace("draft model chain", "model")),
                               rn, memory, validate.MIN_PRIOR_GAMES)
            val = rn.result(fut_val)
            dep = None
            if comps and val.get("status") == "ok":
                dep = validate.validate_deployed("bo1", games, plain, base, inp.cards, tmp, n_jobs, comps, seed=seed, n_rep=rep, cancel=rn.cancel,
                                                 m_ref=keep.get("bo1"), cache=vc, opts=opts)
            res = rn.result(fut_fit)
    finally:
        cardvalue.cleanup(tmp)
    _check(cancel)
    prog(0.9, "Arena Direct / Qualifier: comparing with players' decks")

    st, ft = res["stages"]["bo1"], res["fits"]["bo1"]
    enc = {nm: i for i, nm in enumerate(st.enc.names)}
    dr = _draws(res["coefs"]["bo1"], ft.k, base, st.ref_row, (enc["mull1"], enc["mull2p"]))
    dr.pop("extra")
    csort = cards.sort("card_id")
    psi, psi_se = (csort[c].to_numpy().astype(float)[base.nb_ids] for c in ("psi", "psi_se"))
    hc = handcheck.kappa_and_flags(ft.beta_total, ft.card_se, psi, np.nan_to_num(psi_se, nan=1e3), st.exposure)
    cols = {f"beta_{FMT}": _full(base, ft.beta_total), f"beta_attr_{FMT}": _full(base, ft.beta_attr), f"se_{FMT}": _full(base, ft.card_se),
            f"exposure_{FMT}": _full(base, st.exposure), f"low_data_{FMT}": _full(base, (st.exposure < 2000).astype(float), fill=0.0) > 0.5,
            f"psi_flag_{FMT}": _full(base, hc["flag"].astype(float)) > 0.5}

    regime = config.format_regime(FMT)
    rule = S["regimes"].get(regime) or regime
    bkeys = ref_mod.build_deck_keys(inp.builds, "bo1")
    mull = ref_mod.mull_inputs(inp.decks, bkeys, lambda nl, nc: manasim.mull_split(nl, nc, rule))
    q = ref_mod.reference_q(base, base.rows(bkeys), np.hstack([dr["beta"][:, base.nb_ids], dr["theta"]]), dr["ref"],
                            regime=regime if base.regime_phi else None, mull=(mull, dr["mull"]))

    summary = draftfmt.stage_summary_named(validate.stage_summary(ft, st))
    summary["lam_from"] = {"dprior": "draft", "dbo1": FMT}.get(summary.get("lam_from"), summary.get("lam_from"))
    med = float(np.median(np.log(np.clip(q[0], 1e-6, 1 - 1e-6) / (1 - np.clip(q[0], 1e-6, 1 - 1e-6)))))
    m = {k: (dict(v) if isinstance(v, dict) else v) for k, v in meta.items()}
    m["formats"] = [f for f in meta["formats"] if f != FMT] + [FMT]
    m["n_games"][FMT] = int(st.prob.y.shape[0])
    m["stages"][FMT] = summary
    m["ref"][FMT] = dict(ref=float(dr["ref"][0]), draws_sd=float(np.std(dr["ref"][1:])) if n_boot > 1 else 0.0, reference_wr=float(expit(med)))
    m["validation"][FMT] = _headline(val)
    m["warnings"] = list(meta.get("warnings") or []) + list(ft.warnings)
    m.setdefault("manasim", {}).setdefault("regimes", {})
    m["manasim"]["regimes"] = {**m["manasim"]["regimes"], FMT: regime}
    cm = m.setdefault("castability", {})
    named = games.with_columns(pl.when(pl.col("fmt") == "bo1").then(pl.lit(FMT)).otherwise(pl.col("fmt")).alias("fmt"))
    cm["support"] = {**(cm.get("support") or {}), **pipeline._support_reference(inp, named, S["keys"], [FMT])}
    if S["cast_tabs"]:
        cm["stats"] = {**(cm.get("stats") or {}), **pipeline.castability_stats(inp, named, S["keys"], S["cast_tabs"], [FMT])}
    m["land_support"] = {**(m.get("land_support") or {}), **pipeline._land_support(named, inp.decks, [FMT])}
    m["competitive"] = dict(events={r[0]: int(r[1]) for r in named.filter(pl.col("fmt") == FMT).group_by("event").len().sort("event").iter_rows()},
                            prior_games=int(games.filter(pl.col("fmt") == "draft").height), n_boot=int(n_boot), deployed_components=comps,
                            deployed={k: v for k, v in (dep or {}).items() if k in ("status", "reason", "gain", "lo", "hi", "components")},
                            sigma=float(ft.sigma), w=float(ft.w))
    out_cards = cards.drop([c for c in cols if c in cards.columns]).sort("card_id").with_columns([pl.Series(k, v) for k, v in cols.items()])
    prog(1.0, "Arena Direct / Qualifier: done")
    return m, out_cards, {**draws, FMT: dr}, {**reference, FMT: q}


def _headline(v: dict) -> dict:
    """meta["validation"] entry.  No B1 (the card win rates come from opening hands, which these games do not have)."""
    if v.get("status") != "ok":
        return dict(status=v.get("status"), reason=v.get("reason"))
    c, b0 = v["calibration"], v["metrics"]["B0"]["vs_M"]["logloss"]
    return dict(status="ok", gain_vs_B1=None, ci=None, gain_vs_B0=b0["diff"], ci_vs_B0=[b0["lo"], b0["hi"]], n_holdout_games=v.get("n_holdout_games"), model_logloss=v["metrics"]["M"]["logloss"], model_auc=v["metrics"]["M"]["auc"], calibration_slope=c["slope"],
                calibration={k: c.get(k) for k in ("intercept", "intercept_ci", "slope_ci", "level_logit", "level_logit_ci", "level_pp", "level_pp_ci", "n")},
                holdout_start=v.get("holdout_start"), base_rate_train=v.get("base_rate_train"), base_rate_holdout=v.get("base_rate_holdout"))


def add_to_model(set_code: str, n_jobs: int | None = None, cancel: threading.Event | None = None, progress: Progress | None = None) -> bool:
    """Add the format to the set's stored model without calculating the rest again (scripts, bundles).  True when it was added."""
    import json

    from sealed_lab.model import artifact

    d = config.model_dir(set_code.upper())
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    man = json.loads((config.corpus_dir(set_code.upper()) / "manifest.json").read_text(encoding="utf-8"))
    if meta.get("built_corpus_at") != man.get("built_at"):
        raise RuntimeError(f"{set_code}: the data tables are not the ones the model was made from; calculate the set")
    cards = pl.read_parquet(d / "cards.parquet")
    with np.load(d / "draws.npz", allow_pickle=False) as z:
        draws: dict = {}
        for k in z.files:
            f, name = k.split("__")
            draws.setdefault(f, {})[name] = z[k]
    with np.load(d / "reference.npz", allow_pickle=False) as z:
        ref = {k.split("__")[0]: z[k] for k in z.files}
    got = extend(set_code, meta, cards, draws, ref, n_jobs=n_jobs, n_boot=int(meta.get("n_boot", 16)), seed=int(meta.get("seed", 0)), cancel=cancel, progress=progress)
    if got is None:
        return False
    html, rep = (d / "report.html").read_text(encoding="utf-8"), json.loads((d / "report.json").read_text(encoding="utf-8"))
    artifact.save_artifact(set_code.upper(), *got, html, rep)
    return True
