"""The competitive-only Sealed model (X) against the regular Bo1 model (C) on Arena Direct / Qualifier games: docs/competitive_sealed/RULE_2.md.

    python scripts/competitive_sealed_check2.py --home SCRATCH_HOME --set FRA --out OUT.json [--jobs N]

SEALED_LAB_HOME is set to the scratch home before sealed_lab is imported; the real app home is refused.  Nothing in sealed_lab/ is edited: the
corpus rows of the competitive events (fmt "bo1x") are read as Bo1 rows in memory."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extra_sealed_check import EXTRA_SEALED, PLAIN, _guard_home, _no_links  # noqa: E402


def card_part_gain(y, groups, p, b0, n_rep: int, seed: int) -> dict:
    """RULE_2 point 2: C's and X's card parts, each with X's covariates and its own refitted weights, cross-fitted over halves of the runs."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    from sealed_lab.model import validate

    L = lambda q: logit(np.clip(q, 1e-6, 1 - 1e-6))       # noqa: E731
    G = int(groups.max()) + 1
    half = np.random.default_rng(seed).permutation(G) < G // 2
    out, coefs = {}, {}
    for m in ("C", "X"):
        Z = np.column_stack([np.ones(len(y)), L(b0["X"]), L(p[m]) - L(b0[m])])
        q = np.empty(len(y))
        for side in (True, False):
            tr, te = half[groups] == side, half[groups] != side

            def f(w, Zt=Z[tr], yt=y[tr]):
                e = Zt @ w
                return float(np.mean(np.logaddexp(0, e) - yt * e)), Zt.T @ (expit(e) - yt) / len(yt)

            w = minimize(f, np.array([0.0, 1.0, 1.0]), jac=True, method="BFGS").x
            q[te] = expit(Z[te] @ w)
            coefs.setdefault(m, []).append([round(float(x), 4) for x in w])
        out[m] = q
    met = validate.cluster_metrics(y, {"M": out["X"], "B": out["C"]}, groups, n_rep, 5)
    d = met["B"]["vs_M"]["logloss"]
    return dict(gain=d["diff"], lo=d["lo"], hi=d["hi"], logloss_X=met["M"]["logloss"], logloss_C=met["B"]["logloss"], weights=coefs)


def run(home: Path, set_code: str, out_path: Path, n_jobs: int) -> dict:
    _guard_home(home)
    _no_links(home / "sets" / set_code)
    os.environ["SEALED_LAB_HOME"] = str(home)
    import numpy as np
    import polars as pl

    from sealed_lab import config
    from sealed_lab.ingest import corpus
    from sealed_lab.model import cardvalue, castability as cast_mod, design, glm, memory, parallel, pipeline, validate

    assert Path(config.app_home()).resolve() == home.resolve(), config.app_home()
    t0 = time.time()
    n_rep, seed = validate.N_REP, 0
    opts = cardvalue.ChainOpts(sigma_cv="time", stack=True, leak_free=False, theta_sigma="rule")

    orig_load = corpus.load_corpus

    def load_all(code: str, extra_events: bool = False):
        c = orig_load(code, extra_events=True)
        as_bo1 = pl.col("fmt").replace(config.EXTRA_SEALED_FMT, "bo1")
        return {**c, "games": c["games"].with_columns(as_bo1), "builds": c["builds"].with_columns(as_bo1)}

    corpus.load_corpus = load_all
    try:
        inp = pipeline.load_inputs(set_code)
    finally:
        corpus.load_corpus = orig_load
    inp.cards = cast_mod.with_cost_groups(inp.cards, set_code)
    inp = pipeline.without_extra_draft(inp)
    games = inp.games
    unknown = games.filter((pl.col("fmt") == "bo1") & ~pl.col("event").is_in([PLAIN, *EXTRA_SEALED]))
    if unknown.height:
        raise RuntimeError(f"unexpected Bo1 events: {unknown['event'].unique().to_list()}")
    is_comp = (pl.col("fmt") == "bo1") & pl.col("event").is_in(list(EXTRA_SEALED))
    is_plain = (pl.col("fmt") == "bo1") & (pl.col("event") == PLAIN)
    g_comp = games.filter(is_comp)

    orig_split = validate._holdout_split
    fix = orig_split(g_comp)
    if fix is None:
        raise RuntimeError("too few competitive games for a hold-out")
    hold_ids, t_cut = fix[0], fix[1]
    validate._holdout_split = lambda gT: fix if (gT.height and (gT["fmt"] == "bo1").all()) else orig_split(gT)

    plain_pre = design.event_starts(games.filter(is_plain)).filter(pl.col("start") < t_cut)["draft_id"]
    other = games.filter(pl.col("fmt") != "bo1")
    g_ho = g_comp.filter(pl.col("draft_id").is_in(hold_ids))
    tables = {"C": pl.concat([other, games.filter(is_plain & pl.col("draft_id").is_in(plain_pre)), g_ho]), "X": pl.concat([other, g_comp])}
    keys, table = pipeline.phi_for_corpus(inp, n_jobs, None, None, config.cache_dir(set_code))
    space = pipeline.plain_space(inp, keys, table)[0]

    keeps: dict[str, dict] = {c: {} for c in tables}
    tmp = cardvalue.make_tmpdir(config.cache_dir(set_code))
    try:
        with contextlib.ExitStack() as stack:
            if n_jobs > 1:
                stack.enter_context(memory.budget())
                stack.enter_context(glm.shared_pool(n_jobs))
                rn = stack.enter_context(parallel.Runner(None, max_active=8))
            else:
                rn = parallel.InlineRunner(None)
            futs = {c: rn.spawn(validate.run_validation, "bo1", g, space, inp.cards, inp.lazy["hands"], os.path.join(tmp, f"cs2_{c}"), n_jobs,
                                seed=seed, n_rep=n_rep, cancel=rn.cancel, progress=None, runner=rn, keep=keeps[c], opts=opts,
                                cache=pipeline.val_cache(set_code, g, inp.cards, prefix=f"cs2{c}_")) for c, g in tables.items()}
            vals = {c: rn.result(f) for c, f in futs.items()}
    finally:
        cardvalue.cleanup(tmp)

    for c in tables:
        if vals[c].get("status") != "ok" or "bo1" not in keeps[c]:
            raise RuntimeError(f"model {c}: {vals[c].get('status')} {vals[c].get('reason')}")
    y, groups = np.asarray(keeps["C"]["bo1"]["y"]), np.asarray(keeps["C"]["bo1"]["groups"])
    if not (np.array_equal(keeps["X"]["bo1"]["y"], y) and np.array_equal(keeps["X"]["bo1"]["groups"], groups)):
        raise RuntimeError("the hold-out of X differs from C's")
    p = {c: np.asarray(keeps[c]["bo1"]["pM"]) for c in tables}
    b0 = {c: np.asarray(keeps[c]["bo1"]["pB0"]) for c in tables}
    met = validate.cluster_metrics(y, {"M": p["X"], "B": p["C"]}, groups, n_rep, 5)
    d = met["B"]["vs_M"]["logloss"]
    res_x = dict(gain=d["diff"], lo=d["lo"], hi=d["hi"], logloss_X=met["M"]["logloss"], logloss_C=met["B"]["logloss"], n_games=int(len(y)),
                 n_events=int(groups.max()) + 1, halves=validate.half_gains(y, p["C"], p["X"], groups, validate.half_masks(g_ho), n_rep, 7))
    decision = pipeline.decide_component("auto", "competitive", {"bo1c": {"status": "ok", "competitive": res_x}}, True, "",
                                         "the competitive Sealed model", confirm=True)
    card = card_part_gain(y, groups, p, b0, n_rep, 11)
    ho = (g_ho.group_by("event").agg(pl.len().alias("games"), pl.col("draft_id").n_unique().alias("runs"), pl.col("game_time").min().alias("first"),
                                     pl.col("game_time").max().alias("last"), pl.col("won").cast(pl.Float64).mean().alias("win_rate")).sort("event").to_dicts())
    res = dict(rule="docs/competitive_sealed/RULE_2.md", set=set_code, cut=str(t_cut), holdout=ho,
               n_train={c: vals[c].get("n_train_games") for c in tables}, X_over_C=res_x, gate=decision, card_part=card,
               logloss={c: {m: vals[c]["metrics"][m]["logloss"] for m in ("M", "B0")} for c in tables}, seconds=round(time.time() - t0, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    np.savez_compressed(out_path.with_suffix(".npz"), y=y, groups=groups, pC=p["C"], pX=p["X"], b0C=b0["C"], b0X=b0["X"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True, type=Path)
    ap.add_argument("--set", required=True, dest="set_code")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    r = run(a.home.resolve(), a.set_code.upper(), a.out.resolve(), a.jobs)
    print(json.dumps(dict(X_over_C=r["X_over_C"], card_part=r["card_part"], gate=r["gate"]["reason"], seconds=r["seconds"]), indent=1))


if __name__ == "__main__":
    sys.exit(main())
