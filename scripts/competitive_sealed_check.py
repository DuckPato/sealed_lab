"""Is a model made for the competitive Sealed events (ArenaDirect_Sealed + QualifierPlayInSealed) better on those events' games than
the regular Bo1 model?  Data experiment for docs/competitive_sealed/RULE.md: nothing in sealed_lab/ is edited.

    python scripts/competitive_sealed_check.py --home HOME --out OUT.json [--jobs N]

HOME = a scratch home prepared by `scripts/extra_sealed_check.py setup` (TRK, SealedCombined re-ingested with every Sealed event
kept). SEALED_LAB_HOME is set to HOME before sealed_lab is imported; the real app home is never read or written.
"""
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

from extra_sealed_check import EXTRA_SEALED, PLAIN, SET, _guard_home, _no_links  # noqa: E402

COMP = EXTRA_SEALED


def run(home: Path, out_path: Path, n_jobs: int) -> dict:
    _guard_home(home)
    _no_links(home)
    os.environ["SEALED_LAB_HOME"] = str(home)
    import numpy as np
    import polars as pl

    from sealed_lab import config
    from sealed_lab.model import cardvalue, castability as cast_mod, design, glm, memory, parallel, pipeline, validate

    assert Path(config.app_home()).resolve() == home.resolve(), config.app_home()
    t0 = time.time()
    n_rep, seed = validate.N_REP, 0
    opts = cardvalue.ChainOpts(sigma_cv="time", stack=True, leak_free=False, theta_sigma="rule")

    inp = pipeline.load_inputs(SET)
    inp.cards = cast_mod.with_cost_groups(inp.cards, SET)
    inp = pipeline.without_extra_draft(inp)
    games = inp.games
    is_comp = (pl.col("fmt") == "bo1") & pl.col("event").is_in(list(COMP))
    is_plain = (pl.col("fmt") == "bo1") & (pl.col("event") == PLAIN)
    g_comp = games.filter(is_comp)
    if not g_comp.height:
        raise RuntimeError("no competitive games: run extra_sealed_check.py setup first")

    # the one hold-out: the time split of the competitive games
    orig_split = validate._holdout_split
    FIX = orig_split(g_comp)
    if FIX is None:
        raise RuntimeError("competitive games too few for a hold-out")
    hold_ids, t_cut = FIX[0], FIX[1]
    validate._holdout_split = lambda gT: FIX if (gT.height and (gT["fmt"] == "bo1").all()) else orig_split(gT)

    ev_plain = design.event_starts(games.filter(is_plain))
    plain_pre = ev_plain.filter(pl.col("start") < t_cut)["draft_id"]
    other = games.filter(pl.col("fmt") != "bo1")
    ho_rows = g_comp.filter(pl.col("draft_id").is_in(hold_ids))
    plain_tr = games.filter(is_plain & pl.col("draft_id").is_in(plain_pre))
    tables = {
        "C": pl.concat([other, plain_tr, ho_rows]),
        "X": pl.concat([other, g_comp]),
        "A": pl.concat([other, plain_tr, g_comp]),
    }
    # (row order of the hold-out rows is the same in every table: the same filter of g_comp)
    keys, table = pipeline.phi_for_corpus(inp, n_jobs, None, None, config.cache_dir(SET))
    space = pipeline.plain_space(inp, keys, table)[0]

    keeps: dict[str, dict] = {c: {} for c in tables}
    tmp = cardvalue.make_tmpdir(config.cache_dir(SET))
    try:
        with contextlib.ExitStack() as stack:
            if n_jobs > 1:
                stack.enter_context(memory.budget())
                stack.enter_context(glm.shared_pool(n_jobs))
                rn = stack.enter_context(parallel.Runner(None, max_active=8))
            else:
                rn = parallel.InlineRunner(None)
            futs = {c: rn.spawn(validate.run_validation, "bo1", g, space, inp.cards, inp.lazy["hands"], os.path.join(tmp, f"cs_{c}"),
                                n_jobs, seed=seed, n_rep=n_rep, cancel=rn.cancel, progress=None,
                                cache=pipeline.val_cache(SET, g, inp.cards, prefix=f"cs{c}_"), runner=rn, keep=keeps[c], opts=opts)
                    for c, g in tables.items()}
            vals = {c: rn.result(f) for c, f in futs.items()}
    finally:
        cardvalue.cleanup(tmp)

    for c in tables:
        if vals[c].get("status") != "ok" or "bo1" not in keeps[c]:
            raise RuntimeError(f"model {c}: {vals[c].get('status')} {vals[c].get('reason')}")
    y, groups = keeps["C"]["bo1"]["y"], keeps["C"]["bo1"]["groups"]
    for c in ("X", "A"):
        if not (np.array_equal(keeps[c]["bo1"]["y"], y) and np.array_equal(keeps[c]["bo1"]["groups"], groups)):
            raise RuntimeError(f"hold-out of {c} differs from C")
    p = {c: np.asarray(keeps[c]["bo1"]["pM"]) for c in tables}
    g_ho = g_comp.filter(pl.col("draft_id").is_in(hold_ids))
    is_first = validate.half_masks(g_ho)

    def gain(cand: str, mask=None) -> dict:
        yy, gg, pc, pk = y, groups, p["C"], p[cand]
        if mask is not None:
            yy, pc, pk = y[mask], pc[mask], pk[mask]
            gg = np.unique(groups[mask], return_inverse=True)[1]
        met = validate.cluster_metrics(yy, {"M": pk, "B": pc}, gg, n_rep, seed + 5)
        d = met["B"]["vs_M"]["logloss"]
        out = dict(gain=d["diff"], lo=d["lo"], hi=d["hi"], logloss_cand=met["M"]["logloss"], logloss_C=met["B"]["logloss"],
                   n_games=int(len(yy)), n_events=int(gg.max()) + 1)
        if mask is None:
            out["halves"] = validate.half_gains(y, pc, pk, groups, is_first, n_rep, seed + 7)
        return out

    res_c = {c: gain(c) for c in ("X", "A")}
    cand = "X" if res_c["X"]["halves"]["A"]["gain"] >= res_c["A"]["halves"]["A"]["gain"] else "A"
    decision = pipeline.decide_component("auto", "competitive", {"bo1c": {"status": "ok", "competitive": res_c[cand]}}, True, "",
                                         f"the competitive Sealed model ({cand})", confirm=True)
    ev_ho = g_ho["event"].to_numpy()
    by_ev = {e: gain(cand, ev_ho == e) for e in COMP if (ev_ho == e).any()}
    base = {c: {m: vals[c]["metrics"][m]["logloss"] for m in ("M", "B0", "B1", "B1d", "B2") if m in vals[c]["metrics"]} for c in tables}
    ho_info = (g_ho.group_by("event").agg(pl.len().alias("games"), pl.col("draft_id").n_unique().alias("entries"),
                                          pl.col("game_time").min().alias("first"), pl.col("game_time").max().alias("last"),
                                          pl.col("won").cast(pl.Float64).mean().alias("win_rate")).sort("event").to_dicts())
    res = dict(rule="docs/competitive_sealed/RULE.md", set=SET, holdout_cut=str(t_cut), holdout=ho_info,
               n_train={c: vals[c].get("n_train_games") for c in tables}, gains=res_c, candidate=cand,
               candidate_by_event=by_ev, logloss=base, decision=decision, seconds=round(time.time() - t0, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    r = run(a.home.resolve(), a.out.resolve(), a.jobs)
    print(json.dumps(dict(candidate=r["candidate"], decision=r["decision"]["reason"]), indent=1))


if __name__ == "__main__":
    sys.exit(main())
