"""Do the extra Sealed events of 17Lands' SealedCombined file (ArenaDirect_Sealed, QualifierPlayInSealed) improve the Bo1 model's
hold-out?  Data experiment for docs/extra_sealed/RULE.md: nothing in sealed_lab/ is edited.

    python scripts/extra_sealed_check.py setup --src SRC_HOME --home HOME [--jobs N]   copy SRC_HOME's TRK set into HOME, re-ingest
                                                                                          SealedCombined keeping every Sealed event
    python scripts/extra_sealed_check.py run --home HOME --out OUT.json [--jobs N]     the pre-registered test

SEALED_LAB_HOME is always set to HOME before sealed_lab is imported; the real app home is never read or written.  HOME holds byte
copies (shutil.copytree / copy2), never links: `setup` refuses a source or destination that holds a link.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SET = "TRK"
EXTRA_SEALED = ("ArenaDirect_Sealed", "QualifierPlayInSealed")
PLAIN = "Sealed"


def _no_links(root: Path) -> None:
    for p in [root, *root.rglob("*")]:
        if p.is_symlink() or p.is_junction():
            raise RuntimeError(f"link found: {p}")


def _guard_home(home: Path) -> None:
    real = Path(os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")) / "sealed_lab"
    if os.path.realpath(home).lower().startswith(os.path.realpath(real).lower()):
        raise RuntimeError(f"{home} is inside the real app home")


def setup(src: Path, home: Path, n_jobs: int) -> dict:
    _guard_home(home)
    s_set, d_set = src / "sets" / SET, home / "sets" / SET
    _no_links(s_set)
    if home.exists():
        shutil.rmtree(home)
    d_set.mkdir(parents=True)
    for f in src.glob("*.json"):
        shutil.copy2(f, home / f.name)
    shutil.copytree(s_set / "corpus", d_set / "corpus")
    shutil.copytree(s_set / "cache", d_set / "cache", ignore=shutil.ignore_patterns("validation", "sealed_lab_*"))
    for f in ("registry.json", "settings.json"):
        if (s_set / f).exists():
            shutil.copy2(s_set / f, d_set / f)
    _no_links(home)

    os.environ["SEALED_LAB_HOME"] = str(home)
    from sealed_lab import config
    from sealed_lab.ingest import corpus, game_data, registry

    assert Path(config.app_home()).resolve() == home.resolve(), config.app_home()
    comb = [f for f in registry.files(SET) if f.kind == "game" and config.is_combined_file(f.path) and f.event == PLAIN]
    if len(comb) != 1:
        raise RuntimeError(f"expected one SealedCombined game file, got {[f.path for f in comb]}")
    fp = comb[0].fingerprint
    shutil.rmtree(game_data.shard_path(config.corpus_dir(SET), fp), ignore_errors=True)
    # keep every Sealed (bo1) event of the Combined file; run the ingest in this process so the patch applies
    game_data.combined_keeps = lambda row_event, file_event: (not row_event) or (
        config.event_format(row_event) == config.event_format(file_event))
    corpus.run_ingest_tasks = lambda tasks, n, progress, cancel, failures=None: {
        t["fingerprint"]: corpus.ingest_worker(dict(t, threads=n)) for t in tasks}
    t0 = time.time()
    man = corpus.build_corpus(SET, n_jobs=n_jobs, fetch_scryfall=False)
    meta = game_data.shard_valid(config.corpus_dir(SET), fp) or {}
    return dict(seconds=round(time.time() - t0, 1), games=man["tables"]["games"], set_aside_events=meta.get("set_aside_events"),
                warnings=man.get("warnings", []))


def run(home: Path, out_path: Path, n_jobs: int, seed: int = 0) -> dict:
    _guard_home(home)
    _no_links(home)
    os.environ["SEALED_LAB_HOME"] = str(home)
    import numpy as np
    import polars as pl

    from sealed_lab import config
    from sealed_lab.model import cardvalue, castability as cast_mod, design, glm, memory, parallel, pipeline, validate

    assert Path(config.app_home()).resolve() == home.resolve(), config.app_home()
    t0 = time.time()
    n_rep = validate.N_REP
    opts = cardvalue.ChainOpts(sigma_cv="time", stack=True, leak_free=False, theta_sigma="rule")   # pipeline.calculate's defaults

    # the hold-out of a Bo1 table is the split of its plain Sealed games (identical in both conditions)
    orig_split = validate._holdout_split

    def split_plain(gT: pl.DataFrame):
        if gT.height and "event" in gT.columns and (gT["fmt"] == "bo1").all():
            return orig_split(gT.filter(pl.col("event") == PLAIN))
        return orig_split(gT)

    validate._holdout_split = split_plain

    inp = pipeline.load_inputs(SET)
    inp.cards = cast_mod.with_cost_groups(inp.cards, SET)
    inp = pipeline.without_extra_draft(inp)                 # the deployed TRK draft stage: ContenderDraft dropped by its own test
    games = inp.games
    by_event = (games.group_by("fmt", "event").agg(pl.len().alias("games"), pl.col("draft_id").n_unique().alias("events"),
                                                    pl.col("won").cast(pl.Float64).mean().alias("win_rate"))
                .sort("fmt", "event"))
    extra_mask = (pl.col("fmt") == "bo1") & pl.col("event").is_in(list(EXTRA_SEALED))
    if not games.filter(extra_mask).height:
        raise RuntimeError("no extra Sealed games in the corpus: run `setup` first")
    unknown = games.filter((pl.col("fmt") == "bo1") & ~pl.col("event").is_in([PLAIN, *EXTRA_SEALED]))
    if unknown.height:
        raise RuntimeError(f"unexpected bo1 events: {unknown['event'].unique().to_list()}")

    keys, table = pipeline.phi_for_corpus(inp, n_jobs, None, None, config.cache_dir(SET))
    g_wo = games.filter(~extra_mask)
    used = g_wo.select("deck_key").unique()
    inp_wo = dataclasses.replace(inp, games=g_wo, decks=inp.decks.join(used, on="deck_key", how="semi"),
                              deck_cards=inp.deck_cards.join(used, on="deck_key", how="semi"))
    sel = np.isin(keys, inp_wo.decks["deck_key"].to_numpy())
    space_w = pipeline.plain_space(inp, keys, table)[0]
    space_o = pipeline.plain_space(inp_wo, keys[sel], table[sel])[0]

    n_games = {f: int(games.filter(pl.col("fmt") == f).height) for f in ("draft", "bo1", "bo3")}
    formats = [f for f in pipeline.FMT_ORDER if n_games.get(f, 0) >= 1]
    # bo1 "with": extra events that started at or after the plain Sealed cut are left out (no data from the hold-out period)
    cuts: dict[str, object] = {}
    for f in formats:
        s = orig_split(g_wo.filter(pl.col("fmt") == f))
        cuts[f] = s[1] if s else None
    ev_x = design.event_starts(games.filter(extra_mask))
    games_w: dict[str, pl.DataFrame] = {}
    extra_in_train: dict[str, int] = {}
    for f in formats:
        if cuts[f] is None:
            games_w[f] = games
            continue
        early = ev_x.filter(pl.col("start") < cuts[f])
        extra_in_train[f] = int(early["n"].sum())
        if f == "bo1":
            late_ids = ev_x.filter(pl.col("start") >= cuts[f])["draft_id"]
            games_w[f] = games.filter(~(extra_mask & pl.col("draft_id").is_in(late_ids)))
        else:
            games_w[f] = games                               # chain_stages keeps only prior events before the Bo3 cut

    caches = {("with", f): pipeline.val_cache(SET, games_w[f], inp.cards, prefix="xs_") for f in formats}
    caches.update({("without", f): pipeline.val_cache(SET, g_wo, inp.cards, prefix="xs_") for f in formats})
    keeps: dict[str, dict] = {"with": {}, "without": {}}
    tmp = cardvalue.make_tmpdir(config.cache_dir(SET))
    try:
        with contextlib.ExitStack() as stack:
            if n_jobs > 1:
                stack.enter_context(memory.budget())
                stack.enter_context(glm.shared_pool(n_jobs))
                rn = stack.enter_context(parallel.Runner(None, max_active=8))
            else:
                rn = parallel.InlineRunner(None)
            runs = [(c, i, f) for c in ("with", "without") for i, f in enumerate(formats)]
            futs = {(c, f): rn.spawn(validate.run_validation, f, games_w[f] if c == "with" else g_wo,
                                     space_w if c == "with" else space_o, inp.cards, inp.lazy["hands"],
                                     os.path.join(tmp, f"xs_{c}_{f}"), n_jobs, seed=seed + i, n_rep=n_rep, cancel=rn.cancel,
                                     progress=None, cache=caches[(c, f)], runner=rn, keep=keeps[c], opts=opts)
                    for (c, i, f) in runs}
            vals = {k: rn.result(fu) for k, fu in futs.items()}
    finally:
        cardvalue.cleanup(tmp)

    tested: dict = {}
    notes: dict = {}
    for i, f in enumerate(formats):
        kw, ko = keeps["with"].get(f), keeps["without"].get(f)
        st = {c: vals[(c, f)].get("status") for c in ("with", "without")}
        if st["with"] != "ok" or st["without"] != "ok" or kw is None or ko is None:
            notes[f] = f"not tested: status {st}"
            continue
        if not (np.array_equal(kw["y"], ko["y"]) and np.array_equal(kw["groups"], ko["groups"])):
            notes[f] = "not tested: the two hold-outs differ"
            continue
        g_t = g_wo.filter(pl.col("fmt") == f)
        hold_ids = orig_split(g_t)[0]
        is_first = validate.half_masks(g_t.filter(pl.col("draft_id").is_in(hold_ids)))
        y, groups = np.asarray(kw["y"]), np.asarray(kw["groups"])
        met = validate.cluster_metrics(y, {"M": np.asarray(kw["pM"]), "B": np.asarray(ko["pM"])}, groups, n_rep, seed + i + 5)
        d = met["B"]["vs_M"]["logloss"]                      # without minus with: positive = the extra events help
        tested[f] = dict(gain=d["diff"], lo=d["lo"], hi=d["hi"], logloss_with=met["M"]["logloss"], logloss_without=met["B"]["logloss"],
                         halves=validate.half_gains(y, np.asarray(ko["pM"]), np.asarray(kw["pM"]), groups, is_first, n_rep, seed + i + 7),
                         n_holdout_events=int(groups.max()) + 1, n_holdout_games=int(len(y)),
                         n_train_games_with=vals[("with", f)].get("n_train_games"),
                         n_train_games_without=vals[("without", f)].get("n_train_games"),
                         holdout_start=vals[("without", f)].get("holdout_start"))
    val = {f: {"status": "ok", "extra_sealed": g} for f, g in tested.items()}
    for f in formats:
        val.setdefault(f, {"status": "untested"})
    decision = pipeline.decide_component("auto", "extra_sealed", val, True, "",
                                         "the extra Sealed events (Arena Direct / Qualifier Play-In)", confirm=True)
    res = dict(rule="docs/extra_sealed/RULE.md", set=SET, formats=formats, seed=seed, n_rep=n_rep,
               by_event=by_event.to_dicts(), extra_games_in_train=extra_in_train, cuts={f: str(c) for f, c in cuts.items()},
               tested=tested, notes=notes, decision=decision, seconds=round(time.time() - t0, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("setup")
    a.add_argument("--src", required=True, type=Path)
    a.add_argument("--home", required=True, type=Path)
    a.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    b = sub.add_parser("run")
    b.add_argument("--home", required=True, type=Path)
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.cmd == "setup":
        print(json.dumps(setup(args.src.resolve(), args.home.resolve(), args.jobs), indent=1, default=str))
    else:
        r = run(args.home.resolve(), args.out.resolve(), args.jobs)
        print(json.dumps(dict(decision=r["decision"], notes=r["notes"]), indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
