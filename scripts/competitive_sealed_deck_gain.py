"""Are the decks of the Arena Direct / Qualifier model better than the Bo1 model's in those events? docs/competitive_sealed/RULE_3.md

    python scripts/competitive_sealed_deck_gain.py hands  SET FILE OUT                 (the competitive games with their hands, from 17Lands' Sealed file)
    python scripts/competitive_sealed_deck_gain.py fit    SET PART SRC OUT [--jobs N]  (PART = even or odd; both models from that part's events only)
    python scripts/competitive_sealed_deck_gain.py build  OUT --src SRC [--pools 60] [--jobs 10]
    python scripts/competitive_sealed_deck_gain.py rest   OUT                          (everything but the spells, by the models of both halves)
    python scripts/competitive_sealed_deck_gain.py worlds OUT --src SRC --invent comp|bo1 [--n 20]
    python scripts/competitive_sealed_deck_gain.py run    OUT --src SRC

SRC = a byte copy of the app's data folder (never the real one). `fit` and `build` never read a result of the part that decides.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import builder_confidence_check as bc  # noqa: E402
import real_first_picks as rf  # noqa: E402
from close_call_order_check import SEEN, drawn_effects  # noqa: E402

SETS, CELLS, PP = ("FRA", "TRK"), (("odd", "even"), ("even", "odd")), bc.PP       # (results, values)
COMP = ("ArenaDirect_Sealed", "QualifierPlayInSealed")
ARMS = dict(bo1="bo1", comp="bo1c")
T16 = 2.12 / 1.96                                                 # four draws in each of four cells: the t value of 16 degrees of freedom


def decide(all_games: dict, comp: dict, per_set: dict, directions: dict) -> tuple[str, dict[str, bool]]:
    lines = dict(all_games=all_games["lo"] > 0, competitive=comp["gain"] > 0, consistent=all(v > 0 for v in [*per_set.values(), *directions.values()]))
    return ("PASS" if all(lines.values()) else "WORSE" if all_games["hi"] < 0 or comp["hi"] < 0 else "INCONCLUSIVE"), lines


def cmd_hands(a) -> None:
    """Rows of the competitive games: one per game and per card in the deck, with whether the card was seen."""
    import polars as pl

    sc, out = a.set.upper(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cards = pl.read_parquet(Path(a.src).resolve() / "sets" / sc / "corpus" / "cards.parquet").sort("card_id")
    ids = {n: i for n, i in cards.select("name", "card_id").iter_rows()}
    lf = pl.scan_csv(a.file, infer_schema_length=0)
    cols = lf.collect_schema().names()
    names = [c[5:] for c in cols if c.startswith("deck_") and c[5:] in ids]
    num = lambda p, n: pl.col(p + n).cast(pl.Float32, strict=False).fill_null(0).cast(pl.Int16).alias(p + n)      # noqa: E731
    meta = ["event_type", "draft_id", "draft_time", "on_play", "user_n_games_bucket", "user_game_win_rate_bucket", "won"]
    d = lf.select(*meta, *[num(p, n) for p in ("deck_", "opening_hand_", "drawn_") for n in names]).filter(pl.col("event_type").is_in(list(COMP))).collect()
    A = {p: d.select([p + n for n in names]).to_numpy() for p in ("deck_", "opening_hand_", "drawn_")}
    k = A["opening_hand_"] + A["drawn_"]
    r, c = np.nonzero(A["deck_"] > 0)
    d.select(meta).with_row_index("row").write_parquet(out / f"{sc}_games.parquet")
    pl.DataFrame(dict(row=r.astype(np.uint32), card_id=np.array([ids[n] for n in names], np.int32)[c], n=A["deck_"][r, c].clip(1, 3).astype(np.int8), x=(k[r, c] > 0).astype(np.int8),
                      seen=k.sum(1).clip(*SEEN)[r].astype(np.int8))).write_parquet(out / f"{sc}_cards.parquet")
    print(sc, d.height, "games", dict(d.group_by("event_type").len().iter_rows()), flush=True)


def _build(j) -> list[dict]:
    out, sc, results, values, picks = j
    import polars as pl

    bc.use_home(bc.home_of(Path(out), sc, values))
    from sealed_lab import config
    from sealed_lab.deck import builder as B

    m = B.load_model(sc)
    spell = ~np.asarray(m.card_arrays.is_land, bool)
    pools = pl.read_parquet(config.corpus_dir(sc).parent / "pools_other.parquet").filter(pl.col("draft_id").is_in(picks))
    rows = []
    for did in picks:
        pool = {int(c): int(n) for c, n in pools.filter(pl.col("draft_id") == did).select("card_id", "n").iter_rows()}
        for arm, fmt in ARMS.items():
            r = B.build(m, pool, fmt, n_decks=1, families=False).decks[0]
            deck = {int(c.card_id): int(c.count) for c in r.cards if c.card_id is not None}
            row = dict(set=sc, results=results, id=did, arm=arm, spells=sum(k for c, k in deck.items() if spell[c]), size=sum(deck.values()), n={c: k for c, k in deck.items() if spell[c]}, deck=deck)
            for f in ("bo1", "bo1c"):                   # the deck's castable copies and everything but its spells, by each model
                i, _, w = m.deck_weights(deck, f)
                s, b = spell[i], m.card_beta(f)
                row[f] = dict(rest=PP * (float(m.logit(deck, f)) - float(w[s] @ b[i[s]])), w={int(a): float(x) for a, x in zip(i[s], w[s])}, total=PP * float(m.logit(deck, f)))
            rows.append(row)
    return rows


def cmd_build(a) -> None:
    import polars as pl

    out, jobs = Path(a.out).resolve(), []
    for sc in SETS:
        for results, values in CELLS:
            v = bc.home_of(out, sc, values) / "sets" / sc
            used = pl.read_parquet(v / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique()
            src = Path(a.src).resolve() / "sets" / sc / "corpus"
            ev = pl.read_parquet(src / "games.parquet", columns=["draft_id", "event"]).filter(pl.col("event").is_in(list(COMP)) & ~pl.col("draft_id").is_in(used.implode()))["draft_id"].unique().sort()
            pools = pl.read_parquet(src / "pools.parquet").filter(pl.col("draft_id").is_in(ev.implode()))
            size = pools.group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum()).filter(pl.col("n").is_between(80, 100))["draft_id"].sort().to_list()
            pick = [size[i] for i in np.random.default_rng([1228, SETS.index(sc), ("odd", "even").index(results)]).permutation(len(size))[:a.pools]]
            pools.filter(pl.col("draft_id").is_in(pick)).write_parquet(v / "pools_other.parquet")
            jobs += [(str(out), sc, results, values, pick[k::6]) for k in range(6) if pick[k::6]]
    t0 = time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(_build, jobs) for r in part]
    (out / "decks.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} decks in {time.time() - t0:.0f}s")
    for sc in SETS:
        t = {(r["results"], r["id"], r["arm"]): r for r in rows if r["set"] == sc}
        pr = [(t[(x, i, "bo1")], t[(x, i, "comp")]) for x, i, m in t if m == "bo1"]
        ch = np.array([sum(max(0, k - p["n"].get(c, 0)) for c, k in q["n"].items()) for p, q in pr])
        print(f"{sc}: cards changed {ch.mean():.2f}, same spells {np.mean(ch == 0):.0%}, spells {np.mean([p['spells'] for p, _ in pr]):.2f} -> {np.mean([q['spells'] for _, q in pr]):.2f}, "
              f"comp's deck by the Bo1 model {np.mean([q['bo1']['total'] - p['bo1']['total'] for p, q in pr]):+.2f}, by its own {np.mean([q['bo1c']['total'] - p['bo1c']['total'] for p, q in pr]):+.2f}")


def _rest(j) -> dict:
    """Mean gap (comp's deck - bo1's) of everything but the spells, per pool and per draw, by one half's models: {fmt: dict(pools, mean, sd)}."""
    out, sc, results, half = j
    bc.use_home(bc.home_of(Path(out), sc, half))
    from sealed_lab.deck import builder as B

    m = B.load_model(sc)
    spell, by = ~np.asarray(m.card_arrays.is_land, bool), {}
    for r in json.loads((Path(out) / "decks.json").read_text(encoding="utf-8")):
        if r["set"] == sc and r["results"] == results:
            by.setdefault(r["id"], {})[r["arm"]] = {int(c): int(k) for c, k in r["deck"].items()}
    got = {}
    for f in ("bo1", "bo1c"):
        def rest(deck):
            i, _, w = m.deck_weights(deck, f)
            s = spell[i]
            return PP * (np.asarray(m.logit(deck, f, draws=True), float) - np.asarray(m._draws[f]["beta"], float)[:, i[s]] @ w[s])

        gap = np.array([rest(p["comp"]) - rest(p["bo1"]) for p in by.values()])                # pools x draws; draw 0 is the estimate
        got[f] = dict(pools=dict(zip(by, gap[:, 0].tolist())), mean=float(gap[:, 0].mean()), sd=float(gap[:, 1:].mean(0).std(ddof=1)))
    return dict(set=sc, results=results, half=half, **got)


def cmd_rest(a) -> None:
    """Amendment to the rule: the models of the results half say what everything but the spells is worth (they built neither deck)."""
    out = Path(a.out).resolve()
    jobs = [(str(out), sc, r, h) for sc in SETS for r, _ in CELLS for h in ("odd", "even")]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res = {f"{r['set']}_{r['results']}_{'results' if r['half'] == r['results'] else 'values'}": r for r in ex.map(_rest, jobs)}
    (out / "rest.json").write_text(json.dumps(res), encoding="utf-8")
    print("by the values half (which built the decks):", {k: (round(v["bo1"]["mean"], 2), round(v["bo1c"]["mean"], 2), "sd", round(v["bo1c"]["sd"], 2)) for k, v in res.items() if k.endswith("values")})


# ---------------------------------------------------------------- results
def _table(out: Path, src: Path, sc: str, results: str, values: str, ids, invent: bool):
    """(games: event, draft, player group, won; rows: game, card, copies, seen, drawn) of every Bo1 event in the results half."""
    import polars as pl

    c, corpus = pl.col, src / "sets" / sc / "corpus"
    used = pl.read_parquet(bc.home_of(out, sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique().implode()
    w = [] if invent else ["won"]
    g = pl.read_parquet(corpus / "games.parquet", columns=["game_key", "event", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play", *w])
    g = g.filter(~c("draft_id").is_in(used) & ~c("event").is_in(list(COMP)) & ~c("event").str.contains("Trad")).with_row_index("row")
    hands = pl.read_parquet(corpus / "hands.parquet").join(g.select("game_key", "row"), on="game_key").select("row", "card_id", (c("opening").cast(pl.Int16) + c("drawn").cast(pl.Int16)).alias("k"))
    total = hands.group_by("row").agg(c("k").sum().clip(*SEEN).cast(pl.Int8).alias("seen"))
    dc = pl.read_parquet(corpus / "deck_cards.parquet").filter(c("card_id").is_in(ids)).unique(["deck_key", "card_id"])
    t = (g.select("row", "deck_key").join(dc.select("deck_key", "card_id", c("n").clip(1, 3).cast(pl.Int8)), on="deck_key").join(total, on="row")
         .join(hands.filter(c("k") > 0).select("row", "card_id", pl.lit(1, pl.Int8).alias("x")), on=["row", "card_id"], how="left").select("row", c("card_id").cast(pl.Int32), "n", c("x").fill_null(0), "seen"))
    h = pl.read_parquet(out / "hands" / f"{sc}_games.parquet").filter(~c("draft_id").is_in(used))
    # (the row order of the file is kept as "old"; results of a run go to one half only)
    h = h.rename({"row": "old", "event_type": "event", "user_game_win_rate_bucket": "skill", "user_n_games_bucket": "n_games_bucket"}).with_row_index("row", offset=g.height)
    u = (pl.read_parquet(out / "hands" / f"{sc}_cards.parquet").filter(c("card_id").is_in(ids)).join(h.select(c("old").alias("row"), c("row").alias("new")), on="row")
         .select(c("new").alias("row"), "card_id", "n", "x", "seen"))
    txt = lambda f, k: f[k].cast(pl.Utf8).fill_null("?").to_list()      # noqa: E731
    group = rf.codes(*(txt(g, k) + txt(h, k) for k in ("event", "skill", "n_games_bucket", "on_play")))
    sk = np.concatenate([f["skill"].cast(pl.Float64, strict=False).fill_null(0.55).fill_nan(0.55).to_numpy() for f in (g, h)])
    won = None if invent else np.concatenate([g["won"].cast(pl.Float64).to_numpy(), (h["won"].str.to_lowercase() == "true").cast(pl.Float64).to_numpy()])
    ev, draft = np.array(g["event"].to_list() + h["event"].to_list()), np.unique(np.array(g["draft_id"].to_list() + h["draft_id"].to_list()), return_inverse=True)[1]
    t = pl.concat([t, u.with_columns(c("row").cast(t.schema["row"]))])
    return dict(event=ev, draft=draft, group=group, skill=sk, won=won), {k: t[k].to_numpy() for k in ("row", "card_id", "n", "x", "seen")}


def _cell(j) -> list:
    """[(world number, {kind: {...}})] of one set and direction."""
    out, src, sc, results, values, invent, seeds = j
    out, src = Path(out), Path(src)
    bc.use_home(bc.home_of(out, sc, values))
    from sealed_lab.deck import builder as B

    m = B.load_model(sc)
    spell = ~np.asarray(m.card_arrays.is_land, bool)
    N = len(spell)
    by: dict = {}
    for r in json.loads((out / "decks.json").read_text(encoding="utf-8")):
        if r["set"] == sc and r["results"] == results:
            by.setdefault(r["id"], {})[r["arm"]] = r

    def vec(d):
        v = np.zeros(N)
        for k, x in d.items():
            v[int(k)] = x
        return v

    P = list(by.values())
    D = {f: np.array([vec(p["comp"][f]["w"]) - vec(p["bo1"][f]["w"]) for p in P]) for f in ("bo1", "bo1c")}
    rest = {f: np.array([p["comp"][f]["rest"] - p["bo1"][f]["rest"] for p in P]) for f in ("bo1", "bo1c")}
    # everything but the spells, for the decision: by the half that built neither deck; in an invented world its truth with that model's own error
    R = json.loads((out / "rest.json").read_text(encoding="utf-8"))[f"{sc}_{results}_{'values' if invent else 'results'}"][ARMS[invent] if invent else "bo1c"]
    rest["held"], rest_se = np.array([R["pools"][k] for k in by]), R["sd"] * T16
    ids = np.nonzero(spell if invent else np.any(np.abs(D["bo1"]) + np.abs(D["bo1c"]) > 0, axis=0))[0]
    g, t = _table(out, src, sc, results, values, ids.tolist(), bool(invent))
    row, card, x = t["row"], t["card_id"].astype(np.int64), t["x"].astype(float)
    ev = np.unique(g["event"], return_inverse=True)[1]
    st = np.unique(((card * 10 + t["n"]) * 100 + t["seen"]) * 10 + ev[row], return_inverse=True)[1]
    share = float(x[t["n"] == 1].mean())
    comp_row = np.isin(g["event"], COMP)[row]
    val = {f: m.card_beta(f) * PP for f in ("bo1", "bo1c")}
    got = []
    for seed in seeds:
        if invent:
            f = ARMS[invent]
            rng = np.random.default_rng([1228, seed, SETS.index(sc)])            # (the two directions share the world's true values)
            eff = val[f] + rng.normal(size=N) * np.nan_to_num(m.card_se(f)) * PP
            p = 0.55 + 0.7 * (np.clip(g["skill"], 0.4, 0.75) - 0.55) + np.bincount(row, (x - share) * eff[card], len(ev)) / (100 * share)
            won = (np.random.default_rng([1228, seed, SETS.index(sc), ("odd", "even").index(results)]).random(len(ev)) < np.clip(p, 0.02, 0.98)).astype(float)
        else:
            won = g["won"]
        won = won - (np.bincount(g["group"], won) / np.bincount(g["group"]))[g["group"]]
        res = {}
        for kind, sel in (("all", slice(None)), ("competitive", comp_row)):
            r_, c_, x_ = row[sel], card[sel], x[sel]
            d, infl = drawn_effects(won[r_], c_, x_, np.unique(st[sel], return_inverse=True)[1], N)
            w_ = np.where(np.isfinite(d), np.nan_to_num(d) * 100 * share, val["bo1"])            # a card nobody played in this part keeps the Bo1 value
            q = dict(games=int(len(np.unique(r_))), covered=float(np.abs(D["bo1"].mean(0))[np.isfinite(d)].sum() / np.abs(D["bo1"].mean(0)).sum()))
            off = float(np.random.default_rng([1229, seed, SETS.index(sc), ("odd", "even").index(results)]).normal()) * R["sd"] if invent else 0.0
            for f, r_name, name, more in (("bo1", "held", "", rest_se), ("bo1", "bo1", "_bo1_rest", 0.0), ("bo1c", "bo1c", "_own_rest", 0.0)):
                W, per = D[f].mean(0), D[f] @ w_ + rest[r_name] + (off if r_name == "held" else 0.0)
                e = np.bincount(g["draft"][r_], W[c_] * infl) * 100 * share
                q["gain" + name] = float(per.mean())
                q["se" + name] = math.hypot(float(np.sqrt((e ** 2).sum())), float(per.std(ddof=1) / math.sqrt(len(per))), more)
            base = np.array([vec(p["bo1"]["bo1"]["w"]) for p in P]).mean(0)
            level = float(base @ (w_ - val["bo1"]) / base.sum())                   # what the shuffler gives every spell over the model
            q.update(level=level, gain_no_level=q["gain"] - level * float(D["bo1"].mean(0).sum()), expected_bo1=float((D["bo1"] @ val["bo1"] + rest["bo1"]).mean()))
            if not invent and kind == "all":
                W = D["bo1"].mean(0)
                q["top"] = [(m.card_name(int(k)), round(float(W[k]), 3), round(float(w_[k]), 2), round(float(val["bo1"][k]), 2), round(float(val["bo1c"][k]), 2)) for k in np.argsort(-np.abs(W))[:14]]
            res[kind] = q
        got.append((seed, res))
    print(f"{sc} results {results}: {len(ev)} games, {int(np.isin(g['event'], COMP).sum())} competitive", flush=True)
    return [(sc, results, s, r) for s, r in got]


def _cells(a, invent, seeds) -> dict:
    jobs = [(str(Path(a.out).resolve()), str(Path(a.src).resolve()), sc, r, v, invent, seeds) for sc in SETS for r, v in CELLS]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res: dict = {}
        for part in ex.map(_cell, jobs):
            for sc, r, s, q in part:
                res.setdefault(s, {})[f"{sc}_{r}"] = q
    return res


def summarise(parts: dict) -> dict:
    def pool(kind, names, key="gain", se="se"):
        q = [parts[n][kind] for n in names]
        v, s = float(np.mean([x[key] for x in q])), math.sqrt(sum(x[se] ** 2 for x in q)) / len(q)
        return dict(gain=v, lo=v - 1.96 * s, hi=v + 1.96 * s)

    al, res = list(parts), {}
    for kind in ("all", "competitive"):
        res[kind] = pool(kind, al)
        res[kind + "_sets"] = {s: pool(kind, [n for n in al if n.startswith(s)]) for s in SETS}
        res[kind + "_directions"] = {w: pool(kind, [n for n in al if n.endswith(w)]) for w, _ in CELLS}
        res[kind + "_bo1_rest"] = pool(kind, al, "gain_bo1_rest", "se_bo1_rest")
        res[kind + "_own_rest"] = pool(kind, al, "gain_own_rest", "se_own_rest")
        res[kind + "_no_level"] = pool(kind, al, "gain_no_level")
    verdict, lines = decide(res["all"], res["competitive"], {k: v["gain"] for k, v in res["all_sets"].items()}, {k: v["gain"] for k, v in res["all_directions"].items()})
    return dict(verdict=verdict, lines=lines, **res, expected_by_bo1=float(np.mean([p["all"]["expected_bo1"] for p in parts.values()])))


def cmd_worlds(a) -> None:
    r = [summarise(p) for p in _cells(a, a.invent, list(range(a.n))).values()]
    (Path(a.out) / f"worlds_{a.invent}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    f = lambda k: (round(float(np.mean([x[k]["gain"] for x in r])), 2), "half width", round(float(np.mean([x[k]["hi"] - x[k]["gain"] for x in r])), 2))      # noqa: E731
    print("world", a.invent, {v: sum(x["verdict"] == v for x in r) for v in ("PASS", "WORSE", "INCONCLUSIVE")}, "of", len(r), "all games", f("all"), "competitive", f("competitive"),
          "lines met", {k: sum(x["lines"][k] for x in r) for k in r[0]["lines"]})


def cmd_run(a) -> None:
    parts = _cells(a, None, [0])[0]
    s = dict(summarise(parts), cells=parts)
    (Path(a.out) / "result.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hands")
    for n in ("set", "file", "out"):
        h.add_argument(n)
    h.add_argument("--src", required=True)
    f = sub.add_parser("fit")
    for n in ("set", "part", "src", "out"):
        f.add_argument(n)
    f.add_argument("--jobs", type=int, default=5)
    for cmd in ("build", "rest", "worlds", "run"):
        s = sub.add_parser(cmd)
        s.add_argument("out")
        s.add_argument("--src", required=cmd != "rest")
        s.add_argument("--jobs", type=int, default=10 if cmd == "build" else 4)
        s.add_argument("--pools", type=int, default=60)
        s.add_argument("--invent", choices=("comp", "bo1"))
        s.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    (bc.cmd_fit if a.cmd == "fit" else globals()[f"cmd_{a.cmd}"])(a)


if __name__ == "__main__":
    main()
