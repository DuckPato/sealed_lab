"""The Deck Builder's choice of cards when little-known cards count for less, against today's builder. docs/builder_confidence/RULE.md

    python scripts/builder_confidence_check.py fit    SET PART SRC OUT [--jobs N]        (PART = even, odd or early; a model from that part's events only)
    python scripts/builder_confidence_check.py build  OUT [--pools 60] [--jobs 10]       (today's deck and each arm's deck for real Sealed pools of the other part)
    python scripts/builder_confidence_check.py run    OUT [--invent score|pull] [--seed N] [--jobs 3]
    python scripts/builder_confidence_check.py worlds OUT --invent W [--n 6] [--jobs 3]
    python scripts/builder_confidence_check.py players OUT [--invent score]             (players' own decks: does uncertainty cost anything there?)
    python scripts/builder_confidence_check.py report OUT [--invent W]

SRC = a byte copy of the app's data folder (never the real one). `fit` and `build` never read a result of the part that decides.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_first_picks as rf  # noqa: E402
from close_call_order_check import SEEN, drawn_effects  # noqa: E402

SETS = rf.SETS
CELLS = (("odd", "even"), ("even", "odd"), ("late", "early"))      # (results, values)
WAYS = ("odd", "even")
PP = 24.75                                        # logit -> points of win rate, the app's scale
ARMS = dict(low_end=1.96, half=1.0, leave_out=None)       # standard errors taken off a spell's value while searching; None: see `little_known`
WIDE = 1.5                                        # little known: a range wider than this many times the median common or uncommon
PULL = dict(pull=0.6, bigpull=2.5)                # invented worlds: little-known cards are truly this many points worse
Z = 2.394                                         # three arms: 98.33% intervals
SEALED = ("Sealed", "TradSealed", "ArenaDirect_Sealed", "QualifierPlayInSealed")
FRESH = (*SEALED, "PickTwoDraft", "TradDraft", "ContenderDraft")      # games the close-call test did not read
Z_FRESH = 1.645                                   # one-sided 95%: a confirmation of a direction already set


# ---------------------------------------------------------------- pure parts (unit-tested)
def little_known(se: np.ndarray, spell: np.ndarray, common: np.ndarray, wide: float = WIDE) -> np.ndarray:
    """Commons and uncommons whose standard error is more than `wide` times the median one of the set's commons and uncommons."""
    m = spell & common
    return m & (se > wide * np.median(se[m]))


def decide(gain, per_set: dict, directions: dict, fresh, sealed) -> tuple[str, dict[str, bool]]:
    """`gain`, `fresh` and `sealed` = (value, low, high)."""
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 4, confirmed=all(v > 0 for v in directions.values()), fresh=fresh[1] > 0, sealed=sealed[2] >= 0)
    return ("PASS" if all(lines.values()) else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


def home_of(out: Path, sc: str, part: str) -> Path:
    return out / "homes" / f"{sc}_{part}"


def use_home(home: Path) -> None:
    os.environ["SEALED_LAB_HOME"] = str(home)


# ---------------------------------------------------------------- a model from one part
def cmd_fit(a) -> None:
    import polars as pl

    sc, src, out = a.set.upper(), Path(a.src).resolve() / "sets" / a.set.upper(), Path(a.out).resolve()
    home = home_of(out, sc, a.part)
    if home.exists():
        shutil.rmtree(home)
    dst = home / "sets" / sc
    first = pl.read_parquet(src / "corpus" / "games.parquet", columns=["draft_id", "draft_time"]).group_by("draft_id").agg(pl.col("draft_time").min())
    rf.cut_corpus(src / "corpus", dst / "corpus", a.part, int(np.median(first.select(rf._day("draft_time")).to_series().to_numpy())))
    shutil.copytree(src / "cache", dst / "cache", ignore=shutil.ignore_patterns("vcache*", "validation*"))
    use_home(home)
    from sealed_lab.model import pipeline

    t0 = time.time()
    meta = pipeline.calculate(sc, progress=lambda f, m: None, n_jobs=a.jobs, **dict(rf.MODEL_OPTS, **pipeline.QUICK_OPTIONS, quick=True))
    print(f"{sc} {a.part}: {time.time() - t0:.0f}s, sigma {({k: round(v.get('sigma') or 0, 4) for k, v in meta['stages'].items()})}", flush=True)


# ---------------------------------------------------------------- decks (no result is read here)
def _build(j) -> list[dict]:
    out, sc, results, values, picks = j
    import polars as pl

    use_home(home_of(Path(out), sc, values))
    from sealed_lab import config
    from sealed_lab.deck import builder as B
    from sealed_lab.model import artifact

    fmt = rf.FMT.get(sc, "bo1")
    m = B.load_model(sc)
    ca, se = m.card_arrays, np.nan_to_num(m.card_se(fmt)) * PP
    spell = ~np.asarray(ca.is_land, bool)
    common = np.array([str(r)[:1].upper() in "CU" for r in m.cards.sort("card_id")["rarity"].to_list()])
    few = little_known(se, spell, common)
    beta = m.card_beta(fmt)
    pools = pl.read_parquet(config.corpus_dir(sc).parent / "pools_other.parquet").filter(pl.col("draft_id").is_in(picks))
    rows = []
    for did in picks:
        pool = {int(c): int(n) for c, n in pools.filter(pl.col("draft_id") == did).select("card_id", "n").iter_rows()}
        for arm in ("today", *ARMS):
            t0 = time.time()
            artifact.CAUTION = (ARMS.get(arm) or 0.0)
            try:
                r = B.build(m, pool, fmt, n_decks=1, families=False, excluded=set(np.nonzero(few)[0].tolist()) if arm == "leave_out" else None).decks[0]
            finally:
                artifact.CAUTION = 0.0
            deck = {int(c.card_id): int(c.count) for c in r.cards if c.card_id is not None}
            ids, cnt, w = m.deck_weights(deck, fmt)
            s = spell[ids]
            rows.append(dict(set=sc, results=results, values=values, id=did, arm=arm, wr=100 * float(r.game_wr), score=float(r.score), colors=r.colors, seconds=time.time() - t0,
                             rest=PP * (float(m.logit(deck, fmt)) - float(w[s] @ beta[ids[s]])), w={int(i): float(x) for i, x in zip(ids[s], w[s])}, n={int(i): int(x) for i, x in zip(ids[s], cnt[s])},
                             few=int(cnt[few[ids]].sum())))
    return rows


def cmd_build(a) -> None:
    import polars as pl

    out = Path(a.out).resolve()
    jobs = []
    for sc in SETS:
        fmt = rf.FMT.get(sc, "bo1")
        for results, values in CELLS:
            v = home_of(out, sc, values) / "sets" / sc
            used = set(pl.read_parquet(v / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].to_list())
            src = Path(a.src).resolve() / "sets" / sc / "corpus"
            ev = pl.read_parquet(src / "games.parquet", columns=["draft_id", "fmt"]).filter((pl.col("fmt") == fmt) & ~pl.col("draft_id").is_in(list(used)))["draft_id"].unique().sort()
            pools = pl.read_parquet(src / "pools.parquet").filter(pl.col("draft_id").is_in(ev.implode()))
            size = pools.group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum()).filter(pl.col("n").is_between(80, 100))["draft_id"].sort().to_list()
            pick = [size[i] for i in np.random.default_rng([1224, SETS.index(sc), ("odd", "even", "late").index(results)]).permutation(len(size))[:a.pools]]
            pools.filter(pl.col("draft_id").is_in(pick)).write_parquet(v / "pools_other.parquet")
            jobs += [(str(out), sc, results, values, pick[k::6]) for k in range(6) if pick[k::6]]
    t0, rows = time.time(), []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(_build, jobs)):
            rows += r
    (out / "decks.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} decks in {time.time() - t0:.0f}s, {np.mean([r['seconds'] for r in rows]):.1f}s each")
    for arm in ("today", *ARMS):
        x = [r for r in rows if r["arm"] == arm]
        t = {(r["set"], r["results"], r["id"]): r["n"] for r in rows if r["arm"] == "today"}
        diff = [sum(abs(r["n"].get(c, 0) - t[(r["set"], r["results"], r["id"])].get(c, 0)) for c in set(r["n"]) | set(t[(r["set"], r["results"], r["id"])])) / 2 for r in x]
        print(f"{arm:10} win rate shown {np.mean([r['wr'] for r in x]):.2f}, score {np.mean([r['score'] for r in x]):.1f}, little-known commons and uncommons {np.mean([r['few'] for r in x]):.2f}, "
              f"spells changed {np.mean(diff):.2f}, same spells {np.mean(np.array(diff) == 0):.0%}")


# ---------------------------------------------------------------- results
def truth(m, fmt: str, invent: str, seed) -> np.ndarray:
    """An invented world's worth of each card (points per copy): the values the builder used, off by as much as their own error says; "pull" lowers the little-known ones."""
    se = np.nan_to_num(m.card_se(fmt)) * PP
    spell = ~np.asarray(m.card_arrays.is_land, bool)
    v = m.card_beta(fmt) * PP + np.random.default_rng(seed).normal(size=len(se)) * se
    return v - PULL[invent] * (spell & (se > WIDE * np.median(se[spell]))) if invent in PULL else v


def worth(out: Path, src: Path, sc: str, results: str, values: str, W: dict[str, np.ndarray], invent: str | None, seed, only=None) -> dict:
    """Per arm, sum of W x (the cards' worth in the games of `results`, by the shuffler) with its standard error by event; and the worth itself."""
    import polars as pl

    use_home(home_of(out, sc, values))
    from sealed_lab.deck import builder as B

    c, fmt, m = pl.col, rf.FMT.get(sc, "bo1"), B.load_model(sc)
    corpus = src / "sets" / sc / "corpus"
    used = set(pl.read_parquet(home_of(out, sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].to_list())
    g = pl.read_parquet(corpus / "games.parquet", columns=["game_key", "event", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play"] + ([] if invent else ["won"]))
    g = g.filter(~c("draft_id").is_in(list(used)))
    if only:
        g = g.filter(c("event").is_in(only))
    g = g.with_row_index("row")
    hands = pl.read_parquet(corpus / "hands.parquet").join(g.select("game_key", "row"), on="game_key").select("row", "card_id", (c("opening").cast(pl.Int16) + c("drawn").cast(pl.Int16)).alias("k"))
    total = hands.group_by("row").agg(c("k").sum().clip(*SEEN).alias("seen"))
    n_cards = len(m.card_beta(fmt))
    ids = np.nonzero(np.any([np.abs(w) > 0 for w in W.values()], axis=0))[0] if not invent else np.nonzero(~np.asarray(m.card_arrays.is_land, bool))[0]
    dc = pl.read_parquet(corpus / "deck_cards.parquet").filter(c("card_id").is_in(ids.tolist())).unique(["deck_key", "card_id"])
    t = (g.select("row", "deck_key").join(dc.select("deck_key", "card_id", c("n").clip(1, 3)), on="deck_key").join(total, on="row")
         .join(hands.filter(c("k") > 0).select("row", "card_id", pl.lit(1, pl.Int8).alias("x")), on=["row", "card_id"], how="left").with_columns(c("x").fill_null(0)))
    del hands, dc, total
    row, card, x = t["row"].to_numpy(), t["card_id"].to_numpy().astype(np.int64), t["x"].to_numpy().astype(float)
    share = float(x[t["n"].to_numpy() == 1].mean())
    if invent:
        eff = truth(m, fmt, invent, [*seed, 0])
        sk = g["skill"].cast(pl.Float64).fill_null(0.55).fill_nan(0.55).to_numpy()
        p = 0.55 + 0.7 * (np.clip(sk, 0.4, 0.75) - 0.55) + np.bincount(row, (x - share) * eff[card], len(g)) / (100 * share)
        won = (np.random.default_rng([*seed, 1]).random(len(g)) < np.clip(p, 0.02, 0.98)).astype(float)
    else:
        won = g["won"].to_numpy().astype(float)
    ev = np.unique(g["event"].to_numpy(), return_inverse=True)[1]
    group = rf.codes(*(g[k].cast(pl.Utf8).fill_null("?").to_list() for k in ("event", "skill", "n_games_bucket", "on_play")))
    won = won - (np.bincount(group, won) / np.bincount(group))[group]
    st = np.unique(((card * 10 + t["n"].to_numpy()) * 100 + t["seen"].to_numpy()) * 10 + ev[row], return_inverse=True)[1]
    del t
    d, infl = drawn_effects(won[row], card, x, st, n_cards)
    draft = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1][row]
    v, ok, res = m.card_beta(fmt) * PP, np.isfinite(d), {}
    w_ = np.where(ok, np.nan_to_num(d) * 100 * share, v)                   # a card nobody played in this part keeps the builder's value
    for arm, w in W.items():
        q = np.bincount(draft, w[card] * infl) * 100 * share
        top = np.argsort(-np.abs(w * (w_ - 0)))[:8]
        res[arm] = dict(cards=float(w @ w_), se=float(np.sqrt((q ** 2).sum())), model=float(w @ v), covered=float(np.abs(w[ok]).sum() / max(np.abs(w).sum(), 1e-9)),
                        top=[(m.card_name(int(k)), round(float(w[k]), 3), round(float(w_[k]), 2), round(float(v[k]), 2)) for k in top])
    return dict(arms=res, worth=w_.tolist(), games=len(g), share=share)


def _cell(j) -> tuple[str, dict]:
    out, src, sc, results, values, invent, seed, sealed = j
    rows = [r for r in json.loads((Path(out) / "decks.json").read_text(encoding="utf-8")) if r["set"] == sc and r["results"] == results]
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["arm"]] = r
    n_cards = 1 + max(int(c) for r in rows for c in r["w"])
    use_home(home_of(Path(out), sc, values))
    from sealed_lab.deck import builder as B
    n_cards = max(n_cards, len(B.load_model(sc).card_beta(rf.FMT.get(sc, "bo1"))))

    def vec(r):
        v = np.zeros(n_cards)
        for k, x in r["w"].items():
            v[int(k)] = x
        return v

    D = {arm: np.array([vec(p[arm]) - vec(p["today"]) for p in by.values()]) for arm in ARMS}
    rest = {arm: np.array([p[arm]["rest"] - p["today"]["rest"] for p in by.values()]) for arm in ARMS}
    W = {arm: x.mean(0) for arm, x in D.items()}
    base = np.array([vec(p["today"]) for p in by.values()]).mean(0)
    res = {}
    for name, only in (("all", None), ("fresh", FRESH), ("sealed", SEALED)) if sealed else (("all", None), ("fresh", FRESH)):
        q = worth(Path(out), Path(src), sc, results, values, dict(W, today=base), invent, seed, only)
        w_ = np.array(q["worth"])
        for arm in ARMS:
            per = D[arm] @ w_ + rest[arm]                            # gap of every pool
            r = q["arms"][arm]
            r.update(gain=float(per.mean()), se=math.hypot(r["se"], float(per.std(ddof=1) / math.sqrt(len(per)))), rest=float(rest[arm].mean()), expected=r["model"] + float(rest[arm].mean()))
        res[name] = q
    print(f"{sc} results {results}: {res['all']['games']} games", flush=True)
    return f"{sc}_{results}", res


def _players(j) -> tuple[str, dict]:
    """Players' own Sealed decks in the results half: do decks with more uncertain spells win less than the model says?"""
    out, src, sc, results, values, invent, seed = j
    import polars as pl

    use_home(home_of(Path(out), sc, values))
    from sealed_lab.deck import builder as B

    fmt = rf.FMT.get(sc, "bo1")
    m, corpus = B.load_model(sc), Path(src) / "sets" / sc / "corpus"
    used = set(pl.read_parquet(home_of(Path(out), sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].to_list())
    g = pl.read_parquet(corpus / "games.parquet", columns=["fmt", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play"] + ([] if invent else ["won"]))
    g = g.filter((pl.col("fmt") == fmt) & ~pl.col("draft_id").is_in(list(used)))
    dc = pl.read_parquet(corpus / "deck_cards.parquet").filter(pl.col("deck_key").is_in(g["deck_key"].unique().implode()))
    se, spell, x = np.nan_to_num(m.card_se(fmt)) * PP, ~np.asarray(m.card_arrays.is_land, bool), {}
    for (k,), d in dc.group_by("deck_key"):
        deck = dict(zip(d["card_id"].to_list(), d["n"].to_list()))
        if sum(deck.values()) in (40, 41):
            ids, _, w = m.deck_weights(deck, fmt)
            x[k] = (PP * float(m.logit(deck, fmt)), float((w * se[ids])[spell[ids]].sum()))
    g = g.filter(pl.col("deck_key").is_in(list(x)))
    X = np.array([x[k] for k in g["deck_key"].to_list()])
    sk = g["skill"].cast(pl.Float64).fill_null(0.55).fill_nan(0.55).to_numpy()
    won = g["won"].to_numpy().astype(float) if not invent else (np.random.default_rng(seed).random(len(g)) < 0.55 + 0.7 * (np.clip(sk, 0.4, 0.75) - 0.55) + (X[:, 0] - X[:, 0].mean()) / 100).astype(float)
    group = rf.codes(*(g[k].cast(pl.Utf8).fill_null("?").to_list() for k in ("skill", "n_games_bucket", "on_play")))
    n = np.bincount(group)
    c = lambda v: v - (np.bincount(group, v) / n)[group]  # noqa: E731
    Z_ = np.column_stack([c(X[:, 0]), c(X[:, 1])]) / 100
    A = np.linalg.inv(Z_.T @ Z_)
    b = A @ (Z_.T @ c(won))
    e = (c(won) - Z_ @ b)[:, None] * Z_
    dr = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1]
    S = np.column_stack([np.bincount(dr, e[:, i]) for i in range(2)])
    V = A @ (S.T @ S) @ A
    return f"{sc}_{results}", dict(games=len(g), slope=float(b[0]), slope_se=float(V[0, 0] ** 0.5), unsure=float(b[1]), unsure_se=float(V[1, 1] ** 0.5), spread=float(X[:, 1].std()))


def cmd_players(a) -> None:
    """Points of win rate per point of summed standard error, at the same estimate and player group (0: the plain estimate is right; -1.96: the low end is)."""
    jobs = [(str(Path(a.out).resolve()), str(Path(a.src).resolve()), sc, r, v, a.invent, [a.seed, i, j, 7]) for j, (r, v) in enumerate(CELLS[:2]) for i, sc in enumerate(SETS)]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(_players, jobs))
    w = np.array([1 / r["unsure_se"] ** 2 for r in res.values()])
    v, se = float(w @ np.array([r["unsure"] for r in res.values()]) / w.sum()), float(w.sum() ** -0.5)
    s = dict(cells=res, pooled=[v, v - 1.96 * se, v + 1.96 * se], equal_sets=float(np.mean([r["unsure"] for r in res.values()])))
    (Path(a.out) / f"players{_name(a)}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


def _run(a, seed: int, cells, sealed: bool = True) -> dict:
    jobs = [(str(Path(a.out).resolve()), str(Path(a.src).resolve()), sc, r, v, a.invent, [seed, i, j], sealed) for j, (r, v) in enumerate(cells) for i, sc in enumerate(SETS)]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        return dict(ex.map(_cell, jobs))


def pooled(parts: dict, arm: str, kind: str = "all", sets=SETS, ways=WAYS, z: float = Z) -> list[float]:
    q = [parts[f"{s}_{w}"][kind]["arms"][arm] for s in sets for w in ways]
    v, se = float(np.mean([x["gain"] for x in q])), math.sqrt(sum(x["se"] ** 2 for x in q)) / len(q)
    return [v, v - z * se, v + z * se]


def summarise(parts: dict) -> dict:
    res = {}
    for arm in ARMS:
        g, f = pooled(parts, arm), pooled(parts, arm, "fresh", z=Z_FRESH)
        s = pooled(parts, arm, "sealed", z=1.96) if "sealed" in next(iter(parts.values())) else (0, 0, 0)
        per, dirs = {x: pooled(parts, arm, sets=(x,)) for x in SETS}, {w: pooled(parts, arm, ways=(w,)) for w in WAYS}
        verdict, lines = decide(g, {k: v[0] for k, v in per.items()}, {k: v[0] for k, v in dirs.items()}, f, s)
        q = [parts[f"{x}_{w}"]["all"]["arms"][arm] for x in SETS for w in WAYS]
        res[arm] = dict(verdict=verdict, lines=lines, gain=g, fresh=f, sealed=s, per_set=per, directions=dirs, if_values_right=float(np.mean([x["expected"] for x in q])),
                        covered=float(np.mean([x["covered"] for x in q])), late=pooled(parts, arm, ways=("late",)) if f"{SETS[0]}_late" in parts else None)
    today = [parts[f"{x}_{w}"]["all"]["arms"]["today"] for x in SETS for w in WAYS]
    res["today"] = dict(cards_by_value=float(np.mean([t["model"] for t in today])), cards_by_shuffler=float(np.mean([t["cards"] for t in today])), se=math.sqrt(sum(t["se"] ** 2 for t in today)) / len(today))
    return res


def _name(a) -> str:
    return f"_{a.invent}" if a.invent else ""


def cmd_run(a) -> None:
    parts = _run(a, a.seed, CELLS)
    (Path(a.out) / f"parts{_name(a)}.json").write_text(json.dumps(parts), encoding="utf-8")
    cmd_report(a)


def cmd_worlds(a) -> None:
    res = [summarise(_run(a, a.seed + 100 + i, CELLS[:2], False)) for i in range(a.n)]
    for arm in ARMS:
        print("world", a.invent, arm, [r[arm]["verdict"] for r in res], "gain", round(float(np.mean([r[arm]["gain"][0] for r in res])), 2), "half width", round(float(np.mean([r[arm]["gain"][2] - r[arm]["gain"][0] for r in res])), 2),
              "missed lines", [[k for k, v in r[arm]["lines"].items() if not v] for r in res])


def cmd_report(a) -> None:
    s = summarise(json.loads((Path(a.out) / f"parts{_name(a)}.json").read_text(encoding="utf-8")))
    (Path(a.out) / f"result{_name(a)}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    for k, v in s.items():
        for x, y in v.items():
            print(k, x, json.dumps(y)[:500])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    for n in ("set", "part", "src", "out"):
        f.add_argument(n)
    f.add_argument("--jobs", type=int, default=5)
    for cmd in ("build", "run", "worlds", "players", "report"):
        s = sub.add_parser(cmd)
        s.add_argument("out")
        s.add_argument("--src", default="")
        s.add_argument("--jobs", type=int, default=10 if cmd == "build" else 3)
        s.add_argument("--pools", type=int, default=60)
        s.add_argument("--invent", choices=("score", *PULL))
        s.add_argument("--seed", type=int, default=1224)
        s.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
