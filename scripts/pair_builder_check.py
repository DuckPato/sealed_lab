"""The Deck Builder with each card's lead in the deck's color pair, against today's builder. docs/pair_builder/RULE.md, RULE_2.md

    python scripts/pair_builder_check.py build  OUT --homes DIR [--jobs 10]      (decks of today and both arms for the pools of builder_confidence_check.py; no result is read)
    python scripts/pair_builder_check.py run    OUT --homes DIR [--invent null|pair] [--seed N] [--jobs 5]
    python scripts/pair_builder_check.py worlds OUT --homes DIR --invent W [--n 5]
    python scripts/pair_builder_check.py pairs  OUT --homes DIR                  (reported only: a pair's results beyond the model)
    ... build|run|worlds OUT --homes DIR --kind draft|sealed [--invent null|rate]     (RULE_2.md: six other sets, drafted or Sealed pools; OUT/data/SET.parquet = the picks)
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
import pair_score_check as ps  # noqa: E402

SETS, WAYS, PAIRS, PP = ps.SETS, ps.WAYS, ps.PAIRS, bc.PP
CELLS = (("even", "odd"), ("odd", "even"))        # (results, values)
ARMS = ("in_hand", "drawn")
SEALED = ("Sealed", "TradSealed", "ArenaDirect_Sealed", "QualifierPlayInSealed")
Z = ps.Z
ARMS_2 = ("in_hand", "rate")
OWN = dict(draft=("PremierDraft", "TradDraft"), sealed=SEALED)
BO3_ONLY = ("SOS", "ECL", "TDM")
POOLS = 60


def fmt_of(sc: str, kind: str | None = None) -> str:
    return "dbo1" if kind == "draft" else "bo3" if sc in BO3_ONLY else "bo1"


# ---------------------------------------------------------------- pure parts (unit-tested)
def centre_leads(lead: dict, games: dict) -> dict:
    """{(card, pair): value} with every pair's games-weighted mean taken off."""
    top, bottom = {}, {}
    for (c, p), v in lead.items():
        n = games.get((c, p), 0)
        top[p], bottom[p] = top.get(p, 0.0) + n * v, bottom.get(p, 0.0) + n
    return {(c, p): v - (top[p] / bottom[p] if bottom[p] else 0.0) for (c, p), v in lead.items()}


def rate_leads(rate: dict, value: dict, games: dict) -> dict:
    """{(card, pair): what to add to the card's value} so that it counts at `rate` in the pair, shifted by one number per pair that keeps the pair's games-weighted mean value."""
    return centre_leads({(c, p): v - value[c] for (c, p), v in rate.items() if c in value}, games)


def decide(gain, per_set: dict, directions: dict, sealed, need: int = 4) -> tuple[str, dict[str, bool]]:
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= need, confirmed=all(v > 0 for v in directions.values()), sealed=sealed[2] >= 0)
    return ("PASS" if all(lines.values()) else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


# ---------------------------------------------------------------- leads and builders (values half only)
def leads_of(corpus: Path, beta: np.ndarray | None = None) -> dict:
    """{arm: {(card, pair): points per copy}}, each pair centred, plus what is left uncertain (for the invented world)."""
    import polars as pl

    raw = ps.lead_tables(corpus)
    _, t = ps.hands_table([corpus], pl.col("fmt") == "draft")
    n = {(int(c), p): k for c, p, k in t.group_by("card_id", "pair").len().iter_rows()}
    res = {a: centre_leads({k: v[0] for k, v in raw[a].items()}, n) for a in ARMS} | dict(left={k: v[1] for k, v in raw["in_hand"].items()}, share=raw["share"])
    if beta is not None:
        res["rate"] = rate_leads(raw["rate"], {i: float(b) * PP for i, b in enumerate(beta)}, n)
        res["rate_left"] = raw["rate_left"]
    return res


def install(lead: dict | None) -> None:
    """From here on `builder.build` counts a card at its value plus its lead in the main pair of the configuration (search) and of the deck (comparison)."""
    from sealed_lab.deck import builder as B
    from sealed_lab.model import structure

    if not hasattr(B, "_plain"):
        B._plain = (B.Ctx, B.make_spec, B._upper_bound, B.Searcher)
    B.Ctx, B.make_spec, B._upper_bound, B.Searcher = B._plain
    if lead is None:
        return
    Ctx, make_spec, upper, Searcher = B._plain

    class PairCtx(Ctx):
        def __init__(self, model, fmt, draw=0):
            super().__init__(model, fmt, draw)
            self.plain, self.plain_lin = self.beta, self.lin_base
            self.lead = {p: np.zeros(self.n_cards) for p in PAIRS}
            for (c, p), v in lead.items():
                if not self.is_land[c]:
                    self.lead[p][c] = v / PP
            self.none = np.zeros(self.n_cards)

        def use(self, pair):
            x = self.lead.get(pair, self.none)
            self.beta, self.lin_base = self.plain + x, self.plain_lin + x

        def logit(self, deck):
            kept, self.beta = self.beta, self.plain
            try:
                v = super().logit(deck)
            finally:
                self.beta = kept
            x = self.lead.get(structure.deck_colors(deck, self.model.cards)[0])
            if x is None:
                return v
            ids, w = self.weights(deck)
            return v + float(x[ids] @ w)

    class PairSearcher(Searcher):
        def run(self, *a, **k):
            self.ctx.use(self.cfg.main)
            return super().run(*a, **k)

    def with_pair(f):
        def g(ctx, cfg, *a, **k):
            ctx.use(cfg.main)
            return f(ctx, cfg, *a, **k)
        return g

    B.Ctx, B.make_spec, B._upper_bound, B.Searcher = PairCtx, with_pair(make_spec), with_pair(upper), PairSearcher


def _build(j) -> list[dict]:
    homes, sc, results, values, ids, kind, data = j
    import polars as pl

    home = bc.home_of(Path(homes), sc, values)
    bc.use_home(home)
    from sealed_lab.deck import builder as B
    from sealed_lab.model import structure

    fmt = fmt_of(sc, kind)
    m, corpus = B.load_model(sc), home / "sets" / sc / "corpus"
    leads, arms = leads_of(corpus, m.card_beta(fmt) if kind else None), ARMS_2 if kind else ARMS
    beta, spell = m.card_beta(fmt), ~np.asarray(m.card_arrays.is_land, bool)
    if kind is None:
        pools = pl.read_parquet(home / "sets" / sc / "pools_other.parquet")
    elif kind == "sealed":
        pools = pl.read_parquet(bc.home_of(Path(homes), sc, results) / "sets" / sc / "corpus" / "pools.parquet").filter(pl.col("draft_id").is_in(ids))
    else:
        num = {}
        for q in m.cards.iter_rows(named=True):
            num.setdefault(q["front_name"] or q["name"], q["card_id"])
        num |= dict(m.cards.select("name", "card_id").iter_rows())
        pools = (pl.read_parquet(Path(data) / f"{sc}.parquet").filter(pl.col("draft_id").is_in(ids)).with_columns(pl.col("pick").replace_strict(num, default=None, return_dtype=pl.Int64).alias("card_id"))
                 .drop_nulls("card_id").group_by("draft_id", "card_id").agg(pl.len().alias("n")))
    rows = []
    for did in ids:
        pool = {int(c): int(n) for c, n in pools.filter(pl.col("draft_id") == did).select("card_id", "n").iter_rows()}
        for arm in ("today", *arms):
            t0 = time.time()
            install(leads.get(arm))
            r = B.build(m, pool, fmt, n_decks=1, families=False).decks[0]
            install(None)
            deck = {int(c.card_id): int(c.count) for c in r.cards if c.card_id is not None}
            i, cnt, w = m.deck_weights(deck, fmt)
            s = spell[i]
            pair = structure.deck_colors(deck, m.cards)[0]
            rows.append(dict(set=sc, results=results, values=values, id=did, arm=arm, wr=100 * float(r.game_wr), pair=pair, seconds=time.time() - t0, rest=PP * (float(m.logit(deck, fmt)) - float(w[s] @ beta[i[s]])),
                             w={int(a): float(x) for a, x in zip(i[s], w[s])}, n={int(a): int(x) for a, x in zip(i[s], cnt[s])},
                             leads=float(sum(x * leads[arm if arm in arms else "in_hand"].get((int(a), pair), 0.0) for a, x in zip(i[s], w[s])))))
    return rows


def pools_for(homes: Path, data: Path, sc: str, results: str, kind: str) -> list[str]:
    """POOLS events of the results half, drawn at random: complete Premier Drafts or Sealed pools (no result is read)."""
    import polars as pl

    corpus = bc.home_of(homes, sc, results) / "sets" / sc / "corpus"
    g = pl.read_parquet(corpus / "games.parquet", columns=["draft_id", "event"]).unique("draft_id")
    if kind == "draft":
        n = pl.read_parquet(data / f"{sc}.parquet", columns=["draft_id"]).group_by("draft_id").len()
        n = n.filter(pl.col("len") == int(n["len"].max())).join(g.filter(pl.col("event") == "PremierDraft"), on="draft_id", how="semi")
    else:
        n = pl.read_parquet(corpus / "pools.parquet").group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum().alias("len")).filter(pl.col("len").is_between(75, 100))
        n = n.join(g.filter(pl.col("event") == ("TradSealed" if fmt_of(sc) == "bo3" else "Sealed")), on="draft_id", how="semi")
    ids = n["draft_id"].sort().to_list()
    return [ids[i] for i in np.random.default_rng([1227, ps.SETS_2.index(sc), WAYS.index(results), len(kind)]).permutation(len(ids))[:POOLS]]


def cmd_build(a) -> None:
    import polars as pl

    jobs, data = [], Path(a.out).resolve() / "data"
    for sc in ps.SETS_2 if a.kind else SETS:
        for results, values in CELLS:
            ids = pools_for(Path(a.homes), data, sc, results, a.kind) if a.kind else pl.read_parquet(bc.home_of(Path(a.homes), sc, values) / "sets" / sc / "pools_other.parquet")["draft_id"].unique().sort().to_list()
            jobs += [(a.homes, sc, results, values, ids[k::3], a.kind, str(data)) for k in range(3)]
    t0 = time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for x in ex.map(_build, jobs) for r in x]
    (Path(a.out) / f"pair_decks{tail(a.kind)}.json").write_text(json.dumps(rows), encoding="utf-8")
    today = {(r["set"], r["results"], r["id"]): r for r in rows if r["arm"] == "today"}
    print(f"{len(rows)} decks in {time.time() - t0:.0f}s")
    for arm in ARMS_2 if a.kind else ARMS:
        x = [(r, today[(r["set"], r["results"], r["id"])]) for r in rows if r["arm"] == arm]
        d = [sum(abs(r["n"].get(c, 0) - t["n"].get(c, 0)) for c in set(r["n"]) | set(t["n"])) / 2 for r, t in x]
        print(f"{arm}: spells changed {np.mean(d):.2f}, same spells {np.mean(np.array(d) == 0):.0%}, other pair {np.mean([r['pair'] != t['pair'] for r, t in x]):.0%}, win rate shown {np.mean([r['wr'] - t['wr'] for r, t in x]):+.2f}")


# ---------------------------------------------------------------- results
def tail(kind: str | None) -> str:
    return f"_{kind}" if kind else ""


def _cell(j) -> tuple[str, dict]:
    out, homes, sc, results, values, invent, seed, second = j
    import polars as pl

    c, home = pl.col, bc.home_of(Path(homes), sc, values)
    bc.use_home(home)
    from sealed_lab.deck import builder as B

    fmt = fmt_of(sc, second)
    m, vsrc, rsrc = B.load_model(sc), home / "sets" / sc / "corpus", bc.home_of(Path(homes), sc, results) / "sets" / sc / "corpus"
    beta = m.card_beta(fmt) * PP
    pools: dict = {}
    for r in json.loads((Path(out) / f"pair_decks{tail(second)}.json").read_text(encoding="utf-8")):
        if r["set"] == sc and r["results"] == results:
            pools.setdefault(r["id"], {})[r["arm"]] = r
    leads = leads_of(vsrc, m.card_beta(fmt)) if invent in ("pair", "rate") else None
    res = {}
    for kind in ("all", "own" if second else "sealed"):
        g, t = ps.hands_table([rsrc], pl.lit(True) if kind == "all" else c("event").is_in(OWN[second] if second else SEALED), won=not invent)
        share = float(t.filter(c("n") == 1)["x"].mean())
        if invent:
            rng = np.random.default_rng([*seed, 0])
            eff = beta + rng.normal(size=len(beta)) * np.nan_to_num(m.card_se(fmt)) * PP
            name, left = ("rate", "rate_left") if invent == "rate" else ("in_hand", "left")
            extra = {k: v + rng.normal() * math.sqrt(leads[left][k]) - (float(eff[k[0]] - beta[k[0]]) if invent == "rate" else 0.0) for k, v in sorted(leads[name].items())} if leads else {}
            tab = pl.DataFrame([(i, p, float(eff[i]) + extra.get((i, p), 0.0)) for i in range(len(beta)) for p in PAIRS], schema=["card_id", "pair", "e"], orient="row")
            e = t.join(tab, on=["card_id", "pair"], how="left", maintain_order="left")["e"].fill_null(0.0).to_numpy()
            sk = g["skill"].cast(pl.Float64).fill_null(0.55).fill_nan(0.55).to_numpy()
            p = 0.55 + 0.7 * (np.clip(sk, 0.4, 0.75) - 0.55) + np.bincount(t["row"].to_numpy(), (t["x"].to_numpy() - share) * e, len(g)) / (100 * share)
            won = (np.random.default_rng([*seed, 1, len(kind)]).random(len(g)) < np.clip(p, 0.02, 0.98)).astype(float)
        else:
            won = g["won"].to_numpy().astype(float)
        ev = np.unique(g["event"].to_numpy(), return_inverse=True)[1]
        won = won - (np.bincount(ev, won) / np.bincount(ev))[ev]
        e = ps.cell_effects(g, t, won)
        f = 100 * share
        at, at1 = {k: i for i, k in enumerate(e["keys"])}, {int(k): i for i, k in enumerate(e["ids"])}
        mean = {}
        for p in PAIRS:
            ix = [i for i, k in enumerate(e["keys"]) if k[1] == p and e["n"][i] >= ps.MIN_CELL and np.isfinite(e["d"][i]) and np.isfinite(e["d1"][at1[k[0]]])]
            n = e["n"][ix].astype(float)
            mean[p] = float((n * np.array([e["d"][i] - e["d1"][at1[e["keys"][i][0]]] for i in ix])).sum() / n.sum()) * f if len(ix) else 0.0
        known = {}

        def worth(card: int, pair: str):
            """(points per copy, "c"ell / "o"verall / None, position)"""
            k = (card, pair)
            if k not in known:
                i, o = at.get(k), at1.get(card)
                if i is not None and e["n"][i] >= ps.MIN_CELL and np.isfinite(e["d"][i]):
                    known[k] = (float(e["d"][i]) * f - mean[pair], "c", i)
                elif o is not None and np.isfinite(e["d1"][o]):
                    known[k] = (float(e["d1"][o]) * f, "o", o)
                else:
                    known[k] = (float(beta[card]), None, 0)
            return known[k]

        res[kind] = dict(games=len(g), share=share)
        for arm in ARMS_2 if second else ARMS:
            Wc, Wo, per, cells = np.zeros(len(e["d"])), np.zeros(len(e["d1"])), [], [0.0, 0.0]
            for q in pools.values():
                gap = q[arm]["rest"] - q["today"]["rest"]
                for r, s in ((q[arm], 1.0), (q["today"], -1.0)):
                    for card, x in r["w"].items():
                        v, kd, i = worth(int(card), r["pair"])
                        gap += s * x * v
                        if kd:
                            (Wc if kd == "c" else Wo)[i] += s * x / len(pools)
                        cells[kd == "c"] += x
                per.append(gap)
            infl = np.bincount(e["draft"], Wc[e["cell"]] * e["infl"] + Wo[e["one"]] * e["infl1"]) * f
            res[kind][arm] = dict(gain=float(np.mean(per)), se=math.hypot(float(np.sqrt((infl ** 2).sum())), float(np.std(per, ddof=1) / math.sqrt(len(per)))), in_pair=cells[1] / sum(cells),
                                  same_pair=float(np.mean([g_ for g_, q in zip(per, pools.values()) if q[arm]["pair"] == q["today"]["pair"]] or [0.0])))
    return f"{sc}_{results}", res


def _run(a, seed: int) -> dict:
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        return dict(ex.map(_cell, [(a.out, a.homes, s, r, v, a.invent, [seed, i, k], a.kind) for i, s in enumerate(ps.SETS_2 if a.kind else SETS) for k, (r, v) in enumerate(CELLS)]))


def pooled(parts: dict, arm: str, kind: str = "all", sets=SETS, ways=WAYS, z: float = Z) -> list[float]:
    q = [parts[f"{s}_{w}"][kind][arm] for s in sets for w in ways]
    v, se = float(np.mean([x["gain"] for x in q])), math.sqrt(sum(x["se"] ** 2 for x in q)) / len(q)
    return [round(v, 3), round(v - z * se, 3), round(v + z * se, 3)]


def summarise(parts: dict) -> dict:
    res = {}
    for arm in ARMS:
        g, s = pooled(parts, arm), pooled(parts, arm, "sealed", z=1.96)
        per, dirs = {x: pooled(parts, arm, sets=(x,)) for x in SETS}, {w: pooled(parts, arm, ways=(w,)) for w in WAYS}
        verdict, lines = decide(g, {k: v[0] for k, v in per.items()}, {k: v[0] for k, v in dirs.items()}, s)
        res[arm] = dict(verdict=verdict, lines=lines, gain=g, sealed=s, per_set=per, directions=dirs, worth_read_in_pair=round(float(np.mean([parts[f"{x}_{w}"]["all"][arm]["in_pair"] for x in SETS for w in WAYS])), 2),
                        same_pair_only=round(float(np.mean([parts[f"{x}_{w}"]["all"][arm]["same_pair"] for x in SETS for w in WAYS])), 3))
    return res


def summarise_2(parts: dict) -> dict:
    res, sets = {}, ps.SETS_2
    for arm in ARMS_2:
        g, own = pooled(parts, arm, sets=sets), pooled(parts, arm, "own", sets=sets, z=1.96)
        per, dirs = {x: pooled(parts, arm, sets=(x,)) for x in sets}, {w: pooled(parts, arm, sets=sets, ways=(w,)) for w in WAYS}
        verdict, lines = decide(g, {k: v[0] for k, v in per.items()}, {k: v[0] for k, v in dirs.items()}, own, need=5)
        res[arm] = dict(verdict=verdict, lines=lines, gain=g, own_games=own, per_set=per, directions=dirs, same_pair_only=round(float(np.mean([p["all"][arm]["same_pair"] for p in parts.values()])), 3))
    return res


def _pairs(j) -> tuple[str, dict]:
    """Results of the Sealed decks of a half beyond the model of the OTHER half, per color pair, at equal player groups."""
    homes, sc, results, values = j
    import polars as pl

    c, home = pl.col, bc.home_of(Path(homes), sc, values)
    bc.use_home(home)
    from sealed_lab.deck import builder as B

    fmt, m = bc.rf.FMT.get(sc, "bo1"), B.load_model(sc)
    src = bc.home_of(Path(homes), sc, results) / "sets" / sc / "corpus"
    g = pl.read_parquet(src / "games.parquet", columns=["event", "fmt", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play", "main_colors", "won"]).filter(c("event").is_in(SEALED))
    dc = pl.read_parquet(src / "deck_cards.parquet").join(g.select("deck_key").unique(), on="deck_key", how="semi")
    est = {}
    for (k,), d in dc.group_by("deck_key"):
        deck = dict(zip(d["card_id"].to_list(), d["n"].to_list()))
        if sum(deck.values()) in (40, 41):
            est[k] = PP * float(m.logit(deck, fmt)) / 100
    g = g.filter(c("deck_key").is_in(list(est)))
    pair = np.array(["".join(x for x in "WUBRG" if x in (v or "")) for v in g["main_colors"].to_list()])
    group = bc.rf.codes(*(g[k].cast(pl.Utf8).fill_null("?").to_list() for k in ("event", "skill", "n_games_bucket", "on_play")))
    free = lambda v: v - (np.bincount(group, v) / np.bincount(group))[group]  # noqa: E731
    y, x = free(g["won"].to_numpy().astype(float)), free(np.array([est[k] for k in g["deck_key"].to_list()]))
    y = y - x * float(x @ y / (x @ x))
    dr = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1]
    res = {}
    for p in PAIRS:
        w = pair == p
        if w.sum() >= 200:
            q = np.bincount(dr[w], y[w] - y[w].mean())
            res[p] = (float(100 * y[w].mean()), float(100 * math.sqrt((q ** 2).sum()) / w.sum()), int(w.sum()))
    return f"{sc}_{results}", res


def cmd_pairs(a) -> None:
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(_pairs, [(a.homes, s, r, v) for s in SETS for r, v in CELLS]))
    (Path(a.out) / "pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pts = []
    for s in SETS:
        one, two = res[f"{s}_even"], res[f"{s}_odd"]
        both = [p for p in PAIRS if p in one and p in two]
        print(s, {p: (round(one[p][0], 1), round(two[p][0], 1), round(math.hypot(one[p][1], two[p][1]) / 2, 1)) for p in both})
        pts += [(one[p][0], two[p][0], one[p][1], two[p][1]) for p in both]
    q = np.array(pts)
    w = 1 / (q[:, 2] ** 2 + q[:, 3] ** 2)
    print("correlation of the halves", round(float(np.corrcoef(q[:, 0], q[:, 1])[0, 1]), 2), "real spread (points)", round(math.sqrt(max(0.0, float((w * q[:, 0] * q[:, 1]).sum() / w.sum()))), 2), "pairs", len(q))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "run", "worlds", "pairs"))
    ap.add_argument("out")
    ap.add_argument("--homes", required=True)
    ap.add_argument("--invent", choices=("null", "pair", "rate"))
    ap.add_argument("--kind", choices=("draft", "sealed"))
    ap.add_argument("--seed", type=int, default=1228)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    total = summarise_2 if a.kind else summarise
    if a.cmd == "build":
        cmd_build(a)
    elif a.cmd == "pairs":
        cmd_pairs(a)
    elif a.cmd == "worlds":
        assert a.invent
        for i in range(a.n):
            print("world", a.invent, i, {k: (v["verdict"], v["gain"]) for k, v in total(_run(a, a.seed + 100 + i)).items()}, flush=True)
    else:
        parts, name = _run(a, a.seed), tail(a.kind) + tail(a.invent)
        s = total(parts)
        (Path(a.out) / f"pair_builder{name}.json").write_text(json.dumps(dict(result=s, parts=parts), indent=1), encoding="utf-8")
        for k, v in s.items():
            print(k, json.dumps(v))


if __name__ == "__main__":
    main()
