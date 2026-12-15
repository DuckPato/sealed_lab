"""Live pick with a card's mana and curve help added to its value, against today's default order. docs/deck_help/RULE.md

    python scripts/deck_help_sim.py help   SET HALVES OUT HALF                    (OUT/help/SET_HALF.json)
    python scripts/deck_help_sim.py pools  SET HALVES OUT STAGE --exclude ROOT [ROOT ...]        (STAGE = dev or test)
    python scripts/deck_help_sim.py run    SET HALVES OUT STAGE [--jobs 10] [--limit N] [--timing]
    python scripts/deck_help_sim.py games  HALVES OUT                             (rule line 5, the arm chosen by dev)
    python scripts/deck_help_sim.py report OUT STAGE

HALVES = a split-half tree (homes/SET_A, homes/SET_B, fits/). All homes are scratch copies; the 17Lands files are only read.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_split as das  # noqa: E402
import soft_color_sim as scs  # noqa: E402
from land_rank_sim import cluster_ci  # noqa: E402
from pick_versatility_sim import seen_pack  # noqa: E402

SETS, FMT = scs.SETS, scs.FMT
PP = 24.75
BASE = scs.ARMS["P4_N14_quality"]              # Live pick's default order since 0.2.13
ARMS = {"S1": (1.0, False), "S05": (0.5, False), "L1": (1.0, True), "L05": (0.5, True)}      # name -> (weight, lands too)
STAGES = {"dev": dict(drafts=40, seed=1215, starts=(0, 7)), "test": dict(drafts=200, seed=1216, starts=(0, 7, 14))}
N_DECKS, N_SWAPS, SHRINK, SEED = 60, 3, 20, 1215


# ---------------------------------------------------------------- pure parts (unit-tested)
def swap_help(logit, beta, deck: dict[int, int], card: int, other: int) -> float:
    """Points of whole-deck score that `card` adds over `other` in this deck beyond the difference of their card values."""
    alt = dict(deck)
    alt[card] -= 1
    if not alt[card]:
        del alt[card]
    alt[other] = alt.get(other, 0) + 1
    return PP * ((logit(deck) - logit(alt)) - (beta[card] - beta[other]))


def shrink(vals: list[float]) -> float:
    """Mean over decks, pulled to 0 when few decks play the card."""
    return 0.0 if not vals else sum(vals) / len(vals) * len(vals) / (len(vals) + SHRINK)


def arm_help(arm: str | None, is_land: bool, h: float) -> float:
    if arm is None:
        return 0.0
    w, lands = ARMS[arm]
    return w * h if lands or not is_land else 0.0


def decide(pooled, per_set, halves, starts, b_mean, b_sets) -> tuple[str, dict[str, bool]]:
    _, lines = scs.decide(pooled, per_set, halves, starts)
    lines = dict(lines, real_games=b_mean[1] > 0 and sum(v[0] > 0 for v in b_sets.values()) >= 4)
    return ("PASS" if all(lines.values()) else "FAIL"), lines


# ---------------------------------------------------------------- help
def cmd_help(a) -> None:
    import numpy as np
    import polars as pl

    sc, s = a.set.upper(), a.half
    fmt = FMT.get(sc, "bo1")
    das._winit(a.halves, sc, fmt)
    m = das._W[s]["model"]
    home = Path(das._home(a.halves, sc, s)) / "sets" / sc
    cut = json.loads((Path(a.halves) / "fits" / f"{sc}_{s}.json").read_text(encoding="utf-8"))["cut"]
    g = (pl.read_parquet(home / "corpus" / "games.parquet", columns=["deck_key", "draft_time", "main_colors"])
         .filter(pl.col("draft_time").cast(pl.Utf8).str.slice(0, 19) < cut).group_by("deck_key").agg(pl.col("main_colors").first()))
    mains = dict(g.iter_rows())
    dc = pl.read_parquet(home / "corpus" / "deck_cards.parquet").filter(pl.col("n") > 0).join(g.select("deck_key"), on="deck_key", how="semi")
    size = dc.group_by("deck_key").agg(pl.col("n").sum().alias("t")).filter(pl.col("t") == 40)
    dc = dc.join(size.select("deck_key"), on="deck_key", how="semi")
    cards = m.cards.select("card_id", "name", "colors", "is_land", "is_basic").sort("card_id").to_dicts()
    land = {c["card_id"]: bool(c["is_land"]) for c in cards}
    basic = {c["card_id"]: bool(c["is_basic"]) for c in cards}
    by_card = {k[0]: sorted(v["deck_key"].to_list()) for k, v in dc.select("card_id", "deck_key").partition_by("card_id", as_dict=True).items()}
    rng = np.random.default_rng(SEED)
    pick: dict[int, list] = {}
    for c in cards:
        i = c["card_id"]
        if basic[i]:
            continue
        need = {x for x in str(c["colors"] or "") if x in scs.COLORS}
        ks = [k for k in by_card.get(i, []) if need <= set(mains[k] or "")]
        pick[i] = [ks[j] for j in rng.permutation(len(ks))[:N_DECKS]]
    used = {k for v in pick.values() for k in v}
    decks: dict = {}
    for k, i, n in dc.filter(pl.col("deck_key").is_in(list(used))).sort("deck_key", "card_id").select("deck_key", "card_id", "n").iter_rows():
        decks.setdefault(k, {})[int(i)] = int(n)
    beta = m.card_beta(fmt).astype(float)
    full: dict = {}
    out, t0 = {}, time.time()
    for n_done, c in enumerate(cards):
        i = c["card_id"]
        if i not in pick:
            continue
        vals = []
        for k in pick[i]:
            d = decks[k]
            if k not in full:
                full[k] = m.logit(d, fmt)
            lg = lambda x, k=k, d=d: full[k] if x is d else m.logit(x, fmt)  # noqa: E731
            if land[i]:
                pool = [x for x in d if basic[x]]
                p = np.array([d[x] for x in pool], float)
            else:
                pool = [x for x in d if not land[x] and x != i]
                p = np.array([d[x] for x in pool], float)
            if not pool:
                continue
            o = rng.choice(pool, N_SWAPS, p=p / p.sum())
            vals.append(sum(swap_help(lg, beta, d, i, int(x)) for x in o) / N_SWAPS)
        sd = float(np.std(vals)) if vals else 0.0
        out[i] = dict(name=c["name"], help=round(float(shrink(vals)), 4), n=len(vals), sd=round(sd, 4), value=round(float(beta[i]) * PP, 4), is_land=land[i])
        if n_done % 50 == 0:
            print(f"{sc}_{s} {n_done}/{len(cards)} {time.time() - t0:.0f}s", flush=True)
    p = Path(a.out) / "help" / f"{sc}_{s}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(set=sc, half=s, fmt=fmt, cut=cut, cards=out), indent=0), encoding="utf-8")
    print(f"{sc}_{s} done: {len(out)} cards, {len(decks)} decks, {time.time() - t0:.0f}s")


def load_help(out: str, sc: str, s: str) -> dict[int, dict]:
    d = json.loads((Path(out) / "help" / f"{sc}_{s}.json").read_text(encoding="utf-8"))["cards"]
    return {int(k): v for k, v in d.items()}


# ---------------------------------------------------------------- the simulated drafts
def _winit(halves: str, sc: str, out: str) -> None:
    from sealed_lab import live_pick as lp

    das._winit(halves, sc, FMT.get(sc, "bo1"))
    for s in ("A", "B"):
        scs._C[s] = scs._cards(lp, das._W[s]["rows"], das._W[s]["shift"])
        h = load_help(out, sc, s)
        for c in scs._C[s].values():
            c["help"] = h.get(int(c["row"]["card_id"]), {}).get("help", 0.0)


def choose(s: str, arm: str | None, pack: list[str], taken: list[str]) -> str:
    """The top card of today's default order (arm None), or of the same order with the card's help added."""
    from sealed_lab import live_pick as lp

    cards, floor = scs._C[s], das._W[s]["shift"]
    top = scs.top_colors([cards[x] for x in taken if x in cards], BASE[1], floor)
    known = [x for x in dict.fromkeys(pack) if x in cards and not lp.is_basic_land(cards[x]["row"], x)]
    if not known:
        return pack[0]

    def key(x):
        c, fit = cards[x], scs._fit(s, x, top)
        v = None if c["value"] is None else c["value"] + arm_help(arm, c["is_land"], c["help"])
        return scs.score(BASE, fit, v, len(taken), floor), fit, [-ord(ch) for ch in x]

    return max(known, key=key)


def draft(s: str, arm: str | None, picks: list[dict], start: int) -> list[str]:
    real = {q["k"]: q["pick"] for q in picks}
    mine = {k: v for k, v in real.items() if k < start}
    for q in picks:
        k = q["k"]
        if k in mine:
            continue
        pack = seen_pack([nm for nm, c in q["pack"].items() for _ in range(c)], k, real, mine)
        if pack:
            mine[k] = choose(s, arm, pack, [mine[i] for i in sorted(mine)])
    return [mine[i] for i in sorted(mine)]


def _one(job: dict) -> dict:
    t0 = time.time()
    fmt, res, built = das._W["fmt"], {}, {}

    def value(s, o, cards):
        key = (s, tuple(sorted(cards)))
        if key not in built:
            d = das._build(s, das._ids({x: cards.count(x) for x in set(cards)}))
            dd = None if d is None else das._deck_dict(d)
            built[key] = None if dd is None else (das._W[s]["model"].evaluate(dd, fmt).game_wr, das._W[o]["model"].evaluate(dd, fmt).game_wr, d.colors)
        return built[key]

    for s, o in (("A", "B"), ("B", "A")):
        for k0 in job["starts"]:
            base = value(s, o, draft(s, None, job["picks"], k0))
            for name in job["arms"]:
                v = value(s, o, draft(s, name, job["picks"], k0))
                if base is not None and v is not None:
                    res[f"{s}|{k0}|{name}"] = [round((v[1] - base[1]) * 100, 4), round((v[0] - base[0]) * 100, 4), v[2], base[2]]
    agree = {}
    for name in [None, *job["arms"]]:
        hit = [choose("A", name, [nm for nm, c in q["pack"].items() for _ in range(c)],
                      [p["pick"] for p in job["picks"] if p["k"] < q["k"]]) == q["pick"] for q in job["picks"]]
        agree[name or "today"] = [sum(hit), len(hit)]
    return dict(draft=job["draft"], draft_time=job["draft_time"], res=res, agree=agree, seconds=round(time.time() - t0, 1))


def cmd_pools(a) -> None:
    sc = a.set.upper()
    old = {d["draft"] for r in a.exclude for d in json.loads((Path(r) / sc / "pools.json").read_text(encoding="utf-8"))["drafts"]}
    want, root = STAGES[a.stage]["drafts"], Path(a.out) / a.stage
    das.cmd_pools(argparse.Namespace(set=sc, halves=a.halves, out=str(root), drafts=want + len(old), seed=STAGES[a.stage]["seed"]))
    p = root / sc / "pools.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["drafts"] = [j for j in d["drafts"] if j["draft"] not in old][:want]
    p.write_text(json.dumps(d), encoding="utf-8")
    print(f"{sc} {a.stage}: {len(d['drafts'])} drafts kept, {len(old)} used before and left out")


def chosen_arm(out: str) -> str:
    arm = json.loads((Path(out) / "dev" / "result.json").read_text(encoding="utf-8"))["chosen"]
    if arm is None:
        raise SystemExit("the dev stage chose no arm: nothing to test")
    return arm


def cmd_run(a) -> None:
    sc = a.set.upper()
    out = Path(a.out) / a.stage / sc
    arms = list(ARMS) if a.stage == "dev" else [chosen_arm(a.out)]
    rp = out / ("timing.jsonl" if a.timing else "rows.jsonl")
    done = {json.loads(x)["draft"] for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()} if rp.exists() and not a.timing else set()
    jobs = [dict(j, arms=arms, starts=STAGES[a.stage]["starts"]) for j in json.loads((out / "pools.json").read_text(encoding="utf-8"))["drafts"]
            if j["draft"] not in done][: a.limit or None]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, sc, a.out)) as ex:
        for n, r in enumerate(ex.map(_one, jobs), start=1):
            if a.timing:        # no outcome numbers in timing runs
                r = dict(draft=r["draft"], seconds=r["seconds"], n=len(r["res"]))
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{sc} {a.stage} {n}/{len(jobs)} {time.time() - t0:.0f}s ({r['seconds']}s)", flush=True)


# ---------------------------------------------------------------- rule line 5: real games
def fit_games(won, V, H, groups: list, cluster):
    """OLS of won (points) on V, H and group dummies; returns ((a, se), (b, se)), standard errors by cluster."""
    import numpy as np

    X = [np.asarray(V, float), np.asarray(H, float), np.ones(len(won))]
    for g in groups:
        _, ix = np.unique(np.asarray(g), return_inverse=True)
        X += [(ix == j).astype(float) for j in range(1, ix.max() + 1)]
    X = np.column_stack(X)
    y = np.asarray(won, float) * 100
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ (X.T @ y)
    e = y - X @ b
    _, cl = np.unique(np.asarray(cluster), return_inverse=True)
    M = np.zeros((cl.max() + 1, X.shape[1]))
    np.add.at(M, cl, X * e[:, None])
    cov = inv @ (M.T @ M) @ inv
    return (float(b[0]), float(cov[0, 0] ** 0.5)), (float(b[1]), float(cov[1, 1] ** 0.5))


def cmd_games(a) -> None:
    import polars as pl

    arm = chosen_arm(a.out)
    res = {}
    for sc in SETS:
        home = Path(das._home(a.halves, sc, "A")) / "sets" / sc / "corpus"
        cut = json.loads((Path(a.halves) / "fits" / f"{sc}_A.json").read_text(encoding="utf-8"))["cut"]
        h = [load_help(a.out, sc, s) for s in ("A", "B")]
        tab = pl.DataFrame([dict(card_id=i, v=(c["value"] + h[1][i]["value"]) / 2,
                                 h=(arm_help(arm, c["is_land"], c["help"]) + arm_help(arm, c["is_land"], h[1][i]["help"])) / 2 / ARMS[arm][0])
                            for i, c in h[0].items()], schema_overrides={"card_id": pl.Int64})
        g = pl.read_parquet(home / "games.parquet", columns=["event", "deck_key", "draft_id", "draft_time", "won", "skill", "n_games_bucket", "main_colors"])
        g = g.filter((pl.col("event") == "PremierDraft") & (pl.col("draft_time").cast(pl.Utf8).str.slice(0, 19) >= cut))
        dc = pl.read_parquet(home / "deck_cards.parquet").filter(pl.col("n") > 0).join(g.select(pl.col("deck_key").unique()), on="deck_key", how="semi")
        dk = (dc.with_columns(pl.col("card_id").cast(pl.Int64)).join(tab, on="card_id")
              .group_by("deck_key").agg((pl.col("n") * pl.col("v")).sum().alias("V"), (pl.col("n") * pl.col("h")).sum().alias("H")))
        g = g.join(dk, on="deck_key").with_columns(pl.col("skill").round(2).cast(pl.Utf8).fill_null("?"), pl.col("n_games_bucket").cast(pl.Utf8).fill_null("?"),
                                                   pl.col("main_colors").fill_null("?"))
        A, B = fit_games(g["won"].to_numpy(), g["V"].to_numpy(), g["H"].to_numpy(), [g["skill"].to_list(), g["n_games_bucket"].to_list(),
                         g["main_colors"].to_list()], g["draft_id"].to_list())
        ci = lambda t: (t[0], t[0] - 1.96 * t[1], t[0] + 1.96 * t[1])  # noqa: E731
        res[sc] = dict(games=g.height, drafts=g["draft_id"].n_unique(), a=ci(A), b=ci(B), b_se=B[1], a_se=A[1], sd_V=float(g["V"].std()), sd_H=float(g["H"].std()))
        print(sc, json.dumps(res[sc]), flush=True)
    for k in ("a", "b"):
        m, se = sum(res[sc][k][0] for sc in SETS) / len(SETS), sum(res[sc][k + "_se"] ** 2 for sc in SETS) ** 0.5 / len(SETS)
        res["mean_" + k] = (m, m - 1.96 * se, m + 1.96 * se)
    (Path(a.out) / "games.json").write_text(json.dumps(dict(arm=arm, **res), indent=1), encoding="utf-8")
    print("mean a", res["mean_a"], "mean b", res["mean_b"])


# ---------------------------------------------------------------- the report
def cmd_report(a) -> None:
    root = Path(a.out) / a.stage
    flat, agree = [], {}
    for sc in SETS:
        ds = [json.loads(x) for x in (root / sc / "rows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(ds) == STAGES[a.stage]["drafts"], (sc, len(ds))
        mid = sorted(d["draft_time"] for d in ds)[len(ds) // 2]
        for d in ds:
            for k, v in d["res"].items():
                s, k0, arm = k.split("|")
                flat.append(dict(sc=sc, key=f"{sc}:{d['draft']}", half="later" if d["draft_time"] >= mid else "earlier", start=int(k0), arm=arm,
                                 out=v[0], inn=v[1], colors=v[2], base=v[3]))
            for k, (h, n) in d["agree"].items():
                t = agree.setdefault(k, [0, 0])
                t[0] += h
                t[1] += n

    def ci(where, key="out"):
        g: dict[str, list[float]] = {}
        for r in flat:
            if where(r):
                g.setdefault(r["key"], []).append(r[key])
        return cluster_ci(g, level=0.95)

    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    ag = lambda k: f"{agree[k][0] / agree[k][1]:.1%}"  # noqa: E731
    starts, n_dr = STAGES[a.stage]["starts"], len({r["key"] for r in flat})
    if a.stage == "dev":
        arms = {x: ci(lambda r, x=x: r["arm"] == x) for x in ARMS}
        best = max(arms, key=lambda x: arms[x][0])
        chosen = best if arms[best][0] > 0 else None
        md = ["# Stage 1: choosing the arm", "", f"{n_dr} drafts. Gap = the arm's final deck minus today's Live pick's, scored by the half model that",
              "did not choose (pp of game win rate, 95% intervals). These numbers only choose the arm; they decide nothing.", "",
              f"**Chosen: {chosen or 'none (no arm above 0)'}**", "", "| arm | gap | " + " | ".join(f"from pick {k + 1}" for k in starts) + " | same pick as the drafter |",
              "|---|---:|" + "---:|" * (len(starts) + 1)]
        for x in sorted(arms, key=lambda x: -arms[x][0]):
            md.append(f"| {x} | {f(arms[x])} | " + " | ".join(f"{ci(lambda r, x=x, k=k: r['arm'] == x and r['start'] == k)[0]:+.3f}" for k in starts) + f" | {ag(x)} |")
        md += ["| today | | " + " | ".join("" for _ in starts) + f" | {ag('today')} |"]
        out = dict(chosen=chosen, arms=arms)
    else:
        arm = flat[0]["arm"]
        gm = json.loads((Path(a.out) / "games.json").read_text(encoding="utf-8"))
        assert gm["arm"] == arm
        b_sets = {sc: gm[sc]["b"] for sc in SETS}
        pooled = ci(lambda r: True)
        per_set = {sc: ci(lambda r, sc=sc: r["sc"] == sc) for sc in SETS}
        halves = {h: ci(lambda r, h=h: r["half"] == h) for h in ("earlier", "later")}
        st = {k: ci(lambda r, k=k: r["start"] == k) for k in starts}
        verdict, lines = decide(pooled, per_set, halves, st, gm["mean_b"], b_sets)
        ok = lambda x: "pass" if lines[x] else "fail"  # noqa: E731
        md = [f"# Result: {arm} (card help added to the value) against today's Live pick order", "", f"**Verdict: {verdict}**", "",
              f"{n_dr} drafts. Gap = the arm's final deck minus today's, scored by the half model that did not choose (pp of game win rate,",
              "95% intervals, bootstrap over drafts).", "", "| line | needs | result | |", "|---|---|---|---|",
              f"| 1 gain | pooled low > 0 | {f(pooled)} | {ok('gain')} |",
              f"| 2 consistent | > 0 in >= 4 of 5 sets | {sum(v[0] > 0 for v in per_set.values())} of 5 | {ok('consistent')} |",
              "| 3 confirmed | > 0 in both time halves | " + ", ".join(f"{h} {f(v)}" for h, v in halves.items()) + f" | {ok('confirmed')} |",
              "| 4 no start worse | no start's high < 0 | " + ", ".join(f"pick {k + 1}: {f(v)}" for k, v in st.items()) + f" | {ok('no_start_worse')} |",
              f"| 5 real games | mean b low > 0, b > 0 in >= 4 of 5 sets | {f(gm['mean_b'])}, {sum(v[0] > 0 for v in b_sets.values())} of 5 | {ok('real_games')} |", "",
              "| set | gap | real games: one point of value (a) | one point of help (b) | games |", "|---|---:|---:|---:|---:|",
              *[f"| {sc} | {f(v)} | {f(gm[sc]['a'])} | {f(gm[sc]['b'])} | {gm[sc]['games']:,} |" for sc, v in per_set.items()], "",
              f"Same pick as the drafter: today {ag('today')}, {arm} {ag(arm)}.", "",
              f"Final deck in other colors than today's: {sum(r['colors'] != r['base'] for r in flat) / len(flat):.0%}.", "",
              f"Scored by the half model that chose (optimistic): {f(ci(lambda r: True, 'inn'))}."]
        out = dict(arm=arm, verdict=verdict, lines=lines, pooled=pooled, per_set=per_set, halves=halves, starts=st, games=gm, agree=agree)
    (root / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (root / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("help", "pools", "run"):
        s = sub.add_parser(name)
        for x in ("set", "halves", "out"):
            s.add_argument(x)
        if name == "help":
            s.add_argument("half", choices=("A", "B"))
            continue
        s.add_argument("stage", choices=list(STAGES))
        if name == "pools":
            s.add_argument("--exclude", nargs="+", required=True)
        else:
            s.add_argument("--jobs", type=int, default=10)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument("--timing", action="store_true")
    s = sub.add_parser("games")
    s.add_argument("halves")
    s.add_argument("out")
    s = sub.add_parser("report")
    s.add_argument("out")
    s.add_argument("stage", choices=list(STAGES))
    a = ap.parse_args()
    {"help": cmd_help, "pools": cmd_pools, "run": cmd_run, "games": cmd_games, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
