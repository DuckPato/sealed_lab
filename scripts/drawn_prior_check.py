"""Today's card values against the same values with the win rate when drawn as a starting point. docs/drawn_prior/RULE.md

    python scripts/drawn_prior_check.py fit    SET PART ARM SRC FIRST OUT [--jobs N]   (PART = even, odd, early or all; ARM = plain or drawn)
    python scripts/drawn_prior_check.py choose SET PART FIRST OUT                      (what each order takes from the real packs)
    python scripts/drawn_prior_check.py run    SET FIRST OUT [--boot 2000] [--invent null|model]
    python scripts/drawn_prior_check.py report SET OUT [--invent null|model]           (OUT/result*.json, printed as text)

FIRST = output folder of `real_first_picks.py extract`, OUT also holds the picks of `draft_values_picks.py picks`; SRC = a byte copy of the
app's data folder. Every fit has its own home with only the games of its part. In the reused pick analysis "S" = plain and "D" = drawn.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_values_picks as dv  # noqa: E402
import real_first_picks as rf  # noqa: E402

GAMMA = 0.25                 # share of a card's drawn-win-rate lead used as the prior mean of its value (RULE.md)
SMOOTH = 200                 # games added at a lead of 0
P_VAR = 0.247                # win probability -> logit near 55%
MIN_GAIN = 1e-4              # the app's own minimum gain, log loss per game
ARMS = ("plain", "drawn")
PARTS = (("even", "odd"), ("odd", "even"), ("late", "early"))     # (results, values)
SEALED = ("Sealed", "TradSealed")
OTHER_DRAFT = ("TradDraft", "ContenderDraft")


# ---------------------------------------------------------------- pure parts (unit-tested)
def drawn_lead(n: np.ndarray, s: np.ndarray, land: np.ndarray, smooth: float = SMOOTH) -> np.ndarray:
    """Per card: mean result (against players alike) of the games it was drawn in, minus the average card's; shrunk; lands 0.
    `n` = games drawn in, `s` = sum of the results."""
    ok = ~land & (n > 0)
    mean = s[ok].sum() / n[ok].sum()
    return np.where(ok, (s - mean * n) / (n + smooth), 0.0)


def game_gain(r: np.ndarray, a: np.ndarray, b: np.ndarray, group: np.ndarray, cluster: np.ndarray) -> dict:
    """How much better `b` than `a` explains results `r` (0/1) inside player groups; each has one scale fitted here.
    Log loss per game, x 1e-4: (gain, standard error by cluster), and what `a` alone explains."""
    def centre(x):
        m = np.bincount(group, x) / np.bincount(group)
        return x - m[group]

    y, a, b = centre(r.astype(float)), centre(a), centre(b)
    loss = lambda x: (y - x * (x @ y) / (x @ x)) ** 2 / (2 * P_VAR)  # noqa: E731
    d = (loss(a) - loss(b)) * 1e4
    _, k = np.unique(cluster, return_inverse=True)
    q = np.bincount(k, d - d.mean())
    return dict(gain=float(d.mean()), se=float(np.sqrt((q ** 2).sum()) / len(d)), base=float(((y ** 2) / (2 * P_VAR) * 1e4 - loss(a) * 1e4).mean()),
                scale_a=float(a @ y / (a @ a)), scale_b=float(b @ y / (b @ b)), games=int(len(d)))


def decide(game: tuple, ways: list[float], picks: tuple) -> tuple[str, dict[str, bool]]:
    """`game` and `picks` = (value, low, high)."""
    lines = dict(gain=game[1] > 0, size=game[0] >= MIN_GAIN * 1e4, both_ways=all(v > 0 for v in ways), picks=picks[2] >= 0)
    return ("PASS" if all(lines.values()) else "FAIL"), lines


# ---------------------------------------------------------------- the prior inside the app's own fit
class Leads:
    """The drawn leads of one draft stage, from any subset of its games (so that cross-validation never scores games the lead has seen)."""

    def __init__(self, won, group, game, card, land):
        self.won, self.group, self.game, self.card, self.land = won.astype(float), group, game, card, land

    def lead(self, use: np.ndarray | None = None) -> np.ndarray:
        use = np.ones(len(self.won), bool) if use is None else use
        k = int(self.group.max()) + 1
        mean = np.bincount(self.group[use], self.won[use], k) / np.maximum(np.bincount(self.group[use], minlength=k), 1)
        r, m = self.won - mean[self.group], use[self.game]
        c = self.card[m]
        return drawn_lead(np.bincount(c, minlength=len(self.land)).astype(float), np.bincount(c, r[self.game[m]], len(self.land)), self.land)


def install_prior(corpus: Path) -> list[dict]:
    """From here on every draft stage the app fits starts from GAMMA x the drawn lead, taken from that stage's own games only; in its
    cross-validation, from the games outside the fold that is scored."""
    import polars as pl

    from sealed_lab.model import cardvalue, glm

    cards = pl.read_parquet(corpus / "cards.parquet").sort("card_id")
    nb = cards.filter(~pl.col("is_basic")).with_row_index("col")
    hands = (pl.read_parquet(corpus / "hands.parquet").filter((pl.col("opening") + pl.col("drawn")) > 0)
             .join(nb.select("card_id", "col"), on="card_id").select("game_key", "col"))
    land = nb["is_land"].to_numpy().astype(bool)
    plain, setup, log, known = cardvalue.run_chain, cardvalue._cv_setup, [], {}

    def leads_of(st) -> Leads:
        g = st.games.select("game_key", "event", "skill", "on_play", "won").with_row_index("row")
        h = hands.join(g.select("game_key", "row"), on="game_key")
        group = rf.codes(*(g[c].cast(pl.Utf8).fill_null("?").to_list() for c in ("event", "skill", "on_play")))
        return Leads(g["won"].cast(pl.Float64).to_numpy(), group, h["row"].to_numpy(), h["col"].to_numpy(), land)

    def run_chain(stages, n_card, *a, **k):
        st = stages.get("draft")
        if st is None:
            return plain(stages, n_card, *a, **k)
        assert n_card == nb.height and k.get("draft_prior") is None
        q = known[id(st)] = leads_of(st)
        lead = q.lead()
        k["draft_prior"] = GAMMA * lead / P_VAR
        fits = plain(stages, n_card, *a, **k)
        del known[id(st)]
        log.append(dict(games=st.n_games, sd=float(np.std(lead)), sigma={n: float(f.sigma) for n, f in fits.items()}))
        return fits

    def cv_setup(stage, prior_deck, scheme, tmpdir, seed, has_prior, fold_prior_fn=None):
        path, folds, extra, pm_of, fp = setup(stage, prior_deck, scheme, tmpdir, seed, has_prior, fold_prior_fn)
        q = known.get(id(stage))
        if q is None:
            return path, folds, extra, pm_of, fp
        assert scheme != "forward"
        fold, means = glm._get_problem(path)[1]["fold"], {}
        assert len(fold) == len(q.won)
        for f in folds:
            d = np.array(prior_deck, float)
            d[:len(land)] = GAMMA * q.lead(fold != f) / P_VAR
            means[f] = cardvalue.prior_vector(stage.prob.k, d)
        return path, folds, extra, means.__getitem__, fp

    cardvalue.run_chain, cardvalue._cv_setup = run_chain, cv_setup
    return log


def _home(out: Path, sc: str, part: str, arm: str) -> Path:
    return out / ("homes" if arm == "plain" else "homes_drawn") / f"{sc}_{part}"


def cmd_fit(a) -> None:
    import polars as pl

    sc, src, first, out = a.set.upper(), Path(a.src).resolve() / "sets" / a.set.upper(), Path(a.first).resolve(), Path(a.out).resolve()
    home = _home(out, sc, a.part, a.arm)
    if home.exists():
        shutil.rmtree(home)
    dst = home / "sets" / sc
    if a.part == "all":
        shutil.copytree(src / "corpus", dst / "corpus", ignore=shutil.ignore_patterns("_shards"))
    else:
        rf.cut_corpus(src / "corpus", dst / "corpus", a.part, rf._median_day(first, sc))
    shutil.copytree(src / "cache", dst / "cache", ignore=shutil.ignore_patterns("vcache*", "validation*"))
    dv._use_home(home)
    from sealed_lab import deck_help, live_pick as lp
    from sealed_lab.model import pipeline
    from sealed_lab.model.artifact import SetModel

    log = install_prior(dst / "corpus") if a.arm == "drawn" else []
    t0, fmt = time.time(), rf.FMT.get(sc, "bo1")
    meta = pipeline.calculate(sc, progress=lambda f, m: None, n_jobs=a.jobs, **dict(rf.MODEL_OPTS, **pipeline.QUICK_OPTIONS, quick=True))
    model = SetModel.load(sc)
    hp = deck_help.compute_formats(model, dst / "corpus", [fmt], n_jobs=a.jobs)[fmt]
    rows = lp._load_model_rows(sc, fmt)[1]
    front = {r["card_id"]: r["front_name"] for r in model.cards.iter_rows(named=True)}
    for r in rows:
        r.update(front=front.get(r["card_id"]) or r["name"], help=hp.get(r["card_id"], {}).get("help", 0.0))
    (out / "numbers").mkdir(parents=True, exist_ok=True)
    (out / "numbers" / f"{sc}_{a.part}_{a.arm}.json").write_text(json.dumps(dict(
        rows=rows, fmt=fmt, floor=lp.land_rank_shift_pp(sc, fmt), seconds=round(time.time() - t0), prior=log,
        sigma={k: v.get("sigma") for k, v in meta["stages"].items()}, applied=sorted(k for k, v in meta.items() if isinstance(v, dict) and v.get("applied")))), encoding="utf-8")
    print(f"{sc} {a.part} {a.arm}: {time.time() - t0:.0f}s, sigma {({k: round(v.get('sigma') or 0, 4) for k, v in meta['stages'].items()})}, prior used in {len(log)} fits", flush=True)


def _load(out: Path, sc: str, part: str) -> dict[str, dict]:
    return {arm: json.loads((out / "numbers" / f"{sc}_{part}_{arm}.json").read_text(encoding="utf-8")) for arm in ARMS}


def cmd_choose(a) -> None:
    import polars as pl

    sc, part, first, out = a.set.upper(), a.part, Path(a.first).resolve(), Path(a.out).resolve()
    dv._use_home(_home(out, sc, part, "plain"))
    from sealed_lab import live_pick as lp

    f = _load(out, sc, part)
    num = {r["card_id"]: dict(front=r["front"], h_s=r["help"]) for r in f["plain"]["rows"]}
    for r in f["drawn"]["rows"]:
        num[r["card_id"]]["h_d"] = r["help"]
    pp = lambda v: None if v is None else v * lp.PP_SCALE  # noqa: E731
    pl.DataFrame([dict(card_id=r["card_id"], name=r["name"], front=r["front"], is_land=r["is_land"], is_basic=r["is_basic"], v_s=pp(r["beta"]), v_d=pp(q["beta"]),
                       h_s=r["help"], h_d=q["help"]) for r, q in zip(f["plain"]["rows"], f["drawn"]["rows"], strict=True)],
                 infer_schema_length=None).write_parquet(out / "numbers" / f"{sc}_{part}.parquet")
    order = {k: dv.Order(lp, f[arm]["rows"], num, h, f[arm]["floor"]) for k, arm, h in (("S", "plain", "h_s"), ("D", "drawn", "h_d"))}
    other = {"even": "odd", "odd": "even", "early": "late"}[part]
    p = (pl.read_parquet(out / "data" / f"{sc}_picks.parquet").join(dv._drafts(first, sc, other)[0].select("draft_id"), on="draft_id", how="semi")
         .sort("draft_id", "pick_no"))
    res, cur, made, checked = [], None, [], 0
    for d, n, taken, pack in p.iter_rows():
        if d != cur:
            cur, made = d, []
        pk = pack.split("|")
        if len(made) == n:
            got = {k: o.take(pk, made) for k, o in order.items()}
            res.append((d, n, taken, got["D"], got["S"], order["D"].take_plain(pk), order["S"].take_plain(pk)))
            if len(res) % 5003 == 5:                          # the app's own function must take the same card
                for k, arm in (("S", "plain"), ("D", "drawn")):
                    o = order[k]
                    top = lp.rank_pack_from_rows(sc, f[arm]["rows"], pk, list(made), fmt=f[arm]["fmt"], sort="color_penalty", safest_first=False, land_shift_pp=lp.LAND_SHIFT_SCALE * o.floor,
                                                 floor_pp=o.floor, help_pp={i: r["h_" + k.lower()] for i, r in num.items()})["cards"][0]["name"]
                    assert o.rows[got[k]]["name"] == top, (k, pk, made, got[k], top)
                    checked += 1
        made.append(taken)
    df = pl.DataFrame(res, schema=["draft_id", "pick_no", "taken", *dv.ORDERS], orient="row")
    df.write_parquet(out / "data" / f"{sc}_{part}_choices.parquet")
    print(f"{sc}, values of {part}: {df['draft_id'].n_unique()} drafts, {checked} choices checked against the app; same card {float((df['D'] == df['S']).mean()):.1%}", flush=True)


# ---------------------------------------------------------------- real games of the other part
def games(first: Path, out: Path, sc: str, results: str, values: str, invent: str | None, seed) -> dict:
    """Paired gain of the drawn values over the plain ones for decks of the part `results`, by kind of event."""
    import polars as pl

    src = _home(out, sc, results if results != "late" else "all", "plain") / "sets" / sc / "corpus"
    seen = set(pl.read_parquet(_home(out, sc, values, "plain") / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique().to_list())
    g = pl.read_parquet(src / "games.parquet", columns=["event", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play"] + ([] if invent else ["won"]))
    if results == "late":
        g = g.filter(~pl.col("draft_id").is_in(list(seen)))
    assert not seen & set(g["draft_id"].unique().to_list()), "a draft is in both parts"
    dc = pl.read_parquet(src / "deck_cards.parquet").with_columns(pl.col("card_id").cast(pl.Int64), pl.col("n").cast(pl.Int64))

    def sums(part):
        t = pl.read_parquet(out / "numbers" / f"{sc}_{part}.parquet").filter(~pl.col("is_basic")).with_columns(pl.col("card_id").cast(pl.Int64), pl.col("v_s", "v_d").fill_null(0.0))
        t = dc.join(t, on="card_id").group_by("deck_key").agg((pl.col("n") * (pl.col("v_s") + pl.col("h_s"))).sum().alias("S"), (pl.col("n") * (pl.col("v_d") + pl.col("h_d"))).sum().alias("D"))
        t = g.select("deck_key").join(t, on="deck_key", how="left", maintain_order="left")
        assert t["S"].null_count() == 0
        return t["S"].to_numpy(), t["D"].to_numpy()

    S, D = sums(values)
    if invent:
        push = 0.0
        if invent == "model" and results != "late":
            u = sums(results)[1]
            push = (u - u.mean()) / 100
        won = (np.random.default_rng(seed).random(len(g)) < np.clip(dv.base_chance(g["skill"].cast(pl.Float64).to_numpy()) + push, 0.02, 0.98)).astype(float)
    else:
        won = g["won"].to_numpy().astype(float)
    group = rf.codes(*(g[c].cast(pl.Utf8).fill_null("?").to_list() for c in ("event", "skill", "n_games_bucket", "on_play")))
    ev, did, res = g["event"].to_numpy(), g["draft_id"].to_numpy(), {}
    for name, events in (("premier", ("PremierDraft",)), ("other_draft", OTHER_DRAFT), ("sealed", SEALED)):
        m = np.isin(ev, events)
        if m.sum() > 1000:
            res[name] = game_gain(won[m], S[m], D[m], np.unique(group[m], return_inverse=True)[1], did[m])
    return res


def _job(j) -> tuple[str, dict]:
    sc, first, out, results, values, boot, invent, seed = j
    dv._home = lambda o, s, p: _home(o, s, p, "plain")           # where the reused loader looks for the part's games
    r = dv.analyse(dv.load_picks(Path(first), Path(out), sc, results, values, invent, [*seed, 1]), boot, [*seed, 2], boot_skill=0)
    r["games"] = games(Path(first), Path(out), sc, results, values, invent, [*seed, 3])
    return results, r


def cmd_run(a) -> None:
    jobs = [(a.set.upper(), a.first, a.out, res, val, a.boot, a.invent, [a.seed, j]) for j, (res, val) in enumerate(PARTS)]
    with cf.ProcessPoolExecutor(3) as ex:
        parts = dict(ex.map(_job, jobs))
    (Path(a.out) / f"parts_{a.set.upper()}{'_' + a.invent if a.invent else ''}.json").write_text(json.dumps(parts), encoding="utf-8")


# ---------------------------------------------------------------- report
def summarise(parts: dict) -> dict:
    ways = ("even", "odd")

    def pick_sum(x, ref, ps, picks=range(dv.N_PICKS)):
        v = np.mean([sum(parts[p]["point"][f"gap|{k}|{x}"] - parts[p]["point"][f"gap|{k}|{ref}"] for k in picks) for p in ps])
        d = np.mean([sum(np.array(parts[p]["draws"][f"gap|{k}|{x}"]) - np.array(parts[p]["draws"][f"gap|{k}|{ref}"]) for k in picks) for p in ps], axis=0)
        return [float(v), *rf.interval(d, 0.95)]

    def game_mean(kind, ps):
        q = [parts[p]["games"][kind] for p in ps if kind in parts[p]["games"]]
        v, se = np.mean([x["gain"] for x in q]), np.sqrt(sum(x["se"] ** 2 for x in q)) / len(q)
        return [float(v), float(v - 1.96 * se), float(v + 1.96 * se)]

    g, p = game_mean("premier", ways), pick_sum("D", "S", ways)
    verdict, lines = decide(tuple(g), [parts[w]["games"]["premier"]["gain"] for w in ways], tuple(p))
    return dict(verdict=verdict, lines=lines, premier=g, premier_ways={w: parts[w]["games"]["premier"] for w in ways}, picks=p, picks_ways={w: pick_sum("D", "S", (w,)) for w in ways},
                per_pick=[pick_sum("D", "S", ways, (k,)) for k in range(dv.N_PICKS)], other_draft=game_mean("other_draft", ways), sealed=game_mean("sealed", ways),
                late=dict(premier=game_mean("premier", ("late",)), picks=pick_sum("D", "S", ("late",))), against_drafters=dict(drawn=pick_sum("D", "drafters", ways), plain=pick_sum("S", "drafters", ways)),
                same_card=float(np.mean([parts[w]["agree"][f"{k}|D|S"] for w in ways for k in range(dv.N_PICKS)])), drafts={k: r["n"] for k, r in parts.items()}, cards={k: r["cards"] for k, r in parts.items()})


def cmd_report(a) -> None:
    tail = f"{a.set.upper()}{'_' + a.invent if a.invent else ''}"
    s = summarise(json.loads((Path(a.out) / f"parts_{tail}.json").read_text(encoding="utf-8")))
    (Path(a.out) / f"result_{tail}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    for k, v in s.items():
        print(k, json.dumps(v)[:700])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, names in (("fit", ("set", "part", "arm", "src", "first", "out")), ("choose", ("set", "part", "first", "out")), ("run", ("set", "first", "out")), ("report", ("set", "out"))):
        s = sub.add_parser(c)
        for n in names:
            s.add_argument(n, **(dict(choices=ARMS) if n == "arm" else {}))
        if c == "fit":
            s.add_argument("--jobs", type=int, default=4)
        if c == "run":
            s.add_argument("--boot", type=int, default=2000)
            s.add_argument("--seed", type=int, default=1222)
        if c in ("run", "report"):
            s.add_argument("--invent", choices=("null", "model"))
    a = ap.parse_args()
    dict(fit=cmd_fit, choose=cmd_choose, run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
