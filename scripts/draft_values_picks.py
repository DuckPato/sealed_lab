"""Draft card values against Sealed ones in Live pick's order, on real Premier Drafts. docs/draft_values_picks/RULE.md

    python scripts/draft_values_picks.py picks  SET DRAFT_FILE OUT          (OUT/data/SET_picks.parquet; pack 1 picks 1-8, the file is only read)
    python scripts/draft_values_picks.py fit    SET PART FIRST OUT [--jobs] (PART = even, odd or early; OUT/numbers/SET_PART.parquet)
    python scripts/draft_values_picks.py choose SET PART FIRST OUT          (OUT/data/SET_PART_choices.parquet: what each order takes)
    python scripts/draft_values_picks.py run    FIRST OUT [--boot 2000] [--jobs 8] [--invent null|model] [--seed N]
    python scripts/draft_values_picks.py report OUT [--invent null|model]   (OUT/NUMBERS.md, OUT/result.json)

FIRST = the output folder of `real_first_picks.py` (its `extract` and its per-part homes, which hold only the games of their part).
`--invent` replaces every real result by a made-up one before anything is computed: "null" (no card better than another) or "model" (the
Draft numbers of the other half are the truth). It is the dry run of the whole path; its files carry the suffix `_null` / `_model`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_first_picks as rf  # noqa: E402

SETS, FMT = rf.SETS, rf.FMT
DRAFT = "dbo1"
N_PICKS = 8
DECIDE = range(1, N_PICKS)                        # picks 2 to 8 (0-based): pick 1 has been looked at before and is only reported
ORDERS = ("D", "S", "D0", "S0")                   # Draft order, Sealed order, and both from the card numbers alone
LEVEL = 0.95
BOOT_SKILL = 400                                  # samples for the by-skill table (reported only)
PARTS = (("even", "odd"), ("odd", "even"), ("late", "early"))      # (results, values)


# ---------------------------------------------------------------- pure parts (unit-tested)
def best_card(pack, rows: dict, penalty) -> str | None:
    """The pack's top card: highest `score` - penalty, then better color fit, then name, as Live pick sorts. Basics never; no value = last."""
    best = None
    for c in pack:
        r = rows.get(c)
        if r is None or r["basic"]:
            continue
        fit, pen = penalty(c, r)
        t = (r["score"] is not None, r["score"] - pen if r["score"] is not None else -1e9, fit)
        if best is None or t > best[0] or (t == best[0] and r["name"] < best[1]):
            best = (t, r["name"], c)
    return best[2] if best else None


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: list[np.ndarray], cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on the columns of X with group dummies: (coefficients of X, their standard errors by cluster)."""
    from scipy import sparse

    Z, _ = rf.design(groups[:-1], groups[-1], int(np.max(groups[-1])) + 1)
    Z = sparse.hstack([sparse.csr_matrix(X), Z]).tocsr()
    A = (Z.T @ Z).toarray()
    A[np.diag_indices_from(A)] += 1e-6
    inv = np.linalg.inv(A)[:, :X.shape[1]]
    coef = np.linalg.solve(A, Z.T @ y)
    infl = (Z @ inv) * (y - Z @ coef)[:, None]
    _, cl = np.unique(cluster, return_inverse=True)
    S = np.column_stack([np.bincount(cl, infl[:, j]) for j in range(X.shape[1])])
    return coef[:X.shape[1]], np.sqrt((S ** 2).sum(0))


def decide(gain, per_set: dict, directions: dict, allow: float, b_mean, b_sets: dict) -> tuple[str, dict[str, bool]]:
    """`gain` and `b_mean` = (value, low, high). `decks` (line 5) is reported and does not decide."""
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 4, confirmed=all(v > 0 for v in directions.values()),
                 beyond_skill=gain[1] > allow, decks=b_mean[1] > 0 and sum(v > 0 for v in b_sets.values()) >= 4)
    return ("PASS" if all(v for k, v in lines.items() if k != "decks") else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


# ---------------------------------------------------------------- packs and picks (results are not read here)
def cmd_picks(a) -> None:
    import polars as pl

    rows = []
    with gzip.open(a.file, "rb") as fh:
        h = next(csv.reader([fh.readline().decode("utf-8")]))
        assert h[:10] == rf.LEAD, h[:10]
        pc = [i for i, c in enumerate(h) if c.startswith("pack_card_")]
        lo, hi, names = pc[0], pc[-1], [h[i][10:] for i in pc]
        assert hi - lo + 1 == len(pc)
        for line in fh:
            p = line.split(b",", 9)
            if p[1] != b"PremierDraft" or p[7] != b"0" or int(p[8]) >= N_PICKS:      # (TRK's combined file also holds Contender drafts)
                continue
            r = next(csv.reader([line.decode("utf-8")]))
            rows.append((r[2], int(r[8]), r[9], "|".join(n for n, v in zip(names, r[lo:hi + 1]) if v not in ("", "0") for _ in range(int(float(v))))))
    out = Path(a.out) / "data"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["draft_id", "pick_no", "pick", "pack"], orient="row").sort("draft_id", "pick_no").write_parquet(out / f"{a.set.upper()}_picks.parquet")
    print(a.set, len(rows), "picks")


# ---------------------------------------------------------------- one part's Sealed and Draft numbers
def _home(out: Path, sc: str, part: str) -> Path:
    return out / "homes" / f"{sc}_{part}"


def _use_home(home: Path) -> None:
    os.environ["SEALED_LAB_HOME"] = str(home)
    os.environ["SEALED_LAB_SETTINGS"] = str(home / "settings.ini")


def cmd_fit(a) -> None:
    import polars as pl

    sc, part, first, out = a.set.upper(), a.part, Path(a.first).resolve(), Path(a.out).resolve()
    home = _home(out, sc, part)
    if home.exists():
        shutil.rmtree(home)
    for d in ("corpus", "cache"):
        shutil.copytree(_home(first, sc, part) / "sets" / sc / d, home / "sets" / sc / d)
    _use_home(home)
    from sealed_lab import deck_help, live_pick as lp
    from sealed_lab.model import pipeline
    from sealed_lab.model.artifact import SetModel

    t0 = time.time()
    meta = pipeline.calculate(sc, progress=lambda f, m: None, n_jobs=a.jobs, draft_formats=True, draft_boot=4, **rf.MODEL_OPTS)
    s, model, corpus = FMT.get(sc, "bo1"), SetModel.load(sc), home / "sets" / sc / "corpus"
    hp = deck_help.compute_formats(model, corpus, [s, DRAFT], n_jobs=a.jobs)
    # the app's land adjustment formula, on the decks of Premier Draft (the app's own function finds no decks for Draft values: RULE.md)
    keys = pl.read_parquet(corpus / "games.parquet", columns=["deck_key", "event"]).filter(pl.col("event") == "PremierDraft").select(pl.col("deck_key").unique())
    beta = f"beta_{DRAFT}"
    worst = (pl.read_parquet(corpus / "deck_cards.parquet", columns=["deck_key", "card_id"]).join(keys, on="deck_key", how="semi").join(model.cards, on="card_id")
             .filter(~pl.col("is_land") & ~pl.col("is_basic") & pl.col(beta).is_not_null() & pl.col(beta).is_finite())
             .group_by("deck_key").agg(pl.col(beta).min().alias("w"))["w"])
    floor = dict(sealed=lp.land_rank_shift_pp(sc, s), draft=min(0.0, float(worst.median()) * lp.PP_SCALE))
    pp = lambda v: None if v is None else v * lp.PP_SCALE  # noqa: E731
    rows = [dict(card_id=r["card_id"], name=r["name"], front=r["front_name"] or r["name"], is_land=r["is_land"], is_basic=r["is_basic"], v_s=pp(r[f"beta_{s}"]), v_d=pp(r[beta]),
                 h_s=hp[s].get(r["card_id"], {}).get("help", 0.0), h_d=hp[DRAFT].get(r["card_id"], {}).get("help", 0.0)) for r in model.cards.iter_rows(named=True)]
    (out / "numbers").mkdir(exist_ok=True, parents=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(out / "numbers" / f"{sc}_{part}.parquet")
    (out / "numbers" / f"{sc}_{part}.json").write_text(json.dumps(dict(floor=floor, seconds=round(time.time() - t0), formats=meta["formats"])), encoding="utf-8")
    print(f"{sc} {part}: {time.time() - t0:.0f}s, weakest spell {floor}", flush=True)


# ---------------------------------------------------------------- what each order takes
def _drafts(first: Path, sc: str, part: str):
    """The drafts of a part (no results): draft_id, day, rank, games_group, skill; and the first day of the format."""
    import polars as pl

    f = pl.read_parquet(first / "data" / sc / "first.parquet").select("draft_id", "rank", "games_group", "skill", rf._day("draft_time").alias("day"))
    d0 = int(f["day"].min())
    return f.filter(pl.Series(rf.part_mask(f["day"].to_numpy(), part, rf._median_day(first, sc)))).sort("draft_id"), d0


class Order:
    """Live pick's default order with one kind of values, given the picks made. Same steps as `live_pick.rank_pack_from_rows`."""

    def __init__(self, lp, rows: list[dict], num: dict, h: str, floor: float):
        self.lp, self.floor, self.rows, self._fit, self._top = lp, floor, {}, {}, {}
        for r in rows:
            n = num[r["card_id"]]
            plain = None if r["beta"] is None else float(r["beta"]) * lp.PP_SCALE + n[h]
            r = dict(r, plain=plain, score=None if plain is None else plain + (lp.LAND_SHIFT_SCALE * floor if r["is_land"] else 0.0), basic=lp.is_basic_land(r, r["name"]))
            self.rows[r["name"]] = r
            self.rows.setdefault(n["front"], r)
        self.plain = {k: dict(r, score=r["plain"]) for k, r in self.rows.items()}

    def colors(self, made: list[str]) -> tuple:
        key = tuple(made)
        if key not in self._top:
            got = self.lp.value_top_colors([self.rows[m] for m in made if m in self.rows], self.floor)
            self._top[key] = tuple(sorted(got, key=self.lp.COLORS.index))
        return self._top[key]

    def take(self, pack: list[str], made: list[str]) -> str | None:
        top = self.colors(made)

        def penalty(c, r):
            k = (top, c)
            if k not in self._fit:
                self._fit[k] = self.lp.fit_in_pool(r, dict(by_value=True, pool_open=len(top) < 2, top_colors=list(top)))[1]
            return self._fit[k], self.lp.color_penalty_pp(self._fit[k], len(made))

        return best_card(pack, self.rows, penalty)

    def take_plain(self, pack: list[str]) -> str | None:
        return best_card(pack, self.plain, lambda c, r: (0, 0.0))


def cmd_choose(a) -> None:
    import polars as pl

    sc, part, first, out = a.set.upper(), a.part, Path(a.first).resolve(), Path(a.out).resolve()
    _use_home(_home(out, sc, part))
    from sealed_lab import live_pick as lp

    num = {r["card_id"]: r for r in pl.read_parquet(out / "numbers" / f"{sc}_{part}.parquet").iter_rows(named=True)}
    floor = json.loads((out / "numbers" / f"{sc}_{part}.json").read_text(encoding="utf-8"))["floor"]
    fmt = FMT.get(sc, "bo1")
    raw = {"S": lp._load_model_rows(sc, fmt)[1], "D": lp._load_model_rows(sc, DRAFT)[1]}
    order = dict(S=Order(lp, raw["S"], num, "h_s", floor["sealed"]), D=Order(lp, raw["D"], num, "h_d", floor["draft"]))
    other = {"even": "odd", "odd": "even", "early": "late"}[part]
    p = pl.read_parquet(out / "data" / f"{sc}_picks.parquet").join(_drafts(first, sc, other)[0].select("draft_id"), on="draft_id", how="semi").sort("draft_id", "pick_no")
    res, cur, made, checked = [], None, [], 0
    for d, n, taken, pack in p.iter_rows():
        if d != cur:
            cur, made = d, []
        pk = pack.split("|")
        if len(made) == n:                                              # (8 drafts miss a pick in the files: nothing after it is used)
            got = {k: order[k].take(pk, made) for k in ("D", "S")}
            res.append((d, n, taken, got["D"], got["S"], order["D"].take_plain(pk), order["S"].take_plain(pk)))
            if len(res) % 5003 == 5:                                    # the app's own function must take the same card
                for k, f in (("S", fmt), ("D", DRAFT)):
                    o = order[k]
                    top = lp.rank_pack_from_rows(sc, raw[k], pk, list(made), fmt=f, sort="color_penalty", safest_first=False, land_shift_pp=lp.LAND_SHIFT_SCALE * o.floor, floor_pp=o.floor,
                                                 help_pp={i: r["h_" + k.lower()] for i, r in num.items()})["cards"][0]["name"]
                    assert o.rows[got[k]]["name"] == top, (k, pk, made, got[k], top)
                    checked += 1
        made.append(taken)
    df = pl.DataFrame(res, schema=["draft_id", "pick_no", "taken", *ORDERS], orient="row")
    df.write_parquet(out / "data" / f"{sc}_{part}_choices.parquet")
    print(f"{sc}, values of {part}: {df['draft_id'].n_unique()} drafts, {checked} choices checked against the app's own function", flush=True)


# ---------------------------------------------------------------- results
def _numbers(out: Path, sc: str, part: str) -> dict[str, dict]:
    import polars as pl

    num = {r["name"]: r for r in pl.read_parquet(out / "numbers" / f"{sc}_{part}.parquet").iter_rows(named=True)}
    for r in list(num.values()):
        num.setdefault(r["front"], r)
    return num


def _total(r: dict | None, k: str) -> float:
    """Value + help of a card, Sealed ("s") or Draft ("d"); 0 without a value."""
    return 0.0 if r is None or r["v_" + k] is None else r["v_" + k] + r["h_" + k]


def base_chance(skill: np.ndarray) -> np.ndarray:
    """Invented results only: a player's chance to win."""
    return np.clip(0.55 + 0.8 * (np.nan_to_num(np.asarray(skill, float), nan=0.55) - 0.55), 0.25, 0.8)


def load_picks(first: Path, out: Path, sc: str, results: str, values: str, invent: str | None, seed) -> dict:
    """The drafts of one part as arrays; the orders' choices come from the other part's numbers."""
    import polars as pl

    f, d0 = _drafts(first, sc, results)
    r = pl.read_parquet(first / "data" / sc / "results.parquet").with_columns((pl.col("wins") + pl.col("losses")).alias("m"))
    if invent:
        r = r.drop("wins", "losses")
    f = f.join(r, on="draft_id", how="left", maintain_order="left").filter(pl.col("m") > 0)
    seen = pl.read_parquet(_home(out, sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique()
    assert not set(seen.to_list()) & set(f["draft_id"].to_list()), "a draft is in both parts"
    ch = pl.read_parquet(out / "data" / f"{sc}_{values}_choices.parquet")
    pk = pl.read_parquet(out / "data" / f"{sc}_picks.parquet").select("draft_id", "pick_no", "pack")
    mine = _numbers(out, sc, values)
    truth = _numbers(out, sc, results) if invent == "model" and results != "late" else None
    skill, m = f["skill"].cast(pl.Float64, strict=False).to_numpy().astype(float), f["m"].to_numpy().astype(float)
    picks, made, push = [], np.zeros(len(f)), np.zeros(len(f))
    for k in range(N_PICKS):
        j = (f.select("draft_id").join(ch.filter(pl.col("pick_no") == k), on="draft_id", how="left", maintain_order="left")
             .join(pk.filter(pl.col("pick_no") == k).drop("pick_no"), on="draft_id", how="left", maintain_order="left"))
        ok = j.select(pl.all_horizontal(pl.col("pack", "taken", *ORDERS).is_not_null())).to_series().to_numpy()
        j = j.filter(pl.Series(ok))
        packs = [p.split("|") for p in j["pack"].to_list()]
        names = sorted({c for p in packs for c in p})
        ix = {c: i for i, c in enumerate(names)}
        col = lambda c: np.array([ix[x] for x in j[c].to_list()], np.int32)  # noqa: E731
        taken = col("taken")
        picks.append(dict(names=names, at=np.flatnonzero(ok), packs=np.array([[ix[c] for c in p] for p in packs], np.int32), taken=taken,
                          tops=dict(drafters=taken, **{o: col(o) for o in ORDERS}), made=made[ok].copy()))
        made[ok] += np.array([(_total(mine.get(c), "s") + _total(mine.get(c), "d")) / 2 for c in names])[taken]
        if truth:
            t = np.array([_total(truth.get(c), "d") for c in names])[taken]
            push[ok] += (t - t.mean()) / 100
    if invent:
        wins = np.random.default_rng(seed).binomial(m.astype(int), np.clip(base_chance(skill) + push, 0.02, 0.98)).astype(float)
    else:
        wins = f["wins"].to_numpy().astype(float)
    return dict(set=sc, wins=wins, games=m, skill=skill, player=rf.codes(rf.skill_group(skill), f["games_group"].fill_null("").to_list()),
                rank=rf.codes(f["rank"].fill_null("").to_list()), week=rf.codes((f["day"].to_numpy() - d0) // 7), picks=picks)


def analyse(q: dict, boot: int, seed, boot_skill: int = BOOT_SKILL) -> dict:
    """Effects of the orders' choices at every pick: point values and bootstrap draws, in points of match win rate."""
    from scipy import sparse

    n, y = q["games"], q["wins"] / q["games"]
    third = np.digitize(np.nan_to_num(q["skill"], nan=0.5), rf.SKILL_EDGES)
    prep = []
    for p in q["picks"]:
        K, at, a = len(p["names"]), p["at"], p["taken"]
        eff, few = rf.effect_of(p["packs"], a, K)

        def full(groups, at=at, eff=eff, a=a, K=K, before=p["made"]):
            Z, off = rf.design([g[at] for g in groups], eff[a], K + 3)
            return sparse.hstack([sparse.csr_matrix(before[:, None]), Z]).tocsr(), off + 1

        chance = np.zeros(p["packs"].shape)
        for t in range(3):
            m = third[at] == t
            if m.any():
                chance[m] = rf.pick_chances(p["packs"][m], a[m], K)
        weight = {o: rf.same_pack_weight(a, p["tops"][o], (chance * (p["packs"] == p["tops"][o][:, None])).sum(1)) for o in ("D", "S")}
        prep.append(dict(p=p, eff=eff, few=few, Z=full([q["player"], q["rank"], q["week"]]), Zb=full([q["week"]]), weight=weight))

    def once(w, skill_too):
        o, effects = {}, []
        for k, x in enumerate(prep):
            at, tops, eff = x["p"]["at"], x["p"]["tops"], x["eff"]
            wk, nk, yk = w[at], n[at], y[at]
            W = wk.sum()
            mean = lambda v, wk=wk, W=W: float((wk * v).sum() / W)  # noqa: E731
            Z, off = x["Z"]
            b = rf.wls(Z, yk, wk * nk)
            c = b[off:] * 100
            effects.append(c)
            o |= {f"gap|{k}|{t}": mean(c[eff[v]]) for t, v in tops.items()}
            left = nk / mean(nk) * (yk - Z @ b) * 100
            o |= {f"same|{k}|{t}": o[f"gap|{k}|{t}"] + mean(v * left) for t, v in x["weight"].items()}
            Zb, offb = x["Zb"]
            cb = rf.wls(Zb, yk, wk * nk)[offb:] * 100
            o |= {f"blind|{k}|{t}": mean(cb[eff[tops[t]]]) for t in ("D", "S", "drafters")}
            for t in range(3) if skill_too else ():
                m = wk * (third[at] == t)
                ct = rf.wls(Z, yk, m * nk)[off:] * 100
                o |= {f"skill{t}|{k}|{z}": float((m * ct[eff[tops[z]]]).sum() / m.sum()) for z in ("D", "S", "drafters")}
        return o, effects

    point, effects = once(np.ones(len(n)), True)
    rng = np.random.default_rng(seed)
    draws = [once(rng.poisson(1.0, len(n)).astype(float), i < boot_skill)[0] for i in range(boot)]
    cards: dict[str, list] = {}
    for k in DECIDE:
        x = prep[k]
        tops, nm = x["p"]["tops"], x["p"]["names"]
        sh = {t: np.bincount(tops[t], minlength=len(nm)) / len(tops[t]) for t in ("D", "S")}
        e = effects[k][x["eff"]] - point[f"gap|{k}|drafters"]
        for i in np.flatnonzero(sh["D"] != sh["S"]):
            g = cards.setdefault(nm[i], [0.0, 0.0, 0.0])
            for j, v in enumerate(((sh["D"][i] - sh["S"][i]) * e[i], sh["D"][i], sh["S"][i])):
                g[j] += float(v)
    top = sorted(((c, *[round(v, 4) for v in g]) for c, g in cards.items()), key=lambda v: -abs(v[1]))[:8]
    agree = {f"{k}|{u}|{v}": float((x["p"]["tops"][u] == x["p"]["tops"][v]).mean())
             for k, x in enumerate(prep) for u, v in (("D", "S"), ("D", "drafters"), ("S", "drafters"), ("D0", "S0"))}
    return dict(point=point, draws={key: [round(d[key], 5) for d in draws if key in d] for key in point}, n=len(n), cards=top, agree=agree,
                shared={f"{k}|{t}": float(x["few"][x["p"]["tops"][t]].mean()) for k, x in enumerate(prep) for t in ("D", "S", "drafters")})


def decks(out: Path, sc: str, results: str, values: str, invent: str | None, seed) -> dict:
    """Line 5 (reported): won = a x mean of the Draft and Sealed sums + b x (Draft - Sealed) + player's groups + main colors, over the other part's games.
    The player's groups are 17Lands' own win-rate and number-of-games groups, every combination, as in the power estimate of the rule."""
    import polars as pl

    def table(part):
        rows = [dict(card_id=r["card_id"], s=_total(r, "s"), d=_total(r, "d")) for r in pl.read_parquet(out / "numbers" / f"{sc}_{part}.parquet").iter_rows(named=True) if not r["is_basic"]]
        return pl.DataFrame(rows, schema_overrides=dict(card_id=pl.Int64), infer_schema_length=None)

    c = _home(out, sc, results) / "sets" / sc / "corpus"
    cols = ["event", "deck_key", "draft_id", "skill", "n_games_bucket", "main_colors"] + ([] if invent else ["won"])
    g = pl.read_parquet(c / "games.parquet", columns=cols).filter(pl.col("event") == "PremierDraft")
    seen = pl.read_parquet(_home(out, sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique()
    assert not set(seen.to_list()) & set(g["draft_id"].unique().to_list()), "a draft is in both parts"
    dc = (pl.read_parquet(c / "deck_cards.parquet").with_columns(pl.col("card_id").cast(pl.Int64), pl.col("n").cast(pl.Int64))
          .join(g.select(pl.col("deck_key").unique()), on="deck_key", how="semi"))

    def sums(part):
        t = dc.join(table(part), on="card_id").group_by("deck_key").agg((pl.col("n") * pl.col("s")).sum().alias("S"), (pl.col("n") * pl.col("d")).sum().alias("D"))
        t = g.select("deck_key").join(t, on="deck_key", how="left", maintain_order="left")
        assert t["S"].null_count() == 0
        return t["S"].to_numpy(), t["D"].to_numpy()

    S, D = sums(values)
    if invent:
        push = 0.0
        if invent == "model":
            u = sums(results)[1]
            push = (u - u.mean()) / 100
        won = (np.random.default_rng(seed).random(len(g)) < np.clip(base_chance(g["skill"].cast(pl.Float64).to_numpy()) + push, 0.02, 0.98)).astype(float)
    else:
        won = g["won"].to_numpy().astype(float)
    text = lambda x: g[x].cast(pl.Utf8).fill_null("?").to_list()  # noqa: E731
    b, se = cluster_ols(won * 100, np.column_stack([(S + D) / 2, D - S]), [rf.codes(text("skill"), text("n_games_bucket")), rf.codes(text("main_colors"))], np.array(text("draft_id")))
    return dict(a=float(b[0]), a_se=float(se[0]), b=float(b[1]), b_se=float(se[1]), games=len(g), drafts=g["draft_id"].n_unique())


def _job(j):
    first, out, sc, results, values, boot, invent, seed = j
    t0 = time.time()
    r = analyse(load_picks(Path(first), Path(out), sc, results, values, invent, [*seed, 1]), boot, [*seed, 2])
    if results != "late":
        r["decks"] = decks(Path(out), sc, results, values, invent, [*seed, 3])
    print(f"{sc} results {results}, values {values}: {r['n']} drafts, {time.time() - t0:.0f}s", flush=True)
    return f"{sc}_{results}", r


def _suffix(a) -> str:
    return f"_{a.invent}" if a.invent else ""


def cmd_run(a) -> None:
    jobs = [(a.first, a.out, sc, res, val, a.boot, a.invent, [a.seed, i, j]) for i, sc in enumerate(SETS) for j, (res, val) in enumerate(PARTS)]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(_job, jobs))
    (Path(a.out) / f"parts{_suffix(a)}.json").write_text(json.dumps(res), encoding="utf-8")


# ---------------------------------------------------------------- report
def summarise(parts: dict) -> dict:
    one = lambda s: (lambda d: rf.pool(d, (s,)))  # noqa: E731
    way = lambda w: (lambda d: sum(d[f"{s}_{w}"] for s in SETS) / len(SETS))  # noqa: E731

    def both(x, ref, kind="gap", use=rf.pool, picks=DECIDE):
        """(value, low, high) of the sum over `picks` of effect(x) - effect(ref)."""
        pt = {p: sum(r["point"][f"{kind}|{k}|{x}"] - r["point"][f"{kind}|{k}|{ref}"] for k in picks) for p, r in parts.items()}
        dr = {p: sum(np.array(r["draws"][f"{kind}|{k}|{x}"]) - np.array(r["draws"][f"{kind}|{k}|{ref}"]) for k in picks) for p, r in parts.items()}
        return [float(use(pt)), *rf.interval(np.asarray(use(dr)), LEVEL)]

    def slope(k, sets=SETS):
        n = 2 * len(sets)
        v = sum(parts[f"{s}_{w}"]["decks"][k] for s in sets for w in ("even", "odd")) / n
        se = sum(parts[f"{s}_{w}"]["decks"][k + "_se"] ** 2 for s in sets for w in ("even", "odd")) ** 0.5 / n
        return [v, v - 1.959964 * se, v + 1.959964 * se]

    avg = lambda f: float(rf.pool({p: f(r) for p, r in parts.items()}))  # noqa: E731
    gain, blind = both("D", "S"), both("D", "S", "blind")
    allow = rf.allowance(blind[0], gain[0])
    per_set = {s: both("D", "S", use=one(s)) for s in SETS}
    dirs = {w: both("D", "S", use=way(w)) for w in ("even", "odd")}
    b = dict(mean=slope("b"), per_set={s: slope("b", (s,)) for s in SETS}, a=slope("a"), a_per_set={s: slope("a", (s,)) for s in SETS})
    verdict, lines = decide(gain, {s: v[0] for s, v in per_set.items()}, {w: v[0] for w, v in dirs.items()}, allow, b["mean"], {s: v[0] for s, v in b["per_set"].items()})
    per_pick = [dict(gain=both("D", "S", picks=(k,)), draft=both("D", "drafters", picks=(k,)), sealed=both("S", "drafters", picks=(k,)),
                     same=avg(lambda r: r["agree"][f"{k}|D|S"]), d_agree=avg(lambda r: r["agree"][f"{k}|D|drafters"]), s_agree=avg(lambda r: r["agree"][f"{k}|S|drafters"]),
                     d_shared=avg(lambda r: r["shared"][f"{k}|D"]), s_shared=avg(lambda r: r["shared"][f"{k}|S"])) for k in range(N_PICKS)]
    return dict(verdict=verdict, lines=lines, gain=gain, per_set=per_set, directions=dirs, blind=blind, allowance=allow, decks=b, per_pick=per_pick,
                draft_drafters=both("D", "drafters"), sealed_drafters=both("S", "drafters"),
                drafters_per_set={s: dict(D=both("D", "drafters", use=one(s)), S=both("S", "drafters", use=one(s))) for s in SETS},
                skill=[both("D", "S", f"skill{t}") for t in range(3)], late=both("D", "S", use=way("late")),
                late_per_set={s: both("D", "S", use=lambda d, s=s: d[f"{s}_late"]) for s in SETS},
                late_draft=both("D", "drafters", use=way("late")), late_sealed=both("S", "drafters", use=way("late")),
                plain=both("D0", "S0"), plain_same=avg(lambda r: float(np.mean([r["agree"][f"{k}|D0|S0"] for k in DECIDE]))),
                same_pack=both("D", "S", "same"), same_pack_per_set={s: both("D", "S", "same", use=one(s)) for s in SETS},
                drafts={p: r["n"] for p, r in parts.items()}, games={p: r["decks"]["games"] for p, r in parts.items() if "decks" in r}, cards={p: r["cards"] for p, r in parts.items()})


def markdown(s: dict, invent: str | None = None) -> str:
    f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
    ok = lambda x: "yes" if x else "no"  # noqa: E731
    L, b = s["lines"], s["decks"]
    two = lambda d, x: d[x + "_even"] + d[x + "_odd"]  # noqa: E731
    md = ["# Numbers: Draft values against Sealed values in Live pick's order" + (f" (INVENTED results: {invent})" if invent else ""), "",
          f"{sum(two(s['drafts'], x) for x in SETS):,} real Premier Drafts, picks 2 to 8 of pack 1. Gains in points of match win rate, summed over the seven picks; 95% intervals, "
          "bootstrap over drafts. Made by `scripts/draft_values_picks.py report`.", "", f"## Verdict: {s['verdict']}", "", "| line | needs | result | met |", "|---|---|---|---|",
          f"| 1 gain | low > 0 | {f(s['gain'])} | {ok(L['gain'])} |",
          f"| 2 consistent | > 0 in >= 4 of 5 sets | {sum(v[0] > 0 for v in s['per_set'].values())} of 5 | {ok(L['consistent'])} |",
          f"| 3 confirmed | > 0 both ways | results of even days {f(s['directions']['even'])}, odd days {f(s['directions']['odd'])} | {ok(L['confirmed'])} |",
          f"| 4 beyond hidden skill | low > allowance | allowance {s['allowance']:.3f} (gain without skill groups {f(s['blind'])}) | {ok(L['beyond_skill'])} |",
          f"| 5 real decks agree (reported, does not decide) | mean b low > 0, b > 0 in >= 4 of 5 sets | {f(b['mean'])}, {sum(v[0] > 0 for v in b['per_set'].values())} of 5 | {ok(L['decks'])} |", "",
          "| set | drafts | gain | decks: b | decks: a | games |", "|---|---:|---:|---:|---:|---:|",
          *[f"| {x} | {two(s['drafts'], x):,} | {f(v)} | {f(b['per_set'][x])} | {f(b['a_per_set'][x])} | {two(s['games'], x):,} |" for x, v in s["per_set"].items()], "",
          "## By pick", "", "| pick | gain | Draft order against the drafters | Sealed order against the drafters | same card | Draft order = drafter | Sealed order = drafter | rarely taken card: Draft, Sealed |",
          "|---|---:|---:|---:|---:|---:|---:|---:|",
          *[f"| {k + 1}{' (not in the sum)' if k not in DECIDE else ''} | {f(p['gain'])} | {f(p['draft'])} | {f(p['sealed'])} | {p['same']:.0%} | {p['d_agree']:.0%} | {p['s_agree']:.0%} | "
            f"{p['d_shared']:.1%}, {p['s_shared']:.1%} |" for k, p in enumerate(s["per_pick"])],
          f"| 2 to 8 | {f(s['gain'])} | {f(s['draft_drafters'])} | {f(s['sealed_drafters'])} | | | | |", "",
          "| set | Draft order against the drafters, picks 2 to 8 | Sealed order against the drafters |", "|---|---:|---:|",
          *[f"| {x} | {f(v['D'])} | {f(v['S'])} |" for x, v in s["drafters_per_set"].items()], "",
          "## Checks (reported, not decided on)", "",
          "- By player's win rate: " + ", ".join(f"{t} {f(v)}" for t, v in zip(("below 52%", "52 to 58%", "above"), s["skill"])) + f" ({BOOT_SKILL} bootstrap samples).",
          f"- Values of the first half, later results: {f(s['late'])}; " + ", ".join(f"{x} {v[0]:+.2f}" for x, v in s["late_per_set"].items())
          + f". Against the drafters: Draft order {f(s['late_draft'])}, Sealed order {f(s['late_sealed'])}.",
          f"- Card numbers alone (no land adjustment, no color penalty): {f(s['plain'])}; same card in {s['plain_same']:.0%} of picks.",
          f"- Same-pack check: {f(s['same_pack'])}; " + ", ".join(f"{x} {v[0]:+.2f}" for x, v in s["same_pack_per_set"].items()) + ".", "",
          "## Cards behind the gain", "",
          "Part of the gain = sum over picks 2 to 8 of (share the Draft order takes it - share the Sealed order takes it) x (its effect - average pick). Shares are summed over the seven picks.", "",
          "| set, results of | card | part of the gain | Draft order takes | Sealed order takes |", "|---|---|---:|---:|---:|"]
    for p, c in s["cards"].items():
        if not p.endswith("late"):
            md += [f"| {p.replace('_', ', ')} days | {x[0]} | {x[1]:+.2f} | {x[2]:.1%} | {x[3]:.1%} |" for x in c[:4]]
    return "\n".join(md) + "\n"


def cmd_report(a) -> None:
    x = _suffix(a)
    s = summarise(json.loads((Path(a.out) / f"parts{x}.json").read_text(encoding="utf-8")))
    (Path(a.out) / f"result{x}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (Path(a.out) / f"NUMBERS{x}.md").write_text(markdown(s, a.invent), encoding="utf-8")
    print(markdown(s, a.invent))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("picks")
    for x in ("set", "file", "out"):
        s.add_argument(x)
    for c in ("fit", "choose"):
        s = sub.add_parser(c)
        s.add_argument("set")
        s.add_argument("part", choices=("even", "odd", "early"))
        s.add_argument("first")
        s.add_argument("out")
        if c == "fit":
            s.add_argument("--jobs", type=int, default=None)
    s = sub.add_parser("run")
    s.add_argument("first")
    s.add_argument("out")
    s.add_argument("--boot", type=int, default=2000)
    s.add_argument("--jobs", type=int, default=8)
    s.add_argument("--seed", type=int, default=1216)
    s.add_argument("--invent", choices=("null", "model"))
    s = sub.add_parser("report")
    s.add_argument("out")
    s.add_argument("--invent", choices=("null", "model"))
    a = ap.parse_args()
    {"picks": cmd_picks, "fit": cmd_fit, "choose": cmd_choose, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
