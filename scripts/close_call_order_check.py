"""Live pick's order in a close call: today (highest score first) against the best-known card first, and against little-known cards stepping back.
docs/close_call_order/RULE.md

    python scripts/close_call_order_check.py choose SET PART FIRST OUT        (PART = even, odd or early: whose values; what each order takes from the real packs)
    python scripts/close_call_order_check.py run    FIRST OUT [--boot 2000] [--jobs 8] [--invent null|score|pull] [--seed N]
    python scripts/close_call_order_check.py worlds FIRST OUT --invent W [--n 8]   (lines 1 to 3 in N invented worlds)
    python scripts/close_call_order_check.py report OUT [--invent W]          (OUT/result*.json, printed)

FIRST = output folder of `real_first_picks.py extract`; OUT holds the picks of `draft_values_picks.py picks` and the numbers and homes of
`drawn_prior_check.py fit SET PART plain`. In the reused pick analysis "S" = today's order, "D" = surest first and "D0" = step back ("S0" repeats "S").
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_values_picks as dv  # noqa: E402
import real_first_picks as rf  # noqa: E402

SETS, WAYS, PICKS = rf.SETS, ("even", "odd"), range(dv.N_PICKS)
WIDTH = 1.96                 # the low end of the range Live pick shows
WIDE = 1.5                   # step back: a card is little known when its range is wider than this many times the set's median range
PULL = 0.7                   # invented world "pull": little-known cards are truly this many points worse
UNSEEN = ("FRA", "HOB", "MSH")
ARMS = dict(surest="D", step_back="D0")
Z = 2.2414                   # two arms: 97.5% intervals
SEEN = (7, 24)               # cards seen in a game, clipped: a stratum each


# ---------------------------------------------------------------- pure parts (unit-tested)
def close_group(cards: list[tuple], z_max: float = 1.0) -> list[int]:
    """Indices of the close call's cards. `cards` = (score, standard error or None) in today's order."""
    s0, e0 = cards[0]
    if s0 is None or not e0:
        return [0]
    return [i for i, (s, e) in enumerate(cards) if i == 0 or (s is not None and e and abs(s0 - s) / math.hypot(e0, e) < z_max)]


def surest(cards: list[tuple], z_max: float = 1.0) -> int:
    """The close call's card with the highest low end; without a close call today's first card."""
    group = close_group(cards, z_max)
    return max(group, key=lambda i: (cards[i][0] - WIDTH * cards[i][1], -i)) if len(group) > 1 else 0


def step_back(cards: list[tuple], wide: float, z_max: float = 1.0) -> int:
    """The close call's first card in today's order that is not little known (standard error above `wide`); if all are, today's first card."""
    return next((i for i in close_group(cards, z_max) if cards[i][1] is None or cards[i][1] <= wide), 0)


def drawn_effects(won: np.ndarray, card: np.ndarray, drawn: np.ndarray, stratum: np.ndarray, n_cards: int):
    """Per card: result when drawn minus when not drawn, within strata (card x copies x cards seen), where only the shuffler decides.
    Returns (effect, rows' influence on their card's effect)."""
    n = np.maximum(np.bincount(stratum), 1)
    x = drawn - (np.bincount(stratum, drawn) / n)[stratum]
    y = won - (np.bincount(stratum, won) / n)[stratum]
    xx = np.bincount(card, x * x, n_cards)
    safe = np.where(xx > 0, xx, 1.0)
    d = np.where(xx > 0, np.bincount(card, x * y, n_cards) / safe, np.nan)
    return d, x * (y - np.nan_to_num(d)[card] * x) / safe[card]


def decide(gain, per_set: dict, directions: dict, picks) -> tuple[str, dict[str, bool]]:
    """`gain` (drawn gap) and `picks` = (value, low, high)."""
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 4, confirmed=all(v > 0 for v in directions.values()), picks=picks[2] >= 0)
    return ("PASS" if all(lines.values()) else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


class Order(dv.Order):
    """The three orders' first card, with the app's own values, colors and penalty."""

    def __init__(self, lp, rows, num, h, floor):
        super().__init__(lp, rows, num, h, floor)
        self.wide = WIDE * lp.PP_SCALE * float(np.median([r["se"] for r in rows if r["se"] and r["beta"] is not None and not r["is_land"] and not r["is_basic"]]))

    def three(self, pack, made):
        """[(card, score without its value)] of today, surest first, step back; None without a known card."""
        top, got = self.colors(made), []
        for c in dict.fromkeys(pack):
            r = self.rows.get(c)
            if r is None or r["basic"]:
                continue
            k = (top, c)
            if k not in self._fit:
                self._fit[k] = self.lp.fit_in_pool(r, dict(by_value=True, pool_open=len(top) < 2, top_colors=list(top)))[1]
            fit = self._fit[k]
            s = None if r["score"] is None else r["score"] - self.lp.color_penalty_pp(fit, len(made))
            rest = 0.0 if s is None else s - float(r["beta"]) * self.lp.PP_SCALE
            got.append(((s is None, -(s or 0.0), -fit, r["name"]), c, rest, s, None if r["se"] is None else float(r["se"]) * self.lp.PP_SCALE))
        if not got:
            return None
        got.sort(key=lambda t: t[0])
        cards, z = [t[3:] for t in got], self.lp.CLOSE_CALL_Z
        return [got[i][1:3] for i in (0, surest(cards, z), step_back(cards, self.wide, z))]


# ---------------------------------------------------------------- what each order takes (results are not read here)
def cmd_choose(a) -> None:
    import polars as pl

    sc, part, first, out = a.set.upper(), a.part, Path(a.first).resolve(), Path(a.out).resolve()
    dv._use_home(dv._home(out, sc, part))
    from sealed_lab import live_pick as lp

    f = json.loads((out / "numbers" / f"{sc}_{part}_plain.json").read_text(encoding="utf-8"))
    num = {r["card_id"]: dict(front=r["front"], h=r["help"]) for r in f["rows"]}
    pp = lambda v: None if v is None else v * lp.PP_SCALE  # noqa: E731
    pl.DataFrame([dict(card_id=r["card_id"], name=r["name"], front=r["front"], is_land=r["is_land"], is_basic=r["is_basic"], v_s=pp(r["beta"]), v_d=pp(r["beta"]), h_s=r["help"], h_d=r["help"],
                       se=pp(r["se"])) for r in f["rows"]], infer_schema_length=None).write_parquet(out / "numbers" / f"{sc}_{part}.parquet")
    o = Order(lp, f["rows"], num, "h", f["floor"])
    p = (pl.read_parquet(out / "data" / f"{sc}_picks.parquet").join(dv._drafts(first, sc, dict(even="odd", odd="even", early="late")[part])[0].select("draft_id"), on="draft_id", how="semi")
         .sort("draft_id", "pick_no"))
    res, cur, made, checked = [], None, [], 0
    for d, n, taken, pack in p.iter_rows():
        if d != cur:
            cur, made = d, []
        pk = pack.split("|")
        if len(made) == n:                                        # (a few drafts miss a pick in the files: nothing after it is used)
            got = o.three(pk, made)
            if got is None:
                made.append(taken)
                continue
            (today, r0), (sure, r1), (back, r2) = got
            res.append((d, n, taken, sure, today, back, today, r1, r0, r2))
            if len(res) % 2003 == 5:                              # the app's own functions must give the same two cards
                rank = lambda new: lp.rank_pack_from_rows(sc, f["rows"], pk, list(made), fmt=f["fmt"], sort="color_penalty", land_shift_pp=lp.LAND_SHIFT_SCALE * o.floor,  # noqa: E731
                                                          floor_pp=o.floor, help_pp={i: v["h"] for i, v in num.items()}, safest_first=new)
                r = rank(False)
                group = lp.close_calls(r) or r["cards"][:1]
                low = lambda c: (lambda t: t[0] - WIDTH * t[1])(lp._card_score_se(c))  # noqa: E731
                known = [c for c in group if c["se_exact_pp"] is None or c["se_exact_pp"] <= o.wide] or group
                want = [r["cards"][0], max(group, key=low) if len(group) > 1 else group[0], known[0]]
                assert [o.rows[c]["name"] for c in (today, sure, back)] == [c["name"] for c in want], (pk, made, today, sure, back)
                assert rank(True)["cards"][0]["name"] == o.rows[sure]["name"], "the app's order in a close call is not the tested one"
                checked += 1
        made.append(taken)
    df = pl.DataFrame(res, schema=["draft_id", "pick_no", "taken", *dv.ORDERS, "rest_D", "rest_S", "rest_D0"], orient="row")
    df.write_parquet(out / "data" / f"{sc}_{part}_choices.parquet")
    print(f"{sc}, values of {part}: {df['draft_id'].n_unique()} drafts, {checked} choices checked against the app; first card changes: surest {float((df['D'] != df['S']).mean()):.1%}, step back {float((df['D0'] != df['S']).mean()):.1%}", flush=True)


# ---------------------------------------------------------------- results
def truth(out: Path, sc: str, values: str, invent: str, seed) -> dict[int, float]:
    """An invented world's card effects (points per copy): the values the orders use, off by as much as their own error says; "pull" lowers the little-known cards."""
    import polars as pl

    t = pl.read_parquet(out / "numbers" / f"{sc}_{values}.parquet").filter(pl.col("v_s").is_not_null()).sort("card_id")
    se = t["se"].fill_null(0.0).to_numpy()
    v = t["v_s"].to_numpy() + np.random.default_rng(seed).normal(size=t.height) * se
    if invent == "pull":
        nl = ~(t["is_land"] | t["is_basic"]).to_numpy() & (se > 0)
        v = v - PULL * (nl & (se > WIDE * np.median(se[nl])))
    return dict(zip(t["card_id"].to_list(), v.tolist()))


def shuffle(out: Path, sc: str, results: str, values: str, invent: str | None, seed) -> dict:
    """The drawn gap of both arms on the Premier Draft games of `results`: the app's value replaced by the card's drawn effect there, the rest of the score kept."""
    import polars as pl

    c = pl.col
    num = pl.read_parquet(out / "numbers" / f"{sc}_{values}.parquet").with_columns(c("card_id").cast(pl.Int64))
    ids: dict[str, int] = {}
    for k in ("front", "name"):
        ids |= dict(zip(num[k].to_list(), num["card_id"].to_list()))
    land = set(num.filter(c("is_land"))["card_id"].to_list())
    ch = pl.read_parquet(out / "data" / f"{sc}_{values}_choices.parquet")
    per = {k: n for k, n in ch.group_by("pick_no").len().iter_rows()}
    names = sorted(ids.values())
    weight, rest, share = {}, {}, {}
    for arm, col in ARMS.items():
        m = ch.filter(c(col) != c("S"))
        x, y = (np.array([ids[n] for n in m[k].to_list()], np.int64) for k in (col, "S"))
        w = 1.0 / np.array([per[k] for k in m["pick_no"].to_list()], float)
        keep = ~(np.isin(x, list(land)) | np.isin(y, list(land)))        # drawing a land is not comparable with drawing a spell
        weight[arm] = (x[keep], y[keep], w[keep])
        rest[arm] = float((w * (m[f"rest_{col}"] - m["rest_S"]).to_numpy())[keep].sum())
        share[arm] = float(w[keep].sum() / max(w.sum(), 1e-9))
    used = np.unique(np.concatenate([np.concatenate(v[:2]) for v in weight.values()]))
    src = [dv._home(out, sc, p) / "sets" / sc / "corpus" for p in (WAYS if results == "late" else (results,))]
    read = lambda t, **k: pl.concat([pl.read_parquet(s / f"{t}.parquet", **k) for s in src])  # noqa: E731
    g = read("games", columns=["game_key", "event", "deck_key", "draft_id", "skill", "n_games_bucket", "on_play"] + ([] if invent else ["won"])).filter(c("event") == "PremierDraft")
    seen = set(pl.read_parquet(dv._home(out, sc, values) / "sets" / sc / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique().to_list())
    g = g.filter(~c("draft_id").is_in(list(seen))) if results == "late" else g
    assert not seen & set(g["draft_id"].unique().to_list()), "a draft is in both parts"
    g = g.with_row_index("row")
    hands = read("hands").join(g.select("game_key", "row"), on="game_key").select("row", c("card_id").cast(pl.Int64), (c("opening").cast(pl.Int32) + c("drawn").cast(pl.Int32)).alias("k"))
    total = hands.group_by("row").agg(c("k").sum().clip(*SEEN).alias("seen"))
    dc = read("deck_cards").with_columns(c("card_id").cast(pl.Int64)).unique(["deck_key", "card_id"])
    cards = names if invent and invent != "null" else used.tolist()
    t = (g.select("row", "deck_key").join(dc.filter(c("card_id").is_in(cards)).select("deck_key", "card_id", c("n").cast(pl.Int32).clip(1, 3)), on="deck_key").join(total, on="row")
         .join(hands.filter(c("k") > 0).select("row", "card_id", pl.lit(1.0).alias("x")), on=["row", "card_id"], how="left").with_columns(c("x").fill_null(0.0)))
    share_drawn = float(t.filter(c("n") == 1)["x"].mean())
    if invent:
        p = dv.base_chance(g["skill"].cast(pl.Float64).to_numpy())
        if invent != "null":
            eff = truth(out, sc, values, invent, [*seed, 0])
            e = t.select("row", ((c("x") - share_drawn) * c("card_id").replace_strict(eff, default=0.0, return_dtype=pl.Float64)).alias("e"))
            p = p + np.bincount(e["row"].to_numpy(), e["e"].to_numpy(), len(g)) / (100 * share_drawn)
            t = t.filter(c("card_id").is_in(used.tolist()))
        won = (np.random.default_rng([*seed, 1]).random(len(g)) < np.clip(p, 0.02, 0.98)).astype(float)
    else:
        won = g["won"].to_numpy().astype(float)
    group = rf.codes(*(g[k].cast(pl.Utf8).fill_null("?").to_list() for k in ("skill", "n_games_bucket", "on_play")))
    won = won - (np.bincount(group, won) / np.bincount(group))[group]
    row, card = t["row"].to_numpy(), np.searchsorted(used, t["card_id"].to_numpy())
    st = np.unique(card.astype(np.int64) * 1000 + t["n"].to_numpy() * 100 + t["seen"].to_numpy(), return_inverse=True)[1]
    d, infl = drawn_effects(won[row], card, t["x"].to_numpy(), st, len(used))
    draft = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1][row]
    res = dict(share_drawn=share_drawn, games=len(g))
    for arm, (x, y, w) in weight.items():
        i, j = np.searchsorted(used, x), np.searchsorted(used, y)
        ok = np.isfinite(d[i]) & np.isfinite(d[j])
        W = np.bincount(i[ok], w[ok], len(used)) - np.bincount(j[ok], w[ok], len(used))
        q = np.bincount(draft, W[card] * infl) * 100 * share_drawn
        app = num.select("card_id", c("v_s").fill_null(0.0)).rows()
        v = np.array([dict(app)[k] for k in used.tolist()])
        top = sorted(range(len(used)), key=lambda k: -abs(W[k]))[:8]
        res[arm] = dict(gain=float(np.nansum(W * np.nan_to_num(d)) * 100 * share_drawn + rest[arm]), se=float(np.sqrt((q ** 2).sum())), expected=float((W * v).sum() + rest[arm]),
                        covered=share[arm] * float(w[ok].sum() / max(w.sum(), 1e-9)),
                        cards=[(num.filter(c("card_id") == int(used[k]))["name"][0], round(float(W[k]), 3), round(float(d[k]) * 100 * share_drawn, 2), round(float(v[k]), 2)) for k in top])
    return res


def _load(first: Path, out: Path, sc: str, results: str, values: str, invent: str | None, seed) -> dict:
    """The real drafts of a part; in an invented world the same card effects as in `shuffle` decide who wins."""
    plain, eff = dv._numbers, truth(out, sc, values, invent, [*seed, 3, 0]) if invent in ("score", "pull") else None

    def numbers(o, s, part):
        num = plain(o, s, part)
        return num if eff is None or part != results else {k: dict(r, v_d=eff.get(r["card_id"])) for k, r in num.items()}

    dv._numbers = numbers
    try:
        return dv.load_picks(first, out, sc, results, values, "model" if eff else invent, [*seed, 1])
    finally:
        dv._numbers = plain


def _job(j) -> tuple[str, dict]:
    first, out, sc, results, values, boot, invent, seed = j
    r = dv.analyse(_load(Path(first), Path(out), sc, results, values, invent, seed), boot, [*seed, 2], boot_skill=0) if boot else {}
    r["shuffle"] = shuffle(Path(out), sc, results, values, invent, [*seed, 3])
    print(f"{sc} results {results} done", flush=True)
    return f"{sc}_{results}", r


def _run(a, boot: int, parts, seed: int) -> dict:
    jobs = [(a.first, a.out, sc, res, val, boot, a.invent, [seed, i, j]) for i, sc in enumerate(SETS) for j, (res, val) in enumerate(parts)]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        return dict(ex.map(_job, jobs))


def _tail(a) -> str:
    return f"_{a.invent}" if a.invent else ""


def cmd_run(a) -> None:
    (Path(a.out) / f"parts{_tail(a)}.json").write_text(json.dumps(_run(a, a.boot, dv.PARTS, a.seed)), encoding="utf-8")


def drawn_gap(parts: dict, arm: str, sets=SETS, ways=WAYS, z: float = Z) -> list[float]:
    """(value, low, high): mean of the sets, each the mean of its ways."""
    q = [parts[f"{s}_{w}"]["shuffle"][arm] for s in sets for w in ways]
    v, se = float(np.mean([x["gain"] for x in q])), math.sqrt(sum(x["se"] ** 2 for x in q)) / len(q)
    return [v, v - z * se, v + z * se]


def summarise(parts: dict) -> dict:
    def pick_gap(x, ref="S", kind="gap", sets=SETS, ways=WAYS, picks=PICKS):
        """(value, low, high) of the sum over `picks` of effect(x) - effect(ref) in the drafts' match win rate."""
        def mean(get):
            return np.mean([np.mean([sum(np.asarray(get(parts[f"{s}_{w}"])[f"{kind}|{k}|{x}"]) - np.asarray(get(parts[f"{s}_{w}"])[f"{kind}|{k}|{ref}"]) for k in picks) for w in ways], axis=0) for s in sets], axis=0)

        return [float(mean(lambda r: r["point"])), *rf.interval(mean(lambda r: r["draws"]), 0.975)]

    res = {}
    for arm, o in ARMS.items():
        g, p = drawn_gap(parts, arm), pick_gap(o)
        per_set, dirs = {s: drawn_gap(parts, arm, (s,)) for s in SETS}, {w: drawn_gap(parts, arm, ways=(w,)) for w in WAYS}
        verdict, lines = decide(g, {s: v[0] for s, v in per_set.items()}, {w: v[0] for w, v in dirs.items()}, p)
        q = {k: r["shuffle"][arm] for k, r in parts.items()}
        res[arm] = dict(verdict=verdict, lines=lines, gain=g, picks=p, per_set=per_set, directions=dirs, unseen_sets=drawn_gap(parts, arm, UNSEEN), late=drawn_gap(parts, arm, ways=("late",)),
                        if_scores_right=float(np.mean([q[f"{s}_{w}"]["expected"] for s in SETS for w in WAYS])), covered=float(np.mean([x["covered"] for x in q.values()])),
                        picks_blind=pick_gap("D", kind="blind") if o == "D" else None, picks_per_set={s: pick_gap(o, sets=(s,)) for s in SETS}, picks_late=pick_gap(o, ways=("late",)),
                        against_drafters=pick_gap(o, "drafters"), cards={k: x["cards"][:5] for k, x in q.items() if not k.endswith("late")})
    return dict(**res, today_against_drafters=pick_gap("S", "drafters"), drafts={k: r["n"] for k, r in parts.items()}, games={k: r["shuffle"]["games"] for k, r in parts.items()})


def cmd_worlds(a) -> None:
    """Lines 1 to 3 in several invented worlds (line 4 needs the bootstrap of `run`)."""
    res = []
    for i in range(a.n):
        parts = _run(a, 0, dv.PARTS[:2], a.seed + 100 + i)
        for arm in ARMS:
            g = drawn_gap(parts, arm)
            v, lines = decide(g, {s: drawn_gap(parts, arm, (s,))[0] for s in SETS}, {w: drawn_gap(parts, arm, ways=(w,))[0] for w in WAYS}, (0, 0, 0))
            res.append(dict(arm=arm, verdict=v, gain=g, lines=lines))
    (Path(a.out) / f"worlds{_tail(a)}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in sorted(res, key=lambda r: r["arm"]):
        print("world:", r["arm"], r["verdict"], [round(v, 3) for v in r["gain"]], [k for k, v in r["lines"].items() if not v])


def cmd_report(a) -> None:
    s = summarise(json.loads((Path(a.out) / f"parts{_tail(a)}.json").read_text(encoding="utf-8")))
    (Path(a.out) / f"result{_tail(a)}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    for k, v in s.items():
        for x, y in v.items() if k in ARMS else ((None, v),):
            print(k, x or "", json.dumps(y)[:700])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, names in (("choose", ("set", "part", "first", "out")), ("run", ("first", "out")), ("worlds", ("first", "out")), ("report", ("out",))):
        s = sub.add_parser(c)
        for n in names:
            s.add_argument(n)
        if c in ("run", "worlds"):
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--seed", type=int, default=1223)
        if c == "run":
            s.add_argument("--boot", type=int, default=2000)
        if c == "worlds":
            s.add_argument("--n", type=int, default=8)
        if c != "choose":
            s.add_argument("--invent", choices=("null", "score", "pull"), required=c == "worlds")
    a = ap.parse_args()
    dict(choose=cmd_choose, run=cmd_run, worlds=cmd_worlds, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
