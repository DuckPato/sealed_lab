"""Live pick's order in packs 2 and 3 with each card's lead in the drafter's color pair added to its score, against today's. docs/pair_score/RULE.md, RULE_2.md

    python scripts/pair_score_check.py run    OUT --homes DIR --old HOME --new HOME [--invent null|pair] [--seed N] [--jobs 4]
    python scripts/pair_score_check.py worlds OUT --homes DIR --old HOME --new HOME --invent W [--n 6]
    python scripts/pair_score_check.py report OUT [--invent W]
    ... run|worlds|report OUT --homes DIR --rule 2 [--invent null|rate]       (RULE_2.md: clear colors only, six other sets, no fresh TRK)

OUT/data/SET.parquet = all picks of a sample of Premier Drafts (draft_id, day, pack_no, pick_no, pick, pack); OUT/numbers/SET_PART.json = the app's card rows of a part's model.
DIR = half models (`builder_confidence_check.py fit`); --old = a scratch home with all games up to the cut, --new = one that also holds the later ones (read only). Results of the part that decides are read in `effects` only.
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
from close_call_order_check import SEEN, drawn_effects, surest  # noqa: E402
from draft_values_picks import base_chance  # noqa: E402

SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
CELLS = (("even", "odd"), ("odd", "even"), ("late", "early"))      # (results, values)
WAYS = ("even", "odd")
ARMS = ("in_hand", "drawn", "plain_rate")      # the last one is reported only
START = 14                    # picks made: the color penalty is full grown (live_pick.PENALTY_FULL_PICKS)
MIN_CELL = 300
COUNT_PENALTY = True          # as the rule was written; False (reported after the verdict): both cards fit the deck finally played, so no color penalty is charged to either
SPREAD_GAMES = 300
DRAFTS = 6000
FRESH_FROM = "2026-12-06"
Z = 2.2414                    # two orders: 97.5% intervals
SETS_2 = ("TMT", "ECL", "TLA", "EOE", "FIN", "TDM")
ARMS_2 = ("in_hand", "plain_rate", "overall_rate")      # the last one is reported only
CLEAR_CARDS = 4               # nonland cards of each of the two colors ...
CLEAR_OTHER = 0.5             # ... and no other color with more than this share of the weaker one's
PAIRS = ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG")


# ---------------------------------------------------------------- pure parts (unit-tested)
def pair_spread(cards: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Real variance of a card's results between pairs (DerSimonian-Laird, summed over cards). `cards` = (result, squared error) per card."""
    top = bottom = 0.0
    for y, v in cards:
        if len(y) < 2:
            continue
        w = 1 / v
        top += float((w * (y - (w * y).sum() / w.sum()) ** 2).sum()) - (len(y) - 1)
        bottom += float(w.sum() - (w ** 2).sum() / w.sum())
    return max(0.0, top / bottom) if bottom > 0 else 0.0


def pair_leads(y: np.ndarray, v: np.ndarray, n: np.ndarray, t2: float) -> tuple[np.ndarray, np.ndarray]:
    """One card's lead in each of its pairs against its games-weighted mean, and the error variance left in each. A single pair: 0."""
    if len(y) < 2 or t2 <= 0:
        return np.zeros(len(y)), np.zeros(len(y))
    w = 1 / (v + t2)
    m = (w * y).sum() / w.sum()
    s = m + t2 / (t2 + v) * (y - m)
    return s - (n * s).sum() / n.sum(), t2 * v / (t2 + v)


def clear_colors(colors: list[str], top: tuple) -> bool:
    """Do the nonland picks (their color strings) show the two colors `top` clearly?"""
    if len(top) != 2:
        return False
    n = {c: sum(c in k for k in colors) for c in "WUBRG"}
    weak = min(n[top[0]], n[top[1]])
    return weak >= CLEAR_CARDS and max(v for c, v in n.items() if c not in top) <= CLEAR_OTHER * weak


def decide_2(gain, per_set: dict, directions: dict, own: float) -> tuple[str, dict[str, bool]]:
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 5, confirmed=all(v > 0 for v in directions.values()), own_worth=own > 0)
    return ("PASS" if all(lines.values()) else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


def decide(gain, per_set: dict, directions: dict, fresh) -> tuple[str, dict[str, bool]]:
    lines = dict(gain=gain[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 4, confirmed=all(v > 0 for v in directions.values()), fresh=fresh[0] > 0)
    return ("PASS" if all(lines.values()) else "WORSE" if gain[2] < 0 else "INCONCLUSIVE"), lines


# ---------------------------------------------------------------- games in which the shuffler decides
def hands_table(srcs: list[Path], events, skip: set | None = None, since: str | None = None, won: bool = True):
    """(games, rows): two-color deck games; one row per game x nonland card of the deck that fits the pair: drawn or not, stratum key."""
    import polars as pl

    c = pl.col
    cols = ["game_key", "event", "fmt", "deck_key", "draft_id", "draft_time", "skill", "n_games_bucket", "on_play", "main_colors"] + (["won"] if won else [])
    read = lambda t, **k: pl.concat([pl.read_parquet(s / f"{t}.parquet", **k) for s in srcs])  # noqa: E731
    g = read("games", columns=cols).filter(events)
    if skip is not None:
        g = g.filter(~c("draft_id").is_in(list(skip)))
    if since:
        g = g.filter(c("draft_time").cast(pl.Utf8).str.slice(0, 10) >= since)
    key = {m: "".join(x for x in "WUBRG" if x in (m or "")) for m in g["main_colors"].unique().to_list()}
    g = g.with_columns(c("main_colors").replace_strict(key, return_dtype=pl.Utf8).alias("pair")).filter(c("pair").is_in(PAIRS)).with_row_index("row")
    cards = pl.read_parquet(srcs[0] / "cards.parquet").filter(~c("is_land") & ~c("is_basic")).select(c("card_id").cast(pl.Int64), c("colors").fill_null(""))
    fits = pl.DataFrame([(int(i), p) for i, k in cards.iter_rows() for p in PAIRS if set(k) <= set(p)], schema=["card_id", "pair"], orient="row")
    hands = read("hands").join(g.select("game_key", "row"), on="game_key").select("row", c("card_id").cast(pl.Int64), (c("opening").cast(pl.Int32) + c("drawn").cast(pl.Int32)).alias("k"))
    total = hands.group_by("row").agg(c("k").sum().clip(*SEEN).alias("seen"))
    dc = read("deck_cards").with_columns(c("card_id").cast(pl.Int64)).unique(["deck_key", "card_id"]).select("deck_key", "card_id", c("n").cast(pl.Int32).clip(1, 3))
    t = (g.select("row", "deck_key", "pair").join(dc, on="deck_key").join(fits, on=["card_id", "pair"]).join(total, on="row")
         .join(hands.filter(c("k") > 0).select("row", "card_id", pl.lit(1.0).alias("x")), on=["row", "card_id"], how="left").with_columns(c("x").fill_null(0.0))
         .select("row", "card_id", "pair", "n", "seen", "x"))
    return g, t


def _group_free(g, won: np.ndarray) -> np.ndarray:
    group = np.unique(np.array([hash(t) for t in g.select("skill", "n_games_bucket", "on_play").iter_rows()]), return_inverse=True)[1]
    return won - (np.bincount(group, won) / np.bincount(group))[group]


def cell_effects(g, t, won: np.ndarray) -> dict:
    """Drawn minus not drawn, per card x pair and per card (over all pairs, compared within pairs), with every row's influence."""
    won = _group_free(g, won)
    row, card = t["row"].to_numpy(), t["card_id"].to_numpy().astype(np.int64)
    pair = t["pair"].replace_strict({p: i for i, p in enumerate(PAIRS)}, return_dtype=t["row"].dtype).to_numpy().astype(np.int64)
    keys, cell = np.unique(card * 10 + pair, return_inverse=True)
    ids, one = np.unique(card, return_inverse=True)
    st = np.unique((card * 10 + pair) * 1000 + t["n"].to_numpy() * 100 + t["seen"].to_numpy(), return_inverse=True)[1]
    x, w = t["x"].to_numpy(), won[row]
    d, infl = drawn_effects(w, cell, x, st, len(keys))
    d1, infl1 = drawn_effects(w, one, x, st, len(ids))
    draft = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1][row]
    return dict(keys=[(int(k // 10), PAIRS[k % 10]) for k in keys], n=np.bincount(cell), d=d, infl=infl, cell=cell, ids=ids, d1=d1, infl1=infl1, one=one, draft=draft)


# ---------------------------------------------------------------- the leads, from the values part only
def lead_tables(corpus: Path) -> dict:
    """{arm: {(card, pair): (lead, error variance)}} in points of win rate per copy; also the plain win rates per pair and the share drawn."""
    import polars as pl

    from sealed_lab import pair_cards as PC

    c = pl.col
    g, t = hands_table([corpus], c("fmt") == "draft")
    share = float(t.filter(c("n") == 1)["x"].mean())
    res: dict = dict(share=share)
    pc = PC.compute(pl.read_parquet(corpus / "games.parquet"), pl.scan_parquet(corpus / "hands.parquet"), pl.read_parquet(corpus / "cards.parquet"), "draft")
    rows = {"in_hand": {}, "drawn": {}}
    for q in pc["cards"]:
        got = [r for r in q["rows"] if not r["splash"]]
        if got:
            rows["in_hand"][q["card_id"]] = ([r["pair"] for r in got], *(np.array([r[k] for r in got], float) for k in ("eff_raw", "se", "n")))
    avg = {p["key"]: p["gih_wr"] for p in pc["pairs"]}
    res["plain_rate"] = {(q["card_id"], r["pair"]): (r["wr"] * r["n"] + avg[r["pair"]] * 200) / (r["n"] + 200) for q in pc["cards"] for r in q["rows"] if not r["splash"]}
    got = {(q["card_id"], r["pair"]): (r["eff"], r["se"]) for q in pc["cards"] for r in q["rows"] if not r["splash"]}
    res["rate"] = {k: v[0] * share for k, v in got.items()}                       # how its games went in the pair, players' skill taken out, shrunk
    res["rate_left"] = {k: share ** 2 * pc["tau"] ** 2 * v[1] ** 2 / (pc["tau"] ** 2 + v[1] ** 2) for k, v in got.items()}
    h = (pl.scan_parquet(corpus / "hands.parquet").filter((c("opening").cast(pl.Int32) + c("drawn").cast(pl.Int32)) > 0).select("game_key", "card_id").unique()
         .join(pl.scan_parquet(corpus / "games.parquet").filter(c("fmt") == "draft").select("game_key", "won"), on="game_key").group_by("card_id").agg(pl.len().alias("n"), c("won").cast(pl.Float64).sum().alias("w")).collect())
    mean = float(h["w"].sum() / h["n"].sum())
    wr = {int(i): 100 * (w + 200 * mean) / (n + 200) for i, n, w in h.select("card_id", "n", "w").iter_rows()}
    res["overall_rate"] = {k: wr[k[0]] for k in res["plain_rate"] if k[0] in wr}
    res["cards_in_pair"] = {(int(i), p): k for i, p, k in t.group_by("card_id", "pair").len().iter_rows()}
    e = cell_effects(g, t, g["won"].to_numpy().astype(float))
    order = np.argsort(e["cell"], kind="stable")
    cuts = np.append(np.searchsorted(e["cell"][order], np.arange(len(e["keys"]))), len(order))
    by: dict[int, list] = {}
    for i, (cid, p) in enumerate(e["keys"]):
        at = order[cuts[i]:cuts[i + 1]]
        if len(at) >= 30 and np.isfinite(e["d"][i]):
            se = math.sqrt(float((np.bincount(np.unique(e["draft"][at], return_inverse=True)[1], e["infl"][at]) ** 2).sum()))
            if se > 0:
                by.setdefault(cid, []).append((p, 100 * e["d"][i], 100 * se, e["n"][i]))
    for cid, got in by.items():
        rows["drawn"][cid] = ([r[0] for r in got], *(np.array([r[j] for r in got], float) for j in (1, 2, 3)))
    for arm, tab in rows.items():
        t2 = pair_spread([(y[n >= SPREAD_GAMES], s[n >= SPREAD_GAMES] ** 2) for _, y, s, n in tab.values()])
        res[arm + "_spread"] = math.sqrt(t2)
        res[arm] = {}
        for cid, (ps, y, s, n) in tab.items():
            lead, left = pair_leads(y, s ** 2, n, t2)
            for p, a, b in zip(ps, lead, left):
                res[arm][(cid, p)] = (float(a) * share, float(b) * share ** 2)
    return res


# ---------------------------------------------------------------- what each order takes (no result is read)
def choices(numbers: dict, leads: dict, picks, drafts: set, sc: str, clear: bool = False) -> list[tuple]:
    """(draft_id, pick number, today, {arm: card}, rest of the score of each) for every pick from the 15th on where the picks show two colors."""
    import os

    os.environ.setdefault("SEALED_LAB_HOME", "nowhere")
    from sealed_lab import live_pick as lp

    rows, floor = {}, numbers["floor"]
    for r in numbers["rows"]:
        v = None if r["beta"] is None else float(r["beta"]) * lp.PP_SCALE
        rest = float(r["help"] or 0.0) + (lp.LAND_SHIFT_SCALE * floor if r["is_land"] else 0.0)
        r = dict(r, v=v, rest=rest, err=None if r["se"] is None else float(r["se"]) * lp.PP_SCALE, basic=lp.is_basic_land(r, r["name"]))
        rows[r["name"]] = r
        rows.setdefault(r["front"], r)
    memo: dict = {}

    def card(top: tuple, name: str):
        """(card id, rest of the score, score, error, sort tail, lead per arm, plain rate) for a pair of colors."""
        k = (top, name)
        if k not in memo:
            r = rows.get(name)
            if r is None or r["basic"]:
                memo[k] = None
            else:
                fit = lp.fit_in_pool(r, dict(by_value=True, pool_open=len(top) < 2, top_colors=list(top)))[1]
                rest = r["rest"] - lp.color_penalty_pp(fit, START)
                p, ok = "".join(top), len(top) == 2 and fit == 3 and not r["is_land"]
                lead = {a: leads[a].get((r["card_id"], p), (0.0,))[0] if ok else 0.0 for a in ("in_hand", "drawn")}
                memo[k] = (r["card_id"], rest, None if r["v"] is None else r["v"] + rest, r["err"], (-fit, r["name"]), lead, leads["plain_rate"].get((r["card_id"], p)) if ok else None, r["is_land"], rest if COUNT_PENALTY and not clear else r["rest"], leads["overall_rate"].get((r["card_id"], p)) if ok else None)
        return memo[k]

    def first(cs: list, arm: str | None):
        s = sorted(((c[2] is None, -((c[2] or 0.0) + (c[5][arm] if arm else 0.0)), *c[4]), i) for i, c in enumerate(cs))
        o = [cs[i] for _, i in s]
        return o[surest([(None if c[2] is None else c[2] + (c[5][arm] if arm else 0.0), c[3]) for c in o], lp.CLOSE_CALL_Z)]

    out, cur, made, top, checked = [], None, [], (), 0
    raw = numbers["rows"]
    for d, pack_no, pick_no, taken, pack in picks.select("draft_id", "pack_no", "pick_no", "pick", "pack").iter_rows():
        if d not in drafts:
            continue
        if d != cur:
            cur, made = d, []
        if len(made) >= START and pack:
            top = tuple(sorted(lp.value_top_colors([rows[m] for m in made if m in rows], floor), key=lp.COLORS.index))
            if clear and not clear_colors([rows[m]["colors"] or "" for m in made if m in rows and not rows[m]["is_land"]], top):
                made.append(taken)
                continue
            pk = list(dict.fromkeys(pack.split("|")))
            cs = [x for x in (card(top, n) for n in pk) if x is not None]
            if cs:
                now = first(cs, None)
                got = {a: first(cs, a) for a in ("in_hand", "drawn")}
                rated = [x for x in cs if x[6] is not None]
                got["plain_rate"] = max(rated, key=lambda x: x[6]) if rated else now
                rated = [x for x in cs if x[9] is not None]
                got["overall_rate"] = max(rated, key=lambda x: x[9]) if rated else now
                out.append((d, len(made), now[0], now[8], now[7], {a: (x[0], x[8], x[7]) for a, x in got.items()}))
                if len(out) % 9001 == 5:                       # the app's own function must take today's card
                    r = lp.rank_pack_from_rows(sc, raw, pk, list(made), fmt=numbers["fmt"], sort="color_penalty", land_shift_pp=lp.LAND_SHIFT_SCALE * floor, floor_pp=floor,
                                               help_pp={q["card_id"]: q["help"] for q in raw})["cards"][0]
                    assert r["card_id"] == now[0], (r["name"], now, pk, made)
                    checked += 1
        made.append(taken)
    print(f"{sc}: {len(out)} picks, {checked} checked against the app", flush=True)
    return out


# ---------------------------------------------------------------- one cell
def cell(j) -> tuple[str, dict]:
    sc, results, values, a, seed = j
    import polars as pl

    c = pl.col
    out, homes = Path(a["out"]), Path(a["homes"])
    home = lambda h, p: Path(h) / "sets" / p / "corpus"  # noqa: E731
    fresh = results == "fresh"
    vsrc = home(a["old"], sc) if fresh else home(homes / f"{sc}_{values}", sc)
    rsrc = [home(a["new"], sc)] if fresh else [home(homes / f"{sc}_{p}", sc) for p in (WAYS if results == "late" else (results,))]
    invent, second = a["invent"], a.get("rule") == 2
    num = json.loads((out / "numbers" / f"{sc}_{'full' if fresh else values}.json").read_text(encoding="utf-8"))
    leads = lead_tables(vsrc)
    seen = set(pl.read_parquet(vsrc / "games.parquet", columns=["draft_id"])["draft_id"].unique().to_list())
    g, t = hands_table(rsrc, c("event") == "PremierDraft", skip=seen if results in ("late", "fresh") else None, since=FRESH_FROM if fresh else None, won=not invent)
    assert not seen & set(g["draft_id"].unique().to_list()), "a draft is in both parts"
    # the numbers' card ids -> the results' card ids (they differ only if a set's card list changed)
    names = dict(pl.read_parquet(rsrc[0] / "cards.parquet").select("name", c("card_id").cast(pl.Int64)).iter_rows())
    same = {r["card_id"]: names.get(r["name"]) for r in num["rows"]}
    final = {d: p for d, p in g.group_by("draft_id", "pair").len().sort("len", "pair").select("draft_id", "pair").iter_rows()}       # the pair most of its games were played in
    alld = set(pl.concat([pl.read_parquet(s / "games.parquet", columns=["draft_id", "event"]) for s in rsrc]).filter(c("event") == "PremierDraft")["draft_id"].unique().to_list()) - seen
    picks = pl.read_parquet(out / "data" / f"{sc}.parquet")
    if fresh:
        picks = picks.filter(c("day") >= FRESH_FROM)
    have = sorted(alld & set(picks["draft_id"].unique().to_list()))
    have = [have[i] for i in np.random.default_rng(1227).permutation(len(have))[:DRAFTS]]
    ch = choices(num, leads, picks, set(have), sc, second)
    share = leads["share"]
    cols = {r["card_id"]: set(r["colors"] or "") for r in num["rows"]}
    if invent:
        rng = np.random.default_rng([*seed, 0])
        eff = {r["card_id"]: float(r["beta"] or 0) * 24.75 + rng.normal() * float(r["se"] or 0) * 24.75 for r in sorted(num["rows"], key=lambda r: r["card_id"])}
        true = {(k, p): eff.get(k, 0.0) for k in eff for p in PAIRS}
        if invent == "pair":
            for k, (m, v) in sorted(leads["in_hand"].items()):
                true[k] = eff.get(k[0], 0.0) + m + rng.normal() * math.sqrt(v)
        if invent == "rate":
            for p in PAIRS:
                ks = sorted(k for k in leads["rate"] if k[1] == p)
                n = np.array([leads["cards_in_pair"].get(k, 0) for k in ks], float)
                if n.sum():
                    shift = float((n * np.array([eff.get(k[0], 0.0) - leads["rate"][k] for k in ks])).sum() / n.sum())
                    for k in ks:
                        true[k] = leads["rate"][k] + shift + rng.normal() * math.sqrt(leads["rate_left"][k])
        tab = pl.DataFrame([(same[k], p, v) for (k, p), v in true.items() if same[k] is not None], schema=["card_id", "pair", "e"], orient="row")
        e = t.join(tab, on=["card_id", "pair"], how="left", maintain_order="left")["e"].fill_null(0.0).to_numpy()
        p = base_chance(g["skill"].cast(pl.Float64).to_numpy()) + np.bincount(t["row"].to_numpy(), (t["x"].to_numpy() - share) * e, len(g)) / (100 * share)
        won = (rng.random(len(g)) < np.clip(p, 0.02, 0.98)).astype(float)
    else:
        won = g["won"].to_numpy().astype(float)
    e = cell_effects(g, t, won)
    at, at1 = {k: i for i, k in enumerate(e["keys"])}, {int(k): i for i, k in enumerate(e["ids"])}
    where = lambda k, p: (("c", at[(k, p)]) if (k, p) in at and e["n"][at[(k, p)]] >= MIN_CELL and np.isfinite(e["d"][at[(k, p)]]) else ("o", at1[k]) if k in at1 and np.isfinite(e["d1"][at1[k]]) else None)  # noqa: E731
    res: dict = dict(share=share, games=len(g), drafts=len(have), picks=len(ch), spread={k: leads[k + "_spread"] for k in ("in_hand", "drawn")})
    name = {r["card_id"]: r["name"] for r in num["rows"]}
    for arm in ARMS_2 if second else ARMS:
        Wc, Wo, rest, changed, used, swaps = np.zeros(len(e["d"])), np.zeros(len(e["d1"])), 0.0, 0, 0, {}
        for d, _n, now, r0, land0, got in ch:
            x, r1, land1 = got[arm]
            if x == now:
                continue
            changed += 1
            p = final.get(d)
            if p is None or land0 or land1 or not (cols[x] | cols[now]) <= set(p):
                continue
            i, k = where(same[x], p), where(same[now], p)
            if i is None or k is None:
                continue
            used += 1
            rest += r1 - r0
            for (kind, pos), s in ((i, 1.0), (k, -1.0)):
                (Wc if kind == "c" else Wo)[pos] += s
            swaps[(x, now, p)] = swaps.get((x, now, p), 0) + 1
        n = len(have)
        infl = Wc[e["cell"]] * e["infl"] + Wo[e["one"]] * e["infl1"]
        q = np.bincount(e["draft"], infl) * 100 * share / n
        gain = (float(np.nansum(Wc * np.nan_to_num(e["d"])) + np.nansum(Wo * np.nan_to_num(e["d1"]))) * 100 * share + rest) / n
        top = sorted(swaps.items(), key=lambda s: -s[1])[:12]
        res[arm] = dict(gain=gain, se=float(np.sqrt((q ** 2).sum())), changed=changed / max(len(ch), 1), counted=used / max(changed, 1), rest=rest / n,
                        swaps=[(name[x], name[o], p, k, round(100 * share * float((e["d"][at[(same[x], p)]] if (same[x], p) in at else np.nan) - (e["d"][at[(same[o], p)]] if (same[o], p) in at else np.nan)), 2)) for (x, o, p), k in top])
    print(f"{sc} results {results}: " + ", ".join(f"{m} changes {res[m]['changed']:.1%}" for m in (ARMS_2 if second else ARMS)), flush=True)
    return f"{sc}_{results}", res


# ---------------------------------------------------------------- together
def _jobs(a, seed: int, late: bool = True) -> list:
    o = {k: str(Path(getattr(a, k) or ".").resolve()) for k in ("out", "homes", "old", "new")} | dict(invent=a.invent, rule=a.rule)
    if a.rule == 2:
        sets = tuple(a.sets.split(",")) if a.sets else SETS_2
        return [(s, r, v, o, [seed, i, k]) for i, s in enumerate(sets) for k, (r, v) in enumerate(CELLS[:2])]
    cells = [(s, r, v) for s in SETS for r, v in CELLS if late or r != "late"] + [("TRK", "fresh", "full")]
    return [(s, r, v, o, [seed, SETS.index(s), k]) for k, (s, r, v) in enumerate(cells)]


def _run(a, seed: int, late: bool = True) -> dict:
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        return dict(ex.map(cell, _jobs(a, seed, late)))


def pooled(parts: dict, arm: str, keys: list[str], z: float = Z) -> list[float]:
    q = [parts[k][arm] for k in keys]
    v, se = float(np.mean([x["gain"] for x in q])), math.sqrt(sum(x["se"] ** 2 for x in q)) / len(q)
    return [round(v, 4), round(v - z * se, 4), round(v + z * se, 4)]


def summarise(parts: dict) -> dict:
    res = {}
    for arm in ARMS:
        per = {s: pooled(parts, arm, [f"{s}_{w}" for w in WAYS]) for s in SETS}
        dirs = {w: pooled(parts, arm, [f"{s}_{w}" for s in SETS]) for w in WAYS}
        gain, fresh = pooled(parts, arm, [f"{s}_{w}" for s in SETS for w in WAYS]), pooled(parts, arm, ["TRK_fresh"])
        verdict, lines = decide(gain, {k: v[0] for k, v in per.items()}, {k: v[0] for k, v in dirs.items()}, fresh)
        res[arm] = dict(verdict=verdict if arm != "plain_rate" else "(reported only)", lines=lines, gain=gain, per_set=per, directions=dirs, fresh=fresh,
                        late=pooled(parts, arm, [f"{s}_late" for s in SETS]) if "TRK_late" in parts else None,
                        changed=round(float(np.mean([parts[f"{s}_{w}"][arm]["changed"] for s in SETS for w in WAYS])), 4), counted=round(float(np.mean([parts[f"{s}_{w}"][arm]["counted"] for s in SETS for w in WAYS])), 4))
    return res


def summarise_2(parts: dict) -> dict:
    sets, res = list(dict.fromkeys(k.split("_")[0] for k in parts)), {}
    for arm in ARMS_2:
        per = {s: pooled(parts, arm, [f"{s}_{w}" for w in WAYS]) for s in sets}
        dirs = {w: pooled(parts, arm, [f"{s}_{w}" for s in sets]) for w in WAYS}
        gain, q = pooled(parts, arm, list(parts)), [p[arm] for p in parts.values()]
        own = float(np.mean([x["gain"] - x["rest"] for x in q]))
        verdict, lines = decide_2(gain, {k: v[0] for k, v in per.items()}, {k: v[0] for k, v in dirs.items()}, own)
        res[arm] = dict(verdict=verdict if arm != "overall_rate" else "(reported only)", lines=lines, gain=gain, own_worth=round(own, 3), per_set=per, directions=dirs, changed=round(float(np.mean([x["changed"] for x in q])), 3),
                        counted=round(float(np.mean([x["counted"] for x in q])), 3), clear_picks_per_draft=round(float(np.mean([p["picks"] / p["drafts"] for p in parts.values()])), 1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "worlds", "report"))
    ap.add_argument("out")
    for k in ("homes", "old", "new"):
        ap.add_argument("--" + k)
    ap.add_argument("--invent", choices=("null", "pair", "rate"))
    ap.add_argument("--seed", type=int, default=1227)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--rule", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sets", default="", help="rule 2 only: other sets, for the report on sets seen before")
    a = ap.parse_args()
    out, tail = Path(a.out), ("_rule2" if a.rule == 2 else "") + (f"_{a.sets.replace(chr(44), chr(45))}" if a.sets else "") + (f"_{a.invent}" if a.invent else "")
    total = summarise_2 if a.rule == 2 else summarise
    if a.cmd == "run":
        (out / f"parts{tail}.json").write_text(json.dumps(_run(a, a.seed)), encoding="utf-8")
    if a.cmd == "worlds":
        assert a.invent
        for i in range(a.n):
            s = total(_run(a, a.seed + 100 + i, late=False))
            print("world", i, {k: (v["verdict"], v["gain"], v["fresh"][0] if "fresh" in v else v["own_worth"]) for k, v in s.items()}, flush=True)
        return
    s = total(json.loads((out / f"parts{tail}.json").read_text(encoding="utf-8")))
    (out / f"result{tail}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    for arm, v in s.items():
        print(arm, json.dumps(v))


if __name__ == "__main__":
    main()
