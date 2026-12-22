"""The numbers behind a question (`ask.Query`): one pass over the set's games, one small table back.

  - Win rate, game length and mulligans count games; "share of decks" and averages of a deck's cards count each event once, by the deck it
    played most (winning decks play more games and would count more).
  - Intervals (95%) treat the games of one event as one deck's: they are wider than for games that have nothing to do with each other.
  - "At equal player skill": from each game's result the result that players of that 17Lands win rate, with that many games, on that side of the
    play or draw, have on average is taken out.
  - Ends of an axis with few games are put together ("15 or more"), and a point needs MIN_GAMES games.
Read-only: nothing is written, and nothing here goes into the model or the Deck Builder.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

from sealed_lab import ask
from sealed_lab.ask import FORMATS, RANKS, WUBRG, Dim, Kind, Query, Where

log = logging.getLogger(__name__)

MIN_GAMES = 30                    # a point with fewer games is not shown
POINT_GAMES = 120                 # a number axis is cut so that a point has about this many
MIN_CARD_GAMES = 200              # a card in a list of cards needs this many
MAX_BARS = 15
MAX_LINES = 5
MAX_POINTS = 24
MANY_Q, FEW_Q = 0.75, 0.25        # "many artifacts" = the quarter of the decks with the most
Z = 1.96
RATE = ("winrate", "share", "mulligans")
GAMES_COLUMNS = ("game_key", "event", "draft_id", "deck_key", "game_time", "rank", "main_colors", "splash_colors", "opp_colors", "on_play", "num_mulligans", "num_turns", "won", "skill", "n_games_bucket")
ORDER_PRIOR = 200                 # a list of cards is ordered as if each had this many average games more (as card_winrates)


@dataclass
class Tables:
    """A set's tables: polars LazyFrames as the corpus has them."""
    games: pl.LazyFrame
    deck_cards: pl.LazyFrame
    hands: pl.LazyFrame | None
    cards: pl.DataFrame


class NoGames(ValueError):
    """The question is understood, but no games answer it."""


# ------------------------------------------------------------------------------------------------ games with what is asked
def _canon(colors: pl.Series) -> dict[str, str]:
    return {c: "".join(x for x in WUBRG if x in c) for c in colors.unique().to_list() if c is not None}


def _games(q: Query, t: Tables) -> pl.DataFrame:
    dims = [d for d in (q.axis, q.series) if d is not None]
    fmts = next((d.only for d in dims if d.name == "format" and d.only), (q.fmt,))
    events = sorted({e for f in fmts for e in FORMATS[f][1]})
    have = t.games.collect_schema().names()
    g = t.games.select([c for c in GAMES_COLUMNS if c in have]).filter(pl.col("won").is_not_null())
    if events:
        g = g.filter(pl.col("event").is_in(events))
    g = g.collect()
    if g.height == 0:
        raise NoGames("There are no games of this format in the set's files (" + " and ".join(FORMATS[f][0] for f in fmts) + ").")
    for c in ("main_colors", "opp_colors"):
        g = g.with_columns(pl.col(c).replace_strict(_canon(g[c]), default=None, return_dtype=pl.String).fill_null(""))
    if any(x.name == "rank" for x in (*dims, *q.where)) and g["rank"].null_count() == g.height:
        raise NoGames(f"17Lands gives no player rank for {' and '.join(FORMATS[f][0] for f in fmts)} games.  Premier Draft games have it.")
    return g.with_columns(splash_colors=pl.col("splash_colors").fill_null(""), won=pl.col("won").cast(pl.Float64))


def _column(d: Dim | Where) -> str:
    return f"n:{d.kind.text}" if d.name in ("count", "has") else {"colors": "main_colors", "opp": "opp_colors", "play": "on_play", "turns": "num_turns", "mulligans": "num_mulligans", "format": "event",
                                                                "week": "game_time", "day": "game_time", "days": "game_time", "splash": "splash_colors"}.get(d.name, d.name)


def _deck_features(q: Query, g: pl.DataFrame, t: Tables) -> pl.DataFrame:
    """The games with, per deck, how many it has of every kind asked for, its size and its mean mana value."""
    things = [d for d in (q.axis, q.series, q.of) if d is not None] + list(q.where)
    kinds = {x.kind.text: x.kind for x in things if x.kind is not None and x.name in ("count", "has")}
    kinds |= {k.text: k for d in (q.axis, q.series) if d is not None and d.name == "cards" for k in d.only}
    names = {x.name for x in things}
    dc = t.deck_cards.select("deck_key", "card_id", pl.col("n").cast(pl.Int64)).join(g.lazy().select("deck_key").unique(), on="deck_key", how="semi")
    if kinds:
        ids = sorted({i for k in kinds.values() for i in k.ids})
        f = dc.filter(pl.col("card_id").is_in(ids)).group_by("deck_key").agg([pl.col("n").filter(pl.col("card_id").is_in(list(k.ids))).sum().alias(f"n:{n}") for n, k in kinds.items()]).collect()
        g = g.join(f, on="deck_key", how="left").with_columns([pl.col(f"n:{n}").fill_null(0) for n in kinds])
    if "mv" in names:
        c = t.cards.filter(~pl.col("is_land").fill_null(False)).select(pl.col("card_id"), pl.col("mana_value").cast(pl.Float64).fill_null(0.0))
        f = dc.join(c.lazy(), on="card_id").group_by("deck_key").agg(mv=(pl.col("n") * pl.col("mana_value")).sum() / pl.col("n").sum()).collect()
        g = g.join(f, on="deck_key", how="left")
    if "size" in names:
        g = g.join(dc.group_by("deck_key").agg(size=pl.col("n").sum()).collect(), on="deck_key", how="left")
    return g.with_columns(ncolors=pl.col("main_colors").str.len_chars())


def _one_per_event(g: pl.DataFrame) -> pl.DataFrame:
    """One row per event: the deck it played most (the last one of a tie)."""
    n = g.group_by("draft_id", "deck_key").agg(pl.len().alias("_n"), pl.col("game_time").max().alias("_t"))
    best = n.sort("_n", "_t", "deck_key", descending=[True, True, False]).unique("draft_id", keep="first", maintain_order=True).select("draft_id", "deck_key")
    return g.join(best, on=["draft_id", "deck_key"], how="semi").sort("game_time").unique("draft_id", keep="first", maintain_order=True)


def _colors_match(c: tuple[str, str], col: str) -> pl.Expr:
    how, letters = c
    return pl.col(col).str.contains(letters, literal=True) if how == "has" else pl.col(col) == letters


def _test(w: Where, g: pl.DataFrame, notes: list[str]) -> pl.Expr:
    """The condition as an expression over the games of `_deck_features`."""
    col = _column(w)
    if w.name == "colors" or w.name == "opp":
        return _colors_match(w.values[0], col)
    if w.name == "rank":
        return pl.col("rank").is_in(list(w.values))
    if w.name == "play":
        return pl.col("on_play") == w.values[0]
    if w.name == "splash":
        return (pl.col("splash_colors") != "") == w.values[0]
    if w.name == "days":
        first, last = g["game_time"].min(), g["game_time"].max()
        d = timedelta(days=float(w.hi or 1))
        return pl.col("game_time") < first + d if w.values[0] == "first" else pl.col("game_time") >= last - d
    if w.values:                                          # many / few
        s = (_one_per_event(g) if w.name in ("count", "mv") else g)[col].drop_nulls()
        whole = w.name != "mv" and w.name != "skill"
        cut = float(s.quantile(MANY_Q if w.values[0] == "many" else FEW_Q, "nearest") or 0)
        if w.values[0] == "many":
            cut = max(cut, 1.0) if whole else cut
        what = ask.where_text(w).removeprefix("with ").capitalize()
        shown = f"{cut:.0f}" if whole else f"{100 * cut:.0f}%" if w.name == "skill" else f"{cut:.1f}"
        notes.append(f"“{what}” means {shown} {'or more' if w.values[0] == 'many' else 'or fewer' if whole else 'or less'}: about the quarter of the decks with the {'most' if w.values[0] == 'many' else 'fewest' if whole else 'least'}."
                     if w.name in ("count", "mv") else f"“{'Good players' if w.values[0] == 'many' else 'Weak players'}”: a 17Lands win rate of {shown} or {'more' if w.values[0] == 'many' else 'less'}, about a quarter of the games."
                     if w.name == "skill" else f"“{what}” means {shown} {'or more' if w.values[0] == 'many' else 'or fewer'}.")
        return pl.col(col) >= cut if w.values[0] == "many" else pl.col(col) <= cut
    e = pl.lit(True)
    if w.lo is not None:
        e = e & (pl.col(col) >= w.lo - 1e-9)
    if w.hi is not None:
        e = e & (pl.col(col) <= w.hi + 1e-9)
    return e


def _drawn(kinds: list[Kind], hand: str, t: Tables) -> list[pl.DataFrame]:
    if t.hands is None:
        raise NoGames("This set's files do not say which cards were drawn.")
    seen = pl.col("opening") > 0 if hand == "opening" else (pl.col("opening") > 0) | (pl.col("drawn") > 0)
    return [t.hands.filter(pl.col("card_id").is_in(list(k.ids)) & seen).select("game_key").unique().collect() for k in kinds]


def _expected(g: pl.DataFrame) -> pl.DataFrame:
    """The games with `y` = the result minus what players like this one have on average, plus the average of all."""
    cell = ["event", pl.col("skill").cast(pl.Float64).round(2).fill_null(-1.0).alias("_s"), pl.col("n_games_bucket").fill_null(-1).alias("_b"), "on_play"]
    m = float(g["won"].mean())
    return g.with_columns(cell[1], cell[2]).with_columns(y=pl.col("won") - pl.col("won").mean().over(["event", "_s", "_b", "on_play"]) + m)


# ------------------------------------------------------------------------------------------------ axis and lines
@dataclass
class Buckets:
    column: pl.Expr                   # the bucket number of a game, null = left out
    labels: list[str]
    xs: list[float]                   # where each stands on a number axis
    numeric: bool
    colors: list[str]                 # deck colors of a bucket, for the chart


def _whole(lo: int, hi: int | None, first: bool, last: bool) -> str:
    if first and last:
        return "all"
    if first and hi != lo:
        return f"{hi} or fewer"
    if last and hi != lo:
        return f"{lo} or more"
    return str(lo) if hi == lo else f"{lo}–{hi}"


def _cut_whole(s: pl.Series, start: int | None = None) -> list[tuple[int, int]]:
    """(from, to) of the points of a whole-number axis: thin ends joined, at most MAX_POINTS."""
    vc = dict(s.drop_nulls().cast(pl.Int64).value_counts().iter_rows())
    if not vc:
        return []
    lo, hi, n = min(vc), max(vc), sum(vc.values())
    need = min(max(POINT_GAMES, 0.004 * n), 400, max(MIN_GAMES, n / 6))
    a, acc = lo, 0
    while a < hi and (acc := acc + vc.get(a, 0)) < need:
        a += 1
    b, acc = hi, 0
    while b > a and (acc := acc + vc.get(b, 0)) < need:
        b -= 1
    w = max(1, math.ceil((b - a + 1) / min(MAX_POINTS, max(5, n / POINT_GAMES))))             # few games: fewer, wider points
    cuts = [(x, min(x + w - 1, b)) for x in range(a, b + 1, w)]
    cuts = [c for c in cuts if any(vc.get(x) for x in range(c[0], c[1] + 1)) or c in (cuts[0], cuts[-1])]
    cuts[0] = (lo, cuts[0][1])
    cuts[-1] = (cuts[-1][0], hi)
    return cuts


def _buckets(d: Dim, g: pl.DataFrame, line: bool, notes: list[str], of: str = "games") -> Buckets:
    """The points of an axis, or the lines (`line`) of a chart."""
    col = _column(d)
    n = g.height
    if d.name == "has":
        k = ask._q(d.kind)
        return Buckets(pl.when(pl.col(col) > 0).then(0).otherwise(1), [f"with {k}", f"without {k}"], [0, 1], False, ["", ""])
    if d.name in ("count", "turns", "mulligans", "size", "ncolors"):
        cuts = _cut_whole(g[col])
        if line:                                          # three groups with about as many games each
            s = g[col].drop_nulls()
            vals = sorted(s.unique().to_list())
            if len(vals) <= 3:
                cuts = [(int(v), int(v)) for v in vals]
            else:
                a, b = int(s.quantile(1 / 3, "nearest")), int(s.quantile(2 / 3, "nearest"))
                b = b if b > a else a + 1
                cuts = [c for c in ((int(vals[0]), a), (a + 1, b), (b + 1, int(vals[-1]))) if c[0] <= c[1]]
        e, labels, xs = pl.lit(None, dtype=pl.Int64), [], []
        for i, (lo, hi) in enumerate(cuts):
            e = pl.when((pl.col(col) >= lo) & (pl.col(col) <= hi)).then(i).otherwise(e)
            labels.append(_whole(lo, hi, i == 0, i == len(cuts) - 1))
            xs.append(float(hi if i == 0 else lo if i == len(cuts) - 1 else (lo + hi) / 2))
        if line:
            labels = [f"{t} {d.kind.text if d.kind else ask.DIM_TEXT[d.name]}" for t in labels]
        return Buckets(e, labels, xs, True, [""] * len(cuts))
    if d.name in ("mv", "skill"):
        w = 0.2 if d.name == "mv" else 0.04
        cuts = _cut_whole((g[col] / w + 1e-6).floor())
        if line:
            a, b = (float(g[col].drop_nulls().quantile(p, "nearest")) for p in (1 / 3, 2 / 3))
            f = (lambda v: f"{v:.1f}") if d.name == "mv" else (lambda v: f"{100 * v:.0f}%")
            what = "mana value" if d.name == "mv" else "player skill"
            return Buckets(pl.when(pl.col(col).is_null()).then(None).when(pl.col(col) <= a).then(0).when(pl.col(col) <= b).then(1).otherwise(2),
                           [f"{what} up to {f(a)}", f"{f(a)} to {f(b)}", f"over {f(b)}"], [0, 1, 2], True, [""] * 3)
        f = (lambda v: f"{v:.1f}") if d.name == "mv" else (lambda v: f"{100 * v:.0f}%")
        k = (pl.col(col) / w + 1e-6).floor()
        e, labels, xs = pl.lit(None, dtype=pl.Int64), [], []
        for i, (lo, hi) in enumerate(cuts):
            e = pl.when((k >= lo) & (k <= hi)).then(i).otherwise(e)
            top = f((hi + 1) * w)
            labels.append(f"under {top}" if i == 0 else f"{f(lo * w)} or more" if i == len(cuts) - 1 else f"{f(lo * w)}–{top}")
            xs.append((hi + 0.5) * w if i == 0 else (lo + 0.5) * w)
        return Buckets(e, labels, xs, True, [""] * len(cuts))
    if d.name in ("week", "day"):
        t0 = g["game_time"].min().replace(hour=0, minute=0, second=0, microsecond=0)
        w = 7 if d.name == "week" else 1
        k = ((pl.col("game_time") - t0).dt.total_seconds() / 86400 / w).floor().cast(pl.Int64)
        vc = dict(g.select(k.alias("k"))["k"].value_counts().iter_rows())
        ks = [x for x in sorted(vc) if vc[x] >= MIN_GAMES]
        if len(ks) > 1 and d.name == "week" and vc[ks[-1]] < 0.25 * vc[ks[-2]]:             # a week that has only begun
            ks, drop = ks[:-1], ks[-1]
            notes.append(f"The last days ({(t0 + timedelta(days=7 * drop)).strftime('%b %d').replace(' 0', ' ')} on) have too few games for a point of their own.")
        ks = ks[:60]
        e = pl.lit(None, dtype=pl.Int64)
        for i, x in enumerate(ks):
            e = pl.when(k == x).then(i).otherwise(e)
        return Buckets(e, [(t0 + timedelta(days=w * x)).strftime("%b %d").replace(" 0", " ") for x in ks], [float(x) for x in ks], True, [""] * len(ks))
    if d.name == "play":
        return Buckets(pl.when(pl.col("on_play")).then(0).when(~pl.col("on_play")).then(1), ["on the play", "on the draw"], [0, 1], False, ["", ""])
    if d.name == "splash":
        return Buckets(pl.when(pl.col("splash_colors") != "").then(0).otherwise(1), ["with a splash", "without a splash"], [0, 1], False, ["", ""])
    if d.name == "rank":
        have = [r for r in RANKS if r in set(d.only or RANKS) and g.filter(pl.col("rank") == r).height >= MIN_GAMES]
        gone = int(g["rank"].is_null().sum())
        if gone > 0.02 * n:
            notes.append(f"{100 * gone / n:.0f}% of these games carry no rank and are left out.")
        if line and len(have) > MAX_LINES:
            have = have[-MAX_LINES:]
        return Buckets(pl.col("rank").replace_strict({r: i for i, r in enumerate(have)}, default=None, return_dtype=pl.Int64), list(have), list(range(len(have))), False, [""] * len(have))
    if d.name == "format":
        fs = d.only or [f for f in ("premier", "trad", "bo1", "bo3", "picktwo", "contender", "direct", "qualifier") if g.filter(pl.col("event").is_in(list(FORMATS[f][1]))).height >= MIN_GAMES]
        e = pl.lit(None, dtype=pl.Int64)
        for i, f in enumerate(fs):
            e = pl.when(pl.col("event").is_in(list(FORMATS[f][1]))).then(i).otherwise(e)
        return Buckets(e, [FORMATS[f][0] for f in fs], list(range(len(fs))), False, [""] * len(fs))
    if d.name in ("colors", "opp"):
        vc = g.filter(pl.col(col).str.len_chars() > 0)[col].value_counts(sort=True)
        most = [c for c, k in vc.iter_rows() if k >= max(MIN_GAMES, 0.01 * n)][:MAX_LINES if line else MAX_BARS]
        if len(most) < vc.height:
            left = 1 - sum(k for c, k in vc.iter_rows() if c in most) / max(n, 1)
            if left > 0.02:
                notes.append(f"The {len(most)} most played colors; the other {100 * left:.0f}% of the {of} are left out.")
        if d.name == "opp":
            notes.append("An opponent's colors are the ones 17Lands saw in the game.")
        return Buckets(pl.col(col).replace_strict({c: i for i, c in enumerate(most)}, default=None, return_dtype=pl.Int64), list(most), list(range(len(most))), False, list(most))
    raise NoGames(f"This split is not known: {d.name}")


def _lines(d: Dim, g: pl.DataFrame, t: Tables, hand: str, notes: list[str], of: str = "games") -> tuple[pl.DataFrame, list[str], list[str], bool]:
    """The games with their line number `s` (a game can be on two lines: a deck with both cards), the names of the lines, their deck colors, and
    whether the lines have an order (few / usual / many)."""
    if d.name == "cards":
        ks = list(d.only)[:MAX_LINES]
        parts = [g.filter(pl.col(f"n:{k.text}") > 0) for k in ks]
        if hand:
            parts = [p.join(h, on="game_key", how="semi") for p, h in zip(parts, _drawn(ks, hand, t))]
        return pl.concat([p.with_columns(s=pl.lit(i, dtype=pl.Int64)) for i, p in enumerate(parts)]), [k.text for k in ks], [""] * len(ks), False
    if d.name == "colors" and d.only:
        cs = list(d.only)[:MAX_LINES]
        return (pl.concat([g.filter(_colors_match(c, "main_colors")).with_columns(s=pl.lit(i, dtype=pl.Int64)) for i, c in enumerate(cs)]), [ask.colors_text(c) for c in cs],
                [c[1] for c in cs], False)
    b = _buckets(d, g, True, notes, of)
    return g.with_columns(s=b.column.cast(pl.Int64)).filter(pl.col("s").is_not_null()), b.labels, b.colors, b.numeric or d.name == "rank"


# ------------------------------------------------------------------------------------------------ means and intervals
def _means(df: pl.DataFrame, rate: bool) -> pl.DataFrame:
    """Per (s, x): mean of y with its interval, games and events; `df` has s, x, y, draft_id."""
    a = df.group_by("s", "x", "draft_id").agg(W=pl.col("y").sum(), N=pl.len().cast(pl.Float64))
    a = a.group_by("s", "x").agg(W=pl.col("W").sum(), N=pl.col("N").sum(), WW=(pl.col("W") ** 2).sum(), WN=(pl.col("W") * pl.col("N")).sum(), NN=(pl.col("N") ** 2).sum(), decks=pl.len()).sort("s", "x")
    m = (a["W"] / a["N"]).to_numpy()
    G = a["decks"].to_numpy().astype(float)
    var = (a["WW"].to_numpy() - 2 * m * a["WN"].to_numpy() + m * m * a["NN"].to_numpy()) / a["N"].to_numpy() ** 2 * G / np.maximum(G - 1, 1)
    se = np.sqrt(np.maximum(var, 0))
    N = a["N"].to_numpy()
    if rate:                                              # Wilson's interval with as many games as they are worth
        p = np.clip(m, 0, 1)
        se = np.maximum(se, np.sqrt(np.maximum(p * (1 - p), 0) / N))
        eff = np.where(se > 0, p * (1 - p) / np.maximum(se, 1e-12) ** 2, N)
        eff = np.clip(eff, 1, N)
        den = 1 + Z * Z / eff
        c, h = (p + Z * Z / (2 * eff)) / den, Z * np.sqrt(p * (1 - p) / eff + Z * Z / (4 * eff * eff)) / den
        lo, hi = c - h, c + h
    else:
        lo, hi = m - Z * se, m + Z * se
    return a.select("s", "x", "decks", games=pl.col("N").cast(pl.Int64)).with_columns(y=pl.Series(m), lo=pl.Series(lo), hi=pl.Series(hi), se=pl.Series(np.maximum(se, 1e-9)))


def _slope(df: pl.DataFrame) -> tuple[float, float]:
    """(change of y per step of `v`, its standard error), the games of one event together."""
    x, y = df["v"].cast(pl.Float64).to_numpy(), df["y"].to_numpy()
    dx = x - x.mean()
    sxx = float(dx @ dx)
    if sxx <= 0:
        return 0.0, float("inf")
    b = float(dx @ (y - y.mean())) / sxx
    e = (y - y.mean() - b * dx) * dx
    code = df["draft_id"].rank("dense").to_numpy().astype(np.int64) - 1
    return b, float(np.sqrt((np.bincount(code, weights=e) ** 2).sum())) / sxx


def _differ(ys: np.ndarray, ses: np.ndarray) -> bool:
    """Whether the points differ by more than luck (chi-square, 1%)."""
    from scipy.stats import chi2

    if len(ys) < 2:
        return False
    w = 1 / ses ** 2
    m = float((ys * w).sum() / w.sum())
    return bool(chi2.sf(float(((ys - m) ** 2 * w).sum()), len(ys) - 1) < 0.01)


# ------------------------------------------------------------------------------------------------ the answer
def _subject(q: Query) -> tuple[list[Where], list[Where]]:
    """(the conditions the question is about, those that only say which games): "share of WB decks with Locutus at gold" is about Locutus."""
    for names in (("count",), ("colors",), ("splash", "ncolors", "size", "mv"), ("turns", "mulligans"), ("opp", "play", "days", "skill", "rank")):
        s = [w for w in q.where if w.name in names]
        if s:
            return s, [w for w in q.where if w not in s]
    return [], list(q.where)


def _y_label(q: Query) -> tuple[str, str]:
    """(name of the y axis, its unit)."""
    if q.measure == "winrate":
        return "win rate" + (" at equal player skill" if q.adjust else ""), "%"
    if q.measure == "share":
        return "share of games" if ask.per_game(q) else "share of decks", "%"
    if q.measure == "mulligans":
        return "mulligan rate", "%"
    if q.measure == "turns":
        return "turns per game", ""
    return ("mana value per card" if q.of and q.of.name == "mv" else f"{q.of.kind.text} per deck"), ""


def _fmt(v: float, unit: str) -> str:
    return f"{v:.1f}%" if unit == "%" else f"{v:.1f}"


def _pm(v: float) -> str:
    return f"± {v:.1f}" if v >= 0.05 else f"± {v:.2f}"


def _signed(v: float) -> str:
    return ("+" if v >= 0.05 else "−" if v <= -0.05 else "") + f"{abs(v):.1f}"


def _point(r: dict, label: str, x: float, k: float) -> dict:
    return dict(label=label, x=x, y=round(k * r["y"], 2), lo=round(k * r["lo"], 2), hi=round(k * r["hi"], 2), games=int(r["games"]), decks=int(r["decks"]))


def run(q: Query, t: Tables) -> dict:
    """The answer: chart ("line" | "bars" | "cards"), series of points, headline and notes."""
    notes: list[str] = []
    label, unit = _y_label(q)
    base = dict(measure=q.measure, y_label=label, unit=unit, x_label="", chart="bars", series=[], headline="", notes=notes, rows_are="decks" if q.measure == "average" or q.measure == "share" and not ask.per_game(q) else "games")
    g = _games(q, t)
    if q.axis is not None and q.axis.name == "card":
        return dict(base, **_card_list(q, g, t, notes), chart="cards")
    g = _deck_features(q, g, t)
    if q.adjust:
        g = _expected(g)
        notes.append("At equal player skill: what players of the same 17Lands win rate win on average, on the play or the draw, is taken out of every game.")
    rate = q.measure in RATE
    k = 100.0 if rate else 1.0
    subject, rest = _subject(q)
    split = q.measure == "share" and (subject or q.axis is None)
    alone = q.axis is None and q.series is None
    tests = {id(w): _test(w, g, notes) for w in q.where}
    for w in rest if (split or alone) else q.where:
        g = g.filter(tests[id(w)])
    one = [w.kind for w in q.where if w.name == "count" and w.kind.card and w.lo == 1]
    drawn = _drawn(one, q.hand, t) if q.hand and one else []
    if drawn and not alone:
        for h in drawn:
            g = g.join(h, on="game_key", how="semi")
    if base["rows_are"] == "decks":
        g = _one_per_event(g)
    if g.height < MIN_GAMES:
        raise NoGames(f"Only {g.height} {base['rows_are']} fit this question: too few for an answer.")
    if q.measure == "average":
        g = g.with_columns(y=pl.col("mv" if q.of.name == "mv" else f"n:{q.of.kind.text}").cast(pl.Float64)).filter(pl.col("y").is_not_null())
    elif q.measure == "turns":
        g = g.with_columns(y=pl.col("num_turns").cast(pl.Float64)).filter(pl.col("y").is_not_null())
    elif q.measure == "mulligans":
        g = g.with_columns(y=(pl.col("num_mulligans") > 0).cast(pl.Float64)).filter(pl.col("y").is_not_null())
    elif q.measure == "winrate" and not q.adjust:
        g = g.with_columns(y=pl.col("won"))
    elif split:
        ok = pl.lit(True)
        for w in subject:
            ok = ok & tests[id(w)]
        g = g.with_columns(y=ok.fill_null(False).cast(pl.Float64))
    g = g.with_columns(n_all=pl.lit(1))

    if alone:
        return dict(base, **_alone(q, g, subject, rest, tests, drawn, rate, k, unit, notes))
    names, colors, ordered = [""], [""], False
    if q.series is not None:
        whole = g
        g, names, colors, ordered = _lines(q.series, g, t, q.hand if q.series.name == "cards" else "", notes, base["rows_are"])
    elif q.axis.name in ("cards",) or (q.axis.name == "colors" and q.axis.only):              # bars, one per card or colors
        whole = g
        g, labels, colors, _ = _lines(q.axis, g, t, q.hand, notes)
        g = g.with_columns(x=pl.col("s"), s=pl.lit(0, dtype=pl.Int64))
        b = Buckets(pl.col("x"), labels, list(range(len(labels))), False, colors)
        return dict(base, **_finish(q, g, whole, b, [""], [""], False, split, rate, k, unit, notes))
    else:
        whole, g = g, g.with_columns(s=pl.lit(0, dtype=pl.Int64))
    b = _buckets(q.axis, whole, False, notes, base["rows_are"])
    g = g.with_columns(x=b.column.cast(pl.Int64)).filter(pl.col("x").is_not_null())
    return dict(base, **_finish(q, g, whole, b, names, colors, ordered, split, rate, k, unit, notes))


def _finish(q: Query, g: pl.DataFrame, whole: pl.DataFrame, b: Buckets, names: list[str], colors: list[str], ordered: bool, split: bool, rate: bool, k: float, unit: str, notes: list[str]) -> dict:
    """Means per point, the chart's shape and the sentence above it."""
    if g.height == 0:
        raise NoGames("No games fit this question.")
    if q.measure == "share" and not split:
        m = _shares(q, g, whole, b)
    else:
        m = _means(g.select("s", "x", "y", "draft_id"), rate)
    m = m.filter(pl.col("games") >= MIN_GAMES)
    series, stats = [], []
    for s, name in enumerate(names):
        rows = m.filter(pl.col("s") == s).sort("x").to_dicts()
        if not rows:
            continue
        pts = [_point(r, b.labels[r["x"]], b.xs[r["x"]], k) for r in rows]
        for p, r in zip(pts, rows):
            p["colors"] = b.colors[r["x"]]
        series.append(dict(name=name, points=pts, colors=colors[s] if s < len(colors) else ""))
        stats.append((name, rows, pts, g.filter(pl.col("s") == s)))
    if not series:
        raise NoGames("Too few games fit this question to show a point.")
    line = b.numeric and max(len(s["points"]) for s in series) > 2
    if not line and len(series) == 1 and q.axis.name not in ("rank", "play", "has", "splash", "format", "ncolors", "count", "size", "turns", "mulligans", "mv", "skill", "week", "day"):
        series[0]["points"].sort(key=lambda p: -p["y"] if not q.worst else p["y"])                  # colors: best first
    total = dict(games=int(g.height), decks=int(g["draft_id"].n_unique()))
    x = {"count": lambda: (f"copies of {q.axis.kind.text} in the deck" if q.axis.kind.card else f"{q.axis.kind.text} in the deck"), "week": lambda: "week starting"}.get(q.axis.name, lambda: ask.DIM_TEXT.get(q.axis.name, ""))()
    head = _headline(q, stats, b, unit, k)
    out = dict(chart="line" if line else "bars", series=series, x_label=x, ordered=ordered, headline=head, total=total)
    if not line and len(series) == 1 and len(series[0]["points"]) > 2 and q.measure in ("winrate", "turns", "average"):
        out["reference"] = dict(y=round(k * float(g["y"].mean()), 2), label="average")
    return out


def _shares(q: Query, g: pl.DataFrame, whole: pl.DataFrame, b: Buckets) -> pl.DataFrame:
    """Share of decks per point: of each line's decks along a number axis ("how many artifacts do decks play"), of the point's decks along
    weeks or ranks ("popularity of color pairs over time")."""
    c = g.group_by("s", "x").agg(w=pl.len())                         # (one row per deck, or per game: see `ask.per_game`)
    if q.series is not None and q.axis.name in ("week", "day", "rank", "skill", "format"):
        den = whole.with_columns(x=b.column.cast(pl.Int64)).group_by("x").agg(n=pl.len())
        c = c.join(den, on="x")
    elif q.series is not None:
        c = c.join(g.group_by("s").agg(n=pl.len()), on="s")
    else:
        c = c.with_columns(n=pl.lit(whole.height))
    p, n = (c["w"] / c["n"]).to_numpy(), c["n"].to_numpy().astype(float)
    den = 1 + Z * Z / n
    mid, h = (p + Z * Z / (2 * n)) / den, Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    out = c.select("s", "x", decks=pl.col("w").cast(pl.Int64), games=pl.col("n").cast(pl.Int64))
    return out.with_columns(y=pl.Series(p), lo=pl.Series(mid - h), hi=pl.Series(mid + h), se=pl.Series(np.maximum(np.sqrt(p * (1 - p) / n), 1e-9)))


def _among(what: str, rest: list[Where]) -> str:
    """The decks (or games) of a bar with the conditions that hold for every bar: "all other decks" -> "all other UB decks on the play"."""
    c = next((w for w in rest if w.name == "colors"), None)
    if c is not None and "decks" in what.split():
        what = " ".join(f"{ask.colors_text(c.values[0])} decks" if w == "decks" else w for w in what.split())
        rest = [w for w in rest if w is not c]
    return " ".join([what, *ask.conditions(rest)])


def _alone(q: Query, g: pl.DataFrame, subject: list[Where], rest: list[Where], tests: dict, drawn: list[pl.DataFrame], rate: bool, k: float, unit: str, notes: list[str]) -> dict:
    """No axis: the games asked about next to the other games of the same kind."""
    if q.measure == "share":
        r = _means(g.with_columns(s=pl.lit(0), x=pl.lit(0)).select("s", "x", "y", "draft_id"), True).to_dicts()[0]
        what = " ".join(ask.conditions(subject))
        what = "have " + what[5:] if what.startswith("with ") else "do not have " + what[8:] if what.startswith("without ") else "are " + what.removeprefix("in ")
        of = "games" if ask.per_game(q) else "decks"
        n = round(r["y"] * r["games"])
        pt = _point(r, _among(_bar_name(subject), rest), 0, k)
        return dict(chart="bars", series=[dict(name="", points=[pt], colors="")], headline=f"{_fmt(pt['y'], unit)} of the {_among(of, rest)} {what}: {n:,} of {r['games']:,}.", total=dict(games=int(g.height), decks=int(g["draft_id"].n_unique())))
    ok = pl.lit(True)
    for w in subject:
        ok = ok & tests[id(w)]
    bars = pl.when(ok.fill_null(False)).then(0).otherwise(1)
    names = [_bar_name(subject), "all other games" if subject and subject[0].name not in ("count", "colors", "splash", "ncolors", "size", "mv") else "all other decks"]
    if drawn:
        g = g.with_columns(_d=pl.lit(True))
        for i, h in enumerate(drawn):
            g = g.join(h.with_columns(pl.lit(True).alias(f"_h{i}")), on="game_key", how="left").with_columns(_d=pl.col("_d") & pl.col(f"_h{i}").fill_null(False))
        bars = pl.when(~ok.fill_null(False)).then(2).when(pl.col("_d")).then(0).otherwise(1)
        how = "in the opening hand" if q.hand == "opening" else "drawn"
        names = [f"{names[0]}, {how}", f"{names[0]}, not {how}", "all other decks"]
        notes.append("Long games see more cards drawn: the bar without the drawn card holds more short games.")
    card = [w for w in subject if w.name == "count" and w.kind.card and w.lo is not None and w.lo >= 1]
    more = [w for w in subject if w not in card]
    against = -1
    if card and not drawn and (more or len(card) == 2):               # "Locutus in artifact decks": next to Locutus in the other decks
        has = [tests[id(w)].fill_null(False) for w in card]
        if more:
            both = pl.all_horizontal(has)
            bars = pl.when(ok.fill_null(False)).then(0).when(both).then(1).otherwise(2)
            names = [names[0], f"other decks {ask.conditions(card)[0]}", "all other decks"]
        else:
            bars = pl.when(has[0] & has[1]).then(0).when(has[0]).then(1).when(has[1]).then(2).otherwise(3)
            names = [names[0], f"only {ask._q(card[0].kind)}", f"only {ask._q(card[1].kind)}", "neither"]
        against = 1
    if not subject:
        bars, names = pl.lit(0), ["all games"]
    names = [_among(n, rest) if i in (0, len(names) - 1) else n for i, n in enumerate(names)]
    g = g.with_columns(x=bars, s=pl.lit(0))
    rows = _means(g.select("s", "x", "y", "draft_id"), rate).filter(pl.col("games") >= MIN_GAMES).to_dicts()
    if not rows or rows[0]["x"] != 0:
        raise NoGames("Too few games fit this question for an answer.")
    pts = [_point(r, names[r["x"]], r["x"], k) for r in rows]
    a = rows[0]
    verb = {"winrate": "win rate", "turns": "turns per game", "mulligans": "mulligan rate", "average": _y_label(q)[0]}[q.measure]
    head = f"{names[0][:1].upper()}{names[0][1:]}: {_fmt(pts[0]['y'], unit)} {verb}"
    if len(rows) > 1:
        i = against if 0 < against < len(rows) else -1
        o = rows[i]
        diff, se = k * (a["y"] - o["y"]), k * math.hypot(a["se"], o["se"])
        head += f", {_fmt(pts[i]['y'], unit)} for {names[o['x']]} ({_signed(diff)}{' points' if unit == '%' else ''}, {_pm(Z * se)})."
        head += "" if abs(diff) > Z * se else "  That is within what luck gives."
    else:
        head += "."
    return dict(chart="bars", series=[dict(name="", points=pts, colors="")], headline=head, total=dict(games=int(g.height), decks=int(g["draft_id"].n_unique())))


def _bar_name(ws: list[Where]) -> str:
    if not ws:
        return "all games"
    parts = [ask.where_text(w) for w in ws]
    return "decks " + " ".join(ask.conditions(ws)) if ws[0].name in ("count", "splash", "ncolors", "size", "mv") else f"{ask.colors_text(ws[0].values[0])} decks" if ws[0].name == "colors" else "games " + " ".join(parts)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _real(rows: list[dict]) -> bool:
    return _differ(np.array([r["y"] for r in rows]), np.array([r["se"] for r in rows]))


def _pair_text(rows: list[dict], pts: list[dict], unit: str, k: float) -> str:
    """Two bars: both values and their difference."""
    d, se = k * (rows[0]["y"] - rows[1]["y"]), Z * k * math.hypot(rows[0]["se"], rows[1]["se"])
    one = lambda p: f"{_fmt(p['y'], unit)} with {p['label']}" if p["label"][:1].isdigit() else f"{_fmt(p['y'], unit)} {p['label']}" if p["label"].startswith(("with", "on ")) else f"{p['label']} {_fmt(p['y'], unit)}"  # noqa: E731
    return (f"{one(pts[0])}, {one(pts[1])}: {_signed(d)}{' points' if unit == '%' else ''} ({_pm(se)})"
            + (", within what luck gives" if abs(d) <= se else ""))


def _noun(q: Query) -> str:
    """What a number on the axis counts (" artifacts"), for the last number of a sentence."""
    if q.axis is None:
        return ""
    if q.axis.name == "count":
        return "" if q.axis.kind.card else f" {q.axis.kind.text}"
    return {"turns": " turns", "mulligans": " mulligans", "size": " cards", "ncolors": " colors"}.get(q.axis.name, "")


def _trend_text(q: Query, rows: list[dict], pts: list[dict], df: pl.DataFrame, b: Buckets, unit: str, k: float) -> tuple[str, bool]:
    """(how y changes along a number axis, whether it does so beyond luck)."""
    col = _column(q.axis)
    lo, hi = b.xs[rows[0]["x"]], b.xs[rows[-1]["x"]]
    d = df.select(v=pl.col(col).cast(pl.Float64).clip(lo, hi), y="y", draft_id="draft_id")
    s, se = _slope(d)
    s, se = k * s, k * se
    n = sum(r["games"] for r in rows)
    big = [(p, r) for p, r in zip(pts, rows) if r["games"] >= 0.03 * n] or list(zip(pts, rows))
    top, low = max(big, key=lambda c: c[0]["y"]), min(big, key=lambda c: c[0]["y"])
    ends = (big[0], big[-1])
    word = q.measure == "winrate"
    if top not in ends and len(big) > 3 and all(k * (top[1]["y"] - e[1]["y"]) > Z * k * math.hypot(top[1]["se"], e[1]["se"]) for e in ends):
        return (f"is highest with {top[0]['label']} ({_fmt(top[0]['y'], unit)}), lower on both sides: {_fmt(big[0][0]['y'], unit)} with {big[0][0]['label']}, {_fmt(big[-1][0]['y'], unit)} with {big[-1][0]['label']}", True)
    q1, q4 = float(d["v"].quantile(0.2, "nearest")), float(d["v"].quantile(0.8, "nearest"))       # the fifth of the games with the fewest, and with the most
    few, many = d.filter(pl.col("v") <= q1), d.filter(pl.col("v") >= q4)
    if abs(s) > 2.58 * se and q1 < q4:
        step = f"{_signed(s)}{' points' if unit == '%' else ''}" if abs(s) >= 0.05 else f"{s:+.2f}".replace("-", "−")
        each = {"turns": "turn", "mulligans": "mulligan", "size": "card"}.get(q.axis.name, "one")
        return (f"{'rises' if s > 0 else 'falls'} by about {step.lstrip('+−')} for each {each} more ({_pm(Z * se)}): {_fmt(k * float(few['y'].mean()), unit)} with {q1:g}{' or fewer' if q1 > lo else ''}, "
                f"{_fmt(k * float(many['y'].mean()), unit)} with {q4:g}{' or more' if q4 < hi else ''}{_noun(q)}", True)
    if _real(rows):
        return f"is highest with {top[0]['label']} ({_fmt(top[0]['y'], unit)}), lowest with {low[0]['label']} ({_fmt(low[0]['y'], unit)})", True
    return ("does not clearly change" + (f" ({_signed(s)} points for each one more, {_pm(Z * se)})" if word and np.isfinite(se) else "") + ": the differences are within what luck gives", False)


def _low_high(q: Query, df: pl.DataFrame, b: Buckets, rows: list[dict]) -> tuple[float, float]:
    """Mean y in the fifth of the games with the lowest values of the axis, and in the fifth with the highest."""
    d = df.select(v=pl.col(_column(q.axis)).cast(pl.Float64).clip(b.xs[rows[0]["x"]], b.xs[rows[-1]["x"]]), y="y").drop_nulls()
    return tuple(float(d.filter(c)["y"].mean()) for c in (pl.col("v") <= d["v"].quantile(0.2, "nearest"), pl.col("v") >= d["v"].quantile(0.8, "nearest")))


def _headline(q: Query, stats: list, b: Buckets, unit: str, k: float) -> str:
    """One or two plain sentences: what the chart shows, and whether it is more than luck."""
    what = _cap(_y_label(q)[0])
    if q.axis.name in ("count", "turns", "size", "mulligans") and b.numeric and q.measure != "share":
        out = [(name, *_trend_text(q, rows, pts, df, b, unit, k)) if len(rows) > 2 else (name, _pair_text(rows, pts, unit, k), True) for name, rows, pts, df in stats if len(rows) > 1]
        if len(out) == 1 and not out[0][0]:
            return f"{what} {out[0][1]}." if len(stats[0][1]) > 2 else f"{what} by {ask.dim_text(q.axis)}: {out[0][1]}."
        if out and not any(real for _n, _t, real in out):
            return f"{what} does not clearly change on any line: the differences are within what luck gives."
        if len(out) > 2:                                      # many lines: each from its fifth of the games with the fewest to the one with the most
            ends = {name: _low_high(q, df, b, rows) for name, rows, _p, df in stats}
            moved = [f"{n} {_fmt(k * ends[n][0], unit)} → {_fmt(k * ends[n][1], unit)}" for n, _t, real in out if real]
            still = [n for n, _t, real in out if not real]
            return f"From few to many{_noun(q)}: {', '.join(moved)}." + (f"  No clear change: {', '.join(still)}." if still else "")
        return "  ".join(f"{_cap(n)}: {text}." for n, text, _r in out)
    if len(stats) == 1:
        _, rows, pts, _df = stats[0]
        if len(pts) == 1:
            return f"{_cap(pts[0]['label'])}: {_fmt(pts[0]['y'], unit)}."
        if q.axis.name in ("skill", "mv") and len(pts) > 2 and q.measure != "share":
            d = _df.select(v=pl.col(_column(q.axis)).cast(pl.Float64), y="y", draft_id="draft_id").drop_nulls()
            s, se = _slope(d)
            q1, q4 = float(d["v"].quantile(0.2, "nearest")), float(d["v"].quantile(0.8, "nearest"))
            a, z = (k * float(d.filter(c)["y"].mean()) for c in (pl.col("v") <= q1, pl.col("v") >= q4))
            f = (lambda v: f"{v:.1f}") if q.axis.name == "mv" else (lambda v: f"{100 * v:.0f}%")
            how = "does not clearly change with" if abs(s) <= 2.58 * se else "rises with" if s > 0 else "falls with"
            return f"{what} {how} {ask.DIM_TEXT[q.axis.name]}: {_fmt(a, unit)} at {f(q1)} or less, {_fmt(z, unit)} at {f(q4)} or more."
        if q.axis.name in ("week", "day"):
            return f"{_fmt(pts[0]['y'], unit)} in the first {q.axis.name} ({pts[0]['label']}), {_fmt(pts[-1]['y'], unit)} in the last ({pts[-1]['label']})." + ("" if _real(rows) else "  The changes are within what luck gives.")
        if q.measure == "share" and not _subject(q)[0]:
            top = max(pts, key=lambda p: p["y"])
            return f"Most common: {top['label']}{_noun(q) if top['label'] != '1' else ''}, {_fmt(top['y'], unit)} of the {'games' if ask.per_game(q) else 'decks'}."
        if len(pts) == 2:
            i = sorted(range(2), key=lambda j: pts[j]["x"])
            return f"{what}: {_pair_text([rows[j] for j in range(2)], sorted(pts, key=lambda p: p['x']), unit, k)}." if i else ""
        top, low = max(pts, key=lambda p: p["y"]), min(pts, key=lambda p: p["y"])
        return f"Highest: {top['label']} ({_fmt(top['y'], unit)}).  Lowest: {low['label']} ({_fmt(low['y'], unit)})." + ("" if _real(rows) else "  The differences are within what luck gives.")
    if q.measure == "share":
        ends = [f"{_cap(name)}: {_fmt(pts[0]['y'], unit)} → {_fmt(pts[-1]['y'], unit)}." for name, _r, pts, _d in stats[:4] if len(pts) > 1]
        return "  ".join(ends) if q.axis.name in ("week", "day", "rank") else ""
    return f"{what} over all these games: " + ", ".join(f"{name} {_fmt(k * sum(r['y'] * r['games'] for r in rows) / sum(r['games'] for r in rows), unit)}" for name, rows, _p, _d in stats) + "."


# ------------------------------------------------------------------------------------------------ lists of cards
def _card_list(q: Query, g: pl.DataFrame, t: Tables, notes: list[str]) -> dict:
    """The best (worst, most played) cards of a kind: one bar per card."""
    g = _deck_features(q, g, t)
    if q.adjust:
        g = _expected(g)
        notes.append("At equal player skill: what players of the same 17Lands win rate win on average, on the play or the draw, is taken out of every game.")
    else:
        g = g.with_columns(y=pl.col("won"))
    for w in q.where:
        g = g.filter(_test(w, g, notes))
    ids = pl.DataFrame({"card_id": list(q.axis.kind.ids)}, schema={"card_id": t.cards.schema["card_id"]})
    nm = dict(t.cards.select("card_id", "name").iter_rows())
    col = dict(t.cards.select("card_id", "colors").iter_rows()) if "colors" in t.cards.columns else {}
    if q.measure == "share":
        d = _one_per_event(g)
        n = d.height
        c = t.deck_cards.join(ids.lazy().with_columns(pl.col("card_id").cast(t.deck_cards.collect_schema()["card_id"])), on="card_id", how="semi").join(d.lazy().select("deck_key", "draft_id"), on="deck_key").group_by("card_id").agg(w=pl.len()).collect()
        rows = sorted(c.iter_rows(), key=lambda r: r[1], reverse=not q.worst)[:q.top]
        pts = []
        for x, (cid, w) in enumerate(rows):
            p = w / n
            h = Z * math.sqrt(p * (1 - p) / n)
            pts.append(dict(label=nm[cid], x=x, y=round(100 * p, 2), lo=round(100 * (p - h), 2), hi=round(100 * (p + h), 2), games=n, decks=int(w), colors=col.get(cid) or ""))
        if not pts:
            raise NoGames("No deck of these games plays such a card.")
        return dict(series=[dict(name="", points=pts, colors="")], headline=f"{pts[0]['label']} is in {pts[0]['y']:.1f}% of the decks.", total=dict(games=n, decks=n), x_label="")
    if q.hand:
        if t.hands is None:
            raise NoGames("This set's files do not say which cards were drawn.")
        seen = pl.col("opening") > 0 if q.hand == "opening" else (pl.col("opening") > 0) | (pl.col("drawn") > 0)
        ty = t.hands.collect_schema()["card_id"]
        h = t.hands.filter(seen).select("game_key", "card_id").join(ids.lazy().with_columns(pl.col("card_id").cast(ty)), on="card_id", how="semi").join(g.lazy().select("game_key", "draft_id", "y"), on="game_key")
    else:
        ty = t.deck_cards.collect_schema()["card_id"]
        h = t.deck_cards.select("deck_key", "card_id").join(ids.lazy().with_columns(pl.col("card_id").cast(ty)), on="card_id", how="semi").join(g.lazy().select("deck_key", "draft_id", "y"), on="deck_key")
    a = h.group_by("card_id", "draft_id").agg(W=pl.col("y").sum(), N=pl.len().cast(pl.Float64)).group_by("card_id").agg(
        W=pl.col("W").sum(), N=pl.col("N").sum(), WW=(pl.col("W") ** 2).sum(), WN=(pl.col("W") * pl.col("N")).sum(), NN=(pl.col("N") ** 2).sum(), decks=pl.len()).collect()
    if a.height == 0:
        raise NoGames("No game fits this question.")
    mean = float(a["W"].sum() / a["N"].sum())
    need = min(MIN_CARD_GAMES, max(MIN_GAMES, 0.02 * g.height))
    few = a.filter(pl.col("N") < need).height
    a = a.filter(pl.col("N") >= need).with_columns(m=pl.col("W") / pl.col("N")).with_columns(o=(pl.col("W") + ORDER_PRIOR * mean) / (pl.col("N") + ORDER_PRIOR))
    if a.height == 0:
        raise NoGames(f"No card of this kind has {need:.0f} games here: too few for a list.")
    a = a.with_columns(se=(((pl.col("WW") - 2 * pl.col("m") * pl.col("WN") + pl.col("m") ** 2 * pl.col("NN")) / pl.col("N") ** 2).clip(0) * pl.col("decks") / (pl.col("decks") - 1).clip(1)).sqrt())
    n_all = a.height
    a = a.sort("o", descending=not q.worst).head(q.top)
    pts = [dict(label=nm[r["card_id"]], x=x, y=round(100 * r["m"], 2), lo=round(100 * (r["m"] - Z * r["se"]), 2), hi=round(100 * (r["m"] + Z * r["se"]), 2), games=int(r["N"]), decks=int(r["decks"]), colors=col.get(r["card_id"]) or "")
           for x, r in enumerate(a.iter_rows(named=True))]
    kind = q.axis.kind.text
    how = {"drawn": "when drawn or in the opening hand", "opening": "when in the opening hand", "": "when in the deck"}[q.hand]
    if few:
        notes.append(f"{few} {'card has' if few == 1 else 'cards have'} fewer than {need:.0f} games here and {'is' if few == 1 else 'are'} left out.")
    if any(p["y"] < r["y"] for p, r in zip(pts, pts[1:])) if not q.worst else any(p["y"] > r["y"] for p, r in zip(pts, pts[1:])):
        notes.append("A card with few games is placed as if it were nearer to the average.")
    lead = f"{'Weakest' if q.worst else 'Best'} of {n_all} {kind}: {pts[0]['label']}, {pts[0]['y']:.1f}% {how}.  The average is {100 * mean:.1f}%."
    return dict(series=[dict(name="", points=pts, colors="")], headline=lead, total=dict(games=int(g.height), decks=int(g["draft_id"].n_unique())), x_label="", reference=dict(y=round(100 * mean, 2), label="average"))


# ------------------------------------------------------------------------------------------------ where to go from here
def next_questions(q: Query, v: ask.Vocab, links: dict[int, list[Kind]] | None = None) -> list[tuple[str, str]]:
    """(short label, question) of a few questions close to this one."""
    out: list[tuple[str, Query]] = []
    cards = [w for w in q.where if w.name == "count" and w.kind.card and w.lo == 1]
    listed = q.axis is not None and q.axis.name == "card"
    if q.axis is None and len(cards) == 1:
        for kind in (links or {}).get(cards[0].kind.ids[0], [])[:2]:
            out.append((f"By number of {kind.text}", replace(q, axis=Dim("count", kind))))
    if q.measure == "winrate" and not q.adjust:
        out.append(("At equal player skill", replace(q, adjust=True)))
    if len(cards) == 1 and q.axis is not None and q.series is None and not q.hand and not listed and q.measure != "share":
        out.append(("With and without it", replace(q, series=Dim("has", cards[0].kind), where=tuple(w for w in q.where if w is not cards[0]))))
    if cards and not q.hand and q.measure == "winrate" and not listed:
        out.append(("When drawn", replace(q, hand="drawn")))
    if q.axis is None:
        out += [("By color pair", replace(q, axis=Dim("colors")))] if not any(w.name == "colors" for w in q.where) else []
        out.append(("Over time", replace(q, axis=Dim("week"))))
    elif q.series is None and not listed and q.axis.name != "play" and q.measure == "winrate":
        out.append(("Split by play or draw", replace(q, series=Dim("play"))))
    if not any(d is not None and d.name == "format" for d in (q.axis, q.series)):
        have = [f for f in ("premier", "bo1", "bo3", "trad") if set(FORMATS[f][1]) & set(v.events)]
        other = [f for f in (("bo1", "bo3") if q.fmt in ("premier", "trad", "drafts", "picktwo") else ("premier",)) if f in have]
        if other:
            out.append((f"In {FORMATS[other[0]][0]}", replace(q, fmt=other[0])))
    if listed and not q.worst and q.measure == "winrate":
        out.append(("The worst instead", replace(q, worst=True)))
    return [(label, ask.describe(x)) for label, x in out[:5]]


def counted(q: Query) -> list[str]:
    """What was counted, per kind of card in the question ("Artifacts: cards with Artifact on their type line (57 in the set)")."""
    return [f"{_cap(k.text)}: {k.note or 'from the card list'} ({len(k.ids)} in the set)." for k in ask.kinds_of(q) if not k.card and k.text != "cards"]


def _swap(q: Query, old: Kind, new: Kind) -> Query:
    d = lambda x: x and replace(x, kind=new if x.kind == old else x.kind, only=tuple(new if k == old else k for k in x.only))  # noqa: E731
    return replace(q, axis=d(q.axis), series=d(q.series), of=d(q.of), where=tuple(replace(w, kind=new) if w.kind == old else w for w in q.where))


def links(cards: pl.DataFrame, v: ask.Vocab) -> dict[int, list[Kind]]:
    """{card: the kinds of card its text counts on} ("Locutus" -> artifact creatures), as kinds a question can name."""
    from sealed_lab import themes

    out: dict[int, list[Kind]] = {}
    if "oracle_text" not in cards.columns:
        return out
    for cid, cls, _text in themes.find(cards)["payoffs"]:
        p = v.kinds.get(tuple(ask.split_words(themes.kind_label(cls).lower())))
        if p is not None:
            out.setdefault(int(cid), []).append(ask._kind([p]))
    return out


def examples(v: ask.Vocab, card_links: dict[int, list[Kind]], fmt: str) -> list[str]:
    """Questions to start from, with cards of the set."""
    out = []
    short = lambda c: v.name(c).split(",")[0] if len(v.names.get(ask.name_words(v.name(c).split(",")[0]), [])) == 1 else v.name(c)  # noqa: E731
    best = [c for c in card_links if not v.rows[c].get("is_land") and card_links[c][0].text not in ("noncreature spells", "legendary cards")]
    best = sorted(best, key=lambda c: -v.plays.get(c, 0)) or sorted(card_links, key=lambda c: -v.plays.get(c, 0))
    if best:
        c = best[0]
        out.append(f"graph win rate of {short(c)} against number of {card_links[c][0].text} in deck")
    out += ["win rate by number of lands, split by play or draw", "best commons" + ("" if fmt == "premier" else " in premier draft"), "win rate by color pair", "how many creatures do decks play"]
    if ("removal",) in v.kinds:
        out.append("how many removal spells should I play?")
    if len(best) > 1:
        out.append(f"win rate with and without {short(best[1])} by color pair")
    out.append("popularity of color pairs over time")
    return out


def default_format(fmt: str, events: tuple[str, ...]) -> str:
    """The format a question without one is about: the chosen one, or the nearest one the set has games of."""
    fmt = {"draft": "premier"}.get(fmt, fmt)
    for f in (fmt, *{"bo1": ("bo3",), "bo3": ("bo1",)}.get(fmt, ("trad",)), "premier", "bo1", "bo3", "picktwo"):
        if set(FORMATS[f][1]) & set(events):
            return f
    return fmt


def _theme_note(q: Query, rows: list[dict]) -> str:
    """The app's own figure for a card and its kind (Theme cards), which leaves out what the other cards and the players bring."""
    cards = [w.kind for w in q.where if w.name == "count" and w.kind.card and w.lo == 1]
    if q.measure != "winrate" or len(cards) != 1 or q.axis is None or q.axis.name != "count" or q.axis.kind.card:
        return ""
    r = next((r for r in rows if r["name"] == cards[0].text and r["label"].lower() == q.axis.kind.text.lower()), None)
    return "" if r is None else (f"With the deck's other cards and the players' skill taken out, 5 more {r['label']} are worth {_signed(r['per5'])} ± {r['per5_se']:.1f} points to {r['name']} "
                                 "(Draft and Sealed together: see Card relations > Theme cards).")


def answer(text: str, v: ask.Vocab, t: Tables, fmt: str = "bo1", card_links: dict[int, list[Kind]] | None = None, theme_rows: list[dict] | None = None) -> dict:
    """A sentence in, everything the page shows out.  `ok` False: `message` says what is missing and `next` where to go instead."""
    out = dict(ok=False, set_code=v.set_code, question=text, read_as="", unread=[], message="", notes=[], counted=[], others=[], next=[])
    dflt = default_format(fmt, v.events)
    try:
        r = ask.parse(text, v, dflt)
    except ask.NotUnderstood as e:
        return dict(out, message=str(e))
    q = r.query
    out |= dict(read_as=r.text, unread=r.unread, counted=counted(q))
    for k in ask.kinds_of(q):
        if k.others:
            by_name = {v.name(i): i for i in v.rows}
            out["others"] += [(n, ask.describe(_swap(q, k, v.card([by_name[n]], "")))) for n in k.others]
    notes = list(r.notes)
    if not r.named_fmt and dflt != {"draft": "premier"}.get(fmt, fmt):
        notes.append(f"{v.set_code} has no {FORMATS[{'draft': 'premier'}.get(fmt, fmt)][0]} games here, so this is {FORMATS[dflt][0]}.")
    try:
        a = run(q, t)
    except NoGames as e:
        other = [f for f in (("premier",) if "no player rank" in str(e) else ("premier", "bo1", "bo3")) if f != q.fmt and set(FORMATS[f][1]) & set(v.events)]
        return dict(out, message=str(e), notes=notes, next=[(f"In {FORMATS[f][0]}", ask.describe(replace(q, fmt=f))) for f in other[:2]] if q.fmt != "all" else [])
    extra = _theme_note(q, theme_rows or [])
    if q.measure == "winrate" and not q.adjust:
        extra = extra or "This is what happened in these games, not what causes it: better players and better cards can be behind a difference."
    return dict(out, **{**a, "notes": notes + a["notes"] + ([extra] if extra else [])}, ok=True, next=next_questions(q, v, card_links))


def tables(corpus: Any) -> Tables:
    """The tables of a corpus folder."""
    h = corpus / "hands.parquet"
    return Tables(pl.scan_parquet(corpus / "games.parquet"), pl.scan_parquet(corpus / "deck_cards.parquet"), pl.scan_parquet(h) if h.exists() else None, pl.read_parquet(corpus / "cards.parquet"))
