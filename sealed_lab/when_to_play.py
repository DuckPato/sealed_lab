"""When to play it: which decks play a card and which leave it in the sideboard ("When to play it" view of Format Discovery).

The method of the pre-registered test (docs/when_to_play/RULE.md, scripts/when_to_play_check.py), unchanged: `play_reasons` reads from the events
that had a card in their colors what sets the decks that played it apart from the decks that did not.  A reason is found in one half of the
events and must repeat in the other.  Only the two kinds of reason that also showed in wins are listed (RESULT.md): the card's text counts on
it ("text"), or the deck already has enough cards like it ("enough").

Partner cards are found without any text: a single other card whose presence makes players play this one, in both halves of the events
(docs/play_limits/RULE_GENERAL.md).  `check` lists what a person should look at: reasons the text does not explain, and reasons the wins do not bear out.

"When drawn" is that test's measure for one card: how much more drawing the card adds to the win rate for every `per` more (or fewer) of what it
goes with, against what the same change does for the set's other cards.

Cached at `sets/<SET>/cache/when_to_play.json`, keyed on the corpus build time and VERSION.  The card values and
the pick advice do not use it; the Deck Builder takes from it which cards it leaves out of a deck (`play_limits`).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import config
from sealed_lab import play_reasons as PR
from sealed_lab.themes import kind_label

log = logging.getLogger(__name__)

VERSION = 3                             # 2: narrow groups (named cards, small kinds); 3: partner cards, wins below the Deck Builder's minimum, `check`
SHOWN = ("text", "enough")              # the kinds of reason that passed the test
LOCK = (0.25, 0.75)                     # a strong lock: hardly ever played at one end, nearly always at the other
MIN_GAMES, MIN_SEEN = 1500, 200         # games of decks with the card before its wins are read; games with and without drawing it
PP_PER_LOGIT = 24.75
CURVE_BINS = 7
WEAKEST, MIN_DRAWN = 3, 30              # a card below its minimum is held against this many weakest cards of its deck; games drawn and not drawn at least
NOTE = ("From every Draft and Sealed event of the set in which a player had the card in their deck's colors. \"With few\" and \"With many\" are the fifth of "
        "these decks with the fewest and the most of that kind; the number is how many they have, without the card itself and scaled to a deck of 23 spells. "
        "It shows what players did. In a test on seven other sets, cards also won more when drawn in the decks that suited them, but the figure for one "
        "card alone is uncertain. The Deck Builder leaves a card out of decks that most players leave it out of; card values and Live pick do not use this.")

_LABELS = {
    "kinds of land": "different lands", "number of lands": "lands", "mana value 0-2": "cheap cards (up to 2 mana)", "mana value 3-4": "cards for 3 or 4 mana",
    "mana value 5+": "expensive cards (5 mana or more)", "power 0-1": "creatures with power 0 or 1", "power 2-3": "creatures with power 2 or 3",
    "keyword flying": "fliers", "Instant": "instants", "Sorcery": "sorceries", "fills the graveyard": "cards that fill the graveyard",
    "makes tokens": "cards that make tokens", "helps your own creatures": "cards that help your own creatures", "finds lands": "cards that find lands",
}


def trait_label(trait: str) -> str:
    """A trait of `play_reasons` in words, plural: "artifact creatures", "different lands", "cards with surveil"."""
    if trait in _LABELS:
        return _LABELS[trait]
    if trait.startswith(PR.NAMED):
        a = trait[len(PR.NAMED):].split(" / ")
        return "copies of " + (", ".join(a[:-1]) + " or " + a[-1] if len(a) > 1 else a[0])
    if trait.startswith("keyword "):
        k = trait[8:]
        return f'cards with "{k}"' if " " in k else f"cards with {k}"
    return kind_label(trait)


def cache_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / "when_to_play.json"


def _unavailable(sc: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, reason=reason, set_code=sc, headline="", note=NOTE, rows=[], others=[], check=[])


def headline(sc: str, rows: list[dict], n_cards: int) -> str:
    if not rows:
        return f"None of the {n_cards} {sc} cards that some decks play and others leave out has a clear reason."
    n = sum(r["lock"] for r in rows)
    strong = f" {n} of them {'is' if n == 1 else 'are'} almost never played in one kind of deck and almost always in the other." if n else ""
    return f"{len(rows)} of the {n_cards} {sc} cards that some decks play and others leave out {'has' if len(rows) == 1 else 'have'} a clear reason.{strong}"


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        from sealed_lab.types import Cancelled
        raise Cancelled()


def _matrix(t: pl.DataFrame, key: str, rows: pl.DataFrame, n: int) -> sp.csr_matrix:
    x = t.join(rows.select("r", key), on=key)
    return sp.csr_matrix((x["n"].to_numpy().astype(float), (x["r"].to_numpy(), x["card_id"].to_numpy())), shape=(rows.height, n))


def curve(x: np.ndarray, y: np.ndarray) -> list[dict]:
    """How often the card was played by how many of the trait the deck has: whole numbers, each with enough decks, and the neighbours that differ
    least put together until CURVE_BINS are left."""
    k, need = np.rint(x).astype(int), max(50, 0.01 * len(x))
    out: list[list[float]] = []
    for v in np.unique(k):
        n, p = np.count_nonzero(k == v), y[k == v].sum()
        if out and out[-1][2] < need:
            out[-1] = [out[-1][0], int(v), out[-1][2] + n, out[-1][3] + p]
        else:
            out.append([int(v), int(v), n, p])
    share = lambda b: b[3] / b[2]  # noqa: E731
    while len(out) > 1 and (len(out) > CURVE_BINS or out[-1][2] < need):
        i = len(out) - 2 if out[-1][2] < need else min(range(len(out) - 1), key=lambda i: abs(share(out[i + 1]) - share(out[i])))
        a, b = out[i], out.pop(i + 1)
        out[i] = [a[0], b[1], a[2] + b[2], a[3] + b[3]]
    return [dict(lo=int(b[0]), hi=int(b[1]), n=int(b[2]), played=round(float(share(b)), 4)) for b in out]


def distinct(found: list[dict], tr: PR.Traits) -> list[dict]:
    """The reasons to show, widest difference first; of two that are nearly the same cards (Borg and artifact creatures) only the first stays."""
    M, out = tr.member.astype(float), []
    for r in sorted((r for r in found if r["kept"] and r["kind"] in SHOWN), key=lambda r: -r["sign"] * (r["played_many"] - r["played_few"])):
        same = any(M[:, r["j"]] @ M[:, o["j"]] >= PR.FAMILY * max(min(M[:, r["j"]].sum(), M[:, o["j"]].sum()), 1) for o in out)
        if not same:
            out.append(r)
    return out


def find(ev: pl.DataFrame, D: sp.csr_matrix, P: sp.csc_matrix, tr: PR.Traits, land: np.ndarray, value: np.ndarray, colors: list[str], names: list[str],
         cancel: threading.Event | None = None) -> tuple[list[dict], dict[int, int]]:
    """(reasons of every card with enough decks, {card: decks} of the cards with too few).  No win is read."""
    dk = PR.decks(D, tr, land, value)
    grp = np.unique((ev["main_colors"] + ev["draft"].cast(pl.String)).to_numpy(), return_inverse=True)[1]
    half, mc = PR.half_of(ev["draft_id"].to_list()), [set(x) for x in ev["main_colors"].to_list()]
    fits = {c: np.array([c <= m for m in mc]) for c in {frozenset(x) for x in colors}}
    has = (D > 0).astype(np.float32).tocsc()
    out, thin = [], {}
    for c in range(len(names)):
        if land[c] or not names[c]:
            continue
        _check(cancel)
        r = np.sort(P.indices[P.indptr[c]:P.indptr[c + 1]])
        r = r[fits[frozenset(colors[c])][r]]
        thin[c] = len(r)
        if len(r) < PR.MIN_EVENTS:
            continue
        X, v, nc = PR.rest_of_deck(dk, tr, c, r, value)
        y = (nc > 0).astype(float)
        if min(y.sum(), (1 - y).sum()) < PR.MIN_SIDE:
            out.append(dict(c=c, events=len(r), played=float(y.mean()), reasons=[], compared=False))      # nearly always or hardly ever played
            continue
        rs = PR.reasons(X, y, v, grp[r], half[r], tr, c)
        for q in rs:
            q["curve"] = curve(X[:, q["j"]], y)
        out.append(dict(c=c, events=len(r), played=float(y.mean()), reasons=rs, compared=True, partners=_partners(c, r, X, y, v, grp[r], half[r], rs, has, D, tr, land)))
    done = {x["c"] for x in out}
    return out, {c: n for c, n in thin.items() if c not in done}


def _partners(c: int, r: np.ndarray, X: np.ndarray, y: np.ndarray, v: np.ndarray, g: np.ndarray, half: np.ndarray, rs: list[dict], has: sp.csc_matrix,
              D: sp.csr_matrix, tr: PR.Traits, land: np.ndarray) -> dict | None:
    """The partner cards of card c (strongest first) with how often it is played without and with them."""
    kept = [q for q in rs if q["kept"]]
    S = np.asarray(has[r].todense())
    f = S.mean(0)
    o = np.flatnonzero((f >= PR.PARTNER_IN[0]) & (f <= PR.PARTNER_IN[1]) & ~land & (np.arange(len(land)) != c))
    got = [int(o[j]) for j in PR.partners(S[:, o], X[:, [q["j"] for q in kept]], y, v, np.unique(g, return_inverse=True)[1], half)]
    got = [x for x in got if not any(tr.member[x, q["j"]] for q in kept if q["kind"] in SHOWN)]              # (its kind says it already)
    if not got:
        return None
    k = np.asarray(D[r][:, got].sum(1)).ravel()
    return dict(cards=got, each=[(float(y[S[:, x] == 0].mean()), float(y[S[:, x] > 0].mean()), int((S[:, x] > 0).sum())) for x in got], many=float(k[k > 0].mean()),
                played_few=float(y[k == 0].mean()), played_many=float(y[k > 0].mean()), curve=curve(k, y))


def _slopes_seen(F: np.ndarray, nc: np.ndarray, w: np.ndarray, y: np.ndarray, var: float) -> tuple[np.ndarray, np.ndarray]:
    """For every trait (columns of F, standardized): how much the gain from drawing the card grows per step, with its standard error.
    y ~ 1 + seen + copies + trait + seen*trait over games, from the sums per deck (`w` games, `y` summed results; columns: not drawn, drawn)."""
    J, W, S, w1, y1, F2 = F.shape[1], w.sum(1), y.sum(1), w[:, 1], y[:, 1], F ** 2
    A, b = np.zeros((J, 5, 5)), np.zeros((J, 5))
    A[:, 0, 0], A[:, 0, 1], A[:, 0, 2], A[:, 1, 1], A[:, 1, 2], A[:, 2, 2] = W.sum(), w1.sum(), W @ nc, w1.sum(), w1 @ nc, W @ nc ** 2
    A[:, 0, 3], A[:, 0, 4], A[:, 2, 3], A[:, 2, 4] = W @ F, w1 @ F, (W * nc) @ F, (w1 * nc) @ F
    A[:, 1, 3] = A[:, 1, 4] = w1 @ F
    A[:, 3, 3], A[:, 3, 4], A[:, 4, 4] = W @ F2, w1 @ F2, w1 @ F2
    iu = np.triu_indices(5, 1)
    A[:, iu[1], iu[0]] = A[:, iu[0], iu[1]]
    b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4] = S.sum(), y1.sum(), nc @ S, S @ F, y1 @ F
    d = np.sqrt(np.maximum(np.einsum("jii->ji", A), 1e-9))
    if nc.std() < 1e-9:                                                  # always one copy: the column says nothing
        A[:, 2, :], A[:, :, 2], b[:, 2] = 0, 0, 0
        A[:, 2, 2], d[:, 2] = 1, 1
    C = A / d[:, :, None] / d[:, None, :]
    ok = np.linalg.cond(C) < 1e8
    t, se = np.full(J, np.nan), np.full(J, np.nan)
    if ok.any():
        inv = np.linalg.inv(C[ok])
        t[ok] = np.einsum("jk,jk->j", inv[:, 4], b[ok] / d[ok]) / d[ok, 4]
        se[ok] = np.sqrt(np.maximum(inv[:, 4, 4], 0) * var) / d[ok, 4]
    return t, se


def results(g: pl.DataFrame) -> np.ndarray:
    """Every game's result against the usual one of the same event, player skill and colors, in points."""
    return g.select((pl.col("won") - pl.col("won").mean().over("event", pl.col("skill").round(2), "main_colors")).cast(pl.Float64))["won"].fill_null(0.0).to_numpy() * 100


def against_weakest(c: int, low: np.ndarray, r: np.ndarray, D: sp.csr_matrix, land: np.ndarray, value: np.ndarray, gr: np.ndarray, ev: np.ndarray, y: np.ndarray,
                    seen: np.ndarray, n: int) -> tuple[float, float] | None:
    """(d, standard error): what drawing card c does in the decks `r[low]`, minus what drawing one of the WEAKEST other nonland cards of the same deck does
    (docs/play_limits/RULE_WIN_RATE.md).  `seen`: sorted game * n + card of the cards drawn.  None with too few games."""
    at = np.full(D.shape[0], -1)
    at[r[low]] = np.arange(int(low.sum()))
    gi = np.flatnonzero(at[gr] >= 0)
    weak = np.full((int(low.sum()), WEAKEST), -1)
    for i, k in enumerate(r[low]):
        o = D.indices[D.indptr[k]:D.indptr[k + 1]]
        o = o[~land[o] & (o != c)]
        o = o[np.argsort(value[o], kind="stable")[:WEAKEST]]
        weak[i, :len(o)] = o
    drawn = lambda card: seen[np.minimum(np.searchsorted(seen, k := gi * n + card), len(seen) - 1)] == k  # noqa: E731
    if not len(gi) or not len(seen):
        return None
    s, w = drawn(np.full(len(gi), c)).astype(float), weak[at[gr[gi]]]
    if min(s.sum(), (1 - s).sum()) < MIN_DRAWN:
        return None
    has = w >= 0
    ws = np.column_stack([drawn(np.maximum(w[:, j], 0)) & has[:, j] for j in range(WEAKEST)]).sum(1).astype(float)
    d, inf = 0.0, np.zeros(len(gi))
    for m, sign in ((s, 1), (1 - s, -1), (ws, -1), (has.sum(1) - ws, 1)):
        k = max(m.sum(), 1e-9)
        a = (m * y[gi]).sum() / k
        d += sign * a
        inf += sign * m * (y[gi] - a) / k
    e = np.bincount(np.unique(ev[gi], return_inverse=True)[1], inf)                  # the games of one event belong together
    return float(d), float(np.sqrt((e ** 2).sum()))


def partner_gain(c: int, r: np.ndarray, with_: np.ndarray, gr: np.ndarray, ev: np.ndarray, y: np.ndarray, seen: np.ndarray, n: int, others: np.ndarray,
                 drawn: np.ndarray) -> tuple[float, float] | None:
    """(d, standard error): what drawing card c adds in its decks `r[with_]` that also play a partner minus what it adds in the rest, each against the other
    cards of the same decks (`others` per deck, `drawn` of them per game)."""
    side = np.zeros(int(gr.max()) + 1, np.int8)
    side[r] = np.where(with_, 1, -1)
    gi = np.flatnonzero(side[gr])
    if not len(gi) or not len(seen):
        return None
    k = gi * n + c
    s, w = (seen[np.minimum(np.searchsorted(seen, k), len(seen) - 1)] == k).astype(float), side[gr[gi]]
    a = drawn[gi] - s
    b = others[gr[gi]] - 1 - a
    d, inf = 0.0, np.zeros(len(gi))
    for sg in (1, -1):
        on = w == sg
        if min((s * on).sum(), ((1 - s) * on).sum()) < MIN_DRAWN:
            return None
        for m, sign in ((s * on, sg), ((1 - s) * on, -sg), (a * on, -sg), (b * on, sg)):
            t = max(m.sum(), 1e-9)
            mu = (m * y[gi]).sum() / t
            d += sign * mu
            inf += sign * m * (y[gi] - mu) / t
    e = np.bincount(np.unique(ev[gi], return_inverse=True)[1], inf)
    return float(d), float(np.sqrt((e ** 2).sum()))


def _read_wins(rows: list[dict], names: list[str], g: pl.DataFrame, dc: pl.DataFrame, hands: pl.DataFrame, n: int, land: np.ndarray, value: np.ndarray, tr: PR.Traits,
               cancel: threading.Event | None = None) -> None:
    """Adds `below` = [d, standard error] to the reasons that could give the Deck Builder a minimum, and the gain with a partner to the partner reasons."""
    from sealed_lab import play_limits

    todo = [(r["card_id"], q, m) for r in rows for q, m, _ in play_limits.options(r)]
    pairs = [(r["card_id"], q) for r in rows for q in r.get("reasons", []) if q["kind"] == "card"]
    if not todo and not pairs:
        return
    dk = g.select(pl.col("deck_key").unique(maintain_order=True)).with_row_index("r")
    D = _matrix(dc, "deck_key", dk, n)
    d = PR.decks(D, tr, land, value)
    gr, ev = g.join(dk, on="deck_key", maintain_order="left")["r"].to_numpy(), np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1]
    y = results(g)
    h = hands.filter(pl.col("opening") + pl.col("drawn") > 0).join(g.select("game_key").with_row_index("gi"), on="game_key")
    hg, hc = h["gi"].to_numpy().astype(np.int64), h["card_id"].to_numpy()
    seen = np.sort(hg * n + hc)
    others = np.asarray(((D > 0).astype(np.float32) @ (~land).astype(np.float32))).ravel()
    drawn = np.bincount(hg[~land[hc]], minlength=g.height).astype(float)
    id_ = {m: i for i, m in enumerate(names) if m}
    decks_of = lambda c: np.sort(d.copies.indices[d.copies.indptr[c]:d.copies.indptr[c + 1]])  # noqa: E731
    copies = lambda r, q: np.asarray(D[r][:, [id_[m] for m in q["cards"]]].sum(1)).ravel()  # noqa: E731
    for c, q, m in todo:
        _check(cancel)
        r = decks_of(c)
        x = copies(r, q) if q["kind"] == "card" else PR.rest_of_deck(d, tr, c, r, value)[0][:, tr.names.index(q["trait"])]
        got = against_weakest(c, np.rint(x) < m, r, D, land, value, gr, ev, y, seen, n)
        if got is not None:
            q["below"] = [round(got[0], 2), round(got[1], 2)]
    for c, q in pairs:
        _check(cancel)
        r = decks_of(c)
        got = partner_gain(c, r, copies(r, q) > 0, gr, ev, y, seen, n, others, drawn)
        if got is not None:
            q["gain"], q["gain_se"] = round(got[0], 2), round(got[1], 2)


def gains(found: list[dict], g: pl.DataFrame, dc: pl.DataFrame, hands: pl.DataFrame, n: int, land: np.ndarray, value: np.ndarray, tr: PR.Traits,
          cancel: threading.Event | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(slope, standard error, one step in cards) per card of `found` x trait, from the games of the decks that play the card: points of win rate against the
    usual result of the same event, player skill and colors."""
    y = results(g)
    dk = g.select(pl.col("deck_key").unique(maintain_order=True)).with_row_index("r")
    d = PR.decks(_matrix(dc, "deck_key", dk, n), tr, land, value)
    gr = g.join(dk, on="deck_key", maintain_order="left")["r"].to_numpy()
    o = np.argsort(gr, kind="stable")
    ptr = np.searchsorted(gr[o], np.arange(dk.height + 1))
    h = hands.filter(pl.col("opening") + pl.col("drawn") > 0).join(g.select("game_key").with_row_index("gi"), on="game_key").sort("card_id")
    hc, hg = h["card_id"].to_numpy(), h["gi"].to_numpy()
    T, E, SD = (np.full((len(found), len(tr.names)), np.nan) for _ in range(3))
    var = float(y.var())
    for i, x in enumerate(found):
        _check(cancel)
        c = x["c"]
        r = np.sort(d.copies.indices[d.copies.indptr[c]:d.copies.indptr[c + 1]])
        if not len(r):
            continue
        F, _, nc = PR.rest_of_deck(d, tr, c, r, value)
        rare, SD[i] = (F > 0).mean(0) < 0.05, F.std(0)
        F = (F - F.mean(0)) / (SD[i] + 1e-9)
        ln = ptr[r + 1] - ptr[r]
        ig = o[np.repeat(ptr[r] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())]
        seen = np.zeros(g.height, bool)
        seen[hg[np.searchsorted(hc, c):np.searchsorted(hc, c, "right")]] = True
        k = np.repeat(np.arange(len(r)), ln) * 2 + seen[ig]
        w = np.bincount(k, minlength=2 * len(r)).reshape(-1, 2).astype(float)
        if w.sum() >= MIN_GAMES and w.sum(0).min() >= MIN_SEEN:
            T[i], E[i] = _slopes_seen(F, nc, w, np.bincount(k, y[ig], 2 * len(r)).reshape(-1, 2), var)
        T[i, rare] = np.nan
    return T, E, SD


def against_others(T: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Each card's slope minus the average slope of the set's other cards for the same trait."""
    w = np.where(np.isfinite(T), 1 / np.maximum(E, 1e-9) ** 2, 0.0)
    t = np.nan_to_num(T) * w
    return T - (t.sum(0) - t) / np.maximum(w.sum(0) - w, 1e-9)


def compute(set_code: str, cancel: threading.Event | None = None) -> dict:
    from sealed_lab import play_limits

    sc = set_code.upper()
    cd, md = config.corpus_dir(sc), config.model_dir(sc)
    if not all((cd / f"{f}.parquet").exists() for f in ("games", "deck_cards", "pools", "hands")):
        return _unavailable(sc, "This set has no 17Lands game data on this computer.")
    if not (md / "cards.parquet").exists():
        return _unavailable(sc, "Calculate the set first.")
    cards = pl.read_parquet(md / "cards.parquet").sort("card_id")
    beta = next((k for k in ("beta_dbo1", "beta_bo1", "beta_bo3") if k in cards.columns), None)
    if beta is None or "oracle_text" not in cards.columns:
        return _unavailable(sc, "The card values or texts of this set are missing: calculate the set again.")
    n, ids = int(cards["card_id"].max()) + 1, cards["card_id"].to_numpy()
    land, value, colors, names = np.zeros(n, bool), np.zeros(n), [""] * n, [""] * n
    land[ids] = cards["is_land"].to_numpy()
    value[ids] = cards[beta].fill_null(0.0).to_numpy() * PP_PER_LOGIT
    for i, c, m in zip(ids, cards["colors"].to_list(), cards["name"].to_list()):
        colors[i], names[i] = c or "", m
    rarity = dict(zip(ids.tolist(), cards["rarity"].to_list())) if "rarity" in cards.columns else {}
    g = pl.read_parquet(cd / "games.parquet").filter(pl.col("main_colors").is_not_null()).with_columns(pl.col("event").str.contains("Draft").alias("draft"))
    dc, pools = pl.read_parquet(cd / "deck_cards.parquet"), pl.read_parquet(cd / "pools.parquet")
    ev = (g.sort("game_time").group_by("draft_id", maintain_order=True).agg(pl.col("deck_key", "main_colors", "draft").first())
          .join(pools.select("draft_id").unique(), on="draft_id", maintain_order="left").with_row_index("r"))
    if ev.height < 2 * PR.MIN_EVENTS:
        return _unavailable(sc, f"This needs at least {2 * PR.MIN_EVENTS:,} events with the player's whole pool; {sc} has {ev.height:,}.")
    tr = PR.read_traits(cards, n)
    D, P = _matrix(dc, "deck_key", ev, n), _matrix(pools, "draft_id", ev, n).tocsc()
    del pools
    found, thin = find(ev, D, P, tr, land, value, colors, names, cancel)
    del D, P
    found, one_sided = [x for x in found if x["compared"]], [x for x in found if not x["compared"]]
    hands = pl.read_parquet(cd / "hands.parquet")
    T, E, SD = gains(found, g, dc, hands, n, land, value, tr, cancel)
    G = against_others(T, E)
    of = lambda x: dict(card_id=x["c"], name=names[x["c"]], colors=colors[x["c"]], rarity=rarity.get(x["c"]) or "", events=x["events"], played=round(x["played"], 4))  # noqa: E731
    either = lambda a: ", ".join(a[:-1]) + " or " + a[-1] if len(a) > 1 else a[0]  # noqa: E731
    rows, others = [], [dict(of(x), why="one_sided") for x in one_sided]
    for i, x in enumerate(found):
        base = of(x)
        rs = []
        for q in distinct(x["reasons"], tr):
            j, s, per = q["j"], q["sign"], max(1, int(round(SD[i, q["j"]]))) if np.isfinite(SD[i, q["j"]]) else 1
            ok = np.isfinite(G[i, j]) and SD[i, j] > 0
            lo, hi = sorted((q["played_few"], q["played_many"]))
            label = trait_label(q["trait"])
            rs.append(dict(trait=q["trait"], kind=q["kind"], more=s > 0, label=label if s > 0 else f"few other {label}", few=round(q["few"], 1), many=round(q["many"], 1),
                           played_few=round(q["played_few"], 4), played_many=round(q["played_many"], 4), lock=bool(lo <= LOCK[0] and hi >= LOCK[1]), per=per,
                           gain=round(float(s * G[i, j] / SD[i, j] * per), 2) if ok else None, gain_se=round(float(E[i, j] / SD[i, j] * per), 2) if ok else None,
                           curve=q["curve"]))
            if s > 0 and tr.inferred[x["c"], j]:
                rs[-1]["inferred"] = True                                                    # (the text does not say it, the app concludes it)
        w = x["partners"]
        if w:
            lo, hi = w["played_few"], w["played_many"]
            rs.append(dict(trait="partners", kind="card", more=True, label=either([names[k] for k in w["cards"]]), cards=[names[k] for k in w["cards"]],
                           each=[[round(a, 4), round(b, 4), k] for a, b, k in w["each"]], few=0.0, many=round(w["many"], 1), played_few=round(lo, 4), played_many=round(hi, 4),
                           lock=bool(lo <= LOCK[0] and hi >= LOCK[1]), per=1, gain=None, gain_se=None, curve=w["curve"]))
        hints = [dict(trait=q["trait"], kind=q["kind"], more=True, label=trait_label(q["trait"]), few=round(q["few"], 1), many=round(q["many"], 1), played_few=round(q["played_few"], 4),
                      played_many=round(q["played_many"], 4), lock=False, per=1, gain=None, gain_se=None, curve=q["curve"])
                 for q in x["reasons"] if q["kept"] and q["sign"] > 0 and q["kind"] in ("none", "theme") and play_limits.minimum(q["curve"]) is not None]
        extra = dict(hints=hints) if hints else {}
        if rs:
            rows.append(dict(base, lock=any(r["lock"] for r in rs), reasons=rs, **extra))
        else:
            others.append(dict(base, why="none", **extra))
    _read_wins(rows + others, names, g, dc, hands, n, land, value, tr, cancel)
    others += [dict(card_id=c, name=names[c], colors=colors[c], rarity=rarity.get(c) or "", events=k, played=None, why="few") for c, k in thin.items()]
    rows.sort(key=lambda r: (-abs(r["reasons"][0]["played_many"] - r["reasons"][0]["played_few"]), r["name"]))
    check = play_limits.to_check(rows + others)
    others.sort(key=lambda r: r["name"])
    return dict(version=VERSION, available=True, reason="", set_code=sc, headline=headline(sc, rows, len(found)), note=NOTE, n_events=ev.height, n_cards=len(found),
                rows=rows, others=others, check=check)


def _signature(sc: str) -> str:
    try:
        built = json.loads((config.corpus_dir(sc) / "manifest.json").read_text(encoding="utf-8")).get("built_at")
    except (OSError, ValueError, AttributeError):
        built = None
    return json.dumps([VERSION, built])


def cached(set_code: str) -> dict | None:
    """The view's data when it has been worked out for the set's present games, else None."""
    sc = set_code.upper()
    try:
        d = json.loads(cache_path(sc).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return dict(d, note=NOTE) if isinstance(d, dict) and d.get("signature") == _signature(sc) else None


def when_to_play(set_code: str, *, refresh: bool = False, cancel: threading.Event | None = None) -> dict:
    """The view's data, from the cache while the corpus is the same."""
    sc = set_code.upper()
    sig, path = _signature(sc), cache_path(sc)
    d = None if refresh else cached(sc)
    if d is not None:
        return d
    out = dict(compute(sc, cancel), signature=sig)
    if out["available"]:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            log.info("when to play it: the answer for %s could not be cached", sc, exc_info=True)
    return out
