"""The check of docs/play_limits/RULE.md on real games.

    python scripts/play_limits_check.py one HOME SET OUT.npz      the sums per event of one set (HOME = a copy of the app home)
    python scripts/play_limits_check.py pool OUT.npz [OUT.npz ...]      the pooled lines
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import play_limits, play_reasons as PR

DECIDE = ("TRK", "FRA", "HOB", "MSH", "SOS")
REPS, SEED, WEAKEST = 500, 1230, 3


def one(home: str, sc: str, out: str) -> None:
    H = Path(home) / "sets" / sc
    cards = pl.read_parquet(H / "model/cards.parquet").sort("card_id")
    lim = play_limits.limits(json.loads((H / "cache/when_to_play.json").read_text(encoding="utf-8")), cards)
    n = int(cards["card_id"].max()) + 1
    value = np.zeros(n)
    value[cards["card_id"].to_numpy()] = cards[next(k for k in ("beta_dbo1", "beta_bo1", "beta_bo3") if k in cards.columns)].fill_null(0.0).to_numpy()
    g = pl.read_parquet(H / "corpus/games.parquet").filter(pl.col("main_colors").is_not_null()).with_row_index("gi")
    y = g.select((pl.col("won") - pl.col("won").mean().over("event", pl.col("skill").round(2), "main_colors")).cast(pl.Float64))["won"].fill_null(0.0).to_numpy() * 100
    dk = g.select(pl.col("deck_key").unique(maintain_order=True)).with_row_index("r")
    gr = g.join(dk, on="deck_key", maintain_order="left")["r"].to_numpy()
    ev = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1]
    x = pl.read_parquet(H / "corpus/deck_cards.parquet").join(dk, on="deck_key")
    D = sp.csr_matrix((x["n"].to_numpy().astype(float), (x["r"].to_numpy(), x["card_id"].to_numpy())), shape=(dk.height, n))
    h = pl.read_parquet(H / "corpus/hands.parquet").filter(pl.col("opening") + pl.col("drawn") > 0).join(g.select("game_key", "gi"), on="game_key")
    seen = sp.csr_matrix((np.ones(h.height), (h["gi"].to_numpy(), h["card_id"].to_numpy())), shape=(g.height, n))
    N = (D @ sp.diags((~lim.is_land).astype(float))).tocsr()
    N.eliminate_zeros()
    kinds = np.asarray((D @ sp.diags(lim.is_land.astype(float)) > 0).sum(1)).ravel()
    tot = np.asarray(N.sum(1)).ravel()
    order = np.argsort(value)
    rank = np.empty(n)
    rank[order] = np.arange(n)
    rows = []
    for k, c in enumerate(lim.cards):
        nc = np.asarray(D[:, [c]].todense()).ravel()
        s = kinds if lim.lands[k] else np.rint(np.asarray(N @ lim.support[k]).ravel() - nc * lim.support[k, c]) / np.maximum(tot - nc, 1) * PR.OTHERS
        low = np.rint(s) < lim.need[k]
        gi = np.flatnonzero(nc[gr] > 0)
        lo = low[gr[gi]]
        P = (N[gr[gi]] > 0).astype(float).tocsr()                               # the other nonland cards of the deck, per game
        P = (P @ sp.diags((np.arange(n) != c).astype(float))).tocsr()
        P.eliminate_zeros()
        S = P.multiply(seen[gi]).tocsr()
        W = P.tocoo()                                                          # the WEAKEST lowest values of every game's deck
        o = np.lexsort((rank[W.col], W.row))
        first = np.r_[0, np.flatnonzero(np.diff(W.row[o])) + 1]
        pos = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
        keep = o[pos < WEAKEST]
        Wk = sp.csr_matrix((np.ones(len(keep)), (W.row[keep], W.col[keep])), shape=P.shape)
        WkS = Wk.multiply(seen[gi]).tocsr()
        drawn = np.asarray(seen[gi][:, [c]].todense()).ravel()
        cnt = lambda A: np.asarray(A.sum(1)).ravel()  # noqa: E731
        yy = y[gi]
        for side in (True, False):
            m = lo == side
            e, inv = np.unique(ev[gi[m]], return_inverse=True)
            add = lambda v: np.bincount(inv, v[m], len(e))  # noqa: E731
            sums = []
            for a, b in ((drawn, 1 - drawn), (cnt(S), cnt(P) - cnt(S)), (cnt(WkS), cnt(Wk) - cnt(WkS))):       # the card, the other cards, the weakest three
                sums += [add(a), add(a * yy), add(b), add(b * yy)]
            rows.append(dict(set=sc, name=lim.rows[k]["name"], label=lim.rows[k]["label"], need=int(lim.need[k]), low=side, games=int(m.sum()), ev=e, sums=np.column_stack(sums)))
    np.savez_compressed(out, rows=np.array(rows, dtype=object))
    print(sc, len(lim), "limits;", g.height, "games")


def gains(t: np.ndarray) -> np.ndarray:
    """Drawn gain of the card, the others and the weakest three from summed columns (..., 12)."""
    t = t.reshape(t.shape[:-1] + (3, 4))
    return t[..., 1] / np.maximum(t[..., 0], 1e-9) - t[..., 3] / np.maximum(t[..., 2], 1e-9)


def pooled(rows: list[dict], what: str) -> dict:
    pairs = {}
    for r in rows:
        pairs.setdefault((r["set"], r["name"]), {})[r["low"]] = r
    pairs = {k: v for k, v in pairs.items() if all(x in v and v[x]["sums"][:, 0].sum() >= 30 and v[x]["sums"][:, 2].sum() >= 30 for x in (True, False))}
    rng = np.random.default_rng(SEED)
    G = {True: [], False: []}
    eff = {True: [], False: []}
    draws = {}
    for (sc, _), v in pairs.items():
        for side in (True, False):
            q = v[side]
            nev = int(max(x["ev"].max() for w in pairs for x in pairs[w].values() if w[0] == sc)) + 1
            if sc not in draws:
                draws[sc] = rng.poisson(1.0, (REPS, nev)).astype(np.float32)     # one weight per event, shared by all cards of the set
            B = draws[sc][:, q["ev"]] @ q["sums"]
            G[side].append(np.vstack([gains(q["sums"].sum(0)[None]), gains(B)]))
            t = q["sums"].sum(0)
            eff[side].append(t[0] * t[2] / (t[0] + t[2]))
    out = dict(what=what, limits=len(pairs))
    if not pairs:
        return out
    L, U = np.array(G[True]), np.array(G[False])                                 # (limits, 1 + REPS, 3)
    wl, wu = np.array(eff[True]), np.array(eff[False])
    wa = wl * wu / (wl + wu)
    avg = lambda d, w: (d * w[:, None]).sum(0) / w.sum()  # noqa: E731
    f = lambda v: f"{v[0]:+.2f} ({np.quantile(v[1:], .025):+.2f} to {np.quantile(v[1:], .975):+.2f})"  # noqa: E731
    out["A at or above minus below, card minus other cards"] = f(avg((U[..., 0] - U[..., 1]) - (L[..., 0] - L[..., 1]), wa))
    out["B below: card minus the three weakest"] = f(avg(L[..., 0] - L[..., 2], wl))
    out["below: card minus other cards"] = f(avg(L[..., 0] - L[..., 1], wl))
    out["at or above: card minus the three weakest"] = f(avg(U[..., 0] - U[..., 2], wu))
    out["games below, with the card in the deck"] = sum(v[True]["games"] for v in pairs.values())
    return out


def pool(files: list[str]) -> None:
    rows = [r for f in files for r in np.load(f, allow_pickle=True)["rows"]]
    seen_before = lambda r: r["set"] == "TRK" and r["label"] == "different lands"  # noqa: E731
    dec = [r for r in rows if r["set"] in DECIDE]
    show = [pooled(dec, "DECIDES: the five newest sets"), pooled([r for r in dec if not seen_before(r)], "without the TRK cards that count lands"),
            pooled([r for r in dec if seen_before(r)], "only those"), pooled([r for r in rows if r["set"] not in DECIDE], "the seven other sets"),
            pooled([r for r in rows if r["label"] == "different lands" and not seen_before(r)], "different lands, all sets but TRK"),
            pooled([r for r in rows if r["name"] == "Cloak and Phaser"], "Cloak and Phaser")]
    show += [pooled([r for r in rows if r["set"] == s], s) for s in DECIDE]
    for s in show:
        print("\n" + s.pop("what"))
        for k, v in s.items():
            print(f"   {k}: {v}")


if __name__ == "__main__":
    one(*sys.argv[2:5]) if sys.argv[1] == "one" else pool(sys.argv[2:])
