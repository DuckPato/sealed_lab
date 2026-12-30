"""The test of docs/play_limits/RULE_GENERAL.md.

    python scripts/play_partners_check.py one SET OUT.pkl      (SEALED_LAB_HOME = a copy of the app home)
    python scripts/play_partners_check.py pool OUT.pkl ...
"""
from __future__ import annotations

import pickle
import sys
from statistics import NormalDist

import numpy as np
import polars as pl

from sealed_lab import config, play_limits as PL, play_reasons as PR, when_to_play as W

SPREAD, SURE, MIN = 1.57, 0.9, 30


def one(sc: str, out: str) -> None:
    cd, md = config.corpus_dir(sc), config.model_dir(sc)
    cards = pl.read_parquet(md / "cards.parquet").sort("card_id")
    n, ids = int(cards["card_id"].max()) + 1, cards["card_id"].to_numpy()
    beta = next(k for k in ("beta_dbo1", "beta_bo1", "beta_bo3") if k in cards.columns)
    land, value, colors, names = np.zeros(n, bool), np.zeros(n), [""] * n, [""] * n
    land[ids], value[ids] = cards["is_land"].to_numpy(), cards[beta].fill_null(0.0).to_numpy() * W.PP_PER_LOGIT
    for i, c, m in zip(ids, cards["colors"].to_list(), cards["name"].to_list()):
        colors[i], names[i] = c or "", m
    g = pl.read_parquet(cd / "games.parquet").filter(pl.col("main_colors").is_not_null()).with_columns(pl.col("event").str.contains("Draft").alias("draft"))
    dc, pools = pl.read_parquet(cd / "deck_cards.parquet"), pl.read_parquet(cd / "pools.parquet")
    e0 = (g.sort("game_time").group_by("draft_id", maintain_order=True).agg(pl.col("deck_key", "main_colors", "draft").first())
          .join(pools.select("draft_id").unique(), on="draft_id", maintain_order="left").with_row_index("r"))
    tr = PR.read_traits(cards, n)
    D, P = W._matrix(dc, "deck_key", e0, n), W._matrix(pools, "draft_id", e0, n).tocsc()
    del pools
    dk = PR.decks(D, tr, land, value)
    grp = np.unique((e0["main_colors"] + e0["draft"].cast(pl.String)).to_numpy(), return_inverse=True)[1]
    half, mc = PR.half_of(e0["draft_id"].to_list()), [set(x) for x in e0["main_colors"].to_list()]
    fits = {c: np.array([c <= m for m in mc]) for c in {frozenset(x) for x in colors}}
    has, rng = (D > 0).astype(np.float32).tocsc(), np.random.default_rng(1232)
    found, tried, false = [], 0, 0
    for c in range(n):
        if land[c] or not names[c]:
            continue
        r = np.sort(P.indices[P.indptr[c]:P.indptr[c + 1]])
        r = r[fits[frozenset(colors[c])][r]]
        if len(r) < PR.MIN_EVENTS:
            continue
        X, v, nc = PR.rest_of_deck(dk, tr, c, r, value)
        y = (nc > 0).astype(float)
        if min(y.sum(), (1 - y).sum()) < PR.MIN_SIDE:
            continue
        gg = np.unique(grp[r], return_inverse=True)[1]
        kept = [q for q in PR.reasons(X, y, v, grp[r], half[r], tr, c) if q["kept"]]
        S = np.asarray(has[r].todense())
        f = S.mean(0)
        shown = [q["j"] for q in kept if q["kind"] in W.SHOWN]
        o = np.flatnonzero((f >= PR.PARTNER_IN[0]) & (f <= PR.PARTNER_IN[1]) & ~land & (np.arange(n) != c))
        Y, K = S[:, o], X[:, [q["j"] for q in kept]]
        got = [int(o[j]) for j in PR.partners(Y, K, y, v, gg, half[r])]
        got = [x for x in got if not any(tr.member[x, j] for j in shown)]
        ys = y.copy()
        for k in np.unique(gg):
            w = np.flatnonzero(gg == k)
            ys[w] = y[rng.permutation(w)]
        tried += 1
        false += bool(PR.partners(Y, K[:, :0], ys, v, gg, half[r]))
        cand = []
        for q in kept:
            if q["sign"] > 0 and (q["kind"] in ("none", "theme") or (q["kind"] == "text" and tr.inferred[c, q["j"]])):
                m = PL.minimum(W.curve(X[:, q["j"]], y))
                if m is not None:
                    cand.append(dict(trait=q["trait"], kind=q["kind"], j=q["j"], min=m))
        if got:
            m = PL.minimum(W.curve(np.asarray(D[r][:, got].sum(1)).ravel(), y))
            if m is not None:
                cand.append(dict(trait="partners", kind="card", j=None, min=m))
        direct = any(q["kind"] == "text" and q["sign"] > 0 and not tr.inferred[c, q["j"]] and PL.minimum(W.curve(X[:, q["j"]], y)) for q in kept)
        found.append(dict(c=c, name=names[c], partners=got, cand=cand, direct=direct,
                          shares=[(float(y[S[:, x] == 0].mean()), float(y[S[:, x] > 0].mean())) for x in got]))
    # wins
    dk2 = g.select(pl.col("deck_key").unique(maintain_order=True)).with_row_index("r")
    D2 = W._matrix(dc, "deck_key", dk2, n)
    d2 = PR.decks(D2, tr, land, value)
    gr, y = g.join(dk2, on="deck_key", maintain_order="left")["r"].to_numpy(), W.results(g)
    ev = np.unique(g["draft_id"].to_numpy(), return_inverse=True)[1]
    hw = PR.half_of(g["draft_id"].to_list(), "wins")
    h = pl.read_parquet(cd / "hands.parquet").filter(pl.col("opening") + pl.col("drawn") > 0).join(g.select("game_key").with_row_index("gi"), on="game_key")
    import scipy.sparse as sp
    seen = np.sort(h["gi"].to_numpy().astype(np.int64) * n + h["card_id"].to_numpy())
    N = ((D2 > 0).astype(np.float32) @ sp.diags((~land).astype(np.float32))).tocsr()
    cnt = np.asarray(N.sum(1)).ravel()
    ns = np.bincount(h.filter(pl.Series(~land[h["card_id"].to_numpy()]))["gi"].to_numpy(), minlength=g.height).astype(float)     # other cards seen (nonland)
    for x in found:
        c = x["c"]
        r = np.sort(d2.copies.indices[d2.copies.indptr[c]:d2.copies.indptr[c + 1]])
        if x["partners"]:
            w = np.zeros(D2.shape[0], bool)
            w[r] = np.asarray(D2[r][:, x["partners"]].sum(1)).ravel() > 0
            on = np.zeros(D2.shape[0], bool)
            on[r] = True
            gi = np.flatnonzero(on[gr])
            k = gi * n + c
            s = (seen[np.minimum(np.searchsorted(seen, k), len(seen) - 1)] == k).astype(float)
            a = ns[gi] - s
            b = cnt[gr[gi]] - 1 - a
            d, inf, ok = 0.0, np.zeros(len(gi)), True
            for side, sg in ((w[gr[gi]], 1), (~w[gr[gi]], -1)):
                ok &= min((s * side).sum(), ((1 - s) * side).sum()) >= MIN
                for m, sign in ((s * side, 1), ((1 - s) * side, -1), (a * side, -1), (b * side, 1)):
                    t = max(m.sum(), 1e-9)
                    mu = (m * y[gi]).sum() / t
                    d += sg * sign * mu
                    inf += sg * sign * m * (y[gi] - mu) / t
            x["win"] = (float(d), float(np.sqrt((np.bincount(np.unique(ev[gi], return_inverse=True)[1], inf) ** 2).sum()))) if ok else None
        if x["cand"]:
            X, _, _ = PR.rest_of_deck(d2, tr, c, r, value)
            for q in x["cand"]:
                low = np.rint(X[:, q["j"]] if q["j"] is not None else np.asarray(D2[r][:, x["partners"]].sum(1)).ravel()) < q["min"]
                q["d"] = [W.against_weakest(c, low, r, D2, land, value, gr[m], ev[m], y[m], _sub(seen, m, n), n) for m in (np.ones(len(gr), bool), hw == 0, hw == 1)]
    pickle.dump(dict(set=sc, tried=tried, false=false, found=[dict(x, partners=[names[p] for p in x["partners"]]) for x in found]), open(out, "wb"))
    print(sc, "cards", tried, "with partners", sum(bool(x["partners"]) for x in found), "shuffled", false, "candidates", sum(len(x["cand"]) for x in found), flush=True)


_CACHE: dict = {}


def _sub(seen: np.ndarray, m: np.ndarray, n: int) -> np.ndarray:
    """`seen` over the games of mask m, renumbered."""
    k = (len(m), int(m.sum()), bool(m[0]))
    if k not in _CACHE:
        new = np.cumsum(m) - 1
        gi, ca = seen // n, seen % n
        t = m[gi]
        _CACHE[k] = new[gi[t]] * n + ca[t]
    return _CACHE[k]


def sure(d: list | tuple | None) -> float:
    """Chance that the card is worse than the weakest three, with the doubting prior of the rule."""
    if d is None:
        return 0.0
    v = 1 / (1 / d[1] ** 2 + 1 / SPREAD ** 2)
    return NormalDist().cdf(-v * d[0] / d[1] ** 2 / v ** 0.5)


def pool(files: list[str]) -> None:
    A = [pickle.load(open(f, "rb")) for f in files]
    t, f = sum(a["tried"] for a in A), sum(a["false"] for a in A)
    print(f"line 1: {f} of {t} cards get a partner when shuffled ({100 * f / t:.2f}%); {sum(bool(x['partners']) for a in A for x in a['found'])} with the real decks")
    w = np.array([x["win"] for a in A for x in a["found"] if x.get("win")])
    k = 1 / w[:, 1] ** 2
    m, s = (k * w[:, 0]).sum() / k.sum(), k.sum() ** -0.5
    print(f"line 2: {len(w)} cards, gain higher with a partner by {m:+.2f} ({m - 1.96 * s:+.2f} to {m + 1.96 * s:+.2f})")
    for a in A:
        z = np.array([x["win"] for x in a["found"] if x.get("win")]).reshape(-1, 2)
        if len(z):
            k = 1 / z[:, 1] ** 2
            print(f"     {a['set']}: {len(z)} cards {(k * z[:, 0]).sum() / k.sum():+.2f} +- {k.sum() ** -.5:.2f}")
    got, by = [], {}
    for a in A:
        for x in a["found"]:
            for q in x["cand"]:
                for i, j in ((1, 2), (2, 1)):
                    if sure(q["d"][i]) >= SURE and q["d"][j] is not None:
                        got.append(q["d"][j])
                        by.setdefault(q["kind"], []).append(q["d"][j])
    for what, z in (("all", got), *by.items()):
        z = np.array(z)
        k = 1 / z[:, 1] ** 2
        m, s = (k * z[:, 0]).sum() / k.sum(), k.sum() ** -0.5
        print(f"line 3, {what}: {len(z)} confirmed in one half, in the other {m:+.2f} ({m - 1.96 * s:+.2f} to {m + 1.96 * s:+.2f})")
    print("limits confirmed on all games, cards without a named limit:")
    for a in A:
        for x in a["found"]:
            q = max((q for q in x["cand"] if sure(q["d"][0]) >= SURE), key=lambda q: sure(q["d"][0]), default=None)
            if q and not x["direct"]:
                print(f"   {a['set']} {x['name']}: {q['min']} {q['trait'] if q['j'] is not None else ' / '.join(x['partners'])} [{q['kind']}] {q['d'][0][0]:+.1f}+-{q['d'][0][1]:.1f}")


if __name__ == "__main__":
    one(*sys.argv[2:4]) if sys.argv[1] == "one" else pool(sys.argv[2:])
