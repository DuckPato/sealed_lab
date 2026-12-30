"""Test of docs/when_to_play/RULE.md: do the reasons read from played-or-benched decks repeat, and do they show in wins?

    python scripts/when_to_play_check.py set  DATA SET OUT [--dry]     one set (DATA/SET/corpus, DATA/SET/model; read only)
    python scripts/when_to_play_check.py judge OUT SET[,SET...]        the lines of the rule
`--dry`: the wins are invented (tests of the rule itself; no real result is computed or stored).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import play_reasons as PR

CELLS = ("all", "Draft", "Sealed", "earlier", "later")
MIN_GAMES = 1500                        # games of decks with the card, in a cell
SD_EFFECT = 0.5                         # spread of the true effects between cards, in the weights
SEED = 1230
LOCK = (0.25, 0.75)                     # a strong lock: hardly played with few (or many), nearly always with many (or few)
DRY_NULL, DRY_ADD = 30, 0.45            # dry run: shuffled results; points per step added in the second kind of run


def slopes_seen(F, nc, w0, y0, w1, y1, var):
    """For every trait: how much the gain from drawing the card grows per step (1 SD) of the trait, with its error.
    y ~ 1 + seen + copies + trait + seen*trait over games, from the sums per deck (w = games; y = summed results, decks x runs)."""
    w, y, J, R = w0 + w1, y0 + y1, F.shape[1], y0.shape[1]
    A, b, F2 = np.zeros((J, 5, 5)), np.zeros((J, 5, R)), F ** 2
    A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = w.sum(), w1.sum(), w @ nc
    A[:, 1, 1], A[:, 1, 2], A[:, 2, 2] = w1.sum(), w1 @ nc, w @ nc ** 2
    A[:, 0, 3], A[:, 0, 4] = w @ F, w1 @ F
    A[:, 1, 3] = A[:, 1, 4] = w1 @ F
    A[:, 2, 3], A[:, 2, 4] = (w * nc) @ F, (w1 * nc) @ F
    A[:, 3, 3], A[:, 3, 4], A[:, 4, 4] = w @ F2, w1 @ F2, w1 @ F2
    iu = np.triu_indices(5, 1)
    A[:, iu[1], iu[0]] = A[:, iu[0], iu[1]]
    b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4] = y.sum(0), y1.sum(0), nc @ y, F.T @ y, F.T @ y1
    d = np.sqrt(np.maximum(np.einsum("jii->ji", A), 1e-9))
    if nc.std() < 1e-9:                                                  # always one copy: the column says nothing
        A[:, 2, :], A[:, :, 2], b[:, 2] = 0, 0, 0
        A[:, 2, 2], d[:, 2] = 1, 1
    S = A / d[:, :, None] / d[:, None, :]
    ok = np.linalg.cond(S) < 1e8
    out, se = np.full((R, J), np.nan), np.full(J, np.nan)
    if ok.any():
        inv = np.linalg.inv(S[ok])
        out[:, ok] = np.einsum("jk,jkr->rj", inv[:, 4], b[ok] / d[ok][:, :, None]) / d[ok, 4]
        se[ok] = np.sqrt(np.maximum(inv[:, 4, 4], 0) * var) / d[ok, 4]
    return out, se


def load(data: Path, s: str):
    H = data / s
    cards = pl.read_parquet(H / "model/cards.parquet").sort("card_id")
    n = int(cards["card_id"].max()) + 1
    g = pl.read_parquet(H / "corpus/games.parquet").filter(pl.col("main_colors").is_not_null()).with_columns(pl.col("event").str.contains("Draft").alias("draft"))
    ids = cards["card_id"].to_numpy()
    land, value, colors, names = np.zeros(n, bool), np.zeros(n), [""] * n, [""] * n
    land[ids] = cards["is_land"].to_numpy()
    b = next(k for k in ("beta_dbo1", "beta_bo1", "beta_bo3") if k in cards.columns)
    value[ids] = cards[b].fill_null(0.0).to_numpy() * 24.75
    for i, c, m in zip(ids, cards["colors"].to_list(), cards["name"].to_list()):
        colors[i], names[i] = c or "", m
    return cards, n, g, pl.read_parquet(H / "corpus/deck_cards.parquet"), land, value, colors, names


def matrix(t: pl.DataFrame, key: str, rows: pl.DataFrame, n: int) -> sp.csr_matrix:
    x = t.join(rows.select("r", key), on=key)
    return sp.csr_matrix((x["n"].to_numpy().astype(float), (x["r"].to_numpy(), x["card_id"].to_numpy())), shape=(rows.height, n))


def find(cards, n, g, dc, pools, land, value, colors, names, tr):
    """Reasons of every card (no win is read), with a run on shuffled choices next to it."""
    ev = (g.sort("game_time").group_by("draft_id", maintain_order=True).agg(pl.col("deck_key", "main_colors", "draft").first()).join(pools.select("draft_id").unique(), on="draft_id", maintain_order="left").with_row_index("r"))
    D, P = matrix(dc, "deck_key", ev, n), matrix(pools, "draft_id", ev, n).tocsc()
    dk = PR.decks(D, tr, land, value)
    g_ = np.unique((ev["main_colors"] + ev["draft"].cast(pl.String)).to_numpy(), return_inverse=True)[1]
    half, mc = PR.half_of(ev["draft_id"].to_list()), [set(x) for x in ev["main_colors"].to_list()]
    fits = {c: np.array([c <= m for m in mc]) for c in {frozenset(x) for x in colors}}
    rng, out = np.random.default_rng(SEED), []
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
        ys, gr = y.copy(), g_[r]
        for q in np.unique(gr):
            k = np.flatnonzero(gr == q)
            ys[k] = rng.permutation(ys[k])
        out.append(dict(c=c, name=names[c], value=float(value[c]), events=len(r), played=float(y.mean()), reasons=PR.reasons(X, y, v, gr, half[r], tr, c),
                        shuffled=PR.reasons(X, ys, v, gr, half[r], tr, c)))
    return out


def wins(cards_found, g, dc, hands, n, land, value, tr, results):
    """slope and error per card x trait x cell, for every column of `results` (games x runs; points against the expected result)."""
    dk = g.select(pl.col("deck_key").unique(maintain_order=True)).with_row_index("r")
    d = PR.decks(matrix(dc, "deck_key", dk, n), tr, land, value)
    gr = g.join(dk, on="deck_key", maintain_order="left")["r"].to_numpy()
    t = g["game_time"].rank("ordinal").to_numpy()
    cell = g["draft"].to_numpy() * 2 + (t > g.height / 2)
    o = np.argsort(gr, kind="stable")
    ptr = np.searchsorted(gr[o], np.arange(dk.height + 1))
    h = hands.filter(pl.col("opening") + pl.col("drawn") > 0).join(g.select("game_key").with_row_index("gi"), on="game_key").sort("card_id")
    hc, hg = h["card_id"].to_numpy(), h["gi"].to_numpy()
    R, use = results.shape[1], dict(all=(0, 1, 2, 3), Draft=(2, 3), Sealed=(0, 1), earlier=(0, 2), later=(1, 3))
    T = np.full((R, len(CELLS), len(cards_found), len(tr.names)), np.nan)
    E = T.copy()
    var = float(results[:, 0].var())
    for i, x in enumerate(cards_found):
        c = x["c"]
        r = np.sort(d.copies.indices[d.copies.indptr[c]:d.copies.indptr[c + 1]])
        F, _, nc = PR.rest_of_deck(d, tr, c, r, value)
        rare = (F > 0).mean(0) < 0.05
        F = (F - F.mean(0)) / (F.std(0) + 1e-9)
        ln = ptr[r + 1] - ptr[r]
        ig = o[np.repeat(ptr[r] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())]
        seen = np.zeros(g.height, bool)
        seen[hg[np.searchsorted(hc, c):np.searchsorted(hc, c, "right")]] = True
        k = (np.repeat(np.arange(len(r)), ln) * 4 + cell[ig]) * 2 + seen[ig]
        cnt = np.bincount(k, minlength=8 * len(r)).reshape(-1, 4, 2).astype(float)
        s = (sp.csr_matrix((np.ones(len(ig)), (k, np.arange(len(ig)))), shape=(8 * len(r), len(ig))) @ results[ig]).reshape(-1, 4, 2, R)
        for q, name in enumerate(CELLS):
            u = list(use[name])
            w, y = cnt[:, u].sum(1), s[:, u].sum(1)
            if w.sum() >= MIN_GAMES and w.sum(0).min() >= 200:
                T[:, q, i], E[:, q, i] = slopes_seen(F, nc, w[:, 0], y[:, 0], w[:, 1], y[:, 1], var)
        T[:, :, i, rare] = np.nan
    return T, E


def one_set(data: Path, s: str, out: Path, dry: bool) -> None:
    cards, n, g, dc, land, value, colors, names = load(data, s)
    tr = PR.read_traits(cards, n)
    pools = pl.read_parquet(data / s / "corpus/pools.parquet")
    found = find(cards, n, g, dc, pools, land, value, colors, names, tr)
    hands = pl.read_parquet(data / s / "corpus/hands.parquet")
    y = g.select((pl.col("won") - pl.col("won").mean().over("event", pl.col("skill").round(2), "main_colors")).cast(pl.Float64))["won"].fill_null(0.0).to_numpy() * 100
    if dry:                                                              # whole events trade results: the real link of cards and wins is gone
        rng = np.random.default_rng(SEED + 1)
        y = np.column_stack([y[rng.permutation(len(y))] for _ in range(DRY_NULL)])
    else:
        y = y[:, None]
    T, E = wins(found, g, dc, hands, n, land, value, tr, y)
    pickle.dump(dict(set=s, dry=dry, traits=tr.names, found=found, T=T, E=E, games=g.height), open(out / f"{'dry_' if dry else ''}{s}.pkl", "wb"))
    sh = [q for x in found for q in x["reasons"]]
    print(s, "cards", len(found), "| reasons found in half A", len(sh), "| kept", sum(q["kept"] for q in sh), "| cards with a shuffled reason kept", sum(any(q["kept"] for q in x["shuffled"]) for x in found),
          "|", {k: sum(q["kept"] and q["kind"] == k for q in sh) for k in ("text", "theme", "enough", "none")}, flush=True)


# ---------------------------------------------------------------------------------------------- the rule
KINDS = ("text", "theme", "enough")


def effects(d: dict, kinds, run: int, cell: str, add: float = 0.0):
    """(card, trait, sign, effect toward the reason, error) of the kept reasons of these kinds; the other cards' mean for the same trait taken out."""
    q = CELLS.index(cell)
    T, E = d["T"][run, q], d["E"][run, q]
    w = np.where(np.isfinite(T), 1 / np.maximum(E, 1e-9) ** 2, 0.0)
    tot, sm = w.sum(0), np.nansum(T * w, 0)
    L = [(i, r["j"], r["sign"]) for i, x in enumerate(d["found"]) for r in x["reasons"] if r["kept"] and r["kind"] in kinds and np.isfinite(T[i, r["j"]])]
    if not L:
        return np.zeros((0, 5))
    i, j, s = (np.array(a) for a in zip(*L))
    base = (sm[j] - T[i, j] * w[i, j]) / np.maximum(tot[j] - w[i, j], 1e-9)
    return np.column_stack([i, j, s, s * (T[i, j] - base) + add, E[i, j]])


def mean(e: np.ndarray) -> float:
    w = 1 / (e[:, 4] ** 2 + SD_EFFECT ** 2)
    return float((e[:, 3] * w).sum() / w.sum()) if len(e) else np.nan


def interval(parts, level: float, n: int = 2000, seed: int = SEED):
    """Mean over the reasons of several sets with its interval: cards drawn again within each set."""
    rng, num, den = np.random.default_rng(seed), np.zeros(n), np.zeros(n)
    for e in parts:
        if not len(e):
            continue
        card = np.unique(e[:, 0], return_inverse=True)[1]
        W = rng.multinomial(card.max() + 1, np.full(card.max() + 1, 1 / (card.max() + 1)), n)[:, card]
        w = 1 / (e[:, 4] ** 2 + SD_EFFECT ** 2)
        num, den = num + W @ (w * e[:, 3]), den + W @ w
    a = np.concatenate([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.zeros((0, 5))
    lo, hi = np.quantile(num / np.maximum(den, 1e-9), [(1 - level) / 2, (1 + level) / 2]) if len(a) else (np.nan, np.nan)
    return mean(a), float(lo), float(hi), len(a)


def borrowed(ds, kinds, run: int, n: int = 500, add: float = 0.0):
    """The same mean when every card gets the reason of another card of its set."""
    rng, out = np.random.default_rng(SEED), np.zeros(n)
    q, pre = CELLS.index("all"), []
    for d in ds:
        e = effects(d, kinds, run, "all")
        T, E = d["T"][run, q], d["E"][run, q]
        w = np.where(np.isfinite(T), 1 / np.maximum(E, 1e-9) ** 2, 0.0)
        pre.append((e, T, E, np.nansum(T * w, 0) / np.maximum(w.sum(0), 1e-9)))
    for k in range(n):
        v = []
        for e, T, E, base in pre:
            if len(e) < 2:
                continue
            p = rng.permutation(len(e))
            i, j, s = e[:, 0].astype(int), e[p, 1].astype(int), e[p, 2]
            own = {(a, b) for a, b in zip(i, e[:, 1].astype(int))}
            ok = np.array([(a, b) not in own for a, b in zip(i, j)]) & np.isfinite(T[i, j])
            v.append(np.column_stack([i, j, s, s * (T[i, j] - base[j]), E[i, j]])[ok])
        out[k] = mean(np.concatenate(v))
    return out


def lines(ds, kinds=KINDS, run: int = 0, add: float = 0.0, need_sets: int | None = None) -> dict:
    ev = lambda cell: [effects(d, kinds, run, cell, add) for d in ds]
    full = interval(ev("all"), 0.975)
    b = borrowed(ds, kinds, run)
    per = {d["set"]: interval([effects(d, kinds, run, "all", add)], 0.95) for d in ds}
    r = dict(wins=full, borrowed_mean=float(b.mean()), borrowed_p99=float(np.quantile(b, 0.99)), Draft=interval(ev("Draft"), 0.95), Sealed=interval(ev("Sealed"), 0.95),
             earlier=interval(ev("earlier"), 0.95), later=interval(ev("later"), 0.95), sets=per)
    need = need_sets if need_sets is not None else len(ds) - 1
    r["pass"] = dict(wins=full[1] > 0 and full[0] > r["borrowed_p99"], formats=r["Draft"][1] > 0 and r["Sealed"][1] > 0, time=r["earlier"][1] > 0 and r["later"][1] > 0,
                     sets=sum(v[0] > 0 for v in per.values()) >= need)
    return r


def kind_lines(ds, kind: str) -> dict:
    """A kind of reason on its own: wins as line 3, and positive in at least two thirds of the sets that have 3 or more such reasons."""
    r = lines(ds, (kind,))
    v = [x for x in r["sets"].values() if x[3] >= 3]
    r["pass"] = dict(wins=r["pass"]["wins"], sets=bool(v) and sum(x[0] > 0 for x in v) >= 2 / 3 * len(v))
    return r


def is_lock(r: dict) -> bool:
    lo, hi = sorted((r["played_few"], r["played_many"]))
    return r["kept"] and r["kind"] in KINDS and lo <= LOCK[0] and hi >= LOCK[1]


def locks(ds) -> tuple:
    """The strongest locks as one group (reported)."""
    parts = []
    for d in ds:
        e = effects(d, KINDS, 0, "all")
        L = {(i, r["j"]) for i, x in enumerate(d["found"]) for r in x["reasons"] if is_lock(r)}
        parts.append(e[[(int(a), int(b)) in L for a, b in e[:, :2]]] if len(e) else e)
    return interval(parts, 0.95)


def repeat(ds) -> dict:
    a = [r for d in ds for x in d["found"] for r in x["reasons"] if r["kind"] in KINDS]
    n = sum(len(d["found"]) for d in ds)
    s = sum(any(r["kept"] and r["kind"] in KINDS for r in x["shuffled"]) for d in ds for x in d["found"])
    return dict(found=len(a), kept=sum(r["kept"] for r in a), share=sum(r["kept"] for r in a) / max(len(a), 1), cards=n,
                cards_with=sum(any(r["kept"] and r["kind"] in KINDS for r in x["reasons"]) for d in ds for x in d["found"]), shuffled_cards=s, shuffled_share=s / max(n, 1))


def judge(out: Path, sets: list[str], dry: bool) -> None:
    ds = [pickle.load(open(out / f"{'dry_' if dry else ''}{s}.pkl", "rb")) for s in sets]
    f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}] (n {v[3]})"
    if dry:
        for add in (0.0, DRY_ADD / 2, DRY_ADD):
            for kinds in (KINDS, *[(k,) for k in KINDS]):
                R = [lines(ds, kinds, m, add) for m in range(DRY_NULL)]
                p = {k: float(np.mean([r["pass"][k] for r in R])) for k in R[0]["pass"]}
                print(f"added {add:.2f} | {'+'.join(kinds):18s} | all lines {np.mean([all(r['pass'].values()) for r in R]):.0%} |", {k: f"{v:.0%}" for k, v in p.items()}, f"| mean {np.mean([r['wins'][0] for r in R]):+.2f}, spread {np.std([r['wins'][0] for r in R]):.2f}")
        return
    rep = repeat(ds)
    res = dict(sets=sets, repeat=rep, all=lines(ds), kinds={k: kind_lines(ds, k) for k in KINDS}, unexplained=lines(ds, ("none",)), locks=locks(ds))
    print("strong locks", sum(is_lock(r) for d in ds for x in d["found"] for r in x["reasons"]), "| wins", f(res["locks"]))
    print("1 repeats", f"{rep['kept']} of {rep['found']} = {rep['share']:.0%}", "| 2 shuffled", f"{rep['shuffled_cards']} of {rep['cards']} cards = {rep['shuffled_share']:.1%}", "| cards with a shown reason", rep["cards_with"])
    for k, r in (("all shown", res["all"]), *res["kinds"].items(), ("none (hidden)", res["unexplained"])):
        print(f"\n{k}: {r['pass']}\n  wins {f(r['wins'])} | borrowed {r['borrowed_mean']:+.2f}, 99% below {r['borrowed_p99']:+.2f}\n  Draft {f(r['Draft'])} | Sealed {f(r['Sealed'])}\n  earlier {f(r['earlier'])} | later {f(r['later'])}")
        print("  sets:", " ; ".join(f"{s} {f(v)}" for s, v in r["sets"].items()))
    (out / ("result_" + "_".join(sets) + ".json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "set":
        one_set(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), "--dry" in sys.argv)
    else:
        judge(Path(sys.argv[2]), sys.argv[3].split(","), "--dry" in sys.argv)
