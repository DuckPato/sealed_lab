"""Does a deck whose cards fit together, as learned from players' choices, win more? The test of docs/whole_deck/fit_score/RULE.md (the spec).

    python scripts/fit_score.py run SET OUT      one set (reads the corpus under SEALED_LAB_HOME, writes OUT/SET.npz and .json)
    python scripts/fit_score.py report OUT       the lines of the rule, OUT/result.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_themes as DT  # noqa: E402

NEW = ("TRK", "FRA", "HOB", "MSH", "SOS")
OLD = ("ECL", "EOE", "FIN", "TDM", "TLA", "TMT")
ALL = NEW + OLD + ("OM1",)
RIDGE, PULL, MIN_EVENTS, STRONG, N_PLACEBO, SEED, KNOWN = 400.0, 30.0, 300, 0.58, 20, 1241, 100
BIT = {x: 1 << i for i, x in enumerate("WUBRG")}


def mask(s) -> int:
    return sum(BIT.get(x, 0) for x in (s or ""))


class Choices:
    """Played or left out, for every nonland card, from one deck per event."""

    def __init__(self, d: dict, pools: pl.DataFrame):
        N, ca = d["N"], d["cards"]
        k = N.shape[1]
        land, col = np.zeros(k, bool), np.zeros(k, int)
        land[ca["card_id"].to_numpy()] = ca["is_land"].to_numpy()
        col[ca["card_id"].to_numpy()] = [mask(x) for x in ca["colors"]]
        self.sel = np.flatnonzero(~land)
        self.col = col[self.sel]
        self.Dall = (N[:, self.sel] > 0).astype(float).tocsr()                   # every deck, for the scores
        self.size = np.maximum(np.asarray(self.Dall.sum(1)).ravel(), 1)
        t = pl.DataFrame({"ev": d["cl"], "row": d["row"], "hold": d["hold"], "draft_id": d["g"]["draft_id"], "m": d["g"]["main_colors"],
                          "skill": d["g"]["skill"].cast(pl.Float64)})
        # colors per deck: those of its most games
        md = t.group_by("row", "m").len().sort("row", "len", "m", descending=[False, True, False]).group_by("row", maintain_order=True).first()
        self.deck_mask = np.zeros(N.shape[0], int)
        self.deck_mask[md["row"].to_numpy()] = [mask(x) for x in md["m"]]
        e = (t.group_by("ev", "row", "hold", "draft_id").agg(pl.len(), pl.col("skill").first()).sort("ev", "len", "row", descending=[False, True, False])
             .group_by("ev", maintain_order=True).first())
        self.n = e.height
        assert (e["ev"].to_numpy() == np.arange(self.n)).all()
        self.row, self.hold, self.skill = e["row"].to_numpy(), e["hold"].to_numpy(), np.nan_to_num(e["skill"].to_numpy().astype(float))
        q = pools.join(e.select("ev", "draft_id"), on="draft_id").filter(pl.col("n") > 0)
        P = sp.csr_matrix((np.ones(q.height), (q["ev"].to_numpy(), q["card_id"].to_numpy())), shape=(self.n, k))
        self.P = (P[:, self.sel] > 0).astype(float).tocsc()
        self.fold = np.random.default_rng(SEED).integers(0, DT.FOLDS, self.n)
        self.S = (sp.diags(23.0 / self.size) @ self.Dall).tocsr()

    def learn(self, say) -> None:
        """Per card and fold: the partner numbers, for both groups of players; the better group is kept."""
        J, F = len(self.sel), DT.FOLDS
        Dc = self.Dall[self.row].tocsc()
        m = self.deck_mask[self.row]
        strong = self.skill >= STRONG
        tr = self.hold == 0
        W = {g: np.zeros((F + 1, J, J), np.float32) for g in ("all", "strong")}
        R = np.full((F + 1, J, 32), np.nan, np.float32)
        err = {g: 0.0 for g in W}
        err0, kept = 0.0, 0
        for j in range(J):
            r = self.P[:, j].nonzero()[0]
            r = r[tr[r] & ((self.col[j] & ~m[r]) == 0)]
            y = np.asarray(Dc[r, j].todense()).ravel()
            f = self.fold[r]
            for a in range(F + 1):                                              # rates: everybody, the fold left out (F: none)
                u = f != a
                mu = y[u].mean() if u.any() else 0.0
                c, s = np.bincount(m[r][u], minlength=32), np.bincount(m[r][u], weights=y[u], minlength=32)
                R[a, j] = (s + PULL * mu) / (c + PULL)
            if len(r) < MIN_EVENTS:
                continue
            kept += 1
            keep = np.arange(J) != j
            # shares of the OTHER cards
            D_ = self.Dall[self.row[r]][:, keep]
            X = (sp.diags(23.0 / np.maximum(np.asarray(D_.sum(1)).ravel(), 1)) @ D_).tocsr()
            for g in W:
                use = strong[r] if g == "strong" else np.ones(len(r), bool)
                stats = []
                for a in range(F):
                    u = use & (f == a)
                    stats.append((np.asarray((X[u].T @ X[u]).todense()), np.asarray(X[u].sum(0)).ravel(), u))
                for a in range(F + 1):
                    ix = [b for b in range(F) if b != a]
                    u = use & (f != a)
                    if u.sum() < MIN_EVENTS / 2:
                        continue
                    res = y[u] - R[a, j, m[r][u]]
                    sx, n = sum(stats[b][1] for b in ix), u.sum()
                    G = sum(stats[b][0] for b in ix) - np.outer(sx, sx) / n
                    w = np.linalg.solve(G + RIDGE * np.eye(J - 1), X[u].T @ res - sx * res.sum() / n)
                    W[g][a, j, keep] = w
                    if a < F:
                        v = strong[r] & (f == a)
                        err[g] += float((((y[v] - R[a, j, m[r][v]]) - (X[v] @ w - sx @ w / n)) ** 2).sum())
                        if g == "all":
                            err0 += float(((y[v] - R[a, j, m[r][v]]) ** 2).sum())
        self.group = min(err, key=err.get)
        self.W, self.R, self.err = W[self.group], R, dict(err, none=err0)
        say(f"choices learned: {kept} cards, players {self.group}, squared error {err0:.0f} -> {err}")

    def score(self, W: np.ndarray, gw: np.ndarray) -> np.ndarray:
        """Fit of every deck with one set of partner numbers, each card against its usual value (weights gw: games)."""
        D = self.Dall
        V = np.asarray(D @ W.T.astype(float)) * (23.0 / np.maximum(self.size - 1, 1))[:, None]   # decks x cards: what the deck adds to card j (own number is 0)
        C = D.tocoo()
        v = V[C.row, C.col]
        mu = np.bincount(C.col, weights=gw[C.row] * v, minlength=D.shape[1]) / np.maximum(np.bincount(C.col, weights=gw[C.row], minlength=D.shape[1]), 1e-9)
        return np.bincount(C.row, weights=v - mu[C.col], minlength=D.shape[0]) / self.size

    def popular(self, R: np.ndarray) -> np.ndarray:
        C = self.Dall.tocoo()
        return np.bincount(C.row, weights=np.nan_to_num(R[C.col, self.deck_mask[C.row]], nan=0.0), minlength=self.Dall.shape[0]) / self.size


def per_game(d: dict, c: Choices, W: np.ndarray, score) -> np.ndarray:
    """One number per game: an event of fold f by the numbers learned without fold f, hold-out events by all training events; in SDs of the training games."""
    f = np.where(c.hold == 0, c.fold, DT.FOLDS)[d["cl"]]
    tr = d["hold"] == 0
    out = np.zeros(len(f))
    gw = np.bincount(d["row"][tr], minlength=c.Dall.shape[0]).astype(float)
    for a in range(DT.FOLDS + 1):
        g = f == a
        out[g] = (score(W[a], gw) if score is not None else c.popular(W[a]))[d["row"][g]]
    return (out - out[tr].mean()) / out[tr].std()


def shuffled(c: Choices, rng) -> np.ndarray:
    p, q = np.arange(len(c.col)), np.arange(len(c.col))
    for m in np.unique(c.col):
        ix = np.flatnonzero(c.col == m)
        p[ix], q[ix] = rng.permutation(ix), rng.permutation(ix)
    W = c.W[:, p][:, :, q].copy()
    W[:, np.arange(len(p)), np.arange(len(p))] = 0
    return W


def prepare(sc: str, say) -> tuple[dict, Choices]:
    from sealed_lab import config

    d = DT.load(sc)
    c = Choices(d, pl.read_parquet(config.corpus_dir(sc) / "pools.parquet", columns=["draft_id", "card_id", "n"]))
    c.learn(say)
    return d, c


def run(sc: str, out: Path) -> None:
    t0 = time.time()
    say = lambda m: print(f"{sc} {time.time() - t0:5.0f}s {m}", flush=True)  # noqa: E731
    d, c = prepare(sc, say)
    y, h, tr, ev, cl = d["y"], d["hold"] > 0, d["hold"] == 0, d["ev"], d["cl"]
    out.mkdir(parents=True, exist_ok=True)
    pop = per_game(d, c, c.R, None)
    X0, prec0, _ = DT.base_design(d)
    X = sp.hstack([sp.csr_matrix(np.column_stack([pop, pop ** 2 - 1])), X0], format="csr")
    prec = np.concatenate([[1 / 9.0, 1 / 9.0], prec0])
    b, L = DT.fit(X[tr], y[tr], prec)
    base = DT.logloss(y[h], X[h] @ b)
    say(f"{len(y)} games, base fitted")
    sides = np.column_stack([ev < 2, ev >= 2]).astype(float)
    use = np.flatnonzero(sides[tr].sum(0) > 0)
    p = expit(X[tr] @ b)
    res, w = y[tr] - p, p * (1 - p)

    def gain(s):
        import scipy.linalg as sl

        Z = s[:, None] * sides[:, use]
        XWZ = X[tr].T @ (Z[tr] * w[:, None])
        A = sl.cho_solve(L, XWZ)
        C = np.linalg.inv(Z[tr].T @ (Z[tr] * w[:, None]) - XWZ.T @ A + np.eye(len(use)))
        g = C @ (Z[tr].T @ res)
        slope, se = np.zeros(2), np.zeros(2)
        slope[use], se[use] = g, np.sqrt(np.diag(C))
        return base - DT.logloss(y[h], X[h] @ (b - A @ g) + Z[h] @ g), slope, se

    s = per_game(d, c, c.W, c.score)
    gn, slope, se = gain(s)
    say(f"slopes Draft {slope[0]:+.4f} (SE {se[0]:.4f}), Sealed {slope[1]:+.4f} (SE {se[1]:.4f})")
    rng = np.random.default_rng(SEED + 1)
    pg, ps = [], []
    for _ in range(N_PLACEBO):
        g_, s_, _ = gain(per_game(d, c, shuffled(c, rng), c.score))
        pg.append(g_.astype(np.float32))
        ps.append(s_)
    say("placebos done")
    # line 5: players whose skill is known well, all games; slope with the base's prediction refitted on them, by event
    nb = d["g"]["n_games_bucket"].fill_null(0).to_numpy()
    known = (nb >= KNOWN) & np.isfinite(d["g"]["skill"].to_numpy().astype(float))
    kn = {}
    for i, side in enumerate(("draft", "sealed")):
        u = known & (sides[:, i] > 0)
        if u.sum() < 500:
            kn[side] = None
            continue
        bk, Lk = DT.fit(X[u], y[u], prec, start=b)
        import scipy.linalg as sl

        pk = expit(X[u] @ bk)
        wk = pk * (1 - pk)
        z = s[u] - X[u] @ sl.cho_solve(Lk, X[u].T @ (s[u] * wk))
        info = float(s[u] @ (z * wk))
        est = float(z @ (y[u] - pk)) / info
        rob = float(np.sqrt((np.bincount(cl[u], weights=z * (y[u] - pk - est * z * wk)) ** 2).sum())) / info
        kn[side] = [est, rob, int(u.sum())]
    say(f"known players {kn}")
    np.savez_compressed(out / f"{sc}.npz", gain=gn.astype(np.float32), part=d["hold"][h], sealed=ev[h] >= 2, cl=cl[h], pgain=np.array(pg), pslope=np.array(ps))
    (out / f"{sc}.json").write_text(json.dumps(dict(set=sc, group=c.group, err=c.err, slope=slope.tolist(), se=se.tolist(), known=kn, n_train=int(tr.sum()), n_hold=int(h.sum())),
                                               indent=1), encoding="utf-8")
    say("done")


def report(out: Path) -> None:
    J = {s: json.loads((out / f"{s}.json").read_text(encoding="utf-8")) for s in ALL}
    Q = {s: np.load(out / f"{s}.npz") for s in ALL}
    r = {}

    def cut(sets, i, parts=(1, 2)):
        ok = {s: (Q[s]["sealed"] == bool(i)) & np.isin(Q[s]["part"], parts) for s in sets}
        return [Q[s]["gain"][ok[s]].astype(float) for s in sets], [Q[s]["cl"][ok[s]] for s in sets]

    for i, (side, sets, need) in enumerate((("draft", NEW, 4), ("sealed", ALL, 9))):
        a, e, l_ = DT.boot(*cut(sets, i), 0.975), DT.boot(*cut(sets, i, (1,)), 0.95), DT.boot(*cut(sets, i, (2,)), 0.95)
        per = {s: float(cut([s], i)[0][0].mean()) for s in sets}
        n = sum(len(x) for x in cut(sets, i)[0])
        pg = np.array([sum(Q[s]["pgain"][k][Q[s]["sealed"] == bool(i)].astype(float).sum() for s in sets) / n for k in range(N_PLACEBO)])
        kn = np.array([J[s]["known"][side][:2] for s in sets if J[s]["known"][side]])
        w = kn[:, 1] ** -2
        est, se = float(w @ kn[:, 0] / w.sum()), float(w.sum() ** -0.5)
        sl_ = np.array([[J[s]["slope"][i], J[s]["se"][i]] for s in sets])
        v = sl_[:, 1] ** -2
        ok = dict(line1=a[1] > 0, line2=e[1] > 0 and l_[1] > 0, line3=sum(x > 0 for x in per.values()) >= need, line4=int((a[0] > pg).sum()) >= 19, line5=est - 1.96 * se > 0)
        r[side] = dict(games=n, gain=a, earlier=e, later=l_, per_set=per, placebo_mean=float(pg.mean()), placebo_max=float(pg.max()), known_slope=[est, se],
                       slope=[float(v @ sl_[:, 0] / v.sum()), float(v.sum() ** -0.5)])
        if side == "draft":
            o = DT.boot(*cut(OLD, 0), 0.95)
            r[side]["older"] = o
            r[side]["older_per_set"] = {s: float(cut([s], 0)[0][0].mean()) for s in OLD}
            ok["line6"] = o[1] > 0
        r[side].update(ok={k: bool(x) for k, x in ok.items()}, passes=bool(all(ok.values())))
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].upper(), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
