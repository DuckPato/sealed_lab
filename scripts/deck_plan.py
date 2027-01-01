"""Card values that depend on the deck's plan (fast or slow): the test of docs/deck_plan/RULE.md (the spec; do not change the rule here).

    python scripts/deck_plan.py run SET OUT      one set (reads the corpus under SEALED_LAB_HOME, writes OUT/SET.json and .npz)
    python scripts/deck_plan.py report OUT       the lines of the rule, OUT/result.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_themes as DT  # noqa: E402

SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
TAUS = (0.005, 0.01, 0.02, 0.05, 0.1)
TAU_HALF, RIDGE, N_PLACEBO, SEED = 0.05, 300.0, 20, 1231


def turns_per_card(d: dict, train: np.ndarray, spell: np.ndarray) -> np.ndarray:
    """Turns longer or shorter per copy of every card (0 for lands), from the training games."""
    y = d["turns"]
    ok = train & np.isfinite(y) & (y > 0)
    ev, play = d["ev"][ok], d["g"]["on_play"].cast(pl.Float64).fill_null(0.5).to_numpy()[ok]
    C = np.column_stack([(ev == e).astype(float) for e in np.unique(ev)] + [play])
    X = sp.hstack([sp.csr_matrix(C), d["N"][d["row"][ok]]], format="csr")
    A = np.asarray((X.T @ X).todense())
    pen = np.full(len(A), RIDGE)
    pen[:C.shape[1]] = 1e-3
    b = np.linalg.solve(A + np.diag(pen), X.T @ y[ok])[C.shape[1]:]
    return np.where(spell, b, 0.0)


def plan_columns(d: dict, w: np.ndarray, cards: np.ndarray, train: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """(decks x cards: copies x (plan of the other cards - its usual value)), plan of the whole deck), in SDs between training games."""
    N = d["N"].tocsc()
    s = np.asarray(N @ w).ravel()
    gw = np.bincount(d["row"][train], minlength=N.shape[0]).astype(float)
    mu = gw @ s / gw.sum()
    sd = float(np.sqrt(gw @ (s - mu) ** 2 / gw.sum()))
    r, c, v = [], [], []
    for j, i in enumerate(cards):
        a, b = N.indptr[i], N.indptr[i + 1]
        rows, n = N.indices[a:b], N.data[a:b]
        rest = (s[rows] - n * w[i]) / sd
        m = gw[rows] @ rest / max(gw[rows].sum(), 1e-9)
        r.append(rows)
        c.append(np.full(len(rows), j))
        v.append(n * (rest - m))
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N.shape[0], len(cards))), (s - mu) / sd


class Step:
    """One Newton step from the base's maximum with the plan columns added (as deck_themes.Theme, sparse and without a common mean)."""

    def __init__(self, X, y, b, L):
        p = expit(X @ b)
        self.X, self.L, self.r, self.w = X, L, y - p, p * (1 - p)

    def load(self, Z):
        WZ = sp.diags(self.w) @ Z
        XWZ = np.asarray((self.X.T @ WZ).todense())
        self.A = sl.cho_solve(self.L, XWZ)
        self.S = np.asarray((Z.T @ WZ).todense()) - XWZ.T @ self.A
        self.g = Z.T @ self.r
        return self

    def solve(self, tau):
        s = np.linalg.solve(self.S + np.eye(len(self.S)) / tau ** 2, self.g)
        return s, -self.A @ s


def run(sc: str, out: Path) -> None:
    from sealed_lab import config

    t0 = time.time()
    say = lambda m: print(f"{sc} {time.time() - t0:5.0f}s {m}", flush=True)  # noqa: E731
    d = DT.load(sc)
    g = (pl.read_parquet(config.corpus_dir(sc) / "games.parquet", columns=["event", "draft_id", "draft_time", "num_turns", "deck_key"])
         .filter(pl.col("event").is_in(list(DT.EVENTS))).sort("draft_time", "draft_id", maintain_order=True))
    assert (g["deck_key"] == d["g"]["deck_key"]).all()
    d["turns"] = g["num_turns"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    k = d["N"].shape[1]
    land = np.bincount(d["cards"]["card_id"].to_numpy(), weights=d["cards"]["is_land"].cast(pl.Float64).to_numpy(), minlength=k) > 0
    y, cl, row = d["y"], d["cl"], d["row"]
    tr, h = d["hold"] == 0, d["hold"] > 0
    games = np.asarray((d["N"] > 0).T @ np.bincount(row[tr], minlength=d["N"].shape[0])).ravel()
    cards = np.flatnonzero(~land & (games >= DT.MIN_GAMES))
    w = turns_per_card(d, tr, ~land)
    X0, prec0, _ = DT.base_design(d)
    prec = np.concatenate([np.full(2, 1 / 9.0), prec0])

    def design(w_):
        Zd, s = plan_columns(d, w_, cards, tr)
        q = s[row]
        return sp.hstack([sp.csr_matrix(np.column_stack([q, q ** 2 - 1])), X0], format="csr"), Zd[row], s

    X, Z, plan = design(w)
    b, L = DT.fit(X[tr], y[tr], prec)
    say(f"{len(y)} games, {len(cards)} cards, base fitted")
    fold = np.random.default_rng(DT.SEED).integers(0, DT.FOLDS, cl.max() + 1)[cl]
    cv = np.zeros(len(TAUS))
    for f in range(DT.FOLDS):
        a, v = tr & (fold != f), tr & (fold == f)
        bf, Lf = DT.fit(X[a], y[a], prec, start=b)
        T = Step(X[a], y[a], bf, Lf).load(Z[a])
        e0 = DT.logloss(y[v], X[v] @ bf).sum()
        for j, tau in enumerate(TAUS):
            s, db = T.solve(tau)
            cv[j] += DT.logloss(y[v], X[v] @ (bf + db) + Z[v] @ s).sum() - e0
    tau = TAUS[int(np.argmin(cv))]
    base = DT.logloss(y[h], X[h] @ b)
    T = Step(X[tr], y[tr], b, L).load(Z[tr])
    slope, db = T.solve(tau)
    gain = base - DT.logloss(y[h], X[h] @ (b + db) + Z[h] @ slope)
    wide, _ = T.solve(TAU_HALF)
    se = np.sqrt(np.diag(np.linalg.inv(T.S + np.eye(len(cards)) / TAU_HALF ** 2)))
    say(f"tau {tau}, cross-validation {np.round(cv, 1).tolist()}, hold-out gain x1e4 {1e4 * gain.mean():+.3f}")
    half = np.random.default_rng(SEED).integers(0, 2, cl.max() + 1)[cl]
    hs = []
    for f in (0, 1):
        a = tr & (half == f)
        bf, Lf = DT.fit(X[a], y[a], prec, start=b)
        hs.append(Step(X[a], y[a], bf, Lf).load(Z[a]).solve(TAU_HALF)[0])
    say("halves fitted")
    rng = np.random.default_rng(SEED + 1)
    sp_ids, pgain = np.flatnonzero(~land & (games > 0)), []
    for _ in range(N_PLACEBO):
        wp = np.zeros(k)
        wp[sp_ids] = rng.permutation(w[sp_ids])
        Xp, Zp, _ = design(wp)
        bp, Lp = DT.fit(Xp[tr], y[tr], prec, start=b)
        s, dbp = Step(Xp[tr], y[tr], bp, Lp).load(Zp[tr]).solve(tau)
        pgain.append((DT.logloss(y[h], Xp[h] @ bp) - DT.logloss(y[h], Xp[h] @ (bp + dbp) + Zp[h] @ s)).astype(np.float32))
    say("placebos done")
    names = dict(zip(d["cards"]["card_id"].to_list(), d["cards"]["name"].to_list()))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{sc}.npz", gain=gain.astype(np.float32), part=d["hold"][h], sealed=(d["ev"][h] >= 2), cl=cl[h], pgain=np.array(pgain),
                        h0=hs[0], h1=hs[1], games=games[cards], cards=cards, plan=plan.astype(np.float32), turns=w)
    rows = [dict(card=names[int(c)], games=int(games[c]), turns=round(float(w[c]), 3), slope=float(a), wide=float(q), wide_se=float(e))
            for c, a, q, e in zip(cards, slope, wide, se)]
    (out / f"{sc}.json").write_text(json.dumps(dict(set=sc, tau=tau, cv=cv.tolist(), n_train=int(tr.sum()), n_hold=int(h.sum()), cards=rows), indent=1),
                                    encoding="utf-8")
    say("done")


def corr(a, b, w) -> float:
    a, b = a - w @ a / w.sum(), b - w @ b / w.sum()
    return float((w * a) @ b / np.sqrt(((w * a) @ a) * ((w * b) @ b)))


def report(out: Path) -> None:
    Q = {s: np.load(out / f"{s}.npz") for s in SETS}
    rng = np.random.default_rng(DT.SEED)
    est = corr(*(np.concatenate([Q[s][f] for s in SETS]) for f in ("h0", "h1", "games")))
    bs = []
    for _ in range(DT.BOOT):
        ix = {s: rng.integers(0, len(Q[s]["h0"]), len(Q[s]["h0"])) for s in SETS}
        bs.append(corr(*(np.concatenate([Q[s][f][ix[s]] for s in SETS]) for f in ("h0", "h1", "games"))))
    lo, hi = np.quantile(bs, [0.025, 0.975])
    r = dict(line1=dict(correlation=est, lo=float(lo), hi=float(hi), per_set={s: corr(Q[s]["h0"], Q[s]["h1"], Q[s]["games"]) for s in SETS}, ok=bool(lo > 0)))
    for side in ("draft", "sealed"):
        pick = {s: Q[s]["sealed"] == (side == "sealed") for s in SETS}
        part = lambda ps: ([Q[s]["gain"][pick[s] & np.isin(Q[s]["part"], ps)].astype(float) for s in SETS],  # noqa: E731
                           [Q[s]["cl"][pick[s] & np.isin(Q[s]["part"], ps)] for s in SETS])
        a, e, f = DT.boot(*part((1, 2)), 0.975), DT.boot(*part((1,)), 0.95), DT.boot(*part((2,)), 0.95)
        per = {s: float(Q[s]["gain"][pick[s]].mean()) for s in SETS}
        n = sum(int(pick[s].sum()) for s in SETS)
        pg = np.array([sum(Q[s]["pgain"][i][pick[s]].astype(float).sum() for s in SETS) / n for i in range(N_PLACEBO)])
        ok = dict(line2=a[1] > 0, line3=e[1] > 0 and f[1] > 0, line4=sum(v > 0 for v in per.values()) >= 4, line5=int((a[0] > pg).sum()) >= 19)
        r[side] = dict(games=n, gain=a, earlier=e, later=f, per_set=per, placebo_mean=float(pg.mean()), placebo_max=float(pg.max()), above=int((a[0] > pg).sum()), ok=ok,
                       passes=bool(r["line1"]["ok"] and all(ok.values())))
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].upper(), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
