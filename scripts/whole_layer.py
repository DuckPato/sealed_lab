"""Fit score, themes and deck speed in one layer, Draft only: the test of docs/whole_deck/layer/RULE.md (the spec).

    python scripts/whole_layer.py run SET OUT
    python scripts/whole_layer.py report OUT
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
import deck_plan as DP  # noqa: E402
import deck_themes as DT  # noqa: E402
import fit_score as FS  # noqa: E402

SD_FIT = 1.0


class Layer:
    """All new columns at once (one Newton step from the base's maximum); any subset of them is then a small linear system."""

    def __init__(self, X, y, b, L, Z):
        p = expit(X @ b)
        w = p * (1 - p)
        WZ = sp.diags(w) @ Z
        XWZ = np.asarray((X.T @ WZ).todense())
        self.A = sl.cho_solve(L, XWZ)
        self.S = np.asarray((Z.T @ WZ).todense()) - XWZ.T @ self.A
        self.g = np.asarray(Z.T @ (y - p)).ravel()

    def solve(self, prec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(slopes, change of the base) with a prior precision per column; inf leaves a column out."""
        on = np.flatnonzero(np.isfinite(prec))
        s = np.zeros(len(prec))
        s[on] = np.linalg.solve(self.S[np.ix_(on, on)] + np.diag(prec[on]), self.g[on])
        return s, -self.A @ s


def build(sc: str, say) -> dict:
    """Base and layer columns of one set."""
    from sealed_lab import config, themes

    d, c = FS.prepare(sc, say)
    g = (pl.read_parquet(config.corpus_dir(sc) / "games.parquet", columns=["event", "draft_id", "draft_time", "num_turns", "deck_key"])
         .filter(pl.col("event").is_in(list(DT.EVENTS))).sort("draft_time", "draft_id", maintain_order=True))
    assert (g["deck_key"] == d["g"]["deck_key"]).all()
    d["turns"] = g["num_turns"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    k, tr, row = d["N"].shape[1], d["hold"] == 0, d["row"]
    land = np.bincount(d["cards"]["card_id"].to_numpy(), weights=d["cards"]["is_land"].cast(pl.Float64).to_numpy(), minlength=k) > 0
    draft = (d["ev"] < 2).astype(float)
    pop, fit = FS.per_game(d, c, c.R, None), FS.per_game(d, c, c.W, c.score)
    th = themes.find(d["cards"])
    links = list(dict.fromkeys((a, b) for a, b, _ in th["payoffs"]))
    T, _, _, _ = DT.theme_columns(d, links, th["members"], tr)
    games = np.asarray((d["N"] > 0).T @ np.bincount(row[tr], minlength=d["N"].shape[0])).ravel()
    cards = np.flatnonzero(~land & (games >= DT.MIN_GAMES))
    V, plan = DP.plan_columns(d, DP.turns_per_card(d, tr, ~land), cards, tr)
    X0, prec0, _ = DT.base_design(d)
    q = plan[row]
    X = sp.hstack([sp.csr_matrix(np.column_stack([pop, pop ** 2 - 1, q, q ** 2 - 1])), X0], format="csr")
    only = sp.diags(draft)
    Z = (only @ sp.hstack([sp.csr_matrix(np.column_stack([fit, T.sum(1)[row]])), sp.csr_matrix(T)[row], V[row]], format="csr")).tocsr()
    part = np.concatenate([[0, 1], np.full(T.shape[1], 2), np.full(V.shape[1], 3)])
    return dict(d=d, c=c, X=X, Z=Z, part=part, prec=np.concatenate([np.full(4, 1 / 9.0), prec0]), draft=draft > 0)


def prior(part: np.ndarray, fit: bool, t: float, s: float | None) -> np.ndarray:
    """Precision per layer column: fit score, common theme slope, one per link (tau t), one per card (tau s; None: out)."""
    p = np.full(len(part), np.inf)
    if fit:
        p[part == 0] = SD_FIT ** -2
    p[part == 1] = DT.SD_MEAN ** -2
    if t > 0:
        p[part == 2] = t ** -2
    if s is not None:
        p[part == 3] = s ** -2
    return p


def run(sc: str, out: Path) -> None:
    t0 = time.time()
    say = lambda m: print(f"{sc} {time.time() - t0:5.0f}s {m}", flush=True)  # noqa: E731
    B = build(sc, say)
    d, X, Z, part, prec = B["d"], B["X"], B["Z"], B["part"], B["prec"]
    y, cl, tr = d["y"], d["cl"], d["hold"] == 0
    h = (d["hold"] > 0) & B["draft"]
    b, L = DT.fit(X[tr], y[tr], prec)
    say(f"{len(y)} games, {(part == 2).sum()} links, {(part == 3).sum()} cards, base fitted")
    fold = np.random.default_rng(DT.SEED).integers(0, DT.FOLDS, cl.max() + 1)[cl]
    F = []
    for f in range(DT.FOLDS):
        a, v = tr & (fold != f), np.flatnonzero(tr & (fold == f) & B["draft"])
        bf, Lf = DT.fit(X[a], y[a], prec, start=b)
        F.append((Layer(X[a], y[a], bf, Lf, Z[a]), bf, X[v], Z[v], y[v]))

    def cv(p):
        e = 0.0
        for T, bf, Xv, Zv, yv in F:
            s, db = T.solve(p)
            e += DT.logloss(yv, Xv @ (bf + db) + Zv @ s).sum()
        return e

    ct = [cv(prior(part, True, t, None)) for t in DT.TAUS]
    t = DT.TAUS[int(np.argmin(ct))]
    cs = [cv(prior(part, True, t, s)) for s in DP.TAUS]
    s_ = DP.TAUS[int(np.argmin(cs))]
    T = Layer(X[tr], y[tr], b, L, Z[tr])
    ll, sl_ = {}, {}
    for name, p in (("today", prior(part, False, t, None)), ("fit", prior(part, True, t, None)), ("full", prior(part, True, t, s_))):
        s, db = T.solve(p)
        ll[name] = DT.logloss(y[h], X[h] @ (b + db) + Z[h] @ s).astype(np.float32)
        sl_[name] = [float(s[0]), float(s[1])]
    say(f"tau themes {t}, speed {s_}; x1e4: fit over today {1e4 * (ll['today'] - ll['fit']).mean():+.2f}, full over fit {1e4 * (ll['fit'] - ll['full']).mean():+.2f}; {sl_}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{sc}.npz", part=d["hold"][h], cl=cl[h], **ll)
    (out / f"{sc}.json").write_text(json.dumps(dict(set=sc, tau_themes=t, tau_speed=s_, slopes=sl_, n_hold=int(h.sum())), indent=1), encoding="utf-8")


def report(out: Path) -> None:
    Q = {s: np.load(out / f"{s}.npz") for s in FS.NEW + FS.OLD}
    r = {}
    for name, a, b in (("fit over today", "today", "fit"), ("full over fit", "fit", "full"), ("full over today", "today", "full")):
        def cut(sets, parts=(1, 2)):
            ok = {s: np.isin(Q[s]["part"], parts) for s in sets}
            return [(Q[s][a].astype(float) - Q[s][b])[ok[s]] for s in sets], [Q[s]["cl"][ok[s]] for s in sets]

        x = dict(games=sum(len(Q[s]["cl"]) for s in FS.NEW), gain=DT.boot(*cut(FS.NEW), 0.975), earlier=DT.boot(*cut(FS.NEW, (1,)), 0.95), later=DT.boot(*cut(FS.NEW, (2,)), 0.95),
                 older=DT.boot(*cut(FS.OLD), 0.95), per_set={s: float(cut([s])[0][0].mean()) for s in Q})
        x["ok"] = dict(line1=x["gain"][1] > 0, line2=x["earlier"][1] > 0 and x["later"][1] > 0, line3=sum(x["per_set"][s] > 0 for s in FS.NEW) >= 4, line4=x["older"][1] > 0)
        x["passes"] = all(x["ok"].values())
        r[name] = x
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].upper(), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
