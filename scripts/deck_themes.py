"""Cards whose worth depends on the deck: the test of docs/deck_themes/RULE.md (the spec; do not change the rule here).

    python scripts/deck_themes.py run SET OUT       one set (reads the app's corpus, writes OUT/SET.json and OUT/SET.npz)
    python scripts/deck_themes.py report OUT        the lines of the rule over the sets, OUT/result.json

Reads only `sets/SET/corpus` under the app home (SEALED_LAB_HOME or the default); writes only to OUT.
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
SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
EVENTS = {"PremierDraft": 0, "TradDraft": 1, "Sealed": 2, "TradSealed": 3}
SD_CARD, SD_SEALED, SD_MEAN = 0.10, 0.04, 0.5
TAUS = (0.0, 0.02, 0.05, 0.1, 0.2)
MIN_GAMES, MIN_SD, UNIT = 300, 0.5, 5.0
N_PLACEBO, N_PLACEBO_HOLD, FOLDS, BOOT, SEED = 200, 20, 5, 2000, 1221


# ------------------------------------------------------------------------------------------------------------------ data
def load(sc: str) -> dict:
    from sealed_lab import config

    cd = config.corpus_dir(sc)
    g = (pl.read_parquet(cd / "games.parquet", columns=["event", "draft_id", "deck_key", "draft_time", "on_play", "main_colors", "splash_colors",
                                                        "won", "skill", "n_games_bucket"])
         .filter(pl.col("event").is_in(list(EVENTS))).sort("draft_time", "draft_id", maintain_order=True))
    cards = pl.read_parquet(cd / "cards.parquet").sort("card_id")
    dc = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])
    keys = np.unique(g["deck_key"].to_numpy())
    dc = dc.filter(pl.col("deck_key").is_in(keys.tolist()))
    N = sp.csr_matrix((dc["n"].to_numpy().astype(float), (np.searchsorted(keys, dc["deck_key"].to_numpy()), dc["card_id"].to_numpy())),
                      shape=(len(keys), int(cards["card_id"].max()) + 1))
    row = np.searchsorted(keys, g["deck_key"].to_numpy())
    ev = np.array([EVENTS[e] for e in g["event"].to_list()])
    _, cl = np.unique(g["draft_id"].to_numpy(), return_inverse=True)
    # hold-out: the last 25% of the events of each side by start time
    t = g["draft_time"].dt.epoch("us").fill_null(0).to_numpy()
    hold = np.zeros(len(ev), dtype=np.int8)                 # 0 training, 1 earlier half of the hold-out, 2 later half
    for side in (ev < 2, ev >= 2):
        first = pl.DataFrame({"c": cl[side], "t": t[side]}).group_by("c").agg(pl.col("t").min()).sort("t", "c")
        c = first["c"].to_numpy()
        n = len(c)
        part = np.zeros(cl.max() + 1, dtype=np.int8)
        part[c[int(0.75 * n):int(0.875 * n)]] = 1
        part[c[int(0.875 * n):]] = 2
        hold[side] = part[cl[side]]
    return dict(set=sc, g=g, cards=cards, N=N, row=row, ev=ev, cl=cl, hold=hold, y=g["won"].cast(pl.Float64).to_numpy())


def base_design(d: dict) -> tuple[sp.csr_matrix, np.ndarray, int]:
    """(X, prior precision per column, index of the first card column) of the base model, one row per game."""
    g, N, row, ev, ca = d["g"], d["N"], d["row"], d["ev"], d["cards"]
    n = len(ev)
    k = N.shape[1]
    flag = lambda c: np.bincount(ca["card_id"].to_numpy(), weights=ca[c].cast(pl.Float64).fill_null(0).to_numpy(), minlength=k)  # noqa: E731
    land, basic, cre, mv = flag("is_land"), flag("is_basic"), flag("is_creature"), flag("mana_value")
    spell = 1 - land
    size = np.asarray(N.sum(1)).ravel()
    lands, cres, sp_n = N @ land, N @ (cre * spell), N @ spell
    amv = (N @ (mv * spell)) / np.maximum(sp_n, 1)
    cheap = N @ (spell * (mv <= 2))
    z = lambda v: (v - v.mean()) / max(v.std(), 1e-9)  # noqa: E731
    shape = np.column_stack([z(lands), z(lands) ** 2, z(cres), z(cres) ** 2, z(amv), z(amv) ** 2, z(cheap), size > 40])[row]
    mc = g["main_colors"].fill_null("").str.len_chars().to_numpy()
    cols = [np.ones(n)] + [(ev == e).astype(float) for e in (1, 2, 3)]
    pl_ = g["on_play"].cast(pl.Float64).fill_null(0.5).to_numpy()
    cols += [pl_ * (ev < 2), pl_ * (ev >= 2), (mc == 1).astype(float), (mc >= 3).astype(float),
             (g["splash_colors"].fill_null("").str.len_chars().to_numpy() > 0).astype(float)]
    sk = g["skill"].to_numpy().astype(float)
    known = np.isfinite(sk)
    ls = np.where(known, np.log(np.clip(np.where(known, sk, 0.5), 0.2, 0.8) / (1 - np.clip(np.where(known, sk, 0.5), 0.2, 0.8))) - 0.2, 0.0)
    nb = g["n_games_bucket"].fill_null(0).to_numpy()
    cols.append((~known).astype(float))
    for b in np.unique(nb):
        cols += [(nb == b).astype(float), ls * (nb == b)]
    F = np.column_stack(cols + [shape])
    use = np.flatnonzero((np.asarray((N > 0).sum(0)).ravel() > 0) & (basic == 0))
    G = N[:, use][row]
    X = sp.hstack([sp.csr_matrix(F), G, sp.diags((ev >= 2).astype(float)) @ G], format="csr")
    prec = np.concatenate([np.full(F.shape[1], 1 / 3.0 ** 2), np.full(len(use), SD_CARD ** -2), np.full(len(use), SD_SEALED ** -2)])
    return X, prec, F.shape[1]


def theme_columns(d: dict, pairs: list[tuple[int, str]], members: dict, train: np.ndarray, check: bool = True
                  ) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """(Z over the decks (dense), indices of the kept pairs, mean support, SD of the support) for (card, class) pairs."""
    N = d["N"]
    gw = np.bincount(d["row"][train], minlength=N.shape[0]).astype(float)
    Z, keep, ms, sds = [], [], [], []
    sup = {k: np.asarray(N[:, sorted(m)].sum(1)).ravel() for k, m in members.items()}
    for i, (c, k) in enumerate(pairs):
        nc = np.asarray(N[:, c].todense()).ravel()
        s = sup[k] - (nc if c in members[k] else 0)
        w = gw * (nc > 0)
        if w.sum() < MIN_GAMES:
            continue
        m = float(w @ s / w.sum())
        sd = float(np.sqrt(w @ (s - m) ** 2 / w.sum()))
        if sd < MIN_SD:
            continue
        Z.append(nc * (s - m) / UNIT)
        keep.append(i)
        ms.append(m)
        sds.append(sd)
    return (np.column_stack(Z) if Z else np.zeros((N.shape[0], 0))), keep, np.array(ms), np.array(sds)


# ------------------------------------------------------------------------------------------------------------------ fits
def hess(X: sp.csr_matrix, w: np.ndarray) -> np.ndarray:
    n, p = X.shape
    H = np.zeros((p, p))
    for a in range(0, n, 20000):
        B = X[a:a + 20000].toarray().astype(np.float32) * np.sqrt(w[a:a + 20000, None]).astype(np.float32)
        H += B.T @ B
    return H


def fit(X: sp.csr_matrix, y: np.ndarray, prec: np.ndarray, start: np.ndarray | None = None, tol: float = 1e-5) -> tuple[np.ndarray, tuple]:
    """MAP of the logistic regression by Newton steps; (coefficients, Cholesky factor of the Hessian there)."""
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    L = None
    for it in range(12):
        p = expit(X @ b)
        g = X.T @ (y - p) - prec * b
        if L is None or it < 3:
            L = sl.cho_factor(hess(X, p * (1 - p)) + np.diag(prec))
        step = sl.cho_solve(L, g)
        b += step
        if np.abs(step).max() < tol:
            break
    return b, L


class Theme:
    """The theme term on top of a fitted base: one Newton step from the base's maximum (the terms are small, the base's coefficients move
    with them), so many link sets can be tried on one base fit."""

    def __init__(self, X: sp.csr_matrix, y: np.ndarray, b: np.ndarray, L: tuple):
        self.X, self.b, self.L = X, b, L
        p = expit(X @ b)
        self.r, self.w = y - p, p * (1 - p)

    def solve(self, Z: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """(slope per pair, change of the base's coefficients, common slope, its SE) for the game-level columns Z."""
        q = Z.shape[1]
        D = Z.sum(1, keepdims=True) if tau == 0 else np.column_stack([Z.sum(1), Z])
        P = np.diag([SD_MEAN ** -2] + ([] if tau == 0 else [tau ** -2] * q))
        XWZ = self.X.T @ (D * self.w[:, None])
        A = sl.cho_solve(self.L, XWZ)
        S = D.T @ (D * self.w[:, None]) - XWZ.T @ A + P
        C = np.linalg.inv(S)
        g = C @ (D.T @ self.r)
        slope = np.full(q, g[0]) if tau == 0 else g[0] + g[1:]
        return slope, -A @ g, float(g[0]), float(np.sqrt(C[0, 0]))


def logloss(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    return np.logaddexp(0, eta) - y * eta


def placebo(d: dict, pairs: list, linked: set, games: np.ndarray, land: np.ndarray, rng) -> list[tuple[int, str]]:
    """Each link moved to a random other nonland card with half to double the games, whose text does not name the class."""
    out, used = [], set()
    for c, k in pairs:
        ok = np.flatnonzero((games >= games[c] / 2) & (games <= games[c] * 2) & (land == 0) & (games > 0))
        ok = [int(x) for x in ok if (int(x), k) not in linked and (int(x), k) not in used]
        if not ok:
            continue
        x = int(rng.choice(ok))
        used.add((x, k))
        out.append((x, k))
    return out


# ------------------------------------------------------------------------------------------------------------------ one set
def run(sc: str, out: Path) -> None:
    from sealed_lab import themes

    t0 = time.time()
    say = lambda m: print(f"{sc} {time.time() - t0:5.0f}s {m}", flush=True)  # noqa: E731
    d = load(sc)
    th = themes.find(d["cards"])
    text = {(c, k): s for c, k, s in th["payoffs"]}
    links = list(text)
    X, prec, first = base_design(d)
    y, hold, cl = d["y"], d["hold"], d["cl"]
    tr = hold == 0
    say(f"{len(y)} games ({tr.sum()} training), {X.shape[1]} columns, {len(links)} links")
    Zd, keep, ms, sds = theme_columns(d, links, th["members"], tr)
    links = [links[i] for i in keep]
    Xt, yt = X[tr], y[tr]
    b, L = fit(Xt, yt, prec)
    say(f"base fitted; {len(links)} links with enough games")
    Z = Zd[d["row"]]
    # tau by 5-fold cross-validation over the training events
    fold = np.random.default_rng(SEED).integers(0, FOLDS, cl.max() + 1)[cl]
    cv = np.zeros(len(TAUS))
    for f in range(FOLDS):
        a, v = tr & (fold != f), tr & (fold == f)
        bf, Lf = fit(X[a], y[a], prec, start=b)
        T = Theme(X[a], y[a], bf, Lf)
        for j, tau in enumerate(TAUS):
            s, db, _, _ = T.solve(Z[a], tau)
            cv[j] += logloss(y[v], X[v] @ (bf + db) + Z[v] @ s).sum()
        say(f"fold {f + 1}")
    tau = TAUS[int(np.argmin(cv))]
    T = Theme(Xt, yt, b, L)
    slope, db, mu, se = T.solve(Z[tr], tau)
    _, _, mu0, se0 = T.solve(Z[tr], 0.0)                     # one common slope: line 1
    h = hold > 0
    base = logloss(y[h], X[h] @ b)
    gain = base - logloss(y[h], X[h] @ (b + db) + Z[h] @ slope)
    # cluster-robust SE of the common slope
    z1 = Z[tr].sum(1)
    zr = z1 - Xt @ sl.cho_solve(L, Xt.T @ (z1 * T.w))
    sc_c = np.bincount(cl[tr], weights=zr * T.r)
    info = float(zr @ (zr * T.w)) + SD_MEAN ** -2
    rob = float(np.sqrt((sc_c ** 2).sum()) / info)
    say(f"tau {tau}, common slope {mu0:+.4f} (SE {se0:.4f}, by event {rob:.4f}); hold-out gain x1e4 {1e4 * gain.mean():+.2f}")
    # placebos
    k = d["N"].shape[1]
    games = np.asarray((d["N"] > 0).T @ np.bincount(d["row"][tr], minlength=d["N"].shape[0])).ravel()
    land = np.bincount(d["cards"]["card_id"].to_numpy(), weights=d["cards"]["is_land"].cast(pl.Float64).to_numpy(), minlength=k)
    rng = np.random.default_rng(SEED + 1)
    pmu, pse, pgain = [], [], []
    for r in range(N_PLACEBO):
        pp = placebo(d, links, set(text), games, land, rng)
        Pd, _, _, _ = theme_columns(d, pp, th["members"], tr)
        Pz = Pd[d["row"]]
        _, _, m, s_ = T.solve(Pz[tr], 0.0)
        pmu.append(m)
        pse.append(s_)
        if r < N_PLACEBO_HOLD:
            s, pdb, _, _ = T.solve(Pz[tr], tau)
            pgain.append((base - logloss(y[h], X[h] @ (b + pdb) + Pz[h] @ s)).astype(np.float32))
    say(f"placebo slopes mean {np.mean(pmu):+.4f} SD {np.std(pmu):.4f}")
    names = dict(zip(d["cards"]["card_id"].to_list(), d["cards"]["name"].to_list()))
    # each pair alone (for the lists only): slope with the weakest prior of the grid
    alone, _, _, _ = T.solve(Z[tr], TAUS[-1])
    rows = [dict(card=names[c], cls=kk, text=text[(c, kk)], games=int(games[c]), mean_support=round(float(m), 2), sd_support=round(float(q), 2),
                 slope=float(s), slope_wide=float(a)) for (c, kk), m, q, s, a in zip(links, ms, sds, slope, alone)]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{sc}.npz", gain=gain.astype(np.float32), part=hold[h], sealed=(d["ev"][h] >= 2), cl=cl[h], pgain=np.array(pgain),
                        pmu=np.array(pmu), pse=np.array(pse))
    (out / f"{sc}.json").write_text(json.dumps(dict(set=sc, tau=tau, cv=dict(zip(map(str, TAUS), (cv - cv[0]).tolist())), mu=mu0, se=se0, se_event=rob,
                                                    n_train=int(tr.sum()), n_hold=int(h.sum()), pairs=rows), indent=1), encoding="utf-8")
    say("done")


# ------------------------------------------------------------------------------------------------------------------ report
def boot(gains: list[np.ndarray], cls: list[np.ndarray], level: float) -> tuple[float, float, float]:
    """Mean gain per game over the sets' games with a cluster-bootstrap interval over events (sets drawn on their own)."""
    rng = np.random.default_rng(SEED)
    num, den = np.zeros(BOOT), np.zeros(BOOT)
    for g, c in zip(gains, cls):
        _, inv = np.unique(c, return_inverse=True)
        m = int(inv.max()) + 1
        s, n = np.bincount(inv, weights=g, minlength=m), np.bincount(inv, minlength=m).astype(float)
        for a in range(0, BOOT, 50):
            w = rng.multinomial(m, np.full(m, 1 / m), size=min(50, BOOT - a))
            num[a:a + 50] += w @ s
            den[a:a + 50] += w @ n
    q = (1 - level) / 2
    r = num / den
    return float(sum(g.sum() for g in gains) / sum(len(g) for g in gains)), float(np.quantile(r, q)), float(np.quantile(r, 1 - q))


def report(out: Path) -> None:
    J = {s: json.loads((out / f"{s}.json").read_text(encoding="utf-8")) for s in SETS if (out / f"{s}.json").exists()}
    Q = {s: np.load(out / f"{s}.npz") for s in J}
    w = np.array([J[s]["se_event"] ** -2 for s in J])
    mu = float(w @ [J[s]["mu"] for s in J] / w.sum())
    se = float(w.sum() ** -0.5)
    pm = np.array([Q[s]["pmu"] for s in J])
    pooled = w @ pm / w.sum()
    r = dict(sets=list(J), line1=dict(slope=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se, placebo_mean=float(pooled.mean()), placebo_p95=float(np.quantile(pooled, 0.95)),
                                      above=float((mu > pooled).mean())))
    r["line1"]["ok"] = r["line1"]["lo"] > 0 and r["line1"]["above"] >= 0.95
    for side in ("draft", "sealed"):
        pick = {s: Q[s]["sealed"] == (side == "sealed") for s in J}
        part = lambda ps: ([Q[s]["gain"][pick[s] & np.isin(Q[s]["part"], ps)].astype(float) for s in J], [Q[s]["cl"][pick[s] & np.isin(Q[s]["part"], ps)] for s in J])  # noqa: E731
        all_, a, b = boot(*part((1, 2)), 0.975), boot(*part((1,)), 0.95), boot(*part((2,)), 0.95)
        per = {s: float(Q[s]["gain"][pick[s]].mean()) for s in J}
        n = sum(int(pick[s].sum()) for s in J)
        pl_g = np.array([sum(Q[s]["pgain"][i][pick[s]].astype(float).sum() for s in J) / n for i in range(N_PLACEBO_HOLD)])
        x = dict(games=n, gain=all_, earlier=a, later=b, per_set=per, placebo=pl_g.tolist())
        x["ok"] = dict(line2=all_[1] > 0, line3=a[1] > 0 and b[1] > 0, line4=sum(v > 0 for v in per.values()) >= 4, line5=int((all_[0] > pl_g).sum()) >= 19)
        r[side] = x
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].upper(), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
