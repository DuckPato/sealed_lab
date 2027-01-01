"""Is a card worth more when DRAWN in a deck it fits?  The test of docs/whole_deck/drawn/RULE.md (the spec).

    python scripts/fit_drawn.py run SET LAYER OUT      (LAYER = output folder of whole_layer.py, for the chosen spreads)
    python scripts/fit_drawn.py report OUT
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_plan as DP  # noqa: E402
import deck_themes as DT  # noqa: E402
import fit_score as FS  # noqa: E402
import whole_layer as WL  # noqa: E402

PARTS = ("fit", "speed", "themes")
SEEN = (7, 20)
INVENT: dict | None = None             # practice runs only: {"slope": how much of the layer is real when drawn}


def marginals(B: dict, s: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fit, themes + speed parts) as (parts, decks, cards) arrays: logit that one copy of a card adds to the layer in each deck."""
    from sealed_lab import themes

    d, c, part = B["d"], B["c"], B["part"]
    N, tr, k = d["N"], d["hold"] == 0, d["N"].shape[1]
    gw = np.bincount(d["row"][tr], minlength=N.shape[0]).astype(float)
    raw = np.zeros(len(d["row"]))
    f = np.where(c.hold == 0, c.fold, DT.FOLDS)[d["cl"]]
    for a in range(DT.FOLDS):
        g = f == a
        raw[g] = c.score(c.W[a], gw)[d["row"][g]]
    sd = raw[tr].std()
    decks = np.unique(d["row"][(d["hold"] > 0) & B["draft"]])
    M = np.zeros((3, len(decks), k), np.float32)
    n_ = c.size[decks]
    M[0][:, c.sel] = s[0] / sd * (23.0 / (np.maximum(n_ - 1, 1) * n_))[:, None] * (c.Dall[decks] @ (W + W.T).astype(float))
    land = np.bincount(d["cards"]["card_id"].to_numpy(), weights=d["cards"]["is_land"].cast(pl.Float64).to_numpy(), minlength=k) > 0
    w = DP.turns_per_card(d, tr, ~land)
    games = np.asarray((N > 0).T @ np.bincount(d["row"][tr], minlength=N.shape[0])).ravel()
    cards = np.flatnonzero(~land & (games >= DT.MIN_GAMES))
    b = np.zeros(k)
    b[cards] = s[part == 3]
    tot = N @ w
    spread = float(np.sqrt(gw @ (tot - gw @ tot / gw.sum()) ** 2 / gw.sum()))
    Nd = N[decks]
    nn = Nd.toarray()
    M[1] = (b * ((Nd @ w)[:, None] - nn * w) + w * ((Nd @ b)[:, None] - nn * b)) / spread
    th = themes.find(d["cards"])
    links = list(dict.fromkeys((a, q) for a, q, _ in th["payoffs"]))
    _, keep, _, _ = DT.theme_columns(d, links, th["members"], tr)
    Q, slope = np.zeros((k, k)), s[1] + s[part == 2]
    for j, i in enumerate(keep):
        a, q = links[i]
        m = np.array([x for x in th["members"][q] if x != a])
        Q[a, m] += slope[j] / DT.UNIT
    M[2] = Nd @ (Q + Q.T)
    return decks, M


def run(sc: str, layer: Path, out: Path) -> None:
    from sealed_lab import config

    t0 = time.time()
    say = lambda m: print(f"{sc} {time.time() - t0:5.0f}s {m}", flush=True)  # noqa: E731
    B = WL.build(sc, say)
    d, X, Z, part, prec = B["d"], B["X"], B["Z"], B["part"], B["prec"]
    y, tr = d["y"], d["hold"] == 0
    J = json.loads((layer / f"{sc}.json").read_text(encoding="utf-8"))
    b, L = DT.fit(X[tr], y[tr], prec)
    s, _ = WL.Layer(X[tr], y[tr], b, L, Z[tr]).solve(WL.prior(part, True, J["tau_themes"], J["tau_speed"]))
    decks, M = marginals(B, s, B["c"].W[DT.FOLDS])
    say("layer fitted")
    # the hold-out Draft games, one row per nonland card of the deck
    h = np.flatnonzero((d["hold"] > 0) & B["draft"])
    k = d["N"].shape[1]
    land = np.bincount(d["cards"]["card_id"].to_numpy(), weights=d["cards"]["is_land"].cast(pl.Float64).to_numpy(), minlength=k) > 0
    cd = config.corpus_dir(sc)
    key = (pl.read_parquet(cd / "games.parquet", columns=["event", "draft_id", "draft_time", "game_key", "deck_key"]).filter(pl.col("event").is_in(list(DT.EVENTS)))
           .sort("draft_time", "draft_id", maintain_order=True))
    assert (key["deck_key"] == d["g"]["deck_key"]).all()
    g = pl.DataFrame({"game_key": key["game_key"].gather(h), "i": np.arange(len(h))})
    hands = pl.scan_parquet(cd / "hands.parquet").join(g.lazy(), on="game_key").select("i", "card_id", (pl.col("opening").cast(pl.Int16) + pl.col("drawn").cast(pl.Int16)).alias("k")).collect()
    seen = np.clip(np.bincount(hands["i"].to_numpy(), weights=hands["k"].to_numpy(), minlength=len(h)), *SEEN).astype(int)
    N = d["N"][d["row"][h]].tocoo()
    ok = ~land[N.col]
    i, card, n = N.row[ok].astype(np.int64), N.col[ok].astype(np.int64), np.minimum(N.data[ok], 3).astype(np.int64)
    got = np.sort((hands.filter(pl.col("k") > 0)["i"].cast(pl.Int64) * k + hands.filter(pl.col("k") > 0)["card_id"].cast(pl.Int64)).to_numpy())
    q = i * k + card
    at = np.minimum(np.searchsorted(got, q), len(got) - 1)
    x = (got[at] == q).astype(float)
    share = float(x[n == 1].mean())
    st = np.unique(((card * 4 + n) * 32 + seen[i]) * 2 + d["ev"][h][i], return_inverse=True)[1]
    dem = lambda v, gr: v - (np.bincount(gr, v) / np.maximum(np.bincount(gr), 1))[gr]  # noqa: E731
    xr = dem(x, st)
    pos = np.searchsorted(decks, d["row"][h][i])
    V = np.column_stack([dem(M[p][pos, card].astype(float), card) for p in range(3)])
    sk = d["g"]["skill"].cast(pl.Float64).fill_null(0.55).fill_nan(0.55).to_numpy()[h]
    V = np.column_stack([V, dem(np.clip(sk, 0.4, 0.75)[i], card)])
    p = expit(X[h] @ b)
    if INVENT is not None:
        eta = X[h] @ b + np.bincount(i, xr * (V[:, :3].sum(1) * INVENT["slope"] + 0.05 * (1 + card % 7)) / share, len(h))
        yy = (np.random.default_rng(INVENT["seed"]).random(len(h)) < expit(eta)).astype(float)
    else:
        yy = y[h]
    r = ((yy - p) / (p * (1 - p)).mean())[i]                     # logit scale
    R = xr[:, None] * V
    # the usual worth of drawing each card: taken out of the result and of the columns
    den = np.maximum(np.bincount(card, xr ** 2, k), 1e-9)
    out_ = lambda v: v - xr * (np.bincount(card, xr * v, k) / den)[card]  # noqa: E731
    R = np.column_stack([out_(R[:, j]) for j in range(R.shape[1])])
    A = np.linalg.inv(R.T @ R)
    coef = A @ (R.T @ r)
    e = r - xr * (np.bincount(card, xr * r, k) / den)[card] - R @ coef
    cl = np.unique(d["cl"][h], return_inverse=True)[1][i]
    U = np.column_stack([np.bincount(cl, R[:, j] * e) for j in range(R.shape[1])])
    V_ = A @ (U.T @ U) @ A
    est, se = coef * share, np.sqrt(np.diag(V_)) * share
    say(f"{len(h)} games, seen share {share:.3f}; " + ", ".join(f"{a} {est[j]:+.2f} (SE {se[j]:.2f})" for j, a in enumerate(PARTS)))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{sc}.json").write_text(json.dumps(dict(set=sc, games=len(h), share=share, slope=dict(zip(PARTS, est.tolist())), se=dict(zip(PARTS, se.tolist())),
                                                    spread=dict(zip(PARTS, V[:, :3].std(0).tolist()))), indent=1), encoding="utf-8")


def report(out: Path) -> None:
    J = {s: json.loads((out / f"{s}.json").read_text(encoding="utf-8")) for s in FS.NEW + FS.OLD}
    r = {}
    for p in PARTS:
        def pool(sets, z):
            v, w = np.array([J[s]["slope"][p] for s in sets]), np.array([J[s]["se"][p] for s in sets]) ** -2.0
            m, e = float(w @ v / w.sum()), float(w.sum() ** -0.5)
            return [m, m - z * e, m + z * e]

        a, o = pool(FS.NEW, 2.2414), pool(FS.OLD, 1.96)
        ok = dict(line1=a[1] > 0, line2=o[1] > 0, line3=sum(J[s]["slope"][p] > 0 for s in J) >= 8)
        r[p] = dict(newest=a, older=o, per_set={s: [round(J[s]["slope"][p], 3), round(J[s]["se"][p], 3)] for s in J}, ok=ok, passes=all(ok.values()))
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].upper(), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        report(Path(sys.argv[2]))
