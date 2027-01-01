"""How well the cards of a drafted deck go together: what every other card of the deck does to a card's worth.

Two parts, both added to a deck's estimate in the draft formats only (docs/whole_deck):

- **Fit.** Learned from what players choose, not from who wins: for every card, which other cards of the deck go with it being played or left
  out, beyond how often it is played in those colors (one deck per event, ridge regression). Of two decks with the same card values, the one
  whose cards fit better wins more; one number per set says by how much.
- **Fast or slow deck.** How many turns each card makes a game longer or shorter gives the deck's speed; some cards are worth more in a fast
  deck, others in a slow one.

Both were tested on later events, on eleven sets, and in games where only the shuffler decides whether the card was drawn: the fit holds in
full there, the speed to 57% (`KEEP`). Sealed did not pass, so Sealed decks do not use it.

Stored as `sets/<SET>/model/deck_fit.npz` with a stamp of the model; worked out from the set's own games, about a minute, once per calculation
(`ensure`). Card names and numbers only: no players, no events.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from sealed_lab import config

log = logging.getLogger(__name__)

FILE = "deck_fit.npz"
VERSION = 1
KEEP = dict(fit=1.0, speed=0.57)        # the share of each part that holds when the shuffler decides (docs/whole_deck/drawn)
EVENTS = {"PremierDraft": 0, "TradDraft": 1, "Sealed": 2, "TradSealed": 3}
MIN_DRAFTS = 10_000                     # draft events a set needs
RIDGE, PULL, MIN_EVENTS, STRONG, FOLDS, SEED = 400.0, 30.0, 300, 0.58, 5, 1241
TURN_RIDGE, MIN_GAMES = 300.0, 300
SD_CARD, SD_SEALED, SD_FIT, SD_MEAN, TAU_THEME, TAU_SPEED = 0.10, 0.04, 1.0, 0.5, 0.02, 0.01
N_DRAWS = 64
SPELLS = 23.0                           # the shares of the other cards of a deck add up to this
_LOCK = threading.Lock()


# ---------------------------------------------------------------- the layer, as the builder uses it
@dataclass
class DeckFit:
    """Over the model's card ids. `pair[i, j]` (logit, before the division by the deck's number of spells): what j in the deck does to i."""
    pair: np.ndarray                    # (K, K)
    usual: np.ndarray                   # (K,) the fit each card usually finds
    speed_b: np.ndarray                 # (K,) logit per SD of deck speed, per copy
    speed_w: np.ndarray                 # (K,) what one copy adds to the deck's speed, in SDs between decks (above 0: slower)
    speed_m: np.ndarray                 # (K,) the speed the other cards usually give
    spell: np.ndarray                   # (K,) bool: the cards the fit knows
    scale: np.ndarray                   # (1 + N_DRAWS,) the fit's slope in each draw, 1 = the best estimate
    speed_d: np.ndarray                 # (1 + N_DRAWS, K) speed_b in each draw
    theme: float = 1.0                  # the themes' slopes are this much smaller once the fit is in the model
    rate: np.ndarray | None = None      # (K, 32) share of the players who play the card, by the deck's main colors (bit mask, W = 1)
    unit: float = 0.0                   # share of players per logit of `pair`
    info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._both = self.pair + self.pair.T
        self.known = (self.pair != 0).any(1)                        # cards with enough events to say something

    def parts(self, cf: np.ndarray) -> tuple[float, float]:
        """(fit, speed) in logit of a deck with `cf` copies per card id."""
        ids = np.nonzero((cf > 0) & self.spell)[0]
        n = len(ids)
        fit = float((self.pair[np.ix_(ids, ids)].sum() / max(n - 1, 1) - self.usual[ids].sum()) / n) if n else 0.0
        return fit, self._speed(cf, self.speed_b)

    def _speed(self, cf: np.ndarray, b: np.ndarray):
        v = cf * (float(cf @ self.speed_w) - cf * self.speed_w - self.speed_m)
        return b @ v if b.ndim == 2 else float(b @ v)

    def term(self, cf: np.ndarray, draw: int = 0) -> float:
        d = draw if draw == 0 else 1 + (draw - 1) % N_DRAWS
        fit, sp = self.parts(cf)
        return fit * float(self.scale[d]) + (sp if d == 0 else self._speed(cf, self.speed_d[d]))

    def terms(self, cf: np.ndarray, n: int) -> np.ndarray:
        """`term` under the draws 0..n-1."""
        d = np.r_[0, 1 + np.arange(n - 1) % N_DRAWS][:n]
        return self.parts(cf)[0] * self.scale[d] + self._speed(cf, self.speed_d[d])

    def cards(self, cf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(fit, speed): logit that one copy of every card adds to this deck, its own and through the others (a card of the deck: what taking
        the copy out would lose, a card outside: what it would bring)."""
        p = ((cf > 0) & self.spell).astype(float)
        out = cf <= 0
        n = p.sum() + np.where(out, 1.0, 0.0)                       # the deck's different spells with the card in it
        fit = np.where(self.spell, ((self._both @ p) / np.maximum(n - 1, 1) - self.usual) / np.maximum(n, 1), 0.0)
        speed = self.speed_b * (float(cf @ self.speed_w) - cf * self.speed_w - self.speed_m) + self.speed_w * (float(cf @ self.speed_b) - cf * self.speed_b)
        return fit, speed

    def delta(self, cand: np.ndarray, cf: np.ndarray, sign: int) -> np.ndarray:
        """Change of the term from adding (+1) / removing (-1) one copy of each card of `cand` (ranks moves; `term` is exact)."""
        fit, speed = self.cards(cf)
        new = cf[cand] == (0 if sign > 0 else 1)                    # a second copy changes nothing in the fit
        return sign * (np.where(new, fit[cand], 0.0) + speed[cand])

    def chance(self, cf: np.ndarray) -> np.ndarray:
        """How much more often (share of players, above or below 0) each card is played because of the other cards of this deck."""
        p = ((cf > 0) & self.spell).astype(float)
        return self.unit * ((self.pair @ p) / np.maximum(p.sum() - p, 1) - self.usual)

    def partners(self, card: int, cf: np.ndarray) -> list[tuple[int, float]]:
        """(other card of the deck, how much it speaks for playing this card, against the usual card), the strongest first."""
        ids = np.nonzero((cf > 0) & self.spell)[0]
        ids = ids[ids != card]
        v = self.unit * (self.pair[card, ids] - self.usual[card]) / max(len(ids), 1)
        o = np.argsort(-v)
        return [(int(ids[k]), float(v[k])) for k in o]


# ---------------------------------------------------------------- estimation
def _fit_logistic(X, y: np.ndarray, prec: np.ndarray):
    """(coefficients, Cholesky factor of the Hessian) of a ridge logistic regression by Newton steps."""
    import scipy.linalg as sl
    from scipy.special import expit

    b, L = np.zeros(X.shape[1]), None
    for it in range(12):
        p = expit(X @ b)
        if L is None or it < 3:
            w, H = p * (1 - p), np.diag(prec)
            for a in range(0, X.shape[0], 20000):
                B = X[a:a + 20000].toarray().astype(np.float32) * np.sqrt(w[a:a + 20000, None]).astype(np.float32)
                H = H + B.T @ B
            L = sl.cho_factor(H)
        step = sl.cho_solve(L, X.T @ (y - p) - prec * b)
        b += step
        if np.abs(step).max() < 1e-5:
            break
    return b, L


def _mask(s) -> int:
    return sum(1 << "WUBRG".index(x) for x in (s or "") if x in "WUBRG")


def _base(g: pl.DataFrame, N, row: np.ndarray, ev: np.ndarray, cards: pl.DataFrame):
    """(X, prior precision) of everything that is not the layer: player, queue, play or draw, colors, deck shape, every card's own worth."""
    import scipy.sparse as sp

    n, k = len(ev), N.shape[1]
    flag = lambda c: np.bincount(cards["card_id"].to_numpy(), weights=cards[c].cast(pl.Float64).fill_null(0).to_numpy(), minlength=k)  # noqa: E731
    land, basic, cre, mv = flag("is_land"), flag("is_basic"), flag("is_creature"), flag("mana_value")
    spell = 1 - land
    z = lambda v: (v - v.mean()) / max(v.std(), 1e-9)  # noqa: E731
    lands, cres, amv = z(N @ land), z(N @ (cre * spell)), z((N @ (mv * spell)) / np.maximum(N @ spell, 1))
    shape = np.column_stack([lands, lands ** 2, cres, cres ** 2, amv, amv ** 2, z(N @ (spell * (mv <= 2))), np.asarray(N.sum(1)).ravel() > 40])[row]
    mc = g["main_colors"].fill_null("").str.len_chars().to_numpy()
    play = g["on_play"].cast(pl.Float64).fill_null(0.5).to_numpy()
    sk = g["skill"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    known = np.isfinite(sk)
    s = np.clip(np.where(known, sk, 0.5), 0.2, 0.8)
    ls = np.where(known, np.log(s / (1 - s)) - 0.2, 0.0)
    nb = g["n_games_bucket"].fill_null(0).to_numpy()
    cols = [np.ones(n), *((ev == e).astype(float) for e in (1, 2, 3)), play * (ev < 2), play * (ev >= 2), (mc == 1).astype(float), (mc >= 3).astype(float),
            (g["splash_colors"].fill_null("").str.len_chars().to_numpy() > 0).astype(float), (~known).astype(float)]
    for b in np.unique(nb):
        cols += [(nb == b).astype(float), ls * (nb == b)]
    F = np.column_stack(cols + [shape])
    use = np.flatnonzero((np.asarray((N > 0).sum(0)).ravel() > 0) & (basic == 0))
    G = N[:, use][row]
    X = sp.hstack([sp.csr_matrix(F), G, sp.diags((ev >= 2).astype(float)) @ G], format="csr")
    return X, np.concatenate([np.full(F.shape[1], 1 / 9.0), np.full(len(use), SD_CARD ** -2), np.full(len(use), SD_SEALED ** -2)])


def _choices(Dall, mask: np.ndarray, col: np.ndarray, P, row: np.ndarray, skill: np.ndarray, fold: np.ndarray, cancel=None):
    """What the other cards of a deck say about a card being played: (W[fold or FOLDS = nobody left out][card, other card], play rates
    [fold][card, colors], who was learned from). One row per event; an event's own fold never saw it."""
    import scipy.sparse as sp

    J, F = Dall.shape[1], FOLDS
    Dc, m, strong = Dall[row].tocsc(), mask[row], skill >= STRONG
    W = {g: np.zeros((F + 1, J, J), np.float32) for g in ("all", "strong")}
    R, err = np.zeros((F + 1, J, 32), np.float32), dict(all=0.0, strong=0.0)
    for j in range(J):
        if cancel is not None and cancel.is_set():
            from sealed_lab.types import Cancelled

            raise Cancelled("Cancelled")
        r = P[:, j].nonzero()[0]
        r = r[(col[j] & ~m[r]) == 0]
        y, f = np.asarray(Dc[r, j].todense()).ravel(), fold[r]
        for a in range(F + 1):
            u = f != a
            mu = y[u].mean() if u.any() else 0.0
            R[a, j] = (np.bincount(m[r][u], weights=y[u], minlength=32) + PULL * mu) / (np.bincount(m[r][u], minlength=32) + PULL)
        if len(r) < MIN_EVENTS:
            continue
        keep = np.arange(J) != j
        D_ = Dall[row[r]][:, keep]
        X = (sp.diags(SPELLS / np.maximum(np.asarray(D_.sum(1)).ravel(), 1)) @ D_).tocsr()
        for g in W:
            use = strong[r] if g == "strong" else np.ones(len(r), bool)
            stats = [(np.asarray((X[u].T @ X[u]).todense()), np.asarray(X[u].sum(0)).ravel()) for u in (use & (f == a) for a in range(F))]
            for a in range(F + 1):
                ix, u = [b for b in range(F) if b != a], use & (f != a)
                if u.sum() < MIN_EVENTS / 2:
                    continue
                res, sx, n = y[u] - R[a, j, m[r][u]], sum(stats[b][1] for b in ix), u.sum()
                G = sum(stats[b][0] for b in ix) - np.outer(sx, sx) / n
                w = np.linalg.solve(G + RIDGE * np.eye(J - 1), X[u].T @ res - sx * res.sum() / n)
                W[g][a, j, keep] = w
                if a < F:
                    v = strong[r] & (f == a)
                    err[g] += float((((y[v] - R[a, j, m[r][v]]) - (X[v] @ w - sx @ w / n)) ** 2).sum())
    g = min(err, key=err.get)
    return W[g], R, g


def _score(Dall, size: np.ndarray, W: np.ndarray, gw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fit of every deck, usual fit of every card) with one set of partner numbers; `gw` = games of every deck."""
    V = np.asarray(Dall @ W.T.astype(float)) * (SPELLS / np.maximum(size - 1, 1))[:, None]
    C = Dall.tocoo()
    v, J = V[C.row, C.col], Dall.shape[1]
    mu = np.bincount(C.col, weights=gw[C.row] * v, minlength=J) / np.maximum(np.bincount(C.col, weights=gw[C.row], minlength=J), 1e-9)
    return np.bincount(C.row, weights=v - mu[C.col], minlength=Dall.shape[0]) / size, mu


def estimate(set_code: str, cancel: threading.Event | None = None) -> dict | None:
    """The layer from the set's games, as the arrays of `deck_fit.npz`; None for a set without enough drafts."""
    import scipy.linalg as sl
    import scipy.sparse as sp
    from scipy.special import expit

    from sealed_lab.model import decktheme
    from sealed_lab.types import Cancelled

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("Cancelled")

    cd = config.corpus_dir(set_code)
    if not all((cd / f"{t}.parquet").exists() for t in ("games", "pools", "deck_cards", "cards")):
        return None
    g = (pl.read_parquet(cd / "games.parquet", columns=["event", "draft_id", "deck_key", "draft_time", "on_play", "main_colors", "splash_colors", "won", "skill", "n_games_bucket",
                                                        "num_turns"])
         .filter(pl.col("event").is_in(list(EVENTS))).sort("draft_time", "draft_id", "deck_key", maintain_order=True))
    if g.filter(pl.col("event").is_in(["PremierDraft", "TradDraft"]))["draft_id"].n_unique() < MIN_DRAFTS:
        return None
    cards = pl.read_parquet(cd / "cards.parquet").sort("card_id")
    keys, row = np.unique(g["deck_key"].to_numpy(), return_inverse=True)
    dc = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"]).filter(pl.col("deck_key").is_in(pl.Series(keys).implode()))
    K = int(cards["card_id"].max()) + 1
    N = sp.csr_matrix((dc["n"].to_numpy().astype(float), (np.searchsorted(keys, dc["deck_key"].to_numpy()), dc["card_id"].to_numpy())), shape=(len(keys), K))
    ev = g["event"].replace_strict(EVENTS, return_dtype=pl.Int64).to_numpy()
    _, cl = np.unique(g["draft_id"].to_numpy(), return_inverse=True)
    y, gw = g["won"].cast(pl.Float64).to_numpy(), np.bincount(row, minlength=len(keys)).astype(float)
    land, col = np.zeros(K, bool), np.zeros(K, int)
    land[cards["card_id"].to_numpy()] = cards["is_land"].to_numpy()
    col[cards["card_id"].to_numpy()] = [_mask(x) for x in cards["colors"]]
    check()

    # ---- the fit score: one deck per event (the most played), numbers learned without the event's own fifth
    sel = np.flatnonzero(~land)
    Dall = (N[:, sel] > 0).astype(float).tocsr()
    size = np.maximum(np.asarray(Dall.sum(1)).ravel(), 1)
    t = pl.DataFrame({"ev": cl, "row": row, "draft_id": g["draft_id"], "m": g["main_colors"], "skill": g["skill"].cast(pl.Float64)})
    md = t.group_by("row", "m").len().sort("row", "len", "m", descending=[False, True, False]).group_by("row", maintain_order=True).first()
    mask = np.zeros(len(keys), int)
    mask[md["row"].to_numpy()] = [_mask(x) for x in md["m"]]
    e = (t.group_by("ev", "row", "draft_id").agg(pl.len(), pl.col("skill").first()).sort("ev", "len", "row", descending=[False, True, False])
         .group_by("ev", maintain_order=True).first())
    q = pl.read_parquet(cd / "pools.parquet", columns=["draft_id", "card_id", "n"]).join(e.select("ev", "draft_id"), on="draft_id").filter(pl.col("n") > 0)
    P = (sp.csr_matrix((np.ones(q.height), (q["ev"].to_numpy(), q["card_id"].to_numpy())), shape=(e.height, K))[:, sel] > 0).astype(float).tocsc()
    del q, t, dc
    fold = np.random.default_rng(SEED).integers(0, FOLDS, e.height)
    W, R, group = _choices(Dall, mask, col[sel], P, e["row"].to_numpy(), np.nan_to_num(e["skill"].to_numpy().astype(float)), fold, cancel)
    coo = Dall.tocoo()
    fit, pop = np.zeros(len(y)), np.zeros(len(y))
    for a in range(FOLDS):
        m = fold[cl] == a
        fit[m] = _score(Dall, size, W[a], gw)[0][row[m]]
        pop[m] = (np.bincount(coo.row, weights=R[a][coo.col, mask[coo.row]], minlength=len(keys)) / size)[row[m]]
        check()
    sd, zs = float(fit.std()), lambda v: (v - v.mean()) / max(v.std(), 1e-9)
    _, usual = _score(Dall, size, W[FOLDS], gw)

    # ---- the speed of a deck: turns per copy of every card (ridge), and the speed its other cards give a card
    tn = g["num_turns"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ok = np.isfinite(tn) & (tn > 0)
    C = np.column_stack([(ev[ok] == x).astype(float) for x in np.unique(ev[ok])] + [g["on_play"].cast(pl.Float64).fill_null(0.5).to_numpy()[ok]])
    Xt = sp.hstack([sp.csr_matrix(C), N[row[ok]]], format="csr")
    pen = np.full(Xt.shape[1], TURN_RIDGE)
    pen[:C.shape[1]] = 1e-3
    turns = np.where(land, 0.0, np.linalg.solve(np.asarray((Xt.T @ Xt).todense()) + np.diag(pen), Xt.T @ tn[ok])[C.shape[1]:])
    tot = N @ turns
    spread = max(float(np.sqrt(gw @ (tot - gw @ tot / gw.sum()) ** 2 / gw.sum())), 1e-9)
    w_ = turns / spread
    plan = tot / spread
    speed = zs(plan[row])
    games = np.asarray((N > 0).T @ gw).ravel()
    some = np.flatnonzero(~land & (games >= MIN_GAMES))
    Nc, means, cols = N.tocsc(), np.zeros(K), []
    for c in some:
        a, b = Nc.indptr[c], Nc.indptr[c + 1]
        r, n = Nc.indices[a:b], Nc.data[a:b]
        rest = plan[r] - n * w_[c]
        means[c] = gw[r] @ rest / gw[r].sum()
        cols.append(sp.csc_matrix((n * (rest - means[c]), (r, np.zeros(len(r), int))), shape=(len(keys), 1)))
    V = sp.hstack(cols, format="csr")
    links = decktheme.find_links(cards, N, np.arange(K), gw)
    T = decktheme.columns(links, N, np.arange(K)) if links is not None else sp.csr_matrix((len(keys), 0))
    check()

    # ---- how much each part is worth in wins: everything else of the deck and the player in the model, one Newton step for the new columns
    X0, prec0 = _base(g, N, row, ev, cards)
    X = sp.hstack([sp.csr_matrix(np.column_stack([zs(pop), zs(pop) ** 2 - 1, speed, speed ** 2 - 1])), X0], format="csr")
    b, L = _fit_logistic(X, y, np.concatenate([np.full(4, 1 / 9.0), prec0]))
    check()
    Z = (sp.diags((ev < 2).astype(float)) @ sp.hstack([sp.csr_matrix(zs(fit)[:, None]), T[row], V[row]], format="csr")).tocsr()
    nt = T.shape[1]
    prec = np.concatenate([[SD_FIT ** -2], [SD_MEAN ** -2] * min(nt, 1), np.full(max(nt - 1, 0), TAU_THEME ** -2), np.full(len(some), TAU_SPEED ** -2)])
    p = expit(X @ b)
    WZ = sp.diags(p * (1 - p)) @ Z
    XWZ = np.asarray((X.T @ WZ).todense())
    S = np.asarray((Z.T @ WZ).todense()) - XWZ.T @ sl.cho_solve(L, XWZ)
    grad = np.asarray(Z.T @ (y - p)).ravel()
    full = S + np.diag(prec)
    s = np.linalg.solve(full, grad)
    theme = 1.0
    if nt:                                                           # the themes alone, as the model has them
        ix = np.arange(1, 1 + nt)
        alone = np.linalg.solve(full[np.ix_(ix, ix)], grad[ix])
        theme = float(np.clip(s[1] / alone[0], 0.0, 1.0)) if alone[0] > 0 else 1.0
    draws = s[:, None] + sl.solve_triangular(np.linalg.cholesky(full), np.random.default_rng(SEED).normal(size=(len(s), N_DRAWS)), lower=True, trans="T")
    slope = max(float(s[0]), 0.0)
    pair, us = np.zeros((K, K), np.float32), np.zeros(K)
    pair[np.ix_(sel, sel)] = KEEP["fit"] * slope / sd * SPELLS * W[FOLDS]
    us[sel] = KEEP["fit"] * slope / sd * usual
    rate = np.zeros((K, 32), np.float32)
    rate[sel] = R[FOLDS]
    sb = np.zeros((1 + N_DRAWS, K), np.float32)
    sb[:, some] = KEEP["speed"] * np.column_stack([s, draws])[1 + nt:].T
    return dict(pair=pair, usual=us, speed_d=sb, speed_w=w_, speed_m=means, spell=~land, scale=np.r_[1.0, np.maximum(draws[0], 0.0) / slope if slope > 0 else np.ones(N_DRAWS)],
                theme=np.array(theme), names=np.array(cards["name"].to_list(), dtype=str), card_ids=cards["card_id"].to_numpy(), rate=rate, unit=np.array(sd / (KEEP["fit"] * slope) if slope > 0 else 0.0), slope=np.array([slope, float(np.sqrt(np.linalg.inv(full)[0, 0]))]),
                n_games=np.array(len(y)), group=np.array(group))


# ---------------------------------------------------------------- file
def stamp(set_code: str) -> str | None:
    """Model and version; None when the set has no model with games."""
    from sealed_lab import deck_help

    ms = deck_help._model_stamp(set_code)
    return None if ms is None else f"{VERSION}|{ms[0]}"


def path(set_code: str):
    return config.model_dir(set_code) / FILE


def _load(set_code: str, names: list[str]) -> DeckFit | None:
    """The stored layer over a card table with these names, None when it belongs to another model."""
    with np.load(path(set_code), allow_pickle=False) as z:
        if str(z["stamp"]) != stamp(set_code) or "pair" not in z.files:
            return None
        pos = {n: i for i, n in enumerate(names)}
        old, new = z["card_ids"].astype(int), np.array([pos.get(str(n), -1) for n in z["names"]])
        old, new, K = old[new >= 0], new[new >= 0], len(names)

        def vec(a, dtype=float):
            out = np.zeros(K, dtype)
            out[new] = a[old]
            return out

        pair, sd_ = np.zeros((K, K)), np.zeros((z["speed_d"].shape[0], K))
        pair[np.ix_(new, new)] = z["pair"][np.ix_(old, old)]
        sd_[:, new] = z["speed_d"][:, old]
        rate = None
        if "rate" in z.files:
            rate = np.zeros((K, 32))
            rate[new] = z["rate"][old]
        return DeckFit(rate=rate, unit=float(z["unit"]) if "unit" in z.files else 0.0, pair=pair, usual=vec(z["usual"]), speed_b=sd_[0], speed_w=vec(z["speed_w"]), speed_m=vec(z["speed_m"]), spell=vec(z["spell"], bool),
                       scale=z["scale"].astype(float), speed_d=sd_, theme=float(z["theme"]),
                       info=dict(slope=float(z["slope"][0]), se=float(z["slope"][1]), games=int(z["n_games"]), learned_from=str(z["group"])))


def for_model(model, fmt: str | None = None) -> DeckFit | None:
    """The layer of a loaded model (read once per state of the file); None for a Sealed format and while it has not been worked out."""
    sc = getattr(model, "set_code", None)
    if not sc or (fmt is not None and not config.is_draft_format(fmt)) or not any(config.is_draft_format(f) for f in getattr(model, "formats", ())):
        return None
    try:
        key = path(sc).stat().st_mtime_ns
    except OSError:
        return None
    hit = getattr(model, "_deck_fit", None)
    if hit is None or hit[0] != key:
        try:
            hit = (key, _load(sc, model.cards.sort("card_id")["name"].to_list()))
        except Exception:  # noqa: BLE001 - the builder works without it
            log.warning("how the cards of %s fit together could not be read", sc, exc_info=True)
            hit = (key, None)
        model._deck_fit = hit
    return hit[1]


def ready(set_code: str) -> bool:
    """A file of the set's present model is there (also one that says: too few drafts)."""
    try:
        with np.load(path(set_code), allow_pickle=False) as z:
            return str(z["stamp"]) == stamp(set_code)
    except (OSError, ValueError, KeyError):
        return False


def _drafts(set_code: str) -> bool:
    """The set's model has draft formats and its games are here."""
    import json

    try:
        formats = json.loads((config.model_dir(set_code) / "meta.json").read_text(encoding="utf-8")).get("formats") or []
    except (OSError, ValueError, AttributeError):
        return False
    return any(config.is_draft_format(f) for f in formats) and (config.corpus_dir(set_code) / "games.parquet").exists()


def needs_compute(set_code: str) -> bool:
    sc = set_code.upper()
    return stamp(sc) is not None and _drafts(sc) and not ready(sc)


def tag(set_code: str) -> str:
    """For the stamps of what is worked out with the builder: changes when the layer comes or goes."""
    return f"|fit{VERSION}" if ready(set_code) else ""


def ensure(set_code: str, progress=None, cancel: threading.Event | None = None, write_dir=None) -> bool:
    """Work the layer out when the set's model has none yet. True when it is there; never raises but for `Cancelled`."""
    from sealed_lab.types import Cancelled

    sc = set_code.upper()
    dest = path(sc) if write_dir is None else write_dir / FILE
    with _LOCK:
        if write_dir is None and ready(sc):
            return True
        try:
            st = stamp(sc)
            if st is None or not _drafts(sc):
                return False
            if progress is not None:
                progress(0.0, "Reading which cards go together (only the first time)")
            d = estimate(sc, cancel)
            if stamp(sc) != st:                                      # (calculated again meanwhile)
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f"{FILE}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, stamp=np.array(st), **(d or {}))
            os.replace(tmp, dest)
            return True
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - the builder works without it
            log.warning("how the cards of %s fit together could not be worked out", sc, exc_info=True)
            return False
