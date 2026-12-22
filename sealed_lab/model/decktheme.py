"""The deck-theme term: cards whose worth depends on how many cards of their kind the deck has (docs/deck_themes, model "MT").

Example: Locutus, the One Who Speaks counts on artifact creatures, so it is worth more in a deck with many of them.  Which card counts
on which kind of card is read from the card texts (`sealed_lab.themes`), never from results.  For every link j (payoff card c_j, class K_j)
the deck gets one column

    t_j(D) = n(c_j) * (S_j(D) - m_j) / UNIT,      S_j = copies of the OTHER cards of class K_j in the deck,

m_j = the usual S_j of the decks that play c_j.  So the coefficient g_j is the change (logit) of the payoff's worth per UNIT more cards of
its kind, and the payoff's own card value stays its worth in a usual deck.  g_j = g + d_j: one mean shared by the links of the set (prior SD
SD_MEAN) plus a deviation per link (prior SD tau, chosen by cross-validation from TAU_GRID).

Only the draft formats use it: on the pre-registered test the Draft side passed every line, the Sealed side did not (docs/deck_themes/RESULT.md).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import scipy.sparse as sp

log = logging.getLogger(__name__)

UNIT = 5.0                              # cards of the kind per unit of a coefficient
MIN_GAMES = 300                         # games with the payoff card below which a link is left out
MIN_SD = 0.5                            # ... and the spread its support must have between decks
SD_MEAN = 0.5                           # prior SD of the links' common mean
TAU_GRID = (0.002, 0.02, 0.05, 0.1, 0.2)       # prior SD of a link's deviation from it (the smallest = "one slope for all")
PP_PER_LOGIT = 24.75                    # win-rate points per logit at 55%


@dataclass
class Links:
    """The links of one set, over the full card index (`n_cards` = all cards of the model's table)."""
    cards: np.ndarray                   # (K,) payoff card ids
    support: np.ndarray                 # (K, n_cards) bool: the cards of the link's class, without the payoff itself
    mean: np.ndarray                    # (K,) usual support
    lo: np.ndarray                      # (K,) support that 10% of the decks with the payoff stay at or below
    hi: np.ndarray                      # (K,) support that 10% of them reach or pass
    games: np.ndarray                   # (K,) games with the payoff
    classes: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)          # the sentence of the card that names the class

    def __len__(self) -> int:
        return len(self.cards)

    def __post_init__(self) -> None:
        self._S = np.asarray(self.support, dtype=float)

    def values(self, copies: np.ndarray) -> np.ndarray:
        """t_j of one deck, `copies` = copies per card id (n_cards,)."""
        n = copies[self.cards]
        return n * (self._S @ copies - self.mean) / UNIT

    def support_of(self, copies: np.ndarray) -> np.ndarray:
        return self._S @ copies

    def quadratic(self, slopes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Q, b) with sum_j g_j t_j(n) = n'Qn / 2 - b'n for copies n: the change from one more copy of card i is (Q n)_i - b_i, from one
        fewer -((Q n)_i - b_i) (Q has a zero diagonal: a payoff does not support itself)."""
        k = self._S.shape[1]
        A = np.zeros((k, k))
        np.add.at(A, self.cards, np.asarray(slopes, dtype=float)[:, None] * self._S / UNIT)
        b = np.bincount(self.cards, weights=np.asarray(slopes, dtype=float) * self.mean / UNIT, minlength=k)
        return A + A.T, b


def find_links(cards: pl.DataFrame, copies: sp.csr_matrix, nb_ids: np.ndarray, weights: np.ndarray) -> Links | None:
    """The set's links with enough games.  `copies` (decks x non-basic card columns), `nb_ids` = card id of every column, `weights` =
    games of every deck.  Uses card texts and deck lists only (no results).  None when the set has no usable link."""
    from sealed_lab import themes

    th = themes.find(cards)
    col = np.full(cards.height, -1, dtype=np.int64)
    col[nb_ids] = np.arange(len(nb_ids))
    N = copies.tocsc()
    w = np.asarray(weights, dtype=float)
    sup = {k: np.asarray(N[:, col[sorted(m)]].sum(1)).ravel() for k, m in th["members"].items()}
    out: dict[str, list] = dict(c=[], S=[], m=[], lo=[], hi=[], g=[], k=[], t=[])
    for c, k, text in th["payoffs"]:
        if col[c] < 0:
            continue
        a, b = N.indptr[col[c]], N.indptr[col[c] + 1]
        rows, nc = N.indices[a:b], N.data[a:b]
        ww = w[rows]
        s = sup[k][rows] - (nc if c in th["members"][k] else 0.0)
        if ww.sum() < MIN_GAMES:
            continue
        m = float(ww @ s / ww.sum())
        if np.sqrt(ww @ (s - m) ** 2 / ww.sum()) < MIN_SD:
            continue
        o = np.argsort(s, kind="stable")
        cum = np.cumsum(ww[o]) / ww.sum()
        row = np.zeros(cards.height, dtype=bool)
        row[sorted(th["members"][k])] = True
        row[c] = False
        for key, v in zip("c S m lo hi g k t".split(), (c, row, m, s[o][np.searchsorted(cum, 0.10)], s[o][min(np.searchsorted(cum, 0.90), len(o) - 1)],
                                                        ww.sum(), k, text)):
            out[key].append(v)
    if not out["c"]:
        return None
    return Links(cards=np.array(out["c"], dtype=np.int64), support=np.array(out["S"]), mean=np.array(out["m"]), lo=np.array(out["lo"], dtype=float),
                 hi=np.array(out["hi"], dtype=float), games=np.array(out["g"], dtype=float), classes=list(out["k"]), texts=list(out["t"]))


def columns(links: Links, copies: sp.csr_matrix, nb_ids: np.ndarray) -> sp.csr_matrix:
    """(decks x (1 + K)) columns of a deck space: the sum of the links' t_j (its coefficient is the common mean g), then every t_j."""
    N = copies.tocsc()
    col = np.full(links.support.shape[1], -1, dtype=np.int64)
    col[nb_ids] = np.arange(len(nb_ids))
    S = np.asarray((copies @ sp.csr_matrix(links.support[:, nb_ids].astype(float)).T).todense())           # (decks, K)
    rows, cols, vals = [], [], []
    for j, c in enumerate(links.cards):
        a, b = N.indptr[col[c]], N.indptr[col[c] + 1]
        r = N.indices[a:b]
        rows.append(r)
        cols.append(np.full(len(r), j, dtype=np.int64))
        vals.append(N.data[a:b] * (S[r, j] - links.mean[j]) / UNIT)
    T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(copies.shape[0], len(links)))
    return sp.hstack([sp.csr_matrix(T.sum(1)), T], format="csr")


def extras(links: Links) -> list[dict]:
    """The two coefficient blocks of `columns` for `cardvalue.run_chain` (the common mean at a fixed prior SD, the deviations by CV)."""
    return [dict(name="theme_mean", n=1, grid=[SD_MEAN]), dict(name="themes", n=len(links), grid=list(TAU_GRID))]


def slopes(extra: np.ndarray) -> np.ndarray:
    """Slope per link from the coefficients of `columns`: common mean + deviation (any leading axes)."""
    e = np.asarray(extra, dtype=float)
    return e[..., :1] + e[..., 1:]


def arrays(links: Links) -> dict[str, np.ndarray]:
    """What `themes.npz` of a model holds."""
    return dict(cards=links.cards, support=np.packbits(links.support, axis=1), n_cards=np.array(links.support.shape[1]), mean=links.mean, lo=links.lo,
                hi=links.hi, games=links.games, classes=np.array(links.classes, dtype=str), texts=np.array(links.texts, dtype=str))


def from_arrays(z) -> Links:
    n = int(z["n_cards"])
    return Links(cards=z["cards"].astype(np.int64), support=np.unpackbits(z["support"], axis=1)[:, :n].astype(bool), mean=z["mean"].astype(float),
                 lo=z["lo"].astype(float), hi=z["hi"].astype(float), games=z["games"].astype(float), classes=[str(x) for x in z["classes"]],
                 texts=[str(x) for x in z["texts"]])


def summary(links: Links, slope: np.ndarray, names: list[str]) -> dict:
    """JSON-able table of the fitted links, the strongest first."""
    s = np.asarray(slope, dtype=float)
    o = np.argsort(-s)
    return dict(n_links=len(links), n_positive=int((s > 0).sum()), mean_pp=float(PP_PER_LOGIT * s.mean()),
                rows=[dict(card=names[int(links.cards[j])], cls=links.classes[j], games=float(links.games[j]), usual=float(links.mean[j]),
                           pp_per_unit=float(PP_PER_LOGIT * s[j])) for j in o])
