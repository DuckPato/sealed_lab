"""Theme cards: cards that get better the more cards of one kind the deck has ("Theme cards" view of Format Discovery).

The method of the pre-registered test (docs/deck_themes/RULE.md, scripts/deck_themes.py) on all of a set's Premier Draft, Traditional Draft,
Sealed and Traditional Sealed games: one logistic regression with the player's skill, the queue, on the play, the shape of the deck and one
effect per card, plus one column per link between a card and the kind of card its text counts on (`model.decktheme`, links read from the texts).
A link's slope is the change of the card's worth per 5 more cards of its kind; slopes share a common mean and are pulled towards it, more when
a card has few games.  The spread allowed around that mean is the one the games support best (largest marginal likelihood on TAU_GRID).
"Worth it from": the count at which the card's own effect (at the usual count) plus the slope equals the average effect of the set's nonland
cards, weighted by how much they are played.

Cached at `sets/<SET>/cache/deck_themes.json`, keyed on the corpus build time and VERSION.  Information: the Deck Builder uses the model's own
version of it (`model/decktheme.py`), only for drafted decks and only in sets where it passes the calculation's own test.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import polars as pl
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.special import expit

from sealed_lab import config
from sealed_lab.model import decktheme
from sealed_lab.themes import kind_label

log = logging.getLogger(__name__)

VERSION = 3
EVENTS = {"PremierDraft": 0, "TradDraft": 1, "Sealed": 2, "TradSealed": 3}
SD_CARD, SD_SEALED = 0.10, 0.04          # prior SD of a card's effect per copy, and of its difference in Sealed
MIN_TOTAL = 5000                         # games below which a set gets no list
PP = decktheme.PP_PER_LOGIT
NOTE = ("Each card's text names a kind of card it counts on. The points say how much better (or worse) the card makes a deck with few or many "
        "of that kind, compared with the usual deck that plays it, at equal player skill and with every other card's own worth taken out. From all "
        "Draft and Sealed games of the set. In a test on five sets this held in later games for Draft, so a set's calculation uses it for drafted decks "
        "when it also holds in that set's own later games. In Sealed games alone it was not clear enough, so Sealed decks do not use it.")


def cache_path(set_code: str) -> Path:
    return config.cache_dir(set_code.upper()) / "deck_themes.json"


def _unavailable(sc: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, reason=reason, set_code=sc, headline="", note=NOTE, rows=[])


def worth_from(own: float, slope: float, usual: float, few: float, many: float) -> str:
    """From how many cards of its kind the card is better than the set's average card: a number, "always" (already with few), "never" (not even
    with many), or "" when more of the kind does not help it."""
    if slope <= 0:
        return ""
    n = float(np.ceil(usual - own * decktheme.UNIT / slope - 1e-9))
    return "always" if n <= few else "never" if n > many else str(int(n))


def use_text(sc: str, comp: dict | None) -> str:
    """Whether the set's Deck Builder uses it, from the model's "themes" component (None: a model from before it existed)."""
    if not comp:
        return f"{sc} was calculated before this existed: calculate it again and its drafted decks can use it."
    if comp.get("applied"):
        return f"{sc}: the Deck Builder uses it for drafted decks."
    if comp.get("gain"):
        return f"{sc}: the Deck Builder does not use it, because it did not hold in this set's own later games."
    return f"{sc}: the Deck Builder does not use it ({comp.get('reason') or 'not tested'})."


def headline(sc: str, rows: list[dict]) -> str:
    up, n = sum(r["per5"] > 0 for r in rows), len({r["card_id"] for r in rows})
    return (f"{n} {sc} cards count on a kind of card. In {up} of {len(rows)} cases the card does better the more of that kind the deck has: "
            f"on average {float(np.mean([r['per5'] for r in rows])):+.1f} points of win rate for every 5 more.")


def _hessian(X: sp.csr_matrix, w: np.ndarray, cancel: threading.Event | None = None) -> np.ndarray:
    n, p = X.shape
    H = np.zeros((p, p))
    for a in range(0, n, 20000):
        if cancel is not None and cancel.is_set():
            from sealed_lab.types import Cancelled
            raise Cancelled()
        B = X[a:a + 20000].toarray().astype(np.float32) * np.sqrt(w[a:a + 20000, None]).astype(np.float32)
        H += B.T @ B
    return H


def _design(g: pl.DataFrame, N: sp.csr_matrix, row: np.ndarray, cards: pl.DataFrame) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """(one row per game, prior precision per column, card ids of the card columns): queue, play, skill, deck shape, card copies, card
    copies in Sealed."""
    ev = np.array([EVENTS[e] for e in g["event"].to_list()])
    n, k = len(ev), N.shape[1]
    flag = lambda c: np.bincount(cards["card_id"].to_numpy(), weights=cards[c].cast(pl.Float64).fill_null(0).to_numpy(), minlength=k)  # noqa: E731
    land, basic, cre, mv = flag("is_land"), flag("is_basic"), flag("is_creature"), flag("mana_value")
    spell = 1 - land
    n_sp = N @ spell
    amv = (N @ (mv * spell)) / np.maximum(n_sp, 1)
    z = lambda v: (v - v.mean()) / max(float(v.std()), 1e-9)  # noqa: E731
    lands, cres = z(N @ land), z(N @ (cre * spell))
    shape = np.column_stack([lands, lands ** 2, cres, cres ** 2, z(amv), z(amv) ** 2, z(N @ (spell * (mv <= 2))), np.asarray(N.sum(1)).ravel() > 40])[row]
    mc = g["main_colors"].fill_null("").str.len_chars().to_numpy()
    play = g["on_play"].cast(pl.Float64).fill_null(0.5).to_numpy()
    cols = [np.ones(n), *[(ev == e).astype(float) for e in (1, 2, 3)], play * (ev < 2), play * (ev >= 2), (mc == 1).astype(float), (mc >= 3).astype(float),
            (g["splash_colors"].fill_null("").str.len_chars().to_numpy() > 0).astype(float)]
    sk = g["skill"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    known = np.isfinite(sk)
    c = np.clip(np.where(known, sk, 0.5), 0.2, 0.8)
    ls = np.where(known, np.log(c / (1 - c)) - 0.2, 0.0)
    nb = g["n_games_bucket"].fill_null(0).to_numpy()
    cols.append((~known).astype(float))
    for b in np.unique(nb):
        cols += [(nb == b).astype(float), ls * (nb == b)]
    F = np.column_stack(cols + [shape])
    use = np.flatnonzero((np.asarray((N > 0).sum(0)).ravel() > 0) & (basic == 0))
    G = N[:, use][row]
    X = sp.hstack([sp.csr_matrix(F), G, sp.diags((ev >= 2).astype(float)) @ G], format="csr")
    return X, np.concatenate([np.full(F.shape[1], 1 / 9.0), np.full(len(use), SD_CARD ** -2), np.full(len(use), SD_SEALED ** -2)]), use


def fit_slopes(X: sp.csr_matrix, y: np.ndarray, prec: np.ndarray, T: np.ndarray,
               cancel: threading.Event | None = None) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """(slope per link, its standard error, tau, the coefficients of X beside them).  `T` = the links' columns per game.  The regression without links by Newton's method, then one
    joint step with them (they are small, and every other coefficient moves with them)."""
    b, L = np.zeros(X.shape[1]), None
    for it in range(12):
        p = expit(X @ b)
        if L is None or it < 3:
            L = sl.cho_factor(_hessian(X, p * (1 - p), cancel) + np.diag(prec))
        step = sl.cho_solve(L, X.T @ (y - p) - prec * b)
        b += step
        if np.abs(step).max() < 1e-5:
            break
    p = expit(X @ b)
    w = p * (1 - p)
    D = np.column_stack([T.sum(1), T])
    XWD = X.T @ (D * w[:, None])
    S0 = D.T @ (D * w[:, None]) - XWD.T @ sl.cho_solve(L, XWD)
    g = D.T @ (y - p)
    best = None
    for tau in decktheme.TAU_GRID:
        P = np.concatenate([[decktheme.SD_MEAN ** -2], np.full(T.shape[1], tau ** -2)])
        C = np.linalg.inv(S0 + np.diag(P))
        ev = 0.5 * float(g @ C @ g) + 0.5 * float(np.log(P).sum()) + 0.5 * float(np.linalg.slogdet(C)[1])
        if best is None or ev > best[0]:
            best = (ev, tau, C)
    _, tau, C = best
    c = C @ g
    M = np.column_stack([np.ones(T.shape[1]), np.eye(T.shape[1])])
    return M @ c, np.sqrt(np.einsum("ij,jk,ik->i", M, C, M)), float(tau), b - sl.cho_solve(L, XWD @ c)


def compute(set_code: str, cancel: threading.Event | None = None) -> dict:
    sc = set_code.upper()
    cd = config.corpus_dir(sc)
    if not (cd / "games.parquet").exists() or not (cd / "deck_cards.parquet").exists():
        return _unavailable(sc, "This set has no 17Lands game data on this computer.")
    g = pl.read_parquet(cd / "games.parquet", columns=["event", "deck_key", "on_play", "main_colors", "splash_colors", "won", "skill", "n_games_bucket"])
    g = g.filter(pl.col("event").is_in(list(EVENTS)))
    if g.height < MIN_TOTAL:
        return _unavailable(sc, f"This needs at least {MIN_TOTAL:,} games; {sc} has {g.height:,}.")
    cards = pl.read_parquet(cd / "cards.parquet").sort("card_id")
    if "oracle_text" not in cards.columns:
        return _unavailable(sc, "The card texts of this set are missing: calculate the set again.")
    keys, row = np.unique(g["deck_key"].to_numpy(), return_inverse=True)
    dc = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"]).join(pl.DataFrame({"deck_key": keys}), on="deck_key", how="semi")
    N = sp.csr_matrix((dc["n"].to_numpy().astype(float), (np.searchsorted(keys, dc["deck_key"].to_numpy()), dc["card_id"].to_numpy())), shape=(len(keys), cards.height))
    nb = cards.filter(~pl.col("is_basic"))["card_id"].to_numpy().astype(np.int64)
    copies = N[:, nb]
    links = decktheme.find_links(cards, copies, nb, np.bincount(row, minlength=len(keys)))
    if links is None:
        return _unavailable(sc, "No card of this set counts on a kind of card that enough decks play.")
    X, prec, use = _design(g, N, row, cards)
    T = np.asarray(decktheme.columns(links, copies, nb)[:, 1:].todense())[row]
    slope, se, tau, coef = fit_slopes(X, g["won"].cast(pl.Float64).to_numpy(), prec, T, cancel)
    own = np.zeros(cards.height)                                                # each card's own effect, at the usual count of its kind
    own[use] = coef[X.shape[1] - 2 * len(use):X.shape[1] - len(use)]
    played = np.asarray(N.T @ np.bincount(row, minlength=len(keys))).ravel() * ~cards["is_land"].fill_null(False).to_numpy()
    own -= float(played @ own) / max(float(played.sum()), 1.0)                  # 0 = the average nonland card
    c = {r["card_id"]: r for r in cards.select("card_id", "name", "rarity", "colors").to_dicts()} if {"rarity", "colors"} <= set(cards.columns) else \
        {i: dict(name=n, rarity="", colors="") for i, n in zip(cards["card_id"].to_list(), cards["name"].to_list())}
    rows = []
    for j, cid in enumerate(links.cards.tolist()):
        at = lambda s, j=j: round(PP * float(slope[j]) * (float(s) - float(links.mean[j])) / decktheme.UNIT, 2)  # noqa: E731
        col = c[cid].get("colors")
        rows.append(dict(card_id=cid, name=c[cid]["name"], rarity=c[cid].get("rarity") or "", colors="".join(col) if isinstance(col, (list, tuple)) else (col or ""),
                         kind=links.classes[j], label=kind_label(links.classes[j]), text=links.texts[j], usual=round(float(links.mean[j]), 1), few=int(links.lo[j]), many=int(links.hi[j]),
                         own_pp=round(PP * float(own[cid]), 2), worth_from=worth_from(float(own[cid]), float(slope[j]), links.mean[j], links.lo[j], links.hi[j]),
                         few_pp=at(links.lo[j]), many_pp=at(links.hi[j]), per5=round(PP * float(slope[j]), 2), per5_se=round(PP * float(se[j]), 2),
                         clear=bool(slope[j] - 1.96 * se[j] > 0 or slope[j] + 1.96 * se[j] < 0), n=int(links.games[j])))
    rows.sort(key=lambda r: (-(r["many_pp"] - r["few_pp"]), r["name"]))
    return dict(version=VERSION, available=True, reason="", set_code=sc, headline=headline(sc, rows), note=NOTE, n_games=g.height, tau=tau, rows=rows)


def _signature(sc: str) -> str:
    try:
        built = json.loads((config.corpus_dir(sc) / "manifest.json").read_text(encoding="utf-8")).get("built_at")
    except (OSError, ValueError, AttributeError):
        built = None
    return json.dumps([VERSION, built])


def cached(set_code: str) -> dict | None:
    """The view's data when it has been worked out for the set's present games, else None."""
    sc = set_code.upper()
    try:
        d = json.loads(cache_path(sc).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("signature") == _signature(sc) else None


def deck_themes(set_code: str, *, refresh: bool = False, cancel: threading.Event | None = None) -> dict:
    """The view's data, from the cache while the corpus is the same."""
    sc = set_code.upper()
    sig, path = _signature(sc), cache_path(sc)
    if not refresh:
        try:
            d = cached(sc)
            if d is not None:
                return d
        except (OSError, ValueError):
            pass
    out = compute(sc, cancel)
    out["signature"] = sig
    if out["available"]:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            log.info("theme cards of %s could not be cached", sc, exc_info=True)
    return out
