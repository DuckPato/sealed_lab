"""Descriptive "Pool luck" analysis per set and Sealed format.

Measures how much stronger Sealed pools win compared with weaker pools among equally skilled players,
using strict out-of-fold card points (never scoring a pool with points fitted on its own games):
  - Five deterministic folds by event: `crc32(("pl" + draft_id).encode()) % 5`.
  - For each fold, fits a penalised logistic regression on the other four folds controlling for
    pilot covariates (`design.CovEncoder`), deck color-group indicators (splash / 3-color / 4+ / mono),
    and copies of each non-basic card (prior SD 0.05 logit per copy; 1 point = 25 * logit).
  - Pool score = sum of the best 23 nonland cards in the best three colors (lands excluded,
    colorless cards counted in every triad, multiple copies counted up to the 23-card limit).
  - Splits pools with >= 70 cards into five equal fifths and estimates best minus worst fifth
    adjusted for pilot covariates with standard errors clustered by event (`draft_id`).
  - Optionally compares top vs bottom fifth of players with 100+ games when at least 1,000 such
    events exist in the format.

Purely descriptive (information only): never changes card values, the Deck Builder, the Pool tab,
or Live pick. Cached per set and format at `sets/<SET>/cache/pool_luck_<fmt>.json` with zero
local paths so ready-made set bundles work out of the box.
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import bundled, config
from sealed_lab.model import design, glm

log = logging.getLogger(__name__)

POOL_LUCK_VERSION = 1
FORMATS = ("bo1", "bo3")
N_FOLDS = 5
PT = 25.0
PRIOR_SIGMA = 0.05
POOL_TOP_N = 23
MIN_POOL_CARDS = 70
MIN_EVENTS = 2000
MIN_SKILL_100_EVENTS = 1000
MIN_GAMES_BUCKET_100 = 100
CI_Z = 1.96

TRIADS: tuple[frozenset[str], ...] = tuple(frozenset(t) for t in itertools.combinations("WUBRG", 3))
FIFTH_LABELS: tuple[str, ...] = ("Weakest 20%", "2nd fifth", "Middle 20%", "4th fifth", "Best 20%")

TOO_FEW_REASON = "Not enough Sealed events in this format to compare pools."
BUNDLED_MISSING_REASON = "Pool luck data is not included in this ready-made set yet."
POOL_LUCK_NOTE = (
    "A pool's strength is the value of its best 23 cards in its best three colors, measured on other players' games. "
    "A player's skill level includes these same games, so the skill number is probably a little too big."
)


# ---------------------------------------------------------------------------------------------
# core math (exact reference method: 5-fold out-of-fold points + clustered linear probability OLS)
# ---------------------------------------------------------------------------------------------

def event_fold(draft_id: str) -> int:
    """Deterministic 5-fold assignment by event (`crc32('pl' + draft_id) % 5`)."""
    return zlib.crc32(("pl" + str(draft_id)).encode("utf-8")) % N_FOLDS


def _ols_clustered(
    y: np.ndarray,
    X: np.ndarray,
    grp: np.ndarray,
    names: list[str],
) -> tuple[dict[str, tuple[float, float]], np.ndarray, np.ndarray]:
    """Linear probability model with standard errors clustered by event -> `{name: (est_pp, se_pp)}`."""
    Xm = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float)
    A = np.linalg.pinv(Xm.T @ Xm, rcond=1e-10, hermitian=True)
    b = A @ (Xm.T @ yv)
    e = yv - Xm @ b
    G = sp.csr_matrix((np.ones(len(yv), dtype=float), (grp, np.arange(len(yv)))))
    S = np.asarray(G @ (Xm * e[:, None]))
    V = A @ (S.T @ S) @ A
    k = Xm.shape[1] - len(names)
    out = {
        n: (float(100.0 * b[k + i]), float(100.0 * np.sqrt(max(0.0, float(V[k + i, k + i])))))
        for i, n in enumerate(names)
    }
    return out, b, V


def _top_n(P: np.ndarray, order: np.ndarray, pts: np.ndarray, mask: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum of points of the best `n` copies in each pool row, restricted to cards where `mask` is True."""
    o = order[mask[order]]
    if len(o) == 0:
        return np.zeros(P.shape[0], dtype=float), np.zeros(P.shape[0], dtype=P.dtype)
    c = np.minimum(np.cumsum(P[:, o], axis=1), n)
    return np.diff(c, axis=1, prepend=0) @ pts[o], c[:, -1]


def score_pools_with_points(
    P: np.ndarray,
    card_points: np.ndarray,
    card_colors: list[str],
    is_spell: np.ndarray,
    top_n: int = POOL_TOP_N,
) -> np.ndarray:
    """Score pool rows `P` (shape `(n_pools, n_cards)`) by best `top_n` nonland cards in the best 3 colors.

    Lands (`~is_spell`) are excluded; colorless nonland cards (`""`) fit every 3-color triad;
    multiple copies of a card count up to the `top_n` limit.
    """
    pts = np.asarray(card_points, dtype=float)
    spell = np.asarray(is_spell, dtype=bool)
    order = np.argsort(-pts)
    tri_scores = [
        _top_n(P, order, pts, spell & np.array([set(c) <= t for c in card_colors], dtype=bool), top_n)[0]
        for t in TRIADS
    ]
    return np.max(tri_scores, axis=0)


def compute_from_tables(
    cards: pl.DataFrame,
    games: pl.DataFrame,
    deck_cards: pl.DataFrame,
    pools: pl.DataFrame,
    *,
    min_events: int = MIN_EVENTS,
    min_skill_100_events: int = MIN_SKILL_100_EVENTS,
    min_pool_cards: int = MIN_POOL_CARDS,
) -> dict[str, Any]:
    """Compute the descriptive Pool luck summary from already-filtered 40-card Sealed format tables."""
    if games.height == 0 or cards.height == 0:
        return _unavailable_body(TOO_FEW_REASON, n_games=0, n_events=0, min_events=min_events, min_skill_100_events=min_skill_100_events)

    g = games.with_columns(
        pl.col("main_colors").fill_null(""),
        pl.col("splash_colors").fill_null(""),
    )
    ev, di = np.unique(g["draft_id"].to_numpy(), return_inverse=True)
    n_events = int(len(ev))
    n_games = int(g.height)
    if n_events < int(min_events):
        return _unavailable_body(
            TOO_FEW_REASON,
            n_games=n_games,
            n_events=n_events,
            min_events=min_events,
            min_skill_100_events=min_skill_100_events,
        )

    cards_s = cards.sort("card_id")
    nC = int(cards_s["card_id"].max()) + 1
    cols = [""] * nC
    spell = np.zeros(nC, dtype=bool)
    nonbasic = np.zeros(nC, dtype=bool)
    for r in cards_s.iter_rows(named=True):
        cid = int(r["card_id"])
        cols[cid] = str(r.get("colors") or "")
        spell[cid] = not bool(r.get("is_land"))
        nonbasic[cid] = not bool(r.get("is_basic"))

    fold_ev = np.array([event_fold(x) for x in ev], dtype=np.int64)
    dk, ki = np.unique(g["deck_key"].to_numpy(), return_inverse=True)
    dc = deck_cards.join(pl.DataFrame({"deck_key": dk}), on="deck_key", how="semi")
    D = np.zeros((len(dk), nC), dtype=np.int16)
    if dc.height > 0:
        D[np.searchsorted(dk, dc["deck_key"].to_numpy()), dc["card_id"].to_numpy()] = dc["n"].to_numpy()

    po = pools.join(pl.DataFrame({"draft_id": ev}), on="draft_id", how="semi")
    P = np.zeros((len(ev), nC), dtype=np.int16)
    if po.height > 0:
        P[np.searchsorted(ev, po["draft_id"].to_numpy().astype(ev.dtype)), po["card_id"].to_numpy()] = po["n"].to_numpy()
    has_pool = P.sum(1) >= int(min_pool_cards)
    if int(has_pool.sum()) < 5:
        return _unavailable_body(
            TOO_FEW_REASON,
            n_games=n_games,
            n_events=n_events,
            min_events=min_events,
            min_skill_100_events=min_skill_100_events,
        )

    y = g["won"].cast(pl.Float64).to_numpy()
    main, spl = g["main_colors"].to_list(), g["splash_colors"].to_list()
    nm = np.array([len(set(m)) for m in main])
    ns = np.array([len(set(x) - set(m)) for m, x in zip(main, spl)])
    grp = np.where(
        nm + ns >= 4,
        3,
        np.where(nm == 3, 2, np.where((nm == 2) & (ns == 1), 1, np.where(nm == 2, 0, 4))),
    )

    enc = design.CovEncoder.fit(g)
    C = sp.csr_matrix(enc.transform(g))
    sg = np.asarray(enc.sigma, dtype=float)
    cfg = np.column_stack([(grp == i).astype(float) for i in (1, 2, 3, 4)])
    use = np.nonzero(nonbasic & (D.sum(0) > 0))[0]
    X = sp.hstack([C, sp.csr_matrix(cfg), sp.csr_matrix(D[:, use].astype(float))[ki]], format="csr")
    sig = np.concatenate([sg, np.full(4, 1.0), np.full(len(use), PRIOR_SIGMA)])
    fg = fold_ev[di]

    # Out-of-fold card points: fold `k` is fitted strictly on `fg != k`
    pts = np.zeros((N_FOLDS, nC), dtype=float)
    if len(use) > 0:
        for k in range(N_FOLDS):
            tr = fg != k
            if not tr.any():
                continue
            pts[k, use] = PT * glm.fit(glm.Problem(y=y[tr], C=X[tr]), np.zeros(len(sig)), sig, maxiter=500).coef[-len(use):]

    # Score every pool in fold `k` ONLY with `pts[k]` (fitted without fold `k`'s games)
    ps = np.zeros(len(ev), dtype=float)
    for k in range(N_FOLDS):
        r = np.nonzero(fold_ev == k)[0]
        if len(r) == 0:
            continue
        ps[r] = score_pools_with_points(P[r], pts[k], cols, spell, top_n=POOL_TOP_N)

    ok = has_pool[di]
    cut = np.quantile(ps[has_pool], [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(cut, ps[di])

    fifths: list[dict[str, Any]] = []
    by_fifth: list[float | None] = []
    for i in range(5):
        m = ok & (q == i)
        ng = int(m.sum())
        ne = int(len(np.unique(di[m]))) if ng else 0
        wr = float(100.0 * y[m].mean()) if ng else None
        by_fifth.append(wr)
        fifths.append(dict(fifth=i + 1, label=FIFTH_LABELS[i], wr_pct=wr, n_games=ng, n_events=ne))

    Cd = C.toarray()
    Z = np.column_stack([Cd] + [(q == i).astype(float) for i in range(1, 5)])
    r_tb, _, _ = _ols_clustered(y[ok], Z[ok], np.unique(di[ok], return_inverse=True)[1], ["p1", "p2", "p3", "p4"])
    tb_est, tb_se = r_tb["p4"]
    tb_lo, tb_hi = tb_est - CI_Z * tb_se, tb_est + CI_Z * tb_se

    # Optional skill comparison among players with 100+ games (only when >= 1,000 events)
    g100 = (
        g["n_games_bucket"].fill_null(0).to_numpy() >= MIN_GAMES_BUCKET_100
        if "n_games_bucket" in g.columns
        else np.zeros(len(y), dtype=bool)
    )
    sk = g["skill"].to_numpy().astype(float) if "skill" in g.columns else np.full(len(y), np.nan)
    isk = np.array([n.startswith("skill") for n in enc.names], dtype=bool)
    Cn = Cd[:, ~isk]
    sel100 = ok & ~np.isnan(sk) & g100
    e1 = np.unique(di[sel100])
    fifths_100: dict[str, Any] | None = None
    if len(e1) >= int(min_skill_100_events):
        se_ev = np.full(len(ev), np.nan)
        se_ev[di] = sk
        qs = np.searchsorted(np.nanquantile(se_ev[e1], [0.2, 0.4, 0.6, 0.8]), sk, side="right")
        qp = np.searchsorted(np.quantile(ps[e1], [0.2, 0.4, 0.6, 0.8]), ps[di])
        Z100 = np.column_stack(
            [Cn] + [(qp == i).astype(float) for i in range(1, 5)] + [(qs == i).astype(float) for i in range(1, 5)]
        )
        r100, _, _ = _ols_clustered(
            y[sel100],
            Z100[sel100],
            np.unique(di[sel100], return_inverse=True)[1],
            [f"p{i}" for i in range(1, 5)] + [f"s{i}" for i in range(1, 5)],
        )
        p_est, p_se = r100["p4"]
        s_est, s_se = r100["s4"]
        fifths_100 = dict(
            events=int(len(e1)),
            games=int(sel100.sum()),
            pool=[float(p_est), float(p_se)],
            pool_lo=float(p_est - CI_Z * p_se),
            pool_hi=float(p_est + CI_Z * p_se),
            skill=[float(s_est), float(s_se)],
            skill_lo=float(s_est - CI_Z * s_se),
            skill_hi=float(s_est + CI_Z * s_se),
            pool_steps=[[float(r100[f"p{i}"][0]), float(r100[f"p{i}"][1])] for i in range(1, 5)],
        )

    return dict(
        available=True,
        too_few=False,
        reason="",
        n_games=n_games,
        n_events=n_events,
        n_pool_games=int(ok.sum()),
        n_pool_events=int(has_pool.sum()),
        wr_pct=float(100.0 * y.mean()),
        pool_cuts=[float(x) for x in cut],
        by_fifth=by_fifth,
        fifths=fifths,
        pool_top_bottom=[float(tb_est), float(tb_se)],
        pool_top_bottom_lo=float(tb_lo),
        pool_top_bottom_hi=float(tb_hi),
        fifths_100=fifths_100,
        min_events=int(min_events),
        min_skill_100_events=int(min_skill_100_events),
        note=POOL_LUCK_NOTE,
    )


def _unavailable_body(
    reason: str,
    *,
    n_games: int = 0,
    n_events: int = 0,
    min_events: int = MIN_EVENTS,
    min_skill_100_events: int = MIN_SKILL_100_EVENTS,
) -> dict[str, Any]:
    return dict(
        available=False,
        too_few=True,
        reason=reason,
        n_games=int(n_games),
        n_events=int(n_events),
        n_pool_games=0,
        n_pool_events=0,
        wr_pct=None,
        pool_cuts=[],
        by_fifth=[],
        fifths=[],
        pool_top_bottom=None,
        pool_top_bottom_lo=None,
        pool_top_bottom_hi=None,
        fifths_100=None,
        min_events=int(min_events),
        min_skill_100_events=int(min_skill_100_events),
        note=POOL_LUCK_NOTE,
    )


# ---------------------------------------------------------------------------------------------
# portable caching & set entry point (mirrors splash_economics.py)
# ---------------------------------------------------------------------------------------------

def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"pool_luck_{fmt}.json"


def _read_json(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _corpus_stamp(set_code: str) -> str:
    man = _read_json(config.corpus_dir(set_code.upper()) / "manifest.json")
    return str(man.get("built_at") or "") if man else ""


def make_stamp(set_code: str, fmt: str, model_meta: dict | None) -> str | None:
    """Portable stamp keyed by model `built_at` + corpus manifest `built_at` + format + version (zero paths)."""
    m_built = str(model_meta.get("built_at") or "") if model_meta else ""
    c_built = _corpus_stamp(set_code)
    if not m_built and not c_built:
        return None
    return f"{m_built}|c{c_built}|v{POOL_LUCK_VERSION}|{fmt}"


def _read_cache(path: Path, set_code: str, fmt: str, expected_stamp: str | None) -> dict | None:
    d = _read_json(path)
    if d is None:
        return None
    if d.get("version") != POOL_LUCK_VERSION:
        return None
    if d.get("set_code") != set_code.upper() or d.get("fmt") != fmt:
        return None
    if expected_stamp is not None and d.get("stamp") != expected_stamp:
        return None
    return d


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _unavailable(sc: str, fmt: str, reason: str, stamp: str | None = None) -> dict[str, Any]:
    return dict(
        version=POOL_LUCK_VERSION,
        stamp=stamp,
        set_code=sc,
        fmt=fmt,
        **_unavailable_body(reason),
        cached=False,
    )


def pool_luck(
    set_code: str,
    fmt: str = "bo1",
    *,
    refresh: bool = False,
    write_dir: Path | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """Return descriptive Pool luck summary for `(set_code, fmt)`.

    Supports:
      - portable disk cache at `sets/<SET>/cache/pool_luck_<fmt>.json` (zero local paths)
      - `write_dir`: write directly into `write_dir` without touching `APP_HOME` (used by `tools/bundle_sets.py`)
      - `read_only=True`: never writes any file to disk
      - bundled ready-made sets: serves precomputed cache if corpus tables are absent, or returns a
        plain one-sentence unavailable response (never an error)
    """
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")

    cpath = (Path(write_dir) / f"pool_luck_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    meta = _read_json(config.model_dir(sc) / "meta.json")
    stamp = make_stamp(sc, fmt, meta)

    cd = config.corpus_dir(sc)
    req_corpus = [cd / fn for fn in ("cards.parquet", "games.parquet", "decks.parquet", "deck_cards.parquet", "pools.parquet")]
    has_corpus = all(p.exists() for p in req_corpus)

    # Serve cache when not refreshing (accept bundled cache without stamp verification if corpus is absent)
    if not refresh and write_dir is None:
        hit = _read_cache(cpath, sc, fmt, expected_stamp=stamp if has_corpus else None)
        if hit is not None:
            hit["cached"] = True
            return hit

    if not has_corpus:
        if bundled.read_marker(sc) is not None:
            return _unavailable(sc, fmt, BUNDLED_MISSING_REASON, stamp=stamp)
        return _unavailable(sc, fmt, f"No corpus pool data is available for {sc}.", stamp=stamp)

    if meta is not None and (meta.get("formats") or []) and fmt not in (meta.get("formats") or []):
        return _unavailable(sc, fmt, TOO_FEW_REASON, stamp=stamp)

    req_cols = (
        ("decks.parquet", {"deck_key", "n_cards"}),
        ("games.parquet", {"fmt", "draft_id", "deck_key", "won", "main_colors", "splash_colors"}),
        ("cards.parquet", {"card_id", "colors", "is_land", "is_basic"}),
        ("deck_cards.parquet", {"deck_key", "card_id", "n"}),
        ("pools.parquet", {"draft_id", "card_id", "n"}),
    )
    for fn, need in req_cols:
        try:
            cols_present = set(pl.read_parquet_schema(cd / fn).keys())
        except Exception:  # noqa: BLE001
            log.warning("pool_luck: failed, carrying on without it", exc_info=True)
            return _unavailable(sc, fmt, f"No corpus pool data is available for {sc}.", stamp=stamp)
        if not need.issubset(cols_present):
            return _unavailable(sc, fmt, f"No corpus pool data is available for {sc}.", stamp=stamp)

    d40 = pl.read_parquet(cd / "decks.parquet", columns=["deck_key", "n_cards"]).filter(pl.col("n_cards") == 40).select("deck_key")
    games = pl.read_parquet(cd / "games.parquet").filter(pl.col("fmt") == fmt).join(d40, on="deck_key", how="semi")
    cards = pl.read_parquet(cd / "cards.parquet")
    deck_cards = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])
    pools = pl.read_parquet(cd / "pools.parquet", columns=["draft_id", "card_id", "n"])

    stats = compute_from_tables(cards, games, deck_cards, pools)
    out: dict[str, Any] = dict(
        version=POOL_LUCK_VERSION,
        stamp=stamp,
        set_code=sc,
        fmt=fmt,
        **stats,
    )
    if not read_only:
        try:
            _write_cache(cpath, out)
        except OSError:
            log.debug("could not write pool luck cache for %s %s", sc, fmt, exc_info=True)
    out["cached"] = False
    return out
