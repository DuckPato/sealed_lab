"""Pair specialists: single-color and colorless cards that do clearly better in some two-color pairs than in others.

Pure post-processing of `pair_cards.pair_cards(set, fmt)` (no new data reading).  Per card, over its non-splash pair rows with at least
MIN_GAMES in-hand games (2+ such rows needed), with y = the raw skill-adjusted effect (points), s = its cluster-robust standard error and
w = 1/s^2:
  - pooled mean m = sum(w y) / sum(w); Cochran's Q = sum(w (y - m)^2); p = P(chi2_(k-1) >= Q): "all pairs are the same" is rejected;
  - the best pair b = argmax y; gap = y_b - (weighted mean of the other rows), se_gap = sqrt(s_b^2 + 1 / sum(w_others)); the worst pair
    and its gap the same way.
Hundreds of cards are tested at once, so the p-values go through Benjamini-Hochberg over all listed cards of the set and format:
certainty = 1 - q.  "Clear" = certainty >= 95%.  The count of cards that look different on their own (p < 0.05) is returned next to what
luck alone gives (5% of the cards).

Cached per set and format at `sets/<SET>/cache/pair_specialists_<fmt>.json`, keyed on pair_cards' signature and VERSION.  Descriptive only:
the model, the Deck Builder and the pick advice do not use it.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from sealed_lab import config
from sealed_lab import pair_cards as PC

log = logging.getLogger(__name__)

VERSION = 2
MIN_GAMES = 300
CLEAR_AT = 0.95
FORMAT_NAMES = {"draft": "Draft", "bo1": "Sealed Best of 1", "bo3": "Sealed Best of 3"}
NOTE = ("Observed in 17Lands games: how a card's games went when it was in hand, compared with the same players' usual results in that "
        "pair, adjusted for skill, play/draw and mulligans. Certainty takes into account that many cards are tested at once. Pair "
        "results need many games, so Draft data shows them first. Overall card values carry over from Draft to Sealed (see Sealed vs "
        "Draft), but whether these pair differences do has not been checked. The model, the Deck Builder and the pick advice do not "
        "use these figures.")


def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"pair_specialists_{fmt}.json"


def bh_q_values(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p, kind="stable")
    raw = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(raw[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def _gap(y: np.ndarray, s: np.ndarray, i: int) -> tuple[float, float]:
    """Row i's effect minus the weighted mean of the other rows, and its standard error."""
    w = 1.0 / s ** 2
    mask = np.arange(y.size) != i
    wo = w[mask]
    return float(y[i] - np.sum(wo * y[mask]) / np.sum(wo)), float(math.sqrt(s[i] ** 2 + 1.0 / np.sum(wo)))


def _headline(n: int, n_clear: int, n_raw05: int, expected05: int, fmt: str) -> str:
    name = FORMAT_NAMES.get(fmt, fmt)
    if n_clear:
        return (f"{n_clear} of {n} single-color and colorless cards clearly do better in some color pairs than in others "
                f"({name} games).")
    return (f"With this much data, no single-color or colorless card clearly does better in one color pair than in the others "
            f"({name} games): the differences are about what luck alone gives ({n_raw05} {'card looks' if n_raw05 == 1 else 'cards look'} different on their own, about the "
            f"{expected05} luck gives when {n} cards are tested).")


def _unavailable(sc: str, fmt: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, reason=reason, set_code=sc, fmt=fmt, note=NOTE, headline="", n_cards=0, n_clear=0,
                n_raw05=0, expected05=0, rows=[])


def compute(pc: dict, set_code: str = "", fmt: str = "draft") -> dict:
    """The page's data from a `pair_cards` payload."""
    sc = (set_code or pc.get("set_code") or "").upper()
    if not pc.get("available"):
        return _unavailable(sc, fmt, str(pc.get("reason") or "No card data for this format."))
    gih = {p["key"]: p.get("gih_wr") for p in pc.get("pairs") or []}
    pg = [(p.get("games") or 0, p["gih_wr"]) for p in pc.get("pairs") or [] if p.get("gih_wr") is not None and p.get("games")]
    base_all = round(sum(g * w for g, w in pg) / sum(g for g, _ in pg), 2) if pg else None   # games-weighted mean of the pairs' baselines
    cards = []
    for c in pc.get("cards") or []:
        if len(c.get("colors") or "") > 1:
            continue
        rows = [r for r in c.get("rows") or [] if not r.get("splash") and r.get("n", 0) >= MIN_GAMES and r.get("se") is not None
                and r.get("eff_raw") is not None]
        if len(rows) < 2:
            continue
        y = np.array([r["eff_raw"] for r in rows], dtype=float)
        s = np.maximum(np.array([r["se"] for r in rows], dtype=float), 1e-6)
        w = 1.0 / s ** 2
        m = float(np.sum(w * y) / np.sum(w))
        q = float(np.sum(w * (y - m) ** 2))
        p = float(chi2.sf(q, len(rows) - 1))
        b, wst = int(np.argmax(y)), int(np.argmin(y))
        gap, se_gap = _gap(y, s, b)
        wgap, _ = _gap(y, s, wst)
        lines = []                    # every pair row of the card for the hover chart: tested, thin (< MIN_GAMES) and splash
        for r in c.get("rows") or []:
            tested = not r.get("splash") and r.get("n", 0) >= MIN_GAMES and r.get("se") is not None and r.get("eff_raw") is not None
            lines.append(dict(pair=r["pair"], n=int(r["n"]), wr=r.get("wr"), base=gih.get(r["pair"]), eff_raw=r.get("eff_raw"),
                              se=r.get("se"), splash=bool(r.get("splash")), thin=bool(not r.get("splash") and not tested),
                              best=bool(tested and r["pair"] == rows[b]["pair"]), worst=bool(tested and r["pair"] == rows[wst]["pair"])))
        cards.append(dict(
            wr_all=c.get("wr_all"), base_all=base_all, lines=lines,
            card_id=int(c["card_id"]), name=c["name"], rarity=c.get("rarity") or "", colors=c.get("colors") or "",
            n_all=int(c.get("n_all") or 0), best_pair=rows[b]["pair"], best_eff=round(float(y[b]), 2), gap=round(gap, 2),
            se_gap=round(se_gap, 2), worst_pair=rows[wst]["pair"], worst_eff=round(float(y[wst]), 2), worst_gap=round(wgap, 2),
            q_stat=round(q, 3), p=p, k=len(rows),
            pairs=[dict(pair=r["pair"], n=int(r["n"]), eff_raw=r["eff_raw"], se=r["se"]) for r in rows]))
    n = len(cards)
    if n == 0:
        return _unavailable(sc, fmt, f"No single-color or colorless card has {MIN_GAMES} in-hand games in two or more color pairs.")
    qv = bh_q_values(np.array([c["p"] for c in cards]))
    n_raw05 = int(sum(c["p"] < 0.05 for c in cards))
    expected05 = int(round(0.05 * n))
    for c, qi in zip(cards, qv):
        c["q"] = float(qi)
        c["certainty"] = float(1.0 - qi)
        c["clear"] = bool(c["certainty"] >= CLEAR_AT)
    cards.sort(key=lambda c: (not c["clear"], -c["certainty"], -c["gap"], c["name"]))
    n_clear = sum(c["clear"] for c in cards)
    return dict(version=VERSION, available=True, reason="", set_code=sc, fmt=fmt, note=NOTE,
                headline=_headline(n, n_clear, n_raw05, expected05, fmt), n_cards=n, n_clear=n_clear, n_raw05=n_raw05,
                expected05=expected05, min_games=MIN_GAMES, rows=cards)


def pair_specialists(set_code: str, fmt: str = "draft", *, refresh: bool = False, write_dir: Path | None = None) -> dict:
    """The page's data for `(set_code, fmt)`; cached on pair_cards' signature + VERSION.  `write_dir` replaces the cache folder (also
    passed on to pair_cards)."""
    sc = set_code.upper()
    if fmt not in FORMAT_NAMES:
        raise ValueError(f"format must be one of {tuple(FORMAT_NAMES)}")
    pc = PC.pair_cards(sc, fmt, refresh=refresh, write_dir=write_dir)
    if not pc.get("available"):
        return _unavailable(sc, fmt, str(pc.get("reason") or "No card data for this format."))
    sig = json.dumps([VERSION, pc.get("signature")])
    path = (Path(write_dir) / f"pair_specialists_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    if not refresh:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("signature") == sig:
                return d
        except (OSError, ValueError):
            pass
    out = compute(pc, sc, fmt)
    out["signature"] = sig
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        log.info("pair specialists cache for %s %s could not be written", sc, fmt, exc_info=True)
    return out
