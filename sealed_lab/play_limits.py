"""Limits of the Deck Builder: a card is not suggested in a deck that most players would leave it out of.

From "When to play it" (`when_to_play`): Cloak and Phaser counts differently named lands, and most players who had it left it out of decks with
fewer than 4 of them, so the builder does not put it into such a deck.  Card values do not change.  Rule and check: docs/play_limits.

What players do is not proof: a limit goes when the card's own games say that below its minimum it is better than the weakest cards of the
deck, the kind it would make room for (RULE_WIN_RATE.md).  With few games the limit stays.  And a restriction that the text does not name (a
partner card, a kind nobody explains, "mana of any color") becomes a limit only when the wins prove it (RULE_GENERAL.md).
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import polars as pl

from sealed_lab import play_reasons as PR

log = logging.getLogger(__name__)

LOW, HIGH, HALF = 1 / 3, 3 / 4, 1 / 2     # share of decks that play the card: at the lowest step at most, at the highest at least, from the minimum on at least
MEAN, SPREAD, GOES = -1.74, 1.57, 0.9     # points: what cards below their minimum do against the weakest three, over 102 limits of 12 sets; the chance at which a limit goes
SURE = 0.9                                # the chance that a limit without the text's word needs, starting from doubt (mean 0)


def minimum(curve: list[dict]) -> int | None:
    """The smallest number from which most decks play the card, None when the curve shows no clear restriction."""
    if len(curve) < 2 or curve[0]["played"] > LOW or curve[-1]["played"] < HIGH:
        return None
    k = max(i for i, b in enumerate(curve) if b["played"] < HALF) + 1
    return int(curve[k]["lo"])


def _chance_better(below: list[float], mean: float) -> float:
    d, s = below[0], max(below[1], 1e-6)
    v = 1 / (1 / s ** 2 + 1 / SPREAD ** 2)
    return NormalDist().cdf(v * (d / s ** 2 + mean / SPREAD ** 2) / v ** 0.5)


def wrong(below: list[float] | None) -> float:
    """The chance that a card is better below its minimum than the weakest cards of the deck, from [difference, standard error]; pulled to what is usual."""
    return 0.0 if below is None else _chance_better(below, MEAN)


def proven(below: list[float] | None) -> float:
    """The chance that it is worse, for a limit the text does not speak for: starts from doubt."""
    return 0.0 if below is None else 1.0 - _chance_better(below, 0.0)


def options(r: dict) -> list[tuple[dict, int, bool]]:
    """[(reason, minimum, the text names it)] of one card of `when_to_play`: every reason whose curve shows a clear restriction; a named one comes alone."""
    out = []
    for q in r.get("reasons", []) + r.get("hints", []):
        m = minimum(q["curve"]) if q["more"] else None
        if m is not None:
            out.append((q, m, q["kind"] == "text" and not q.get("inferred")))
    named = [o for o in out if o[2]][:1]
    return named or out


def _limit(r: dict, q: dict, m: int) -> dict:
    low = [b for b in q["curve"] if b["hi"] < m]
    return dict(card_id=r["card_id"], name=r["name"], trait=q["trait"], label=("copies of " if q["kind"] == "card" else "") + q["label"], min=m,
                below=sum(b["played"] * b["n"] for b in low) / sum(b["n"] for b in low), wins=q.get("below"), cards=q.get("cards"))


def find(data: dict | None) -> list[dict]:
    """[{card_id, name, trait, label, min, below, wins, cards}]: at most one limit per card.  `below` = share of the decks below the minimum that play the card.
    One the text names holds unless the wins contradict it, any other only when the wins prove it (docs/play_limits/RULE_GENERAL.md)."""
    out = []
    for r in (data or {}).get("rows", []) + (data or {}).get("others", []):
        opt = options(r)
        if opt and opt[0][2]:
            hold = opt if wrong(opt[0][0].get("below")) < GOES else []
        else:
            hold = sorted((o for o in opt if proven(o[0].get("below")) >= SURE), key=lambda o: -proven(o[0]["below"]))
        out += [_limit(r, q, m) for q, m, _ in hold[:1]]
    return out


def to_check(rows: list[dict]) -> list[dict]:
    """What a person should look at, widest difference first: [the card's row with that one reason and `note`]."""
    out = []
    for r in rows:
        for q, m, named in options(r):
            w = q.get("below")
            if named and wrong(w) < 0.5 or q["kind"] == "card":
                continue
            wins = "wins agree" if proven(w) >= SURE else "wins disagree" if w is not None and w[0] > w[1] else "wins unclear"
            why = "named in the text" if named else "only concluded from the text" if q.get("inferred") else "no reason seen in the text"
            out.append(dict({k: v for k, v in r.items() if k not in ("hints", "why")}, lock=False, reasons=[q], min=m, note=f"{why}; {wins}"))
    return sorted(out, key=lambda r: (r["reasons"][0]["played_few"] - r["reasons"][0]["played_many"], r["name"]))


@dataclass
class Limits:
    """The limits of a set over a model's card ids."""
    cards: np.ndarray                   # (K,) card ids
    need: np.ndarray                    # (K,) minimum
    lands: np.ndarray                   # (K,) bool: counts different lands, else the cards of `support`
    support: np.ndarray                 # (K, n_cards) float 0/1, nonland cards, without the card itself
    is_land: np.ndarray                 # (n_cards,) bool
    rows: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.at = {int(c): k for k, c in enumerate(self.cards)}

    def __len__(self) -> int:
        return len(self.cards)

    def count(self, k: int, deck: dict[int, int]) -> int:
        """How many of what card k goes with the deck has, counted as the page counts it."""
        if self.lands[k]:
            return sum(1 for i, n in deck.items() if n > 0 and self.is_land[i])
        c, s, oth = int(self.cards[k]), 0.0, 0
        for i, n in deck.items():
            if i != c and not self.is_land[i]:
                oth += n
                s += n * self.support[k, i]
        return int(np.rint(s / max(oth, 1) * PR.OTHERS))

    def broken(self, deck: dict[int, int], exempt=()) -> list[tuple[int, int, int]]:
        """[(card id, count, minimum)] of the cards of `deck` below their minimum."""
        out = []
        for c in deck:
            k = self.at.get(c)
            if k is not None and deck[c] > 0 and c not in exempt:
                n = self.count(k, deck)
                if n < self.need[k]:
                    out.append((c, n, int(self.need[k])))
        return out

    def text(self, c: int, n: int) -> str:
        """In words why card c is out of place in a deck with `n` of what it goes with."""
        r = self.rows[self.at[c]]
        return f"{r['name']}. Most players leave it out of a deck like this: they play it with {r['min']} or more {r['label']}, and this one has {n or 'none'}."


def limits(data: dict | None, cards: pl.DataFrame) -> Limits | None:
    """The set's limits over the card table `cards` (matched by name: a rebuilt corpus may number the cards differently), None without any."""
    rows = find(data)
    if not rows:
        return None
    cards = cards.sort("card_id")
    n = int(cards["card_id"].max()) + 1
    ids = {m: int(i) for i, m in zip(cards["card_id"], cards["name"])}
    tr = PR.read_traits(cards, n)
    col = {t: j for j, t in enumerate(tr.names)}
    rows = [dict(r, card_id=ids[r["name"]]) for r in rows if r["name"] in ids and (r["trait"] in col or r["cards"])]
    if not rows:
        return None
    is_land = np.zeros(n, bool)
    is_land[cards["card_id"].to_numpy()] = cards["is_land"].to_numpy()
    S = np.array([np.isin(np.arange(n), [ids[m] for m in r["cards"] if m in ids]) if r["cards"] else tr.member[:, col[r["trait"]]] for r in rows], dtype=float)
    return Limits(np.array([r["card_id"] for r in rows]), np.array([r["min"] for r in rows]), np.array([r["trait"] == PR.LANDS[0] for r in rows]), S, is_land, rows)


def for_model(model) -> Limits | None:
    """The limits of a loaded model's set, read once per state of the page's file; None while "When to play it" has not been worked out."""
    from sealed_lab import when_to_play

    sc = getattr(model, "set_code", None)
    if not sc:
        return None
    try:
        stamp = when_to_play.cache_path(sc).stat().st_mtime_ns
    except OSError:
        return None
    hit = getattr(model, "_play_limits", None)
    if hit is None or hit[0] != stamp:
        try:
            hit = (stamp, limits(when_to_play.cached(sc), model.cards))
        except Exception:  # noqa: BLE001 - the builder works without them
            log.warning("the limits of %s could not be read", sc, exc_info=True)
            hit = (stamp, None)
        model._play_limits = hit
    return hit[1]


def notes(model, deck: dict[int, int]) -> list[str]:
    """A line for every card of `deck` below its minimum."""
    lim = for_model(model)
    return [lim.text(c, n) for c, n, _ in lim.broken(deck)] if lim is not None else []


def ensure(set_code: str, progress=None, cancel: threading.Event | None = None) -> None:
    """Work "When to play it" out before a set's first build when nobody has yet (up to about a minute, once per calculation)."""
    from sealed_lab import when_to_play
    from sealed_lab.types import Cancelled

    if when_to_play.cached(set_code) is not None:
        return
    if progress is not None:
        progress(0.0, "Reading which decks play each card (only the first time)")
    try:
        when_to_play.when_to_play(set_code, cancel=cancel)
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - the builder works without them
        log.warning("which decks play each card of %s could not be worked out", set_code, exc_info=True)
