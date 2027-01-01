"""The best deck of every color pair of one pool, side by side (the Deck Builder's "All color pairs").

Each pair is built like the Build button with those two colors pressed (`builder.build_ids(colors=...)`), so a pair shown here and the same
pair built by hand are the same deck.  No splash and no third color: the builder's own best deck may be another one."""
from __future__ import annotations

import itertools
import threading
from collections.abc import Callable
from dataclasses import dataclass

from sealed_lab.types import DeckEval

from . import builder

PAIRS = tuple("".join(p) for p in itertools.combinations(builder.COLORS, 2))


@dataclass
class PairRow:
    colors: str
    playable: int                    # nonland cards of the pool the two colors can play
    deck: DeckEval | None = None     # its best deck, None when there is none (`note` says why)
    note: str = ""
    p_best: float | None = None      # share of the model's refits in which it is the best of the pairs (set when all are done)


def deck_ids(ev: DeckEval) -> dict[int, int]:
    return {c.card_id: c.count for c in ev.cards if c.card_id is not None}


def compare(set_code: str, pool: dict[int, int], fmt: str, progress: Callable[[float, str], None] | None = None,
            cancel: threading.Event | None = None, locked: dict[int, int] | None = None, excluded: set[int] | None = None,
            on_row: Callable[[PairRow], None] | None = None, n_jobs: int | None = None) -> list[PairRow]:
    """One `PairRow` per color pair, highest win rate first.  The pairs with the most playable cards are built first, and `on_row` gets
    every row as soon as it is done.  Raises `Cancelled`."""
    model = builder.load_model(set_code)
    left = set(excluded or ())
    usable = {i: n for i, n in pool.items() if i not in left}
    rows = [PairRow(p, builder.count_playables(model, usable, p)) for p in PAIRS]
    rows.sort(key=lambda r: -r.playable)
    ca = model.card_arrays
    for k, r in enumerate(rows):
        words = "-".join(builder.COLOR_WORDS[c] for c in r.colors)

        def prog(f: float, _msg: str, k: int = k, words: str = words) -> None:
            if progress:
                progress((k + min(f, 1.0)) / len(rows), f"{words} ({k + 1} of {len(rows)})")

        prog(0.0, "")
        off = [i for i in locked or () if 0 <= i < ca.n and not builder.playable_with(model, [i], r.colors)[0]]
        if off:
            r.note = "cannot play a locked card"
        elif r.playable < builder.MIN_CASTABLE:
            r.note = "too few cards"
        else:
            res = builder.build_ids(set_code, pool, fmt, n_decks=1, progress=prog, cancel=cancel, locked=locked, excluded=excluded,
                                    families=True, colors=r.colors, n_jobs=n_jobs)
            r.deck = res.decks[0]
        builder._check(cancel)
        if on_row:
            on_row(r)
    done = [r for r in rows if r.deck is not None]
    if done:
        for r, p in zip(done, builder.p_best_from_draws(model, [deck_ids(r.deck) for r in done], fmt)):
            r.p_best = p
    return ordered(rows)


def ordered(rows: list[PairRow]) -> list[PairRow]:
    """Highest win rate first, the pairs without a deck last."""
    return sorted(rows, key=lambda r: (r.deck is None, -(r.deck.game_wr if r.deck else 0.0), -r.playable))
