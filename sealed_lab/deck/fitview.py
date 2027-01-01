"""Why a card fits a deck or not, in words a player can check: how often players with such a deck play the card, the cards of the deck it goes
with, and the nearest decks real players registered with their records.  Information for every format; what it changes in the estimate is
`deck_fit` and only for drafted decks."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from sealed_lab import config, deck_fit
from sealed_lab.model import structure

log = logging.getLogger(__name__)

PP = 24.75                       # logit -> points of win rate
RARE, OFTEN = 0.35, 0.65         # played by fewer / by more of the players who could: worth a word
SHIFT = 0.05                     # ... and the deck must have something to do with it
N_NEAR = 5
MIN_SHARED = 8                   # fewer shared spells is no similar deck


@dataclass
class FitRow:
    card: int
    in_deck: bool
    chance: float                # share of the players with such a deck, and the card in the pool, who play it
    usual: float                 # the same in these colors, whatever the rest of the deck
    pp: float | None             # points of win rate the rest of the deck adds to the card (drafted decks only)
    good: list[int] = field(default_factory=list)      # cards of the deck it goes with, the strongest first
    bad: list[int] = field(default_factory=list)


@dataclass
class NearDeck:
    shared: int                  # different spells in common
    spells: int                  # different spells of this deck
    colors: str
    event: str                   # as a person reads it ("Premier Draft")
    wins: int
    losses: int
    missing: list[int]           # its spells that this deck does not have


@dataclass
class FitView:
    status: str                  # "ok" or "off"
    message: str = ""
    rows: dict[int, FitRow] = field(default_factory=dict)
    near: list[NearDeck] = field(default_factory=list)
    counted: bool = False        # the estimate uses it (drafted decks)

    def doubtful(self) -> list[FitRow]:
        """Cards of the deck that most players leave out of such a deck."""
        return sorted((r for r in self.rows.values() if r.in_deck and r.chance < RARE and r.chance < r.usual - SHIFT), key=lambda r: r.chance)

    def missing(self) -> list[FitRow]:
        """Sideboard cards that most players would play in such a deck."""
        return sorted((r for r in self.rows.values() if not r.in_deck and r.chance > OFTEN and r.chance > r.usual + SHIFT), key=lambda r: -r.chance)

    def best(self, n: int = 3) -> list[FitRow]:
        """Cards of the deck that gain most from the rest of it."""
        return sorted((r for r in self.rows.values() if r.in_deck and r.chance - r.usual > SHIFT), key=lambda r: r.usual - r.chance)[:n]


def view(model, deck: dict[int, int], pool: dict[int, int] | None, fmt: str) -> FitView:
    ft = deck_fit.for_model(model)
    if ft is None or ft.rate is None:
        return FitView("off", "Not known for this set yet: it is worked out from the set's drafts when a deck is built."
                       if not deck_fit.ready(model.set_code) else "This set has too few drafts to say which cards go together.")
    ca, cf = model.card_arrays, model.copies(deck)
    main, splash, _ = structure.deck_colors(deck, ca)
    m = sum(1 << "WUBRG".index(c) for c in main)
    ok = m | sum(1 << "WUBRG".index(c) for c in splash)
    need = (np.asarray(ca.pips) > 0) @ (1 << np.arange(5))
    ids = sorted({int(c) for c in [*deck, *(pool or {})] if 0 <= int(c) < ca.n and ft.spell[int(c)] and (cf[int(c)] > 0 or not need[int(c)] & ~ok)})
    counted = config.is_draft_format(fmt) and model.fit(fmt) is not None
    fit, speed = ft.cards(cf)
    chance = ft.chance(cf)
    out = FitView("ok", counted=counted)
    for c in ids:
        usual = float(ft.rate[c, m])
        if not ft.known[c] or not usual > 0:
            continue
        part = ft.partners(c, cf)
        big = max((abs(v) for _, v in part), default=0.0)
        out.rows[c] = FitRow(card=c, in_deck=cf[c] > 0, chance=float(np.clip(usual + chance[c], 0.01, 0.99)), usual=usual, pp=PP * float(fit[c] + speed[c]) if counted else None,
                             good=[i for i, v in part[:3] if v > 0.3 * big and v > 0], bad=[i for i, v in part[::-1][:3] if v < -0.3 * big and v < 0])
    try:
        out.near = nearest(model, deck, fmt)
    except Exception:  # noqa: BLE001 - the rest of the view stands without it
        log.warning("the nearest real decks could not be read", exc_info=True)
    return out


# ---------------------------------------------------------------- the nearest real decks
def _index(model, side: str):
    """(deck x card matrix, one row per deck: colors, event, wins, losses) of the set's real decks of one side, kept on the model."""
    import scipy.sparse as sp

    from sealed_lab.deck.explain import _corpus_to_model_ids

    cd = config.corpus_dir(model.set_code)
    key = (cd / "games.parquet").stat().st_mtime_ns
    memo = model.__dict__.setdefault("_near_decks", {})
    hit = memo.get(side)
    if hit is not None and hit[0] == key:
        return hit[1]
    evs = [e for e in deck_fit.EVENTS if ("Draft" in e) == (side == "draft")]
    g = (pl.scan_parquet(cd / "games.parquet").filter(pl.col("event").is_in(evs)).group_by("draft_id", "deck_key")
         .agg(pl.col("event").first(), pl.col("main_colors").first(), pl.col("won").cast(pl.Int32).sum().alias("wins"), pl.len().alias("games")).collect())
    g = (g.with_columns(pl.col("wins").sum().over("draft_id").alias("w"), pl.col("games").sum().over("draft_id").alias("n"))
         .sort("draft_id", "games", "deck_key", descending=[False, True, False]).group_by("draft_id", maintain_order=True).first().with_row_index("row"))
    dc = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id"]).join(g.select("deck_key", "row"), on="deck_key")
    cid, row = dc["card_id"].to_numpy().astype(np.int64), dc["row"].to_numpy()
    remap = _corpus_to_model_ids(model, cd)
    if remap is not None:
        cid = np.where(cid < len(remap), remap[np.minimum(cid, len(remap) - 1)], -1)
    ok = cid >= 0
    ok &= ~np.asarray(model.card_arrays.is_land, bool)[np.maximum(cid, 0)]
    D = sp.csr_matrix((np.ones(int(ok.sum()), np.float32), (row[ok], cid[ok])), shape=(g.height, model.card_arrays.n))
    D.data[:] = 1.0
    got = (D, dict(colors=g["main_colors"].fill_null("").to_list(), event=g["event"].to_list(), wins=g["w"].to_numpy(), losses=(g["n"] - g["w"]).to_numpy()))
    memo[side] = (key, got)
    return got


def nearest(model, deck: dict[int, int], fmt: str, n: int = N_NEAR) -> list[NearDeck]:
    """The decks of other players (one per event) that share most different spells with this one."""
    if not (config.corpus_dir(model.set_code) / "games.parquet").exists():
        return []
    from sealed_lab.deck_search import event_label

    D, info = _index(model, "draft" if config.is_draft_format(fmt) else "sealed")
    p = ((model.copies(deck) > 0) & ~np.asarray(model.card_arrays.is_land, bool)).astype(np.float32)
    s = D @ p
    top = np.argsort(-s, kind="stable")[:n]
    return [NearDeck(shared=int(s[i]), spells=int(p.sum()), colors=info["colors"][i], event=event_label(info["event"][i]), wins=int(info["wins"][i]), losses=int(info["losses"][i]),
                     missing=[int(c) for c in D[i].indices if not p[c]]) for i in top if s[i] >= MIN_SHARED]
