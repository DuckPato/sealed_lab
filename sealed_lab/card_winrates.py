"""Plain win rates per card, overall and by deck colors, as 17Lands shows them (Live pick's pictures and chart).  Purely descriptive.

  - Games: Premier Draft for Best of 1, Traditional Draft for Best of 3, from the set's public 17Lands game files.
  - A card's win rate is 17Lands' "games in hand" win rate: every copy in the opening hand or drawn later counts once, and the rate is
    the share of those that were won.  Nothing is adjusted: good players, good decks and a card's own color pair all raise it.
  - Rows: "All" (every deck) and one per deck colors.  "RG" is a Red-Green deck without a splash, "RG+" one with a splash, "URG" a deck
    with three main colors.  `base` is the win rate of all decks of those colors.
  - A set with only 17Lands pick files has no drawn cards: its figures count a card in every game of a rebuilt deck that plays it
    (`measure` "in deck").

17lands.com shows more games than its public files hold, so its figures differ a little from these.
Cached per set and format in `sets/<SET>/cache/card_winrates_<fmt>.json`, keyed on the corpus build time.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import polars as pl

from sealed_lab import config
from sealed_lab import pair_cards as PC

log = logging.getLogger(__name__)

VERSION = 1
EVENT = {"bo1": "PremierDraft", "bo3": "TradDraft"}
EVENT_LABEL = {"PremierDraft": "Premier Draft", "TradDraft": "Traditional Draft"}
MIN_ROW_GAMES = 50            # card x colors rows with fewer counted cards are left out of the file
FEW_GAMES = 500               # below this a win rate is marked "few games" (17Lands leaves such cards out of its table)
ORDER_PRIOR = 200             # ordering by win rate pulls a card toward the average as if it had this many average games more


def _key(main: str | None, splash: str | None) -> str:
    """'WG', 'WG+' (with a splash), 'URG' ...: the deck's main colors in WUBRG order."""
    m = PC._pair_key(main or "")
    return (m or "C") + ("+" if splash and m else "")


def _unavailable(sc: str, fmt: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, set_code=sc, fmt=fmt, reason=reason, colors={}, cards={})


def summarise(h: pl.DataFrame, decks: pl.DataFrame, fmt: str, set_code: str, measure: str) -> dict:
    """`h`: one row per (card, game or run) with card_id, key, n (counted cards) and w (of those, won).  `decks`: key, games, wins."""
    tot = h.select(pl.col("w").sum() / pl.col("n").sum()).item()
    g_all, w_all = int(decks["games"].sum()), float(decks["wins"].sum())
    rows = h.group_by("card_id", "key").agg(pl.col("n").sum(), pl.col("w").sum())
    cards: dict[str, dict] = {}
    for r in rows.group_by("card_id").agg(pl.col("n").sum(), pl.col("w").sum()).iter_rows(named=True):
        if r["n"]:
            cards[str(int(r["card_id"]))] = dict(n=int(r["n"]), wr=round(100 * r["w"] / r["n"], 2), rows=[])
    for r in rows.filter(pl.col("n") >= MIN_ROW_GAMES).sort("n", "key", descending=[True, False]).iter_rows(named=True):
        cards[str(int(r["card_id"]))]["rows"].append(dict(key=r["key"], n=int(r["n"]), wr=round(100 * r["w"] / r["n"], 2)))
    colors = {r["key"]: dict(games=int(r["games"]), wr=round(100 * r["wins"] / r["games"], 2))
              for r in decks.sort("games", descending=True).iter_rows(named=True) if r["games"]}
    return dict(version=VERSION, available=True, set_code=set_code, fmt=fmt, event=EVENT[fmt], measure=measure, games=g_all,
                deck_wr=round(100 * w_all / g_all, 2), card_wr=round(100 * tot, 2), colors=colors, cards=cards)


def compute(games: pl.DataFrame, hands: pl.LazyFrame | pl.DataFrame, cards: pl.DataFrame, fmt: str, set_code: str = "") -> dict:
    """From corpus tables: `games` (game_key, event, main_colors, splash_colors, won), `hands` (game_key, card_id, opening, drawn)."""
    g = games.filter((pl.col("event") == EVENT[fmt]) & pl.col("won").is_not_null())
    if g.height == 0:
        return _unavailable(set_code, fmt, f"No {EVENT_LABEL[EVENT[fmt]]} games in this set's files.")
    cols = g.select("main_colors", "splash_colors").unique()
    cols = cols.with_columns(key=pl.Series([_key(m, s) for m, s in cols.iter_rows()], dtype=pl.String))
    g = (g.join(cols, on=["main_colors", "splash_colors"], nulls_equal=True)
         .select("game_key", "key", won=pl.col("won").cast(pl.Float64)))
    hl = hands.lazy() if isinstance(hands, pl.DataFrame) else hands
    basics = cards.filter(pl.col("is_basic").fill_null(False))["card_id"].to_list()
    h = (hl.with_columns(n=pl.col("opening").cast(pl.Int64) + pl.col("drawn").cast(pl.Int64))
         .filter((pl.col("n") > 0) & ~pl.col("card_id").is_in(basics))
         .join(g.lazy(), on="game_key")
         .group_by("card_id", "key").agg(pl.col("n").sum(), w=(pl.col("n") * pl.col("won")).sum()).collect())
    if h.height == 0:
        return _unavailable(set_code, fmt, "No drawn-card data for these games.")
    decks = g.group_by("key").agg(games=pl.len(), wins=pl.col("won").sum())
    return summarise(h, decks, fmt, set_code, "drawn")


def compute_runs(runs: pl.DataFrame, deck_cards: pl.DataFrame, cards: pl.DataFrame, set_code: str = "") -> dict:
    """From a pick-file set's rebuilt runs (`pair_cards.compute_runs` has the same inputs): Premier Draft, in deck."""
    r = runs.with_columns(games=(pl.col("wins") + pl.col("losses")).cast(pl.Int64), wins=pl.col("wins").cast(pl.Float64)).filter(pl.col("games") > 0)
    if r.height == 0:
        return _unavailable(set_code, "bo1", "No finished runs in the pick data.")
    sp = r["splash_colors"].to_list() if "splash_colors" in r.columns else [None] * r.height
    r = r.with_columns(key=pl.Series([_key(m, s) for m, s in zip(r["main_colors"].to_list(), sp)], dtype=pl.String))
    basics = cards.filter(pl.col("is_basic").fill_null(False))["card_id"].to_list()
    h = (deck_cards.filter((pl.col("n") > 0) & ~pl.col("card_id").is_in(basics)).select("deck_key", "card_id").unique()
         .join(r.select("deck_key", "key", "games", "wins"), on="deck_key")
         .select("card_id", "key", n="games", w="wins"))
    if h.height == 0:
        return _unavailable(set_code, "bo1", "No deck lists in the pick data.")
    return summarise(h, r.group_by("key").agg(pl.col("games").sum(), pl.col("wins").sum()), "bo1", set_code, "in deck")


def order_rate(rec: dict | None, average: float) -> float | None:
    """The win rate used to ORDER cards: pulled toward the set's average so a card with few games cannot lead by luck."""
    if not rec or not rec.get("n"):
        return None
    return (rec["wr"] * rec["n"] + average * ORDER_PRIOR) / (rec["n"] + ORDER_PRIOR)


def row_for(rec: dict | None, key: str) -> dict | None:
    """The card's row for the deck colors `key`, or None."""
    return next((r for r in (rec or {}).get("rows", []) if r["key"] == key), None)


def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"card_winrates_{fmt}.json"


def card_winrates(set_code: str, fmt: str = "bo1", *, refresh: bool = False, write_dir: Path | None = None) -> dict:
    """Win rates of every card of `set_code` in the draft queue of `fmt` ("bo1" Premier Draft, "bo3" Traditional Draft)."""
    sc = set_code.upper()
    if fmt not in EVENT:
        raise ValueError(f"format must be one of {tuple(EVENT)}")
    cpath = (Path(write_dir) / f"card_winrates_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    need = [config.corpus_dir(sc) / f"{t}.parquet" for t in ("games", "hands", "cards")]
    picks = None
    if all(p.exists() for p in need):
        sig = json.dumps([VERSION, PC._signature(sc, fmt)])
    else:
        picks = PC._pick_tables(sc)
        if picks is None:
            return _unavailable(sc, fmt, f"{sc} has no game data on this computer.")
        if fmt != "bo1":
            return _unavailable(sc, fmt, f"{sc} has only Premier Draft pick files so far.")
        sig = json.dumps([VERSION, sc, "picks", picks[1]])
    if not refresh:
        hit = PC._read_cache(cpath, sig)
        if hit is not None:
            return hit
    if picks is None:
        games = pl.read_parquet(need[0], columns=["game_key", "event", "main_colors", "splash_colors", "won"])
        res = compute(games, pl.scan_parquet(need[1]), pl.read_parquet(need[2]), fmt, sc)
    else:
        mdir = picks[0]
        res = compute_runs(pl.read_parquet(mdir / "pick_decks.parquet"), pl.read_parquet(mdir / "pick_deck_cards.parquet"),
                           pl.read_parquet(mdir / "cards.parquet"), sc)
    res["signature"] = sig
    try:
        PC._write_cache(cpath, res)
    except OSError as e:                      # a read-only home still gets its answer
        log.warning("card_winrates: cache not written (%s)", e)
    return res
