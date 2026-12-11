"""Sealed vs Draft: how each card does when it is in hand in Sealed games next to how it does in Draft games.

Purely descriptive, from each format's OWN corpus games (the model is not used; the model's Sealed values are pulled toward Draft by
the prior, so they cannot show a real difference).  Pairs: "bo1" = Sealed Bo1 (`fmt == "bo1"`) vs Premier Draft; "bo3" = Sealed Bo3
(`fmt == "bo3"`) vs Traditional Draft.  The Arena Direct / Qualifier games (`bo1x`) and Contender Draft are not used.

Per side (Sealed and Draft separately), as the "Cards by color pair" chart (`pair_cards`): games with a main color; each game's
expected win probability from skill, play/draw and both mulligan counts (`pair_cards._expected`, fitted on that side only);
residual r = won - expected; in-hand card-games (opening + drawn > 0, non-basic) with the splash ones dropped (a card whose colors are
not all among the game's main colors); baseline per main-colors key b = mean r of that key's card-games, rr = r - b.  A card's value d
is its mean rr; its variance is cluster-robust by draft_id.  Cards need MIN_GAMES in-hand games in BOTH formats.

diff = d_sealed - d_draft, v = se2_sealed + se2_draft.  Hundreds of cards are compared at once, so the spread of real differences is
estimated from all of them: tau2 = max(0, var(diff) - mean(v)).  The likely real difference is the shrunken one, ds = diff * tau2 /
(tau2 + v), with posterior sd sqrt(tau2 * v / (tau2 + v)); certainty = Phi(|ds| / sd), the chance the card really is better in the
format it points to (exactly 0.5 when tau2 == 0: luck alone explains the differences).  "Clear" is certainty >= 95%.  The raw count of
cards that look 95% different on their own (n_raw95) is returned next to what luck alone gives (expected_raw95), for the headline.

Cached per set and pair at `sets/<SET>/cache/format_compare_<pair>.json`, keyed on the corpus manifest's built_at and `VERSION`.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import polars as pl

from sealed_lab import config
from sealed_lab import pair_cards as PC

log = logging.getLogger(__name__)

VERSION = 3
PAIRS: dict[str, tuple[str, str]] = {"bo1": ("bo1", "PremierDraft"), "bo3": ("bo3", "TradDraft")}
MIN_GAMES = 200
CLEAR_AT = 0.95
PP = 100.0
NOTE = ("Observed in 17Lands games: how a card's games went when it was in hand, compared with the same players' usual results with "
        "decks of the same colors, adjusted for skill, play/draw and mulligans. Sealed and Draft values come from separate games. "
        "'Likely difference' and 'Certainty' take into account that hundreds of cards are compared at once, so luck alone cannot make "
        "a card look different. The model, the Deck Builder and the pick advice do not use these figures.")
HEAD_NONE = ("With this much data, the differences between Sealed and Draft are no bigger than luck would produce: no card clearly plays "
             "differently. A card's value against the other cards of its colors carries over from Draft to Sealed.")


def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def cache_path(set_code: str, pair: str) -> Path:
    return config.cache_dir(set_code) / f"format_compare_{pair}.json"


def _signature(set_code: str, pair: str) -> str:
    try:
        man = json.loads((config.corpus_dir(set_code) / "manifest.json").read_text(encoding="utf-8"))
        built = str(man.get("built_at") or "")
    except (OSError, ValueError):
        built = ""
    return json.dumps([VERSION, set_code.upper(), pair, built])


def _unavailable(sc: str, pair: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, reason=reason, set_code=sc, pair=pair, formats=list(PAIRS.get(pair, ("", ""))), note=NOTE,
                headline="", n_cards=0, n_clear=0, rows=[])


def _side(g: pl.DataFrame, hands: pl.LazyFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """Per card: n (in-hand games), d (mean adjusted residual), se2 (cluster-robust variance of d) and wr (raw in-hand win rate)."""
    g = g.with_columns(pair=pl.col("main_colors").fill_null("").map_elements(PC._pair_key, return_dtype=pl.String)).filter(pl.col("pair") != "")
    empty = pl.DataFrame(schema=dict(card_id=pl.Int64, n=pl.UInt32, d=pl.Float64, se2=pl.Float64, wr=pl.Float64))
    if g.height < 2:
        return empty
    r = g["won"].cast(pl.Float64).to_numpy() - PC._expected(g)
    g = g.select("game_key", "draft_id", "pair", "won").with_columns(r=pl.Series(r))
    h = (hands.filter((pl.col("opening").cast(pl.Int16) + pl.col("drawn").cast(pl.Int16)) > 0)
         .select("game_key", "card_id").unique().join(g.lazy(), on="game_key").collect())
    h = h.join(meta, on="card_id").filter(~pl.col("is_basic"))
    h = PC._splash_flag(h).filter(~pl.col("splash"))
    if h.height == 0:
        return empty
    base = h.group_by("pair").agg(b=pl.col("r").mean())
    h = h.join(base, on="pair").with_columns(rr=pl.col("r") - pl.col("b"), w=pl.col("won").cast(pl.Float64))
    cards = h.group_by("card_id").agg(n=pl.len(), d=pl.col("rr").mean(), wr=pl.col("w").mean())
    cl = (h.join(cards.select("card_id", "d"), on="card_id").with_columns(c=pl.col("rr") - pl.col("d"))
          .group_by("card_id", "draft_id").agg(s=pl.col("c").sum())
          .group_by("card_id").agg(k=pl.len(), ss=(pl.col("s") ** 2).sum()))
    out = cards.join(cl, on="card_id").with_columns(
        se2=pl.max_horizontal(pl.col("ss") / pl.col("n") ** 2 * pl.when(pl.col("k") > 1).then(pl.col("k") / (pl.col("k") - 1)).otherwise(1.0),
                              0.25 / pl.col("n") ** 2))
    return out.select("card_id", "n", "d", "se2", "wr")


def compute(games: pl.DataFrame, hands: pl.LazyFrame | pl.DataFrame, cards: pl.DataFrame, pair: str, set_code: str = "") -> dict:
    """The page's data from corpus tables (`games` with fmt, event, game_key, draft_id, main_colors, won, skill, on_play and the
    mulligan columns; `hands`: game_key, card_id, opening, drawn; `cards`)."""
    fs, ev = PAIRS[pair]
    gs = games.filter(pl.col("fmt") == fs)
    gd = games.filter((pl.col("fmt") == "draft") & (pl.col("event") == ev))
    if gs.height == 0 or gd.height == 0:
        why = ""
        if gs.height == 0:
            from sealed_lab.ingest.corpus import no_sealed_reason

            why = no_sealed_reason(set_code, fs) if set_code else ""
        return _unavailable(set_code, pair, why or f"{set_code} has no {'Sealed' if gs.height == 0 else 'Draft'} games for this comparison.")
    hl = hands.lazy() if isinstance(hands, pl.DataFrame) else hands
    meta = PC._meta(cards)
    s, d = _side(gs, hl, meta), _side(gd, hl, meta)
    j = (s.join(d, on="card_id", suffix="_d").filter((pl.col("n") >= MIN_GAMES) & (pl.col("n_d") >= MIN_GAMES))
         .join(meta.select("card_id", "name", "rarity", "colors"), on="card_id").sort("card_id"))
    n = j.height
    if n == 0:
        return _unavailable(set_code, pair, f"No card has {MIN_GAMES} in-hand games in both formats.")
    diff = (j["d"] - j["d_d"]).to_numpy()
    v = (j["se2"] + j["se2_d"]).to_numpy()
    tau2 = max(0.0, float(np.var(diff, ddof=1)) - float(v.mean())) if n >= 2 else 0.0
    if tau2 > 0:
        ds = diff * tau2 / (tau2 + v)
        sd = np.sqrt(tau2 * v / (tau2 + v))
        cert = np.array([phi(abs(a) / b) for a, b in zip(ds, sd)])
    else:
        ds, sd, cert = np.zeros(n), np.zeros(n), np.full(n, 0.5)
    raw95 = int(sum(phi(abs(a) / math.sqrt(b)) >= CLEAR_AT for a, b in zip(diff, v)))
    n_clear = int((cert >= CLEAR_AT).sum()) if tau2 > 0 else 0
    exp95 = int(round(0.10 * n))
    tau = math.sqrt(tau2) * PP
    if tau2 == 0:
        head = HEAD_NONE + f" {raw95} cards look 95% different on their own, about the {exp95} that luck alone gives when {n} cards are compared."
    else:
        which = ("no single card clearly differs" if n_clear == 0 else "1 card clearly differs" if n_clear == 1
                 else f"{n_clear} cards clearly differ")
        head = (f"Small real differences exist: a typical card plays about ±{tau:.1f} points differently in Sealed than in Draft. "
                f"With this much data, {which}; for the others the data cannot say which format is better."
                f" ({raw95} cards look 95% different on their own, about the {exp95} that luck alone gives when {n} cards are compared.)")
    rows = []
    for i, r in enumerate(j.iter_rows(named=True)):
        rows.append(dict(card_id=int(r["card_id"]), name=r["name"], rarity=r["rarity"], colors=r["colors"] or "",
                         sealed=round(r["d"] * PP, 2), sealed_se=round(math.sqrt(r["se2"]) * PP, 2), draft_se=round(math.sqrt(r["se2_d"]) * PP, 2),
                         likely_sd=round(float(sd[i]) * PP, 2) if tau2 > 0 else 0.0, draft=round(r["d_d"] * PP, 2), wr_sealed=round(r["wr"] * PP, 2),
                         wr_draft=round(r["wr_d"] * PP, 2), n_sealed=int(r["n"]), n_draft=int(r["n_d"]), diff=round(float(diff[i]) * PP, 2),
                         likely=round(float(ds[i]) * PP, 2), certainty=float(cert[i]), clear=bool(tau2 > 0 and cert[i] >= CLEAR_AT)))
    rows.sort(key=lambda x: (-abs(x["likely"]), -abs(x["diff"]), x["name"]))
    return dict(version=VERSION, available=True, reason="", set_code=set_code, pair=pair, formats=[fs, ev], note=NOTE, headline=head,
                n_cards=n, n_clear=n_clear, tau=round(tau, 3), sd_diff=round(float(np.std(diff, ddof=1)) * PP, 3) if n >= 2 else 0.0,
                rms_se=round(math.sqrt(float(v.mean())) * PP, 3), n_raw95=raw95, expected_raw95=exp95, rows=rows)


def compare(set_code: str, pair: str = "bo1", refresh: bool = False) -> dict:
    """The Sealed-vs-Draft table of a set and pair ("bo1" | "bo3") as a JSON-serialisable dict (`available=False` + `reason` when the
    set has no such games).  Cached under the corpus build time + `VERSION`."""
    sc = set_code.upper()
    if pair not in PAIRS:
        raise ValueError(f"pair must be one of {tuple(PAIRS)}")
    cdir = config.corpus_dir(sc)
    need = [cdir / f"{t}.parquet" for t in ("games", "hands", "cards")]
    if not all(p.exists() for p in need):
        return _unavailable(sc, pair, f"{sc} needs game data: this comparison is made from games, and the set has only pick files so far.")
    sig = _signature(sc, pair)
    p = cache_path(sc, pair)
    if not refresh:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("signature") == sig:
                return d
        except (OSError, ValueError):
            pass
    games = pl.read_parquet(need[0], columns=["game_key", "draft_id", "fmt", "event", "main_colors", "on_play", "num_mulligans",
                                              "opp_num_mulligans", "won", "skill"])
    out = compute(games, pl.scan_parquet(need[1]), pl.read_parquet(need[2]), pair, sc)
    out["signature"] = sig
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        log.info("format comparison cache for %s %s could not be written", sc, pair, exc_info=True)
    return out
