"""How each card does in each color pair (the Format Explorer's "Cards by color pair" chart).  Purely descriptive.

For one set and format, from the corpus games of decks with exactly two main colors:
  - A card counts in a game when it was in the opening hand or drawn ("in hand", as 17Lands' GIH).
  - Skill adjustment: one logistic fit of the game result on the pilot's skill, play/draw and both players' mulligans gives each
    game an expected result; a game's residual is result - expected.  A card's raw effect in a pair is the mean residual of its
    in-hand games minus the pair's baseline (the mean residual over the in-hand games of every card of the pair's colors), so it
    says how the card's games went compared with the same players' usual results in that pair.
  - Shrinkage: effects are pulled toward 0 by tau^2 / (tau^2 + se^2) (tau: the spread of real effects, estimated from the
    well-sampled cards of the format), so a card with few games cannot land in a corner by luck.  The standard errors count
    the games of one event (draft_id) as related: one deck's run is not that many independent games.
  - y = the shrunk effect in the pair ("vs the pair's average"); x = the shrunk effect minus the card's games-weighted mean shrunk
    effect over the pairs whose colors it fits ("vs the card's own average": positive = better here than elsewhere).
  - A card outside the pair's colors is a splash there (its row is kept apart from the pair's baseline).
  - Spread ("how specialized"): over the pairs whose colors the card fits (at least TAU_MIN_GAMES games each; fewer let luck top the list), the spread of its
    real effects with the luck taken out (DerSimonian-Laird: the scatter of the raw effects beyond what their standard errors
    explain).  0 = it does the same in every pair; a card that fits one pair only (gold) has none.

The builder and the model do not use these figures.  Live pick's default order uses the plain win rate (`wr`) of the Draft rows once the
drafter's colors are clear (`live_pick.pair_rates_from`), not the effects.  Cached per set and format in
`sets/<SET>/cache/pair_cards_<fmt>.json`, keyed on the corpus build time.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from sealed_lab import config

log = logging.getLogger(__name__)

VERSION = 3
FORMATS = ("draft", "bo1", "bo3", config.EXTRA_SEALED_FMT)       # (the last one: Arena Direct / Qualifier Sealed games, shown here only)
PAIRS = ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG")
MIN_ROW_GAMES = 30            # card x pair rows with fewer in-hand games are left out of the file
TAU_MIN_GAMES = 300           # cards with at least this many in-hand games in a pair estimate the spread tau
TAU_MIN_ROWS = 20             # ... when there are this many such rows; otherwise TAU_FALLBACK_GAMES
TAU_FALLBACK_GAMES = 100
TAU_FLOOR = 0.002             # tau is at least 0.2 points (the shrinkage stays defined)
THIN_TAU = 0.01               # below 1 point the format's games cannot tell the cards apart: the chart says so
THIN_TAU_DECK = 0.005         # in-deck effects (pick files) are about half as wide as in-hand ones (FRA, SOS: sd 1.5 vs 3.0 points,
                              # correlation 0.9 on real decks), so their threshold is half
PP = 100.0
NOTE = ("Observed in 17Lands games, adjusted for the players' skill, play/draw and mulligans; cards with few games are pulled "
        "toward 0.  Describes the data: the model and the Deck Builder do not use these figures.  (Live pick orders cards by their plain win "
        "rate in your colors, not by these.)")
NOTE_PICKS = ("From 17Lands pick files (game files are not out yet): each Premier Draft run's deck is rebuilt from its picks, and a "
              "card counts in every game of a run whose deck plays it (in the deck, not drawn).  Adjusted for the players' skill; "
              "cards with few games are pulled toward 0.  Describes the data: the model, the Deck Builder and the pick advice do not "
              "use these figures.")


def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"pair_cards_{fmt}.json"


def _signature(set_code: str, fmt: str) -> str:
    try:
        man = json.loads((config.corpus_dir(set_code) / "manifest.json").read_text(encoding="utf-8"))
        built = str(man.get("built_at") or "")
    except (OSError, ValueError):
        built = ""
    return json.dumps([VERSION, set_code.upper(), fmt, built])


def _read_cache(path: Path, sig: str) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("signature") == sig else None


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _pair_key(colors: str) -> str:
    """Main colors in WUBRG order ('UW' -> 'WU')."""
    return "".join(c for c in "WUBRG" if c in (colors or ""))


def _expected(g: pl.DataFrame) -> np.ndarray:
    """P(win) of each game from skill, play/draw and mulligans (logistic regression, a tiny ridge for stability)."""
    X = np.column_stack([
        np.ones(g.height),
        g["skill"].fill_null(0.0).cast(pl.Float64).to_numpy(),
        g["on_play"].fill_null(False).cast(pl.Float64).to_numpy(),
        g["num_mulligans"].fill_null(0).cast(pl.Float64).to_numpy(),
        g["opp_num_mulligans"].fill_null(0).cast(pl.Float64).to_numpy(),
    ])
    y = g["won"].cast(pl.Float64).to_numpy()
    b = np.zeros(X.shape[1])
    ridge = 1e-6 * np.eye(X.shape[1])
    for _ in range(25):
        p = expit(X @ b)
        w = p * (1.0 - p)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + ridge, X.T @ (y - p))
        b += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return expit(X @ b)


def _tau2(d: np.ndarray, se2: np.ndarray) -> float:
    """Between-card variance of the real effects (method of moments), at least TAU_FLOOR^2."""
    if d.size < 2:
        return TAU_FLOOR ** 2
    return max(TAU_FLOOR ** 2, float(np.var(d, ddof=1)) - float(np.mean(se2)))


def card_spread(d: np.ndarray, se2: np.ndarray) -> float:
    """Between-pair variance of one card's real effects (DerSimonian-Laird; 0 when the scatter is all luck).  Needs 2+ pairs."""
    w = 1.0 / se2
    mean = float(np.sum(w * d) / np.sum(w))
    q = float(np.sum(w * (d - mean) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    return max(0.0, (q - (d.size - 1)) / c) if c > 0 else 0.0


def _unavailable(sc: str, fmt: str, reason: str) -> dict:
    return dict(version=VERSION, available=False, set_code=sc, fmt=fmt, reason=reason, note=NOTE, pairs=[], cards=[])


def _splash_flag(h: pl.DataFrame) -> pl.DataFrame:
    return h.with_columns(splash=pl.col("colors").str.split("").list.eval(pl.element().filter(pl.element() != ""))
                          .list.set_difference(pl.col("pair").str.split("")).list.len() > 0)


def _summarise(h: pl.DataFrame, pair_games: pl.DataFrame, meta: pl.DataFrame, fmt: str, set_code: str, n_games: int,
               source: str) -> dict:
    """Shared tail of both sources.  `h`: one row per (card, game or run) with card_id, pair, splash, draft_id (the cluster), n (games),
    wins and r (sum of result - expected over those games).  `pair_games`: pair, games, wr."""
    base = (h.filter(~pl.col("splash")).group_by("pair")
            .agg(base_r=pl.col("r").sum() / pl.col("n").sum(), gih_wr=pl.col("wins").sum() / pl.col("n").sum()))
    keys = ["card_id", "pair", "splash"]
    rows = (h.group_by(keys)
            .agg(n=pl.col("n").sum(), wins=pl.col("wins").sum(), rs=pl.col("r").sum())
            .with_columns(wr=pl.col("wins") / pl.col("n"), rm=pl.col("rs") / pl.col("n"))
            .join(base.select("pair", "base_r"), on="pair")
            .with_columns(d=pl.col("rm") - pl.col("base_r")))
    # cluster-robust variance of the mean residual: sum over events of (sum of the event's centred residuals)^2 / n^2
    clus = (h.join(rows.select(*keys, "rm"), on=keys)
            .group_by(*keys, "draft_id").agg(s=(pl.col("r") - pl.col("n") * pl.col("rm")).sum())
            .group_by(keys).agg(ss=(pl.col("s") ** 2).sum(), k=pl.len()))
    rows = (rows.join(clus, on=keys)
            .with_columns(se2=(pl.col("ss") / pl.col("n") ** 2 * (pl.col("k") / (pl.col("k") - 1).clip(lower_bound=1)))
                          .clip(lower_bound=0.25 / pl.col("n") ** 2)))

    fit = rows.filter(~pl.col("splash") & (pl.col("n") >= TAU_MIN_GAMES))
    if fit.height < TAU_MIN_ROWS:
        fit = rows.filter(~pl.col("splash") & (pl.col("n") >= TAU_FALLBACK_GAMES))
    tau2 = _tau2(fit["d"].to_numpy(), fit["se2"].to_numpy())
    rows = rows.with_columns(ds=pl.col("d") * tau2 / (tau2 + pl.col("se2")))
    home = (rows.filter(~pl.col("splash"))
            .group_by("card_id")
            .agg(n_all=pl.col("n").sum(),
                 wr_all=(pl.col("wr") * pl.col("n")).sum() / pl.col("n").sum(),
                 eff_avg=(pl.col("ds") * pl.col("n")).sum() / pl.col("n").sum()))
    rows = rows.join(home, on="card_id", how="left").filter(pl.col("n") >= MIN_ROW_GAMES)

    by_card: dict[int, list[dict]] = {}
    for r in rows.sort("card_id", "pair").iter_rows(named=True):
        x = None if r["eff_avg"] is None else PP * (r["ds"] - r["eff_avg"])
        by_card.setdefault(int(r["card_id"]), []).append(dict(
            pair=r["pair"], splash=bool(r["splash"]), n=int(r["n"]), wr=round(PP * r["wr"], 2),
            eff=round(PP * r["ds"], 2), eff_raw=round(PP * r["d"], 2), se=round(PP * math.sqrt(r["se2"]), 2),
            x=None if x is None else round(x, 2)))
    home_of = {int(r["card_id"]): r for r in home.iter_rows(named=True)}
    spread: dict[int, tuple[float | None, int]] = {}
    for g in rows.filter(~pl.col("splash") & (pl.col("n") >= TAU_MIN_GAMES)).partition_by("card_id"):
        k = g.height
        sp = PP * math.sqrt(card_spread(g["d"].to_numpy(), g["se2"].to_numpy())) if k >= 2 else None
        spread[int(g["card_id"][0])] = (None if sp is None else round(sp, 2), k)
    known = sorted(v for v, _ in spread.values() if v is not None)
    q = (lambda f: known[min(len(known) - 1, int(f * len(known)))] if known else None)
    out_cards = []
    for r in meta.filter(pl.col("card_id").is_in(list(by_card))).sort("name").iter_rows(named=True):
        cid = int(r["card_id"])
        hm = home_of.get(cid)
        out_cards.append(dict(
            card_id=cid, name=r["name"], rarity=(r["rarity"] or "").lower(), colors=r["colors"],
            n_all=int(hm["n_all"]) if hm else 0, wr_all=round(PP * hm["wr_all"], 2) if hm else None,
            eff_avg=round(PP * hm["eff_avg"], 2) if hm else None,
            spread=spread.get(cid, (None, 0))[0], spread_pairs=spread.get(cid, (None, 0))[1], rows=by_card[cid]))
    pg = {r["pair"]: r for r in pair_games.iter_rows(named=True)}
    out_pairs = []
    for r in base.iter_rows(named=True):
        out_pairs.append(dict(key=r["pair"], games=int(pg[r["pair"]]["games"]), wr=round(PP * pg[r["pair"]]["wr"], 2),
                              gih_wr=round(PP * r["gih_wr"], 2)))
    out_pairs.sort(key=lambda d: PAIRS.index(d["key"]))
    return dict(version=VERSION, available=True, set_code=set_code, fmt=fmt, source=source,
                measure="in hand" if source == "games" else "in deck", note=NOTE if source == "games" else NOTE_PICKS,
                n_games=int(n_games), tau=round(PP * math.sqrt(tau2), 2), thin=bool(tau2 < (THIN_TAU if source == "games" else THIN_TAU_DECK) ** 2),
                min_row_games=MIN_ROW_GAMES, spread_q=dict(q50=q(0.5), q75=q(0.75), q90=q(0.9)) if known else None,
                pairs=out_pairs, cards=out_cards)


def _meta(cards: pl.DataFrame) -> pl.DataFrame:
    return cards.select("card_id", "name", "rarity", pl.col("colors").fill_null(""), pl.col("is_basic").fill_null(False))


def compute(games: pl.DataFrame, hands: pl.LazyFrame | pl.DataFrame, cards: pl.DataFrame, fmt: str,
            set_code: str = "") -> dict:
    """The chart's data from corpus tables (`games` of every format; `hands`: game_key, card_id, opening, drawn; `cards`)."""
    g = games.filter(pl.col("fmt") == fmt).with_columns(pair=pl.col("main_colors").fill_null("").map_elements(_pair_key, return_dtype=pl.String))
    g = g.filter(pl.col("pair").is_in(PAIRS))
    if g.height == 0:
        why = ""
        if set_code and fmt in ("bo1", "bo3") and not (games["fmt"] == fmt).any():
            from sealed_lab.ingest.corpus import no_sealed_reason

            why = no_sealed_reason(set_code, fmt)                       # (a themed Sealed event left out: say which)
        return _unavailable(set_code, fmt, why or "No games of two-color decks in this format.")
    p = _expected(g)
    y = g["won"].cast(pl.Float64).to_numpy()
    g = g.select("game_key", "draft_id", "pair", "won").with_columns(r=pl.Series(y - p))

    hl = hands.lazy() if isinstance(hands, pl.DataFrame) else hands
    h = (hl.filter((pl.col("opening").cast(pl.Int16) + pl.col("drawn").cast(pl.Int16)) > 0)
         .select("game_key", "card_id").unique()
         .join(g.lazy(), on="game_key").collect())
    meta = _meta(cards)
    h = h.join(meta, on="card_id").filter(~pl.col("is_basic"))
    if h.height == 0:
        return _unavailable(set_code, fmt, "No in-hand card data for this format.")
    h = _splash_flag(h).with_columns(n=pl.lit(1, pl.Int64), wins=pl.col("won").cast(pl.Float64))
    pair_games = g.group_by("pair").agg(games=pl.len(), wr=pl.col("won").cast(pl.Float64).mean())
    return _summarise(h, pair_games, meta, fmt, set_code, g.height, "games")


def _expected_runs(runs: pl.DataFrame) -> np.ndarray:
    """P(win a game) of each run from its pilot's skill (binomial logistic regression on the run's wins and losses)."""
    X = np.column_stack([np.ones(runs.height), runs["skill"].fill_null(0.0).cast(pl.Float64).to_numpy()])
    w = runs["wins"].cast(pl.Float64).to_numpy()
    n = w + runs["losses"].cast(pl.Float64).to_numpy()
    b = np.zeros(2)
    for _ in range(25):
        p = expit(X @ b)
        step = np.linalg.solve(X.T @ (X * (n * p * (1 - p))[:, None]) + 1e-6 * np.eye(2), X.T @ (w - n * p))
        b += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return expit(X @ b)


def compute_runs(runs: pl.DataFrame, deck_cards: pl.DataFrame, cards: pl.DataFrame, set_code: str = "") -> dict:
    """The chart's data from a pick-file set's rebuilt runs (`runs`: draft_id, skill, wins, losses, deck_key, main_colors;
    `deck_cards`: deck_key, card_id, n).  A card counts in every game of a run whose rebuilt deck plays it ("in deck")."""
    r = (runs.with_columns(pair=pl.col("main_colors").fill_null("").map_elements(_pair_key, return_dtype=pl.String),
                           n=(pl.col("wins") + pl.col("losses")).cast(pl.Int64))
         .filter(pl.col("pair").is_in(PAIRS) & (pl.col("n") > 0)))
    if r.height == 0:
        return _unavailable(set_code, "draft", "No two-color decks in the pick data.")
    p = _expected_runs(r)
    r = r.with_columns(wins=pl.col("wins").cast(pl.Float64), r=pl.Series(r["wins"].cast(pl.Float64).to_numpy() - r["n"].to_numpy() * p))
    meta = _meta(cards)
    h = (deck_cards.filter(pl.col("n") > 0).select("deck_key", "card_id").unique()
         .join(r.select("deck_key", "draft_id", "pair", "n", "wins", "r"), on="deck_key")
         .join(meta, on="card_id").filter(~pl.col("is_basic")))
    if h.height == 0:
        return _unavailable(set_code, "draft", "No deck lists in the pick data.")
    h = _splash_flag(h)
    pair_games = r.group_by("pair").agg(games=pl.col("n").sum(), wr=pl.col("wins").sum() / pl.col("n").sum())
    return _summarise(h, pair_games, meta, "draft", set_code, int(r["n"].sum()), "picks")


def _pick_tables(sc: str) -> tuple[Path, str] | None:
    """(model folder, stamp) of a pick-file set's rebuilt-deck tables, making them when missing; None when there are none."""
    from sealed_lab import provisional

    if not provisional.is_provisional(sc):
        return None
    if provisional.pick_decks_stamp(sc) is None and not provisional.ensure_pick_decks(sc):
        return None
    stamp = provisional.pick_decks_stamp(sc)
    return (config.model_dir(sc), stamp) if stamp else None


def pair_cards(set_code: str, fmt: str = "draft", *, refresh: bool = False, write_dir: Path | None = None) -> dict:
    """The chart's data for `(set_code, fmt)`, from the cache when its data has not changed since it was written.  A set with game
    data uses its games; a set with only 17Lands pick files (game files not out yet) uses its rebuilt Premier Draft runs (Draft only)."""
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    cpath = (Path(write_dir) / f"pair_cards_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    cdir = config.corpus_dir(sc)
    need = [cdir / f"{t}.parquet" for t in ("games", "hands", "cards")]
    if all(p.exists() for p in need):
        sig = _signature(sc, fmt)
        if not refresh:
            hit = _read_cache(cpath, sig)
            if hit is not None:
                return dict(hit, note=NOTE)              # (a file written by an older version has the older words)
        games = pl.read_parquet(need[0], columns=["game_key", "draft_id", "fmt", "main_colors", "on_play", "num_mulligans",
                                                  "opp_num_mulligans", "won", "skill"])
        res = compute(games, pl.scan_parquet(need[1]), pl.read_parquet(need[2]), fmt, sc)
    else:
        picks = _pick_tables(sc)
        if picks is None:
            return _unavailable(sc, fmt, f"{sc} has no game data on this computer.")
        if fmt != "draft":
            return _unavailable(sc, fmt, f"{sc} has only 17Lands pick files so far (Premier Draft): Sealed numbers come with its game "
                                         "files.  Choose Draft.")
        mdir, stamp = picks
        sig = json.dumps([VERSION, sc, fmt, "picks", stamp])
        if not refresh:
            hit = _read_cache(cpath, sig)
            if hit is not None:
                return hit
        res = compute_runs(pl.read_parquet(mdir / "pick_decks.parquet"), pl.read_parquet(mdir / "pick_deck_cards.parquet"),
                           pl.read_parquet(mdir / "cards.parquet"), sc)
    res["signature"] = sig
    try:
        _write_cache(cpath, res)
    except OSError as e:                      # a read-only home still gets its answer
        log.warning("pair_cards: cache not written (%s)", e)
    return res
