"""The best decks of other pools: what the 0-100 score of a deck is compared with, next to the decks players registered.

Players' decks are a weak yardstick for a deck the app built: the best build of an ordinary pool already beats about 95% of them, so
such decks all scored 90 or more. This module takes real pools of the set, builds the best deck of each with the app's own builder and
keeps, per format, their strength and their average card value ("card quality"), and the same two numbers of decks players registered.
Strength is `SetModel.safe_logit`: every spell at the low end of its range, as the builder ranks decks. `SetModel` reads the file when it
loads (see `score_parts`).

Stored per set as `sets/<SET>/model/best_decks.json` with a stamp of the model and of the builder's own settings. No local paths, no
players' ids. A set without the file (a pick-file set, or not computed yet) keeps the score of before: the share of players' decks beaten.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import zlib
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import polars as pl

from sealed_lab import config

log = logging.getLogger(__name__)

FILE = "best_decks.json"
VERSION = 1
N_POOLS = 60                     # pools built per format
CHUNK = 3                        # pools per worker task (progress and cancelling stay prompt)
N_PLAYERS = 1200                 # players' decks measured per format
DECK_CHUNK = 100
SEED = "best-decks"
POOL_CARDS = (80, 100)           # a whole Sealed pool
DRAFT_CARDS = (38, 50)           # a whole draft
PP = 24.75                       # logit -> points of win rate
WORKING_NOTE = "Comparing with the best decks of other pools..."

_BUSY: dict[str, threading.Lock] = {}
_LOCK = threading.Lock()


# ---------------------------------------------------------------- pure parts
def rank(values: np.ndarray, x: float) -> float:
    """Share (0..100, mid-rank) of the sorted `values` below `x`, read off a smooth curve through them (60 decks would jump in steps of 1.7)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2 or v[-1] <= v[0]:
        return 100.0 * float((v < x).sum() + 0.5 * (v == x).sum()) / max(n, 1)
    h = 1.06 * min(float(v.std(ddof=1)), float(np.subtract(*np.percentile(v, [75, 25])) / 1.34) or float(v.std(ddof=1))) * n ** -0.2
    from scipy.special import ndtr

    return float(100.0 * ndtr((x - v) / h).mean())


def rank_many(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`rank` of many numbers (read off 400 points of its curve)."""
    v = np.asarray(values, dtype=float)
    pad = 4.0 * float(v.std()) + 1e-6
    grid = np.linspace(v[0] - pad, v[-1] + pad, 400)
    return np.interp(np.asarray(x, dtype=float), grid, [rank(v, g) for g in grid])


def card_quality(ids, copies, beta, is_land) -> float:
    """Average value of the nonland cards of a deck, in points of game win rate per card."""
    ids, copies = np.asarray(ids, dtype=int), np.asarray(copies, dtype=float)
    s = ~np.asarray(is_land, dtype=bool)[ids]
    n = float(copies[s].sum())
    return PP * float(copies[s] @ np.asarray(beta, dtype=float)[ids[s]]) / n if n else 0.0


def pick(ids: Sequence[str], n: int = N_POOLS) -> list[str]:
    """`n` events, the same ones every time and in every process."""
    return sorted(ids, key=lambda d: (zlib.crc32(f"{SEED}{d}".encode()), d))[:n]


# ---------------------------------------------------------------- stamp and file
def stamp(set_code: str) -> str | None:
    """Model + builder settings; None when the set has no model with games."""
    from sealed_lab import deck_help
    from sealed_lab.model import artifact

    ms = deck_help._model_stamp(set_code)
    return None if ms is None else f"{VERSION}|{N_POOLS}|{artifact.CAUTION}|{ms[0]}"


def read(model_dir: Path, set_code: str) -> dict:
    """{fmt: dict(best=q sorted, quality=..., players=...)} when the file fits the model, else {}."""
    try:
        d = json.loads((Path(model_dir) / FILE).read_text(encoding="utf-8"))
        if d.get("stamp") != stamp(set_code):
            return {}
        return {f: {k: np.asarray(v[k], dtype=float) for k in ("best", "quality", "players", "players_quality")} for f, v in d["formats"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def available(set_code: str) -> bool:
    sc = set_code.upper()
    return bool(read(config.model_dir(sc), sc))


def needs_compute(set_code: str) -> bool:
    sc = set_code.upper()
    return stamp(sc) is not None and all((config.corpus_dir(sc) / f"{t}.parquet").exists() for t in ("games", "pools", "deck_cards")) and not read(config.model_dir(sc), sc)


# ---------------------------------------------------------------- computation
def _events(fmt: str) -> pl.Expr:
    if config.is_draft_format(fmt):
        return pl.col("event") == config.DRAFT_FORMAT_EVENT[fmt]
    return pl.col("fmt") == fmt


def _chunk(task: dict) -> tuple[str, str, list[tuple[float, float]]]:
    """(format, kind, [(strength, card quality)]) of the best deck of every pool, or of every player's deck, of the task."""
    from sealed_lab.deck import builder

    m, fmt, out = builder.load_model(task["set"]), task["fmt"], []
    for cards in task["cards"]:
        try:
            if task["kind"] == "best":
                d = builder.build(m, cards, fmt, n_decks=1, families=False).decks[0]
                cards = {int(c.card_id): int(c.count) for c in d.cards if c.card_id is not None}
            out.append((float(m.safe_logit(cards, fmt)), m.quality(cards, fmt)[0]))
        except Exception:  # noqa: BLE001 - an odd pool (too few playables) has no best deck
            log.debug("one %s deck of %s could not be measured", task["kind"], task["set"], exc_info=True)
    return fmt, task["kind"], out


def _by_id(path: Path, key: str, want: list) -> dict:
    out: dict = {}
    for k, c, n in pl.scan_parquet(path).filter(pl.col(key).is_in(want)).select(key, "card_id", "n").collect().iter_rows():
        out.setdefault(k, {})[int(c)] = int(n)
    return out


def compute(set_code: str, n_jobs: int | None = None, progress: Callable[[float, str], None] | None = None, cancel: threading.Event | None = None) -> dict | None:
    """Build the best deck of `N_POOLS` real pools per format; the finished file's content, or None when the set has no such data."""
    from sealed_lab.deck import builder
    from sealed_lab.model import glm

    sc = set_code.upper()
    st, cd = stamp(sc), config.corpus_dir(sc)
    if st is None or not all((cd / f"{t}.parquet").exists() for t in ("games", "pools", "deck_cards")):
        return None
    m = builder.load_model(sc)
    games = pl.read_parquet(cd / "games.parquet", columns=["draft_id", "event", "fmt", "deck_key"])
    sizes = pl.scan_parquet(cd / "pools.parquet").group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum().alias("size")).collect()
    chosen, theirs = {}, {}
    for f in m.formats:
        lo, hi = DRAFT_CARDS if config.is_draft_format(f) else POOL_CARDS
        g = games.filter(_events(f))
        chosen[f] = pick(g.select("draft_id").unique().join(sizes.filter(pl.col("size").is_between(lo, hi)), on="draft_id")["draft_id"].to_list())
        theirs[f] = pick(g["deck_key"].drop_nulls().unique().to_list(), N_PLAYERS)
    pools = _by_id(cd / "pools.parquet", "draft_id", sorted({d for v in chosen.values() for d in v}))
    decks = _by_id(cd / "deck_cards.parquet", "deck_key", sorted({d for v in theirs.values() for d in v}))
    tasks = [dict(set=sc, fmt=f, kind=kind, cards=[src[d] for d in v[i:i + step] if d in src])
             for kind, src, by, step in (("best", pools, chosen, CHUNK), ("players", decks, theirs, DECK_CHUNK)) for f, v in by.items()
             for i in range(0, len(v), step)]
    got: dict = {}
    for f, kind, r in glm.run_parallel(_chunk, tasks, max(1, n_jobs or min(os.cpu_count() or 1, 6)), cancel=cancel, progress=progress, label="Best decks of other pools"):
        got.setdefault((f, kind), []).extend(r)
    out = {}
    for f in m.formats:
        a, b = np.array(got.get((f, "best"), [])), np.array(got.get((f, "players"), []))
        if len(a) < 20 or len(b) < 100:                             # too few pools or decks of this format to compare with
            continue
        grid = np.linspace(0, 1, 201)
        out[f] = dict(best=sorted(a[:, 0].round(4).tolist()), quality=sorted(a[:, 1].round(4).tolist()),
                      players=np.quantile(b[:, 0], grid).round(4).tolist(), players_quality=np.quantile(b[:, 1], grid).round(4).tolist())
    return dict(stamp=st, formats=out)


def _write(dest: Path, data: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / (FILE + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(dest / FILE)


def ensure(set_code: str, *, refresh: bool = False, n_jobs: int | None = None, progress: Callable[[float, str], None] | None = None,
           cancel: threading.Event | None = None, write_dir: Path | None = None, use_calc_lock: bool = True) -> bool:
    """Compute the set's file when it is missing or belongs to another model.  True when a valid file is there afterwards; False for a set
    that has none (pick files only).  `write_dir`: the bundle tool's folder, the app home then stays untouched.  Raises `SetBusy` while the
    set is being calculated."""
    from sealed_lab import api
    from sealed_lab.ingest import registry
    from sealed_lab.types import SetBusy

    sc = set_code.upper()
    home = config.model_dir(sc)
    with _LOCK:
        busy = _BUSY.setdefault(sc, threading.Lock())
    with busy:
        if not refresh and read(home, sc):
            if write_dir is not None and Path(write_dir) != home:
                _write(Path(write_dir), json.loads((home / FILE).read_text(encoding="utf-8")))
            return True
        if write_dir is not None:
            data = compute(sc, n_jobs, progress, cancel)
            if data is not None:
                _write(Path(write_dir), data)
            return data is not None
        if use_calc_lock and sc in api.calculating_sets():
            raise SetBusy(f"{sc} is being calculated right now")
        with registry.calc_lock(sc) if use_calc_lock else contextlib.nullcontext():
            data = compute(sc, n_jobs, progress, cancel)
            if data is None or data["stamp"] != stamp(sc):          # (no data, or the model changed meanwhile)
                return False
            _write(home, data)
        return True
