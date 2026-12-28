"""How long the games of a deck last, and what playing first is worth to it.  Information only: no score, value or card choice uses it.

Every card gets a number: how many turns longer or shorter a game lasts with one more copy of it in the deck (ridge regression of the game
length on the copies, all Sealed and Draft games of the set, with the queue and who started taken out).  A deck's sum says how fast it is.
The deck list explains only 2 to 6% of the length of one game: it describes the deck, it does not predict a game.

Playing first is worth more to a fast deck.  First games only, where the starter is drawn by lot: the win rate on the play minus on the
draw, as a straight line of the deck's speed.  Both the line and the size of the speed differences are measured on games whose event did
not take part in the card numbers they use (two halves of the events, each judged by the other's).

Stored per set as `sets/<SET>/model/deck_speed.json` with a stamp of the model; a few seconds of work.  No local paths, no players' ids.
Idea: https://github.com/Pyroraptor/MTG-Win-Pred (deck list against game length, one set); the method and the code are our own.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np
import polars as pl

from sealed_lab import config

log = logging.getLogger(__name__)

FILE = "deck_speed.json"
VERSION = 1
RIDGE = 300.0                    # games' worth of "no effect" on every card's number
MIN_GAMES = 3000                 # of a format, to say anything about it
MAX_SE_PP = 3.0                  # what playing first is worth is only said when it is known better than this
LABELS = ("Fast", "Medium-speed", "Slow")          # thirds of the format's games
_LOCK = threading.Lock()


def stamp(set_code: str) -> str | None:
    from sealed_lab import deck_help

    ms = deck_help._model_stamp(set_code)
    return None if ms is None else f"{VERSION}|{ms[0]}"


def read(model_dir: Path, set_code: str) -> dict:
    """The file's content with arrays when it fits the model, else {}."""
    try:
        d = json.loads((Path(model_dir) / FILE).read_text(encoding="utf-8"))
        if d.get("stamp") != stamp(set_code):
            return {}
        return dict(cards=np.asarray(d["cards"], dtype=float), formats=dict(d["formats"]))
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _corpus(sc: str) -> Path:
    return config.corpus_dir(sc)


def needs_compute(set_code: str) -> bool:
    sc = set_code.upper()
    return stamp(sc) is not None and all((_corpus(sc) / f"{t}.parquet").exists() for t in ("games", "deck_cards")) and not read(config.model_dir(sc), sc)


def of_deck(data: dict, deck: dict[int, int], fmt: str) -> dict | None:
    """What the panel shows for `deck`: label, turns, average turns of the format, and what playing first is worth (points, 95% range) or None."""
    fs = data.get("formats") or {}
    f = fs.get("bo1" if fmt == config.COMPETITIVE_FMT else fmt)          # (Arena Direct games last as long as the Sealed queue's: within 0.25 turns)
    if not f:
        return None
    w = data["cards"]
    x = float(sum(n * w[i] for i, n in deck.items() if n > 0 and 0 <= i < len(w)))
    lo, hi = f["range"]
    x = min(max(x, lo), hi)                                          # beyond the format's own decks nothing was measured
    k = 0 if x < f["thirds"][0] else 1 if x < f["thirds"][1] else 2
    out = dict(label=LABELS[k], turns=f["turns"] + x - f["centre"], average=f["turns"], first=None)
    p = f.get("first")
    if p:
        d = x - p["centre"]
        se = float(np.sqrt(max(p["var"][0] + 2 * d * p["var"][1] + d * d * p["var"][2], 0.0)))
        if se <= MAX_SE_PP:
            v = p["at_centre"] + d * p["per_turn"]
            out["first"] = (v, v - 1.96 * se, v + 1.96 * se)
    return out


def _fit(X, y: np.ndarray, n_ctx: int) -> np.ndarray:
    A = np.asarray((X.T @ X).todense(), dtype=float)
    pen = np.full(len(A), RIDGE)
    pen[:n_ctx] = 1e-3
    return np.linalg.solve(A + np.diag(pen), np.asarray(X.T @ y).ravel())


def _first_line(x: np.ndarray, play: np.ndarray, won: np.ndarray, draft: np.ndarray, event: np.ndarray) -> dict[bool, dict]:
    """Win rate gained by playing first (points) as a line of the speed: one slope, a level each for Sealed and Draft."""
    groups = [g for g in (False, True) if (draft == g).sum() >= MIN_GAMES]
    if not groups:
        return {}
    keep = np.isin(draft, groups)
    x, play, won, draft, event = x[keep], play[keep].astype(float), won[keep].astype(float) * 100.0, draft[keep], event[keep]
    centre = {g: float(x[draft == g].mean()) for g in groups}
    d = x - np.where(draft, centre.get(True, 0.0), centre.get(False, 0.0))
    G = [(draft == g).astype(float) for g in groups]
    M = np.column_stack([*G, d, *(g * play for g in G), d * play])
    inv = np.linalg.pinv(M.T @ M)
    b = inv @ (M.T @ won)
    _, e = np.unique(event, return_inverse=True)
    r = (won - M @ b)[:, None] * M
    S = np.column_stack([np.bincount(e, r[:, j]) for j in range(M.shape[1])])
    V = inv @ (S.T @ S) @ inv                                        # games of one event belong together
    k, s = len(groups), 2 * len(groups) + 1
    return {g: dict(at_centre=float(b[k + 1 + i]), per_turn=float(b[s]), centre=centre[g],
                    var=[float(V[k + 1 + i, k + 1 + i]), float(V[k + 1 + i, s]), float(V[s, s])]) for i, g in enumerate(groups)}


def compute(set_code: str, cancel: threading.Event | None = None) -> dict | None:
    """The file's content, or None when the set has no games to measure."""
    import scipy.sparse as sp

    from sealed_lab.types import Cancelled

    sc = set_code.upper()
    st, cd = stamp(sc), _corpus(sc)
    if st is None or not all((cd / f"{t}.parquet").exists() for t in ("games", "deck_cards", "cards")):
        return None
    g = pl.read_parquet(cd / "games.parquet", columns=["draft_id", "event", "fmt", "deck_key", "game_number", "on_play", "num_turns", "won"]).drop_nulls()
    g = g.filter(pl.col("num_turns") > 0)
    if g.height < MIN_GAMES:
        return None
    n_cards = int(pl.scan_parquet(cd / "cards.parquet").select(pl.col("card_id").max()).collect().item()) + 1
    keys = g.select(pl.col("deck_key").unique().sort()).with_row_index("row")
    dc = pl.read_parquet(cd / "deck_cards.parquet").join(keys, on="deck_key").filter(pl.col("card_id").is_between(0, n_cards - 1))
    D = sp.csr_matrix((dc["n"].to_numpy().astype(float), (dc["row"].to_numpy(), dc["card_id"].to_numpy())), shape=(keys.height, n_cards))
    g = g.join(keys, on="deck_key", maintain_order="left")
    row, y = g["row"].to_numpy(), g["num_turns"].to_numpy().astype(float)
    play, event = g["on_play"].to_numpy().astype(bool), g["draft_id"].to_numpy()
    events = g["event"].unique().sort().to_list()
    C = sp.csr_matrix(np.column_stack([*(g["event"].to_numpy() == e for e in events), play]).astype(float))
    X, nc = sp.hstack([C, D[row]]).tocsr(), C.shape[1]
    half = (g["draft_id"].hash(seed=11) % 2).to_numpy().astype(bool)
    other = np.zeros(len(y))                                          # each game's deck, by the card numbers of the other half of the events
    rest = np.zeros(len(y))
    for h in (False, True):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        b = _fit(X[half != h], y[half != h], nc)
        other[half == h] = np.asarray(D[row[half == h]] @ b[nc:]).ravel()
        rest[half == h] = y[half == h] - np.asarray(C[half == h] @ b[:nc]).ravel()
    ox, oy = other - other.mean(), rest - rest.mean()
    scale = float(np.clip((ox @ oy) / max(ox @ ox, 1e-9), 0.0, 1.2))  # how much of the difference holds on games that were not used
    cards = scale * _fit(X, y, nc)[nc:]
    x, other = np.asarray(D @ cards).ravel()[row], scale * other
    fmts = {f: ((g["event"] == config.DRAFT_FORMAT_EVENT[f]) if config.is_draft_format(f) else (g["fmt"] == f) & g["event"].str.contains("Sealed")).to_numpy()
            for f in ("bo1", "bo3", *config.DRAFT_FORMAT_EVENT)}
    draft = ~g["event"].str.contains("Sealed").to_numpy()
    one = (g["game_number"] == 1).to_numpy()                          # the first game of a match: who starts is drawn by lot
    first = _first_line(other[one], play[one], g["won"].to_numpy()[one], draft[one], event[one])
    out = {}
    for f, k in fmts.items():
        if k.sum() < MIN_GAMES:
            continue
        q = np.quantile(x[k], [0.01, 1 / 3, 2 / 3, 0.99])
        out[f] = dict(turns=float(y[k].mean()), centre=float(x[k].mean()), thirds=[float(q[1]), float(q[2])], range=[float(q[0]), float(q[3])],
                      first=first.get(config.is_draft_format(f)))
    return dict(stamp=st, scale=round(scale, 3), cards=[round(float(v), 5) for v in cards], formats=out)


def ensure(set_code: str, *, refresh: bool = False, cancel: threading.Event | None = None, write_dir: Path | None = None) -> bool:
    """Compute the set's file when it is missing or belongs to another model; `write_dir`: the bundle tool's folder, the app home stays untouched."""
    sc = set_code.upper()
    home = config.model_dir(sc)
    with _LOCK:
        if not refresh and read(home, sc):
            data = json.loads((home / FILE).read_text(encoding="utf-8"))
            if write_dir is None or Path(write_dir) == home:
                return True
        else:
            data = compute(sc, cancel)
        if data is None or (write_dir is None and data["stamp"] != stamp(sc)):
            return False
        dest = Path(write_dir) if write_dir is not None else home
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / (FILE + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(dest / FILE)
        return True
