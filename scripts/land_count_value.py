"""A card value that rises with the number of different lands: the test of docs/land_count_value/RULE.md (the spec; do not change the rule here).

    python scripts/land_count_value.py run SET OUT      one set (reads the corpus under SEALED_LAB_HOME, writes OUT/SET.json and .npz)
    python scripts/land_count_value.py report OUT       the lines of the rule, OUT/result.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_themes as DT  # noqa: E402

DT.SETS = ("TRK", "FRA", "SOS")
KIND = "different lands"
_base = DT.base_design
_find = None                             # the app's own themes.find, once it is replaced below


def kinds(d: dict) -> np.ndarray:
    """Number of different land cards of every deck."""
    ca = d["cards"]
    land = np.zeros(d["N"].shape[1], bool)
    land[ca["card_id"].to_numpy()] = ca["is_land"].to_numpy()
    return np.asarray((d["N"][:, np.flatnonzero(land)] > 0).sum(1)).ravel().astype(float)


def find(cards) -> dict:
    """The cards whose own text counts different lands, in the form of `themes.find`."""
    from sealed_lab import play_reasons as PR, themes

    cards = cards.sort("card_id")
    now, themes.find = themes.find, _find or themes.find          # (read_traits itself asks for the kinds of cards)
    try:
        tr = PR.read_traits(cards, int(cards["card_id"].max()) + 1)
    finally:
        themes.find = now
    j = tr.names.index(PR.LANDS[0])
    pay = [(int(r["card_id"]), KIND, r["oracle_text"] or "") for r in cards.iter_rows(named=True)
           if not r["is_land"] and tr.text[r["card_id"], j] and not tr.inferred[r["card_id"], j]]
    return dict(payoffs=pay, members={KIND: set()})


def base_design(d: dict):
    X, prec, first = _base(d)
    k = kinds(d)
    z = ((k - k.mean()) / max(k.std(), 1e-9))[d["row"]]
    return sp.hstack([sp.csr_matrix(np.column_stack([z, z ** 2])), X], format="csr"), np.concatenate([np.full(2, 1 / 3.0 ** 2), prec]), first + 2


def theme_columns(d, pairs, members, train, check=True):
    N, s = d["N"], kinds(d)
    gw = np.bincount(d["row"][train], minlength=N.shape[0]).astype(float)
    Z, keep, ms, sds = [], [], [], []
    for i, (c, _) in enumerate(pairs):
        nc = np.asarray(N[:, c].todense()).ravel()
        w = gw * (nc > 0)
        if w.sum() < DT.MIN_GAMES:
            continue
        m = float(w @ s / w.sum())
        sd = float(np.sqrt(w @ (s - m) ** 2 / w.sum()))
        if sd < DT.MIN_SD:
            continue
        Z.append(nc * (s - m) / DT.UNIT)
        keep.append(i)
        ms.append(m)
        sds.append(sd)
    return (np.column_stack(Z) if Z else np.zeros((N.shape[0], 0))), keep, np.array(ms), np.array(sds)


def report(out: Path) -> None:
    DT.report(out)
    r = json.loads((out / "result.json").read_text(encoding="utf-8"))
    for side in ("draft", "sealed"):
        x = r[side]
        x["ok"]["line4"] = all(x["per_set"].get(s, 0) > 0 for s in ("TRK", "SOS"))
        x["passes"] = bool(r["line1"]["ok"] and all(x["ok"].values()))
        print(side, "line1", r["line1"]["ok"], x["ok"], "PASSES" if x["passes"] else "FAILS")
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")


if __name__ == "__main__":
    from sealed_lab import themes

    _find = themes.find
    themes.find, DT.base_design, DT.theme_columns = find, base_design, theme_columns
    if sys.argv[1] == "run":
        DT.run(sys.argv[2].upper(), Path(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
