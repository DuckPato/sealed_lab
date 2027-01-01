"""Blind check for the owner (docs/whole_deck/PLAN.md, step 5): drafted pools, two decks each, which builder made which is not said.

    python scripts/blind_check.py SET HOME IMAGES OUT [--pools 6]     writes OUT/blind_check.html and OUT/key.json (the answer: do not open it first)

Pools: real Premier Draft pools of the set in a fixed random order, the first ones where the two decks differ by three cards or more. Which deck
is A is drawn by lot. No player, event or record is named. HOME is a scratch copy of the app home with the set's model; IMAGES is only read.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
from html import escape
from pathlib import Path

import numpy as np

SEED, FMT = 20270102, "dbo1"
CSS = """body{background:#17181c;color:#e6e6e6;font:15px/1.45 system-ui,sans-serif;max-width:1060px;margin:24px auto;padding:0 16px}h1{font-size:24px}h2{margin:36px 0 4px;font-size:19px}
.two{display:flex;gap:16px;flex-wrap:wrap}.deck{flex:1 1 420px;background:#212329;border-radius:10px;padding:12px 14px}.deck h3{margin:0 0 8px}
.pics{display:flex;flex-wrap:wrap;gap:8px}.pic{width:120px;font-size:12px;text-align:center}.pic img{width:120px;border-radius:6px;display:block}.noimg{height:167px;border:1px solid #555;border-radius:6px;padding:8px;box-sizing:border-box}
.muted{color:#a5a8b0}details{margin-top:8px}"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("set", "home", "images", "out"):
        ap.add_argument(x)
    ap.add_argument("--pools", type=int, default=6)
    a = ap.parse_args()
    os.environ["SEALED_LAB_HOME"] = str(Path(a.home).resolve())
    import polars as pl

    from sealed_lab import config, deck_fit
    from sealed_lab.deck import builder as B

    sc, rng, out = a.set.upper(), np.random.default_rng(SEED), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert deck_fit.ensure(sc)
    cd = config.corpus_dir(sc)
    ev = pl.scan_parquet(cd / "games.parquet").filter(pl.col("event") == "PremierDraft").select("draft_id").unique()
    pools = pl.scan_parquet(cd / "pools.parquet").join(ev, on="draft_id", how="semi").select("draft_id", "card_id", "n").collect()
    ids = pools.group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum()).filter(pl.col("n").is_between(38, 50))["draft_id"].sort().to_list()
    real, model = deck_fit.for_model, B.load_model(sc)
    tab = {int(r["card_id"]): r for r in model.cards.iter_rows(named=True)}

    def pic(c: int, n: int) -> str:
        name = tab[c]["name"]
        p = find(name)
        img = f"<img alt='{escape(name)}' src='data:image/jpeg;base64,{base64.b64encode(small(p)).decode()}'>" if p else f"<div class='noimg'>{escape(name)}</div>"
        return f"<div class='pic'>{img}{f'{n} × ' if n > 1 else ''}{escape(name)}</div>"

    have = {p.stem.rsplit("_", 1)[0].lower(): p for p in (Path(a.images) / sc).glob("*.jpg")}

    def find(name: str) -> Path | None:
        return have.get(re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower())

    def small(p: Path) -> bytes:
        from PySide6.QtCore import QBuffer, Qt
        from PySide6.QtGui import QImage

        b = QBuffer()
        b.open(QBuffer.OpenModeFlag.WriteOnly)
        QImage(str(p)).scaledToWidth(300, Qt.TransformationMode.SmoothTransformation).save(b, "JPG", 85)
        return bytes(b.data())

    def line(d: dict[int, int]) -> str:
        return ", ".join(f"{f'{n} ' if n > 1 else ''}{escape(tab[c]['name'])}" for c, n in sorted(d.items(), key=lambda x: (tab[x[0]]["is_land"], tab[x[0]]["mana_value"] or 0, tab[x[0]]["name"])))

    body, key = [], []
    for i in rng.permutation(len(ids)):
        if len(key) == a.pools:
            break
        pool = {int(c): int(n) for c, n in pools.filter(pl.col("draft_id") == ids[i]).select("card_id", "n").iter_rows()}
        decks = []
        for arm in ("today", "whole"):
            deck_fit.for_model = real if arm == "whole" else (lambda m, f=None: None)
            d = B.build(model, pool, FMT, n_decks=1, families=False).decks[0]
            decks.append({int(c.card_id): int(c.count) for c in d.cards if c.card_id is not None})
        deck_fit.for_model = real
        only = [{c: n - o.get(c, 0) for c, n in d.items() if n > o.get(c, 0)} for d, o in (decks, decks[::-1])]
        if sum(only[0].values()) < 3:
            continue
        flip = bool(rng.integers(2))
        key.append(dict(pool=len(key) + 1, whole="A" if flip else "B", draft_id=ids[i], decks=decks))
        if flip:
            decks, only = decks[::-1], only[::-1]
        both = {c: min(n, decks[1][c]) for c, n in decks[0].items() if c in decks[1]}
        left = {c: n - max(d.get(c, 0) for d in decks) for c, n in pool.items() if n > max(d.get(c, 0) for d in decks)}
        body.append(f"<h2>Pool {len(key)}</h2><p><b>In both decks:</b> {line(both)}</p><div class='two'>" + "".join(
            f"<div class='deck'><h3>Deck {x}: also plays</h3><div class='pics'>{''.join(pic(c, n) for c, n in o.items())}</div></div>" for x, o in zip("AB", only))
            + f"</div><details><summary class='muted'>In neither deck</summary><p class='muted'>{line(left)}</p></details>")
    (out / "blind_check.html").write_text(
        f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Blind check {sc}</title><style>{CSS}</style><h1>Which deck would you play?</h1>"
        f"<p>{len(key)} drafted {sc} pools. Two versions of the Deck Builder made a deck from each. Only the cards they disagree on are shown as pictures. "
        "For every pool: A, B, or no difference.</p>" + "".join(body), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(len(key), "pools written")


if __name__ == "__main__":
    main()
