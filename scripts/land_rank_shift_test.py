"""Test for docs/land_rank_shift/RULE.md: Live pick with nonbasic lands ranked at value + R (arm S) vs today (arm 0).

Run on a byte-copy scratch home (SEALED_LAB_HOME), never the real app home. Reads pick files read-only.
Usage: python scripts/land_rank_shift_test.py OUT.json [--sets TRK FRA HOB MSH SOS]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sealed_lab import config, draft_stats, live_pick, provisional as prov  # noqa: E402
from sealed_lab.deck.names import NameIndex  # noqa: E402

SETS = ["TRK", "FRA", "HOB", "MSH", "SOS"]
SEED, N, AUDIT_N, AUDIT_SEED = 1201, 600, 300, 1129


def _guard() -> None:
    la = os.environ.get("LOCALAPPDATA")
    if la and config.app_home().resolve() == (Path(la) / "sealed_lab").resolve():
        raise SystemExit("refusing to run on the real app home: set SEALED_LAB_HOME to a byte-copy scratch home")


def _pick_file(sc: str) -> Path:
    paths = [Path(f.path) for f in prov.pick_files(sc) if Path(f.path).exists()]
    return max(paths, key=lambda p: p.stat().st_size)


def choose_drafts(sc: str, path: Path) -> tuple[list[str], list[str]]:
    d = (pl.scan_csv(path, infer_schema_length=0, low_memory=False).select("draft_id", "draft_time")
         .group_by("draft_id").agg(pl.col("draft_time").min().alias("t0"), pl.len().alias("n")).filter(pl.col("n") >= 30)
         .collect().sort(["t0", "draft_id"]))
    if sc == "TRK":   # the audit: seeded random 300 of all drafts
        ids_all = sorted(d["draft_id"].to_list())
        rng = np.random.default_rng(AUDIT_SEED)
        audit = {ids_all[i] for i in rng.choice(len(ids_all), size=min(AUDIT_N, len(ids_all)), replace=False).tolist()}
        pool = d
    else:             # the audit: the latest 300; this test: the latest 25%
        audit = set(d.sort(["t0", "draft_id"], descending=[True, True]).head(AUDIT_N)["draft_id"].to_list())
        pool = d.tail(max(1, d.height // 4))
    pool = pool.filter(~pl.col("draft_id").is_in(list(audit)))
    rng = np.random.default_rng(SEED)
    take = sorted(rng.choice(pool.height, size=min(N, pool.height), replace=False).tolist())
    chosen = pool[take].sort(["t0", "draft_id"])["draft_id"].to_list()
    half = len(chosen) // 2
    return chosen[:half], chosen[half:]


def run_set(sc: str) -> dict:
    t0 = time.time()
    path = _pick_file(sc)
    half_a, half_b = choose_drafts(sc, path)
    _, rows, is_prov, aids = live_pick._load_model_rows(sc, "bo1")
    shift = live_pick.land_rank_shift_pp(sc, "bo1")
    idx = NameIndex(pl.DataFrame({"card_id": [int(r["card_id"]) for r in rows], "name": [str(r["name"]) for r in rows],
                                  "is_basic": [bool(r.get("is_basic")) for r in rows]}))
    live_pick.NameIndex = lambda _df: idx      # same rows every call: build the index once
    by_id = {int(r["card_id"]): r for r in rows}
    cache: dict[str, object] = {}

    def res(raw: str):
        if raw not in cache:
            q = live_pick._clean_card_query(raw)
            m = idx.match(q) if q else None
            cache[raw] = int(m.card_id) if (m is not None and m.ok and m.card_id in by_id) else (q or raw)
        return cache[raw]

    hdr = pl.read_csv(path, n_rows=0, infer_schema_length=0).columns
    pcols = [c for c in hdr if c.startswith("pack_card_")]
    names = [draft_stats.normalize_header_card(c) for c in pcols]
    out = {"shift_pp": round(shift, 3), "halves": {}}
    for hname, ids in (("A", half_a), ("B", half_b)):
        df = (pl.scan_csv(path, infer_schema_length=0, schema_overrides={c: pl.Float32 for c in pcols}, low_memory=False)
              .filter(pl.col("draft_id").is_in(ids)).select(["draft_id", "pack_number", "pick_number", "pick"] + pcols)
              .with_columns(pl.col("pack_number").cast(pl.Int32), pl.col("pick_number").cast(pl.Int32))
              .sort(["draft_id", "pack_number", "pick_number"]).collect())
        mat = df.select(pcols).fill_null(0).to_numpy()
        st = {arm: {sort: {"picks": 0, "agree": 0, "land_top_not_taken": 0} for sort in ("color_fit", "value")} for arm in ("0", "S")}
        cur, picked = None, []
        for i, (did, pick) in enumerate(zip(df["draft_id"].to_list(), df["pick"].to_list())):
            if did != cur:
                cur, picked = did, []
            pack = []
            for j in np.nonzero(mat[i] > 0)[0].tolist():
                pack.extend([res(names[j])] * int(round(float(mat[i, j]))))
            human = res(str(pick or ""))
            hname_ = by_id[human]["name"] if isinstance(human, int) else str(human)
            for arm, sh in (("0", 0.0), ("S", shift)):
                for sort in ("color_fit", "value"):
                    r = live_pick.rank_pack_from_rows(sc, rows, pack, picked, fmt="bo1", sort=sort, provisional=is_prov,
                                                      land_shift_pp=sh)
                    cards = [c for c in r["cards"] if c["known"]]
                    if not cards:
                        continue
                    top = cards[0]
                    s = st[arm][sort]
                    s["picks"] += 1
                    s["agree"] += int(top["name"] == hname_)
                    s["land_top_not_taken"] += int(bool(top["is_land"]) and top["name"] != hname_)
            picked.append(human)
        out["halves"][hname] = st
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", nargs="+", default=SETS)
    a = ap.parse_args()
    _guard()
    res = {}
    for sc in a.sets:
        res[sc] = run_set(sc)
        print(sc, json.dumps(res[sc]), flush=True)
    # decision (RULE.md)
    verdict = {}
    for h in ("A", "B"):
        ok1 = all((res[sc]["halves"][h]["S"]["color_fit"]["agree"] / res[sc]["halves"][h]["S"]["color_fit"]["picks"]
                   - res[sc]["halves"][h]["0"]["color_fit"]["agree"] / res[sc]["halves"][h]["0"]["color_fit"]["picks"]) * 100 >= -1.0
                  for sc in res)
        lt = {arm: sum(res[sc]["halves"][h][arm]["color_fit"]["land_top_not_taken"] for sc in res)
                   / sum(res[sc]["halves"][h][arm]["color_fit"]["picks"] for sc in res) for arm in ("0", "S")}
        verdict[h] = {"criterion1_agreement_not_worse": ok1, "criterion2_land_top_falls": lt["S"] < lt["0"],
                      "land_top_share_0": round(lt["0"], 4), "land_top_share_S": round(lt["S"], 4)}
    res["verdict"] = verdict
    res["ship"] = all(v["criterion1_agreement_not_worse"] and v["criterion2_land_top_falls"] for v in verdict.values())
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("verdict", json.dumps(verdict), "ship", res["ship"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
