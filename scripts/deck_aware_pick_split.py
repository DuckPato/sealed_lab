"""Deck-aware pick advice, step 3: split-half test under docs/deck_aware_pick/RULE.md.

    python scripts/deck_aware_pick_split.py pools  SET HALVES OUT [--drafts 100] [--seed 1203]
    python scripts/deck_aware_pick_split.py run    SET HALVES OUT [--jobs 10]
    python scripts/deck_aware_pick_split.py report OUT

HALVES = the OUT tree of `scripts/split_half_search.py fit` (homes/SET_A, homes/SET_B, fits/SET_A.json with the cut). Both half
homes are scratch copies; SEALED_LAB_HOME is set to them only. The 17Lands files are read where the registry points (read only).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_check as chk  # noqa: E402

PICKS = chk.BUILD_PICKS
TIE = 0.05


def _home(halves: str, sc: str, h: str) -> str:
    return str(Path(halves) / "homes" / f"{sc}_{h}")


def _draft_times(game_path: Path) -> dict[str, str]:
    import polars as pl

    with gzip.open(game_path, "rb") as fh:
        df = pl.read_csv(fh.read(), columns=["draft_id", "draft_time"], infer_schema_length=0)
    return dict(df.group_by("draft_id").agg(pl.col("draft_time").min()).iter_rows())


def cmd_pools(a) -> None:
    sc = a.set.upper()
    chk._setup(_home(a.halves, sc, "A"))
    cut = json.loads((Path(a.halves) / "fits" / f"{sc}_A.json").read_text(encoding="utf-8"))["cut"]
    cut_b = json.loads((Path(a.halves) / "fits" / f"{sc}_B.json").read_text(encoding="utf-8"))["cut"]
    assert cut == cut_b, (cut, cut_b)
    pick_path, game_path = chk._files(sc)
    played = chk.played_decks(game_path)
    times = _draft_times(game_path)
    held = sorted(d for d in played if times.get(d, "") >= cut)
    random.Random(a.seed).shuffle(held)
    # take drafts in shuffled order until `--drafts` have all 42 picks
    cand = held[: a.drafts * 2]
    drafts = chk.read_drafts(pick_path, set(cand))
    chosen = [d for d in cand if len(drafts.get(d) or []) == 42][: a.drafts]
    out = Path(a.out) / sc
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(draft=d, picks=drafts[d], deck=played[d]["deck"], colors=played[d]["colors"], games=played[d]["games"],
                 wins=played[d]["wins"], draft_time=times[d]) for d in chosen]
    (out / "pools.json").write_text(json.dumps(dict(set=sc, cut=cut, seed=a.seed, n_held_out=len(held), drafts=jobs)),
                                    encoding="utf-8")
    print(f"{sc}: cut {cut}, {len(held)} held-out drafts with games, {len(chosen)} chosen")


_W: dict = {}


def _winit(halves: str, sc: str, fmt: str = "bo1") -> None:
    from sealed_lab import live_pick as lp
    from sealed_lab.model.artifact import SetModel

    for h in ("A", "B"):
        chk._setup(_home(halves, sc, h))
        m = SetModel.load(sc)
        _, rows, prov, aids = lp._load_model_rows(sc, fmt)
        _W[h] = dict(model=m, rows=rows, prov=prov, aids=aids, shift=lp.land_rank_shift_pp(sc, fmt))
    chk._setup(_home(halves, sc, "A"))         # corpus, caches: identical copies in both homes
    m = _W["A"]["model"]
    _W.update(sc=sc, fmt=fmt, names=chk._name_map(m),
              is_land={int(r["card_id"]): bool(r["is_land"]) for r in m.cards.select("card_id", "is_land").iter_rows(named=True)})


def _build(h: str, pool: dict[int, int]):
    from sealed_lab.deck import builder

    try:
        return builder.build(_W[h]["model"], pool, _W.get("fmt", "bo1"), n_decks=1, families=False, n_jobs=1).decks[0]
    except ValueError:
        return None


def _deck_dict(d) -> dict[int, int]:
    return {cl.card_id: cl.count for cl in d.cards if cl.card_id is not None and cl.count > 0}


def _ids(cards: dict[str, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for nm, n in cards.items():
        cid = _W["names"].get(nm)
        if cid is not None:
            out[cid] = out.get(cid, 0) + n
    return out


def _one(job: dict) -> dict:
    from sealed_lab import live_pick as lp

    t0 = time.time()
    picks = job["picks"]
    by_k = {p["k"]: p for p in picks}
    last = picks[-1]
    final = dict(last["pool"])
    final[last["pick"]] = final.get(last["pick"], 0) + 1
    final_ids = _ids(final)
    rows = []
    for k in PICKS:
        p = by_k.get(k)
        if p is None:
            continue
        taken_before = [q["pick"] for q in picks if q["k"] < k]
        pool = _ids(p["pool"])
        actual = _W["names"].get(p["pick"])
        pack = [nm for nm, c in p["pack"].items() for _ in range(c)]
        for s, o in (("A", "B"), ("B", "A")):
            S = _W[s]
            r = lp.rank_pack_from_rows(_W["sc"], S["rows"], pack, taken_before, fmt="bo1", sort="color_fit",
                                       provisional=S["prov"], arena_ids=S["aids"], land_shift_pp=S["shift"])
            order = [c["name"] for c in (r.get("cards") or [])]
            row = dict(k=k, dir=s, pick=p["pick"], live=order[0] if order else None)
            base = _build(s, pool)
            if base is None or not order:
                row["skip"] = "base"
                rows.append(row)
                continue
            vals = {}
            for nm in dict.fromkeys(order):
                cid = _W["names"].get(nm)
                if cid is None:
                    continue
                pl2 = dict(pool)
                pl2[cid] = pl2.get(cid, 0) + 1
                d = _build(s, pl2)
                if d is not None:
                    vals[nm] = round((d.game_wr - base.game_wr) * 100, 4)
            row["vals"] = vals
            if row["live"] not in vals or not vals:
                row["skip"] = "live_value"
                rows.append(row)
                continue
            best = max(vals.values())
            da = next(nm for nm in order if nm in vals and vals[nm] == best)
            row["da"] = da
            row["agree"] = (best - vals[row["live"]]) <= TIE
            if not row["agree"]:
                if actual is None or final_ids.get(actual, 0) < 1:
                    row["skip"] = "actual_pick"
                    rows.append(row)
                    continue
                decks = {}
                for tag, nm in (("da", da), ("live", row["live"])):
                    fp = dict(final_ids)
                    fp[actual] -= 1
                    if fp[actual] == 0:
                        del fp[actual]
                    cid = _W["names"][nm]
                    fp[cid] = fp.get(cid, 0) + 1
                    decks[tag] = _build(s, fp)
                if decks["da"] is None or decks["live"] is None:
                    row["skip"] = "final_build"
                    rows.append(row)
                    continue
                ev = {tag: (_W[s]["model"].evaluate(_deck_dict(d), "bo1").game_wr, _W[o]["model"].evaluate(_deck_dict(d), "bo1").game_wr)
                      for tag, d in decks.items()}
                row["gap_in"] = round((ev["da"][0] - ev["live"][0]) * 100, 4)
                row["gap_out"] = round((ev["da"][1] - ev["live"][1]) * 100, 4)
                row["same_deck"] = _deck_dict(decks["da"]) == _deck_dict(decks["live"])
            rows.append(row)
    return dict(draft=job["draft"], wins=job["wins"], games=job["games"], rows=rows, seconds=round(time.time() - t0, 1))


def cmd_run(a) -> None:
    sc = a.set.upper()
    out = Path(a.out) / sc
    pools = json.loads((out / "pools.json").read_text(encoding="utf-8"))
    rp = out / "rows.jsonl"
    done = set()
    if rp.exists():
        done = {json.loads(x)["draft"] for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()}
    jobs = [j for j in pools["drafts"] if j["draft"] not in done]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, sc)) as ex:
        for n, res in enumerate(ex.map(_one, jobs), start=1):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            print(f"{sc} {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


def cmd_report(a) -> None:
    out = Path(a.out)
    res = {}
    for p in sorted(out.glob("*/rows.jsonl")):
        res[p.parent.name] = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def gaps(sets, pack=None, key="gap_out"):
        g = {}
        for sc in sets:
            for d in res[sc]:
                for r in d["rows"]:
                    if key in r and (pack is None or r["k"] // 14 + 1 == pack):
                        g.setdefault(f"{sc}:{d['draft']}", []).append(r[key])
        return g

    sets = sorted(res)
    allg = gaps(sets)
    n_dis = sum(len(v) for v in allg.values())
    pooled = chk._cluster_ci(allg)
    per_set = {sc: chk._cluster_ci(gaps([sc])) for sc in sets}
    per_pack = {pk: chk._cluster_ci(gaps(sets, pk)) for pk in (2, 3)}
    l1 = n_dis >= 200
    l2 = pooled[1] > 0
    l3 = sum(1 for v in per_set.values() if v[0] > 0) >= 3
    l4 = all(v[1] > -0.10 for v in per_pack.values())
    verdict = "PASS" if (l1 and l2 and l3 and l4) else ("INCONCLUSIVE" if not l1 else "FAIL")
    md = ["# Result: deck-aware pick advice, step 3 (split-half)", "",
          "Generated by `scripts/deck_aware_pick_split.py report` under `RULE.md`.", "",
          f"**Verdict: {verdict}**", "",
          "| line | needs | result | |", "|---|---|---|---|",
          f"| 1 evidence | >= 200 disagreements | {n_dis} | {'pass' if l1 else 'fail'} |",
          f"| 2 gain | pooled gap_out CI low > 0 | {pooled[0]:+.3f} [{pooled[1]:+.3f}, {pooled[2]:+.3f}] pp | {'pass' if l2 else 'fail'} |",
          f"| 3 consistent | > 0 in >= 3 of 4 sets | {sum(1 for v in per_set.values() if v[0] > 0)} of {len(per_set)} | {'pass' if l3 else 'fail'} |",
          f"| 4 not worse | each pack CI low > -0.10 | " + ", ".join(f"P{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in per_pack.items())
          + f" | {'pass' if l4 else 'fail'} |", "",
          "## Per set (reported)", "", "| set | drafts | pick-directions | disagree | gap_in | gap_out [95% CI] | same final deck |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sc in sets:
        rows = [r for d in res[sc] for r in d["rows"] if "agree" in r]
        dis = [r for r in rows if not r["agree"]]
        gi = chk._cluster_ci(gaps([sc], key="gap_in"))
        go = per_set[sc]
        same = [r["same_deck"] for r in dis if "same_deck" in r]
        md.append(f"| {sc} | {len(res[sc])} | {len(rows)} | {len(dis) / max(1, len(rows)):.0%} | {gi[0]:+.3f} | "
                  f"{go[0]:+.3f} [{go[1]:+.3f}, {go[2]:+.3f}] | {sum(same) / max(1, len(same)):.0%} |")
    md += ["", "## Per pick (all sets, reported)", "", "| pick | n | disagree | gap_out mean |", "|---|---:|---:|---:|"]
    for k in PICKS:
        rows = [r for sc in sets for d in res[sc] for r in d["rows"] if "agree" in r and r["k"] == k]
        go = [r["gap_out"] for r in rows if "gap_out" in r]
        md.append(f"| {chk._bucket(k)} (#{k}) | {len(rows)} | {sum(not r['agree'] for r in rows) / max(1, len(rows)):.0%} | "
                  f"{(sum(go) / len(go)) if go else float('nan'):+.3f} |")
    # drafter's own choice at disagreements (descriptive)
    took = {"da": [], "live": [], "neither": []}
    for sc in sets:
        for d in res[sc]:
            for r in d["rows"]:
                if r.get("agree") is False and r["dir"] == "A":
                    t = "da" if r["pick"] == r.get("da") else "live" if r["pick"] == r.get("live") else "neither"
                    took[t].append(d["wins"] / max(1, d["games"]))
    md += ["", "## The drafter's own pick at disagreements (direction A; descriptive, unadjusted)", "",
           "| drafter took | picks | their game win rate in the event |", "|---|---:|---:|"]
    for t, v in took.items():
        md.append(f"| {t} | {len(v)} | {(sum(v) / len(v)) if v else float('nan'):.1%} |")
    skips = {}
    for sc in sets:
        for d in res[sc]:
            for r in d["rows"]:
                if "skip" in r:
                    skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    md += ["", f"Skipped pick-directions: {skips or 'none'}."]
    (out / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(dict(verdict=verdict, n_disagree=n_dis, pooled=pooled, per_set=per_set,
                                                     per_pack=per_pack, skips=skips), indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pools")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s.add_argument("--drafts", type=int, default=100)
    s.add_argument("--seed", type=int, default=1203)
    s = sub.add_parser("run")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s.add_argument("--jobs", type=int, default=10)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"pools": cmd_pools, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
