"""Versatile-first pack 1 picks: split-half test under docs/pick_versatility/RULE.md.

    python scripts/pick_versatility_split.py pools  SET HALVES OUT [--drafts 100] [--seed 1206]
    python scripts/pick_versatility_split.py pairs  SET HALVES OUT        (per-half Draft pair numbers -> OUT/SET/pairs_A.json, pairs_B.json)
    python scripts/pick_versatility_split.py run    SET HALVES OUT [--jobs 10]
    python scripts/pick_versatility_split.py report OUT

HALVES = the split-half tree of docs/deck_shape (homes/SET_A, homes/SET_B, fits/, splits/SET.json). The half homes are scratch
copies; SEALED_LAB_HOME is set to them only. The 17Lands files are read where the registry points (read only).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_check as chk  # noqa: E402
import deck_aware_pick_split as das  # noqa: E402

PICKS = tuple(range(8))          # pack 1, k = 0..7
TIE = 0.05


# ---------------------------------------------------------------- pure parts (unit-tested)
def castable_pairs(colors: str, hybrid: bool, pairs) -> list[str]:
    cols = set(colors or "")
    if not cols:
        return list(pairs)
    if hybrid:
        return [p for p in pairs if cols & set(p)]
    return [p for p in pairs if cols <= set(p)]


def flex_value(value_pp: float, colors: str, hybrid: bool, share: dict[str, float], x: dict[str, float]) -> float:
    """sum over castable pairs p of share(p) * (value + x_p), x_p = 0 where the card has no row in p."""
    return sum(share[p] * (value_pp + x.get(p, 0.0)) for p in castable_pairs(colors, hybrid, share))


def pick_flex(order: list[str], flex: dict[str, float]) -> str | None:
    """Highest flex; ties go to the first in Live pick's order."""
    cand = [nm for nm in order if nm in flex]
    if not cand:
        return None
    best = max(flex[nm] for nm in cand)
    return next(nm for nm in cand if flex[nm] == best)


# ---------------------------------------------------------------- per-half pair numbers
def cmd_pairs(a) -> None:
    import polars as pl

    sc = a.set.upper()
    split = json.loads((Path(a.halves) / "splits" / f"{sc}.json").read_text(encoding="utf-8"))
    out = Path(a.out) / sc
    out.mkdir(parents=True, exist_ok=True)
    for h in ("A", "B"):
        chk._setup(das._home(a.halves, sc, h))
        from sealed_lab import config
        from sealed_lab import pair_cards as PC

        cdir = config.corpus_dir(sc)
        games = pl.read_parquet(cdir / "games.parquet", columns=["game_key", "draft_id", "fmt", "main_colors", "on_play", "num_mulligans",
                                                                   "opp_num_mulligans", "won", "skill"])
        ev = set(split[h])
        g = games.filter(pl.col("draft_id").is_in(list(ev)))
        res = PC.compute(g, pl.scan_parquet(cdir / "hands.parquet"), pl.read_parquet(cdir / "cards.parquet"), "draft", sc)
        tot = sum(p["games"] for p in res["pairs"])
        share = {p["key"]: p["games"] / tot for p in res["pairs"]}
        x = {str(c["card_id"]): {r["pair"]: r["x"] for r in c["rows"] if not r["splash"] and r["x"] is not None} for c in res["cards"]}
        (out / f"pairs_{h}.json").write_text(json.dumps(dict(set=sc, half=h, n_games=res["n_games"], tau=res["tau"], share=share, x=x)),
                                             encoding="utf-8")
        print(f"{sc} {h}: {g.height} games of the half, {res['n_games']} draft games, tau {res['tau']}, share "
              + " ".join(f"{k}:{v:.2f}" for k, v in share.items()))


# ---------------------------------------------------------------- the run
_P: dict = {}


def _winit(halves: str, sc: str, out: str) -> None:
    das._winit(halves, sc)
    m = das._W["A"]["model"]
    _P["meta"] = {int(r["card_id"]): (str(r["colors"] or ""), bool(r["hybrid"]))
                  for r in m.cards.select("card_id", "colors", "hybrid").iter_rows(named=True)}
    for h in ("A", "B"):
        _P[h] = json.loads((Path(out) / sc / f"pairs_{h}.json").read_text(encoding="utf-8"))


def _one(job: dict) -> dict:
    from sealed_lab import live_pick as lp

    t0 = time.time()
    W = das._W
    picks = job["picks"]
    by_k = {p["k"]: p for p in picks}
    last = picks[-1]
    final = dict(last["pool"])
    final[last["pick"]] = final.get(last["pick"], 0) + 1
    final_ids = das._ids(final)
    rows = []
    for k in PICKS:
        p = by_k.get(k)
        if p is None:
            continue
        taken_before = [q["pick"] for q in picks if q["k"] < k]
        actual = W["names"].get(p["pick"])
        pack = [nm for nm, c in p["pack"].items() for _ in range(c)]
        for s, o in (("A", "B"), ("B", "A")):
            S = W[s]
            r = lp.rank_pack_from_rows(W["sc"], S["rows"], pack, taken_before, fmt="bo1", sort="color_fit",
                                       provisional=S["prov"], arena_ids=S["aids"], land_shift_pp=S["shift"])
            cards = [c for c in (r.get("cards") or []) if c.get("value_pp") is not None]
            order = [c["name"] for c in (r.get("cards") or [])]
            row = dict(k=k, dir=s, pick=p["pick"], live=order[0] if order else None)
            share, xs = _P[s]["share"], _P[s]["x"]
            flex = {}
            for c in cards:
                cid = W["names"].get(c["name"])
                if cid is None:
                    continue
                colors, hyb = _P["meta"].get(cid, ("", False))
                flex[c["name"]] = flex_value(float(c["value_pp"]), colors, hyb, share, xs.get(str(cid), {}))
            if not order or row["live"] not in flex:
                row["skip"] = "live_value"
                rows.append(row)
                continue
            fx = pick_flex(order, flex)
            row["flex_top"] = fx
            row["flex_gap"] = round(flex[fx] - flex[row["live"]], 4)
            row["gold"] = {nm: len(set(_P["meta"].get(W["names"].get(nm), ("", False))[0])) for nm in (fx, row["live"])}
            row["agree"] = fx == row["live"] or row["flex_gap"] <= TIE
            if not row["agree"]:
                if actual is None or final_ids.get(actual, 0) < 1:
                    row["skip"] = "actual_pick"
                    rows.append(row)
                    continue
                decks = {}
                for tag, nm in (("flex", fx), ("live", row["live"])):
                    fp = dict(final_ids)
                    fp[actual] -= 1
                    if fp[actual] == 0:
                        del fp[actual]
                    cid = W["names"][nm]
                    fp[cid] = fp.get(cid, 0) + 1
                    decks[tag] = das._build(s, fp)
                if decks["flex"] is None or decks["live"] is None:
                    row["skip"] = "final_build"
                    rows.append(row)
                    continue
                ev = {tag: (W[s]["model"].evaluate(das._deck_dict(d), "bo1").game_wr, W[o]["model"].evaluate(das._deck_dict(d), "bo1").game_wr)
                      for tag, d in decks.items()}
                row["gap_in"] = round((ev["flex"][0] - ev["live"][0]) * 100, 4)
                row["gap_out"] = round((ev["flex"][1] - ev["live"][1]) * 100, 4)
                row["same_deck"] = das._deck_dict(decks["flex"]) == das._deck_dict(decks["live"])
                row["flex_in_deck"] = W["names"][fx] in das._deck_dict(decks["flex"])
                row["live_in_deck"] = W["names"][row["live"]] in das._deck_dict(decks["live"])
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
    jobs = [j for j in pools["drafts"] if j["draft"] not in done][: a.limit or None]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, sc, a.out)) as ex:
        for n, res in enumerate(ex.map(_one, jobs), start=1):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            print(f"{sc} {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


def cmd_report(a) -> None:
    out = Path(a.out)
    res = {}
    for p in sorted(out.glob("*/rows.jsonl")):
        res[p.parent.name] = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def gaps(sets, ks=None, key="gap_out", where=None):
        g = {}
        for sc in sets:
            for d in res[sc]:
                for r in d["rows"]:
                    if key in r and (ks is None or r["k"] in ks) and (where is None or where(r)):
                        g.setdefault(f"{sc}:{d['draft']}", []).append(r[key])
        return g

    def ci(g):
        return chk._cluster_ci(g) if g else (float("nan"),) * 3

    sets = sorted(res)
    allg = gaps(sets)
    n_dis = sum(len(v) for v in allg.values())
    pooled = ci(allg)
    per_set = {sc: ci(gaps([sc])) for sc in sets}
    halves = {"picks 1-4": ci(gaps(sets, range(0, 4))), "picks 5-8": ci(gaps(sets, range(4, 8)))}
    l1 = n_dis >= 200
    l2 = pooled[1] > 0
    l3 = sum(1 for v in per_set.values() if v[0] > 0) >= 3
    l4 = all(v[1] > -0.10 for v in halves.values())
    verdict = "PASS" if (l1 and l2 and l3 and l4) else ("INCONCLUSIVE" if not l1 else "FAIL")
    md = ["# Result: versatile-first pack 1 picks (split-half)", "",
          "Generated by `scripts/pick_versatility_split.py report` under `RULE.md`.", "",
          f"**Verdict: {verdict}**", "",
          "| line | needs | result | |", "|---|---|---|---|",
          f"| 1 evidence | >= 200 disagreements | {n_dis} | {'pass' if l1 else 'fail'} |",
          f"| 2 gain | pooled gap_out CI low > 0 | {pooled[0]:+.3f} [{pooled[1]:+.3f}, {pooled[2]:+.3f}] pp | {'pass' if l2 else 'fail'} |",
          f"| 3 consistent | > 0 in >= 3 of 4 sets | {sum(1 for v in per_set.values() if v[0] > 0)} of {len(per_set)} | {'pass' if l3 else 'fail'} |",
          "| 4 not worse | picks 1-4 and 5-8: CI low > -0.10 | " + ", ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in halves.items())
          + f" | {'pass' if l4 else 'fail'} |", "",
          "## Per set (reported)", "", "| set | drafts | pick-directions | disagree | gap_in | gap_out [95% CI] | same final deck |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sc in sets:
        rows = [r for d in res[sc] for r in d["rows"] if "agree" in r]
        dis = [r for r in rows if not r["agree"]]
        gi = ci(gaps([sc], key="gap_in"))
        go = per_set[sc]
        same = [r["same_deck"] for r in dis if "same_deck" in r]
        md.append(f"| {sc} | {len(res[sc])} | {len(rows)} | {len(dis) / max(1, len(rows)):.0%} | {gi[0]:+.3f} | "
                  f"{go[0]:+.3f} [{go[1]:+.3f}, {go[2]:+.3f}] | {sum(same) / max(1, len(same)):.0%} |")
    md += ["", "## Per pick (all sets, reported)", "", "| pick | n | disagree | gap_in mean | gap_out mean |", "|---|---:|---:|---:|---:|"]
    for k in PICKS:
        rows = [r for sc in sets for d in res[sc] for r in d["rows"] if "agree" in r and r["k"] == k]
        go = [r["gap_out"] for r in rows if "gap_out" in r]
        gi = [r["gap_in"] for r in rows if "gap_in" in r]
        md.append(f"| {k + 1} | {len(rows)} | {sum(not r['agree'] for r in rows) / max(1, len(rows)):.0%} | "
                  f"{(sum(gi) / len(gi)) if gi else float('nan'):+.3f} | {(sum(go) / len(go)) if go else float('nan'):+.3f} |")
    # what kind of swap (reported)
    kinds: dict[str, list[float]] = {}
    for sc in sets:
        for d in res[sc]:
            for r in d["rows"]:
                if "gap_out" in r:
                    gf, gl = r["gold"][r["flex_top"]], r["gold"][r["live"]]
                    kind = ("gold" if gl >= 2 else "1-color" if gl == 1 else "colorless") + " -> " + \
                           ("gold" if gf >= 2 else "1-color" if gf == 1 else "colorless")
                    kinds.setdefault(kind, []).append(r["gap_out"])
    md += ["", "## By kind of swap, Live pick's card -> versatile card (reported)", "", "| swap | n | gap_out mean |", "|---|---:|---:|"]
    for kd, v in sorted(kinds.items(), key=lambda t: -len(t[1])):
        md.append(f"| {kd} | {len(v)} | {sum(v) / len(v):+.3f} |")
    inz = [(r["flex_in_deck"], r["live_in_deck"]) for sc in sets for d in res[sc] for r in d["rows"] if "flex_in_deck" in r]
    if inz:
        md += ["", f"The swapped-in card made the final deck: versatile card {sum(a for a, _ in inz) / len(inz):.0%}, "
                   f"Live pick's card {sum(b for _, b in inz) / len(inz):.0%} (of {len(inz)} disagreements)."]
    skips: dict[str, int] = {}
    for sc in sets:
        for d in res[sc]:
            for r in d["rows"]:
                if "skip" in r:
                    skips[r["skip"]] = skips.get(r["skip"], 0) + 1
    md += ["", f"Skipped pick-directions: {skips or 'none'}."]
    (out / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(dict(verdict=verdict, n_disagree=n_dis, pooled=pooled, per_set=per_set,
                                                     halves=halves, skips=skips), indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pools")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s.add_argument("--drafts", type=int, default=100)
    s.add_argument("--seed", type=int, default=1206)
    s = sub.add_parser("pairs")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s = sub.add_parser("run")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s.add_argument("--jobs", type=int, default=10)
    s.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"pools": das.cmd_pools, "pairs": cmd_pairs, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
