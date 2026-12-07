"""Versatile-first pack 1 picks, re-test with simulated later picks: docs/pick_versatility_sim/RULE.md.

    python scripts/pick_versatility_sim.py pools  SET HALVES OUT --exclude OLD_OUT [--drafts 100] [--seed 1207]
    python scripts/pick_versatility_sim.py run    SET HALVES OUT [--jobs 10] [--limit N] [--timing]
    python scripts/pick_versatility_sim.py report OUT

OUT/SET needs pairs_A.json and pairs_B.json (from `pick_versatility_split.py pairs`; they depend on the training halves only).
At a disagreement both arms take their card, then every later pick is made by the same bot (Live pick's top card, "Color fit
first", searching half S) from the real packs the drafter saw, so neither arm inherits the drafter's own later picks.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_check as chk  # noqa: E402
import deck_aware_pick_split as das  # noqa: E402
import pick_versatility_split as pv  # noqa: E402

PICKS = pv.PICKS
TIE = pv.TIE
PACK = 14       # cards per pack in these sets; picks i >= 8 of a pack see the pack from pick i - 8 again (8 drafters)
POD = 8


# ---------------------------------------------------------------- pure parts (unit-tested)
def seen_pack(real: list[str], k: int, real_picks: dict[int, str], arm_picks: dict[int, str]) -> list[str]:
    """The pack the arm sees at overall pick k. The real pack already lacks the drafter's real pick from k - 8 (same pack,
    second lap); if the arm took a different card there, that card is gone instead. The drafter's real card is not put back
    (whether another drafter would have taken it is unknown), so both arms lose the same information."""
    pack = list(real)
    i = k % PACK
    if i >= POD:
        j = k - POD
        mine = arm_picks.get(j)
        if mine is not None and mine != real_picks.get(j) and mine in pack:
            pack.remove(mine)
    return pack


def pick_bot(order: list[str], pack: list[str]) -> str:
    """Live pick's top card; if Live pick ranked nothing, the first card of the pack."""
    for nm in order:
        if nm in pack:
            return nm
    return pack[0]


# ---------------------------------------------------------------- pools: fresh drafts, none of the first test's
def cmd_pools(a) -> None:
    sc = a.set.upper()
    old = {d["draft"] for d in json.loads((Path(a.exclude) / sc / "pools.json").read_text(encoding="utf-8"))["drafts"]}
    a.drafts += len(old)          # draw enough, then drop the old ones
    das.cmd_pools(a)
    p = Path(a.out) / sc / "pools.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    keep = [j for j in d["drafts"] if j["draft"] not in old][: a.drafts - len(old)]
    d["drafts"], d["excluded"] = keep, len(old)
    p.write_text(json.dumps(d), encoding="utf-8")
    print(f"{sc}: {len(keep)} fresh drafts kept (first test's {len(old)} excluded)")


# ---------------------------------------------------------------- the run
def _rank(s: str, pack: list[str], taken: list[str]):
    from sealed_lab import live_pick as lp

    S = das._W[s]
    return lp.rank_pack_from_rows(das._W["sc"], S["rows"], pack, taken, fmt="bo1", sort="color_fit",
                                  provisional=S["prov"], arena_ids=S["aids"], land_shift_pp=S["shift"])


def _simulate(s: str, picks: list[dict], k: int, first: str) -> tuple[list[str], int]:
    """The arm's 42 picks: the real ones before k, `first` at k, the bot after. Returns (picks, bot calls)."""
    real = {q["k"]: q["pick"] for q in picks}
    arm = {q["k"]: q["pick"] for q in picks if q["k"] < k}
    arm[k] = first
    calls = 0
    for q in picks:
        j = q["k"]
        if j <= k:
            continue
        pack = seen_pack([nm for nm, c in q["pack"].items() for _ in range(c)], j, real, arm)
        if not pack:
            continue
        r = _rank(s, pack, [arm[i] for i in sorted(arm)])
        calls += 1
        arm[j] = pick_bot([c["name"] for c in (r.get("cards") or [])], pack)
    return [arm[i] for i in sorted(arm)], calls


def _one(job: dict) -> dict:
    t0 = time.time()
    W = das._W
    picks = job["picks"]
    by_k = {p["k"]: p for p in picks}
    rows, calls = [], 0
    for k in PICKS:
        p = by_k.get(k)
        if p is None:
            continue
        taken_before = [q["pick"] for q in picks if q["k"] < k]
        pack = [nm for nm, c in p["pack"].items() for _ in range(c)]
        for s, o in (("A", "B"), ("B", "A")):
            r = _rank(s, pack, taken_before)
            cards = [c for c in (r.get("cards") or []) if c.get("value_pp") is not None]
            order = [c["name"] for c in (r.get("cards") or [])]
            row = dict(k=k, dir=s, pick=p["pick"], live=order[0] if order else None)
            share, xs = pv._P[s]["share"], pv._P[s]["x"]
            flex = {}
            for c in cards:
                cid = W["names"].get(c["name"])
                if cid is None:
                    continue
                colors, hyb = pv._P["meta"].get(cid, ("", False))
                flex[c["name"]] = pv.flex_value(float(c["value_pp"]), colors, hyb, share, xs.get(str(cid), {}))
            if not order or row["live"] not in flex:
                row["skip"] = "live_value"
                rows.append(row)
                continue
            fx = pv.pick_flex(order, flex)
            row["flex_top"] = fx
            row["flex_gap"] = round(flex[fx] - flex[row["live"]], 4)
            row["gold"] = {nm: len(set(pv._P["meta"].get(W["names"].get(nm), ("", False))[0])) for nm in (fx, row["live"])}
            row["agree"] = fx == row["live"] or row["flex_gap"] <= TIE
            if not row["agree"]:
                decks, cols = {}, {}
                for tag, nm in (("flex", fx), ("live", row["live"])):
                    arm, n = _simulate(s, picks, k, nm)
                    calls += n
                    pool = das._ids({x: arm.count(x) for x in set(arm)})
                    decks[tag] = das._build(s, pool)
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
                row["took"] = "live" if p["pick"] == row["live"] else "flex" if p["pick"] == fx else "other"
            rows.append(row)
    return dict(draft=job["draft"], rows=rows, bot_calls=calls, seconds=round(time.time() - t0, 1))


def _winit(halves: str, sc: str, out: str) -> None:
    pv._winit(halves, sc, out)


def cmd_run(a) -> None:
    sc = a.set.upper()
    out = Path(a.out) / sc
    pools = json.loads((out / "pools.json").read_text(encoding="utf-8"))
    rp = out / ("timing.jsonl" if a.timing else "rows.jsonl")
    done = set()
    if rp.exists() and not a.timing:
        done = {json.loads(x)["draft"] for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()}
    jobs = [j for j in pools["drafts"] if j["draft"] not in done][: a.limit or None]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, sc, a.out)) as ex:
        for n, res in enumerate(ex.map(_one, jobs), start=1):
            if a.timing:       # no outcome numbers in timing runs
                res = dict(draft=res["draft"], seconds=res["seconds"], bot_calls=res["bot_calls"])
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            print(f"{sc} {n}/{len(jobs)} {time.time() - t0:.0f}s ({res['seconds']}s, {res['bot_calls']} bot picks)", flush=True)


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
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    md = ["# Result: versatile-first pack 1 picks, later picks simulated", "",
          "Generated by `scripts/pick_versatility_sim.py report` under `RULE.md`.", "",
          f"**Verdict: {verdict}**", "",
          "| line | needs | result | |", "|---|---|---|---|",
          f"| 1 evidence | >= 200 disagreements | {n_dis} | {'pass' if l1 else 'fail'} |",
          f"| 2 gain | pooled gap_out CI low > 0 | {f(pooled)} pp | {'pass' if l2 else 'fail'} |",
          f"| 3 consistent | > 0 in >= 3 of 4 sets | {sum(1 for v in per_set.values() if v[0] > 0)} of {len(per_set)} | {'pass' if l3 else 'fail'} |",
          "| 4 not worse | picks 1-4 and 5-8: CI low > -0.10 | " + ", ".join(f"{k} {f(v)}" for k, v in halves.items())
          + f" | {'pass' if l4 else 'fail'} |", "",
          "## Per set (reported)", "", "| set | drafts | pick-directions | disagree | gap_in | gap_out [95% CI] | same final deck |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sc in sets:
        rows = [r for d in res[sc] for r in d["rows"] if "agree" in r]
        dis = [r for r in rows if not r["agree"]]
        gi = ci(gaps([sc], key="gap_in"))
        same = [r["same_deck"] for r in dis if "same_deck" in r]
        md.append(f"| {sc} | {len(res[sc])} | {len(rows)} | {len(dis) / max(1, len(rows)):.0%} | {gi[0]:+.3f} | "
                  f"{f(per_set[sc])} | {sum(same) / max(1, len(same)):.0%} |")
    md += ["", "## Per pick (all sets, reported)", "", "| pick | disagreements | gap_out [95% CI] |", "|---|---:|---:|"]
    for k in PICKS:
        g = gaps(sets, [k])
        md.append(f"| {k + 1} | {sum(len(v) for v in g.values())} | {f(ci(g))} |")
    md += ["", "## By the drafter's real pick (reported; the bias of the first test, which this design removes)", "",
           "| drafter took | n | gap_out [95% CI] |", "|---|---:|---:|"]
    for t in ("live", "flex", "other"):
        g = gaps(sets, where=lambda r, t=t: r.get("took") == t)
        md.append(f"| {t} | {sum(len(v) for v in g.values())} | {f(ci(g))} |")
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
        md += ["", f"The pick-k card made the final deck: versatile card {sum(a for a, _ in inz) / len(inz):.0%}, "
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
    s.add_argument("--exclude", required=True)
    s.add_argument("--drafts", type=int, default=100)
    s.add_argument("--seed", type=int, default=1207)
    s = sub.add_parser("run")
    for x in ("set", "halves", "out"):
        s.add_argument(x)
    s.add_argument("--jobs", type=int, default=10)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--timing", action="store_true")
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"pools": cmd_pools, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
