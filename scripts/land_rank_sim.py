"""Does ranking nonbasic lands lower in Live pick give better decks? Simulated drafts: docs/land_rank_sim/RULE.md.

    python scripts/land_rank_sim.py pools  SET HALVES OUT [--drafts 150] [--seed 1212]
    python scripts/land_rank_sim.py run    SET HALVES OUT [--jobs 8] [--limit N] [--timing]
    python scripts/land_rank_sim.py report OUT

HALVES = a split-half tree (homes/SET_A, homes/SET_B, fits/). All homes are scratch copies; the 17Lands files are only read.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_split as das  # noqa: E402
from pick_versatility_sim import pick_bot, seen_pack  # noqa: E402

N_PICKS = 42
LEVEL = 0.975        # two arms


# ---------------------------------------------------------------- pure parts (unit-tested)
def compare_tops(ship: list[dict], none: list[dict], half: list[dict]) -> dict | None:
    """Rankings of one pack under the shipped, no and half shift -> the disagreement, or None when no shift changes nothing.

    `h` says whether the half shift also puts the land on top (then it must be the same land)."""
    if not ship or not none or ship[0]["name"] == none[0]["name"] or ship[0].get("is_land"):
        return None        # a land is on top either way (a different one only through rounding ties)
    land, top = none[0], ship[0]
    if not land.get("is_land"):
        raise AssertionError(f"the no-shift top is not a land: {land['name']}")
    h = bool(half[0].get("is_land"))
    return dict(land=land["name"], top=top["name"], h=h, fit=land["color_fit"],
                margin=round(float(land["value_pp"]) - float(top["value_pp"]), 4), land_value=land["value_pp"])


def cluster_ci(groups: dict[str, list[float]], level: float = LEVEL, reps: int = 4000, seed: int = 0):
    """(mean, low, high), bootstrap over drafts."""
    import numpy as np

    keys = [k for k, v in groups.items() if v]
    if not keys:
        return (float("nan"),) * 3
    s = np.array([sum(groups[k]) for k in keys], float)
    n = np.array([len(groups[k]) for k in keys], float)
    ix = np.random.default_rng(seed).integers(0, len(keys), (reps, len(keys)))
    b = s[ix].sum(1) / n[ix].sum(1)
    a = (1 - level) / 2
    return float(s.sum() / n.sum()), float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def decide(n: int, pooled, per_set: dict, halves: dict, packs: dict) -> tuple[str, dict[str, bool]]:
    lines = dict(evidence=n >= 200, gain=pooled[1] > 0, consistent=sum(v[0] > 0 for v in per_set.values()) >= 4,
                 confirmed=all(v[0] > 0 for v in halves.values()), no_pack_worse=not any(v[2] < 0 for v in packs.values()))
    return ("INCONCLUSIVE" if not lines["evidence"] else "PASS" if all(lines.values()) else "FAIL"), lines


# ---------------------------------------------------------------- the run
def _rank(s: str, pack: list[str], taken: list[str], scale: float = 1.0) -> list[dict]:
    from sealed_lab import live_pick as lp

    S = das._W[s]
    r = lp.rank_pack_from_rows(das._W["sc"], S["rows"], pack, taken, fmt=das._W["fmt"], sort="color_fit", provisional=S["prov"],
                               arena_ids=S["aids"], land_shift_pp=S["shift"] * scale)
    return r.get("cards") or []


def _cards(q: dict) -> list[str]:
    return [nm for nm, c in q["pack"].items() for _ in range(c)]


def _simulate(s: str, picks: list[dict], k: int, first: str | None, scale: float = 1.0) -> list[str]:
    """The arm's 42 picks: the real ones before k, `first` at k (None: the bot picks), the bot after."""
    real = {q["k"]: q["pick"] for q in picks}
    arm = {q["k"]: q["pick"] for q in picks if q["k"] < k}
    if first is not None:
        arm[k] = first
    for q in picks:
        j = q["k"]
        if j in arm:
            continue
        pack = seen_pack(_cards(q), j, real, arm)
        if pack:
            arm[j] = pick_bot([c["name"] for c in _rank(s, pack, [arm[i] for i in sorted(arm)], scale)], pack)
    return [arm[i] for i in sorted(arm)]


def _score(s: str, o: str, arm: list[str]):
    """(deck, win rate under s, win rate under o) of s's best deck from the arm's picks, or None."""
    deck = das._build(s, das._ids({x: arm.count(x) for x in set(arm)}))
    if deck is None:
        return None
    dd = das._deck_dict(deck)
    return dd, das._W[s]["model"].evaluate(dd, das._W["fmt"]).game_wr, das._W[o]["model"].evaluate(dd, das._W["fmt"]).game_wr


def _one(job: dict) -> dict:
    t0 = time.time()
    picks, names = job["picks"], das._W["names"]
    rows, whole = [], {}
    for s, o in (("A", "B"), ("B", "A")):
        for p in picks:
            k = p["k"]
            taken = [q["pick"] for q in picks if q["k"] < k]
            pack = _cards(p)
            d = compare_tops(_rank(s, pack, taken), _rank(s, pack, taken, 0.0), _rank(s, pack, taken, 0.5))
            row = dict(k=k, dir=s)
            rows.append(row)
            if d is None:
                continue
            row.update(d)
            row["took"] = "land" if p["pick"] == d["land"] else "top" if p["pick"] == d["top"] else "other"
            a, b = (_score(s, o, _simulate(s, picks, k, nm)) for nm in (d["land"], d["top"]))
            if a is None or b is None:
                row["skip"] = "final_build"
                continue
            row.update(gap_in=round((a[1] - b[1]) * 100, 4), gap_out=round((a[2] - b[2]) * 100, 4), same_deck=a[0] == b[0],
                       land_in_deck=names.get(d["land"]) in a[0], top_in_deck=names.get(d["top"]) in b[0])
        a, b = (_score(s, o, _simulate(s, picks, -1, None, sc)) for sc in (0.0, 1.0))
        if a is not None and b is not None:
            whole[s] = round((a[2] - b[2]) * 100, 4)
    return dict(draft=job["draft"], draft_time=job["draft_time"], rows=rows, whole=whole, seconds=round(time.time() - t0, 1))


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
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=das._winit, initargs=(a.halves, sc, a.fmt)) as ex:
        for n, res in enumerate(ex.map(_one, jobs), start=1):
            n_dis = sum("land" in r for r in res["rows"])
            if a.timing:       # no outcome numbers in timing runs
                res = dict(draft=res["draft"], seconds=res["seconds"], disagreements=n_dis)
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            print(f"{sc} {n}/{len(jobs)} {time.time() - t0:.0f}s ({res['seconds']}s, {n_dis} disagreements)", flush=True)


# ---------------------------------------------------------------- the report
def cmd_report(a) -> None:
    out = Path(a.out)
    res = {p.parent.name: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
           for p in sorted(out.glob("*/rows.jsonl"))}
    sets = sorted(res)
    flat = []
    for sc in sets:
        times = sorted(d["draft_time"] for d in res[sc])
        mid = times[len(times) // 2]
        for d in res[sc]:
            for r in d["rows"]:
                if "gap_out" in r:
                    flat.append(dict(r, sc=sc, key=f"{sc}:{d['draft']}", half="later" if d["draft_time"] >= mid else "earlier",
                                     pack=r["k"] // 14 + 1))

    def ci(where, key="gap_out"):
        g: dict[str, list[float]] = {}
        for r in flat:
            if where(r):
                g.setdefault(r["key"], []).append(float(r[key]))
        return cluster_ci(g)

    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    md = ["# Result: ranking nonbasic lands lower in Live pick, simulated drafts", "",
          "Generated by `scripts/land_rank_sim.py report` under `RULE.md`. Gap = the land arm's deck minus the shipped arm's, scored",
          "by the half model that did not choose (pp of game win rate). Above 0 = the land was the better pick. 97.5% intervals.", ""]
    verdicts = {}
    for arm, label, inarm in (("N", "no shift", lambda r: True), ("H", "half shift", lambda r: r["h"])):
        n = sum(map(inarm, flat))
        pooled = ci(inarm)
        per_set = {sc: ci(lambda r, sc=sc: inarm(r) and r["sc"] == sc) for sc in sets}
        halves = {h: ci(lambda r, h=h: inarm(r) and r["half"] == h) for h in ("earlier", "later")}
        packs = {pk: ci(lambda r, pk=pk: inarm(r) and r["pack"] == pk) for pk in (1, 2, 3)}
        v, lines = decide(n, pooled, per_set, halves, packs)
        verdicts[arm] = dict(verdict=v, lines=lines, n=n, pooled=pooled, per_set=per_set, halves=halves, packs=packs)
        ok = lambda x: "pass" if lines[x] else "fail"  # noqa: E731
        md += [f"## Arm {arm} ({label}): {v}", "", "| line | needs | result | |", "|---|---|---|---|",
               f"| 1 evidence | >= 200 disagreements | {n} | {ok('evidence')} |",
               f"| 2 gain | pooled low > 0 | {f(pooled)} | {ok('gain')} |",
               f"| 3 consistent | > 0 in >= 4 of 5 sets | {sum(x[0] > 0 for x in per_set.values())} of {len(sets)} | {ok('consistent')} |",
               "| 4 confirmed | > 0 in both time halves | " + ", ".join(f"{h} {f(x)}" for h, x in halves.items()) + f" | {ok('confirmed')} |",
               "| 5 no pack worse | no pack's high < 0 | " + ", ".join(f"P{pk} {f(x)}" for pk, x in packs.items()) + f" | {ok('no_pack_worse')} |", "",
               "| set | disagreements | gap |", "|---|---:|---:|"]
        md += [f"| {sc} | {sum(inarm(r) and r['sc'] == sc for r in flat)} | {f(x)} |" for sc, x in per_set.items()] + [""]

    def table(title, groups):
        rows = [f"| {g} | {sum(map(w, flat))} | {f(ci(w))} |" for g, w in groups if any(map(w, flat))]
        return [f"## {title} (reported)", "", "| | n | gap |", "|---|---:|---:|", *rows, ""]

    md += table("By how far the land's value is above the shipped top card's",
                [(f"{lo} to {hi} pp", lambda r, lo=lo, hi=hi: lo <= r["margin"] < hi) for lo, hi in ((0, .25), (.25, .5), (.5, 1), (1, 1.5), (1.5, 9))])
    md += table("By color fit of the land", [(x, lambda r, x=x: r["fit"] == x) for x in sorted({r["fit"] for r in flat})])
    md += table("By what the drafter took", [(x, lambda r, x=x: r["took"] == x) for x in ("land", "top", "other")])
    n_rows = sum(len(d["rows"]) for sc in sets for d in res[sc])
    skips = sum("skip" in r for sc in sets for d in res[sc] for r in d["rows"])
    n = max(1, len(flat))
    wh = cluster_ci({f"{sc}:{d['draft']}": list(d["whole"].values()) for sc in sets for d in res[sc]})
    md += [f"The land made its arm's final deck in {sum(r['land_in_deck'] for r in flat) / n:.0%} of disagreements, the shipped top card in "
           f"{sum(r['top_in_deck'] for r in flat) / n:.0%}; both arms ended with the same deck in {sum(r['same_deck'] for r in flat) / n:.0%}.", "",
           f"Scored by the half model that chose (optimistic): {f(ci(lambda r: True, 'gap_in'))}.", "",
           f"Whole drafts made by the bot, no shift minus shipped: {f(wh)} pp per draft.", "",
           f"{sum(len(res[sc]) for sc in sets)} drafts, {n_rows} pick-directions, {len(flat)} disagreements, {skips} skipped (no legal deck)."]
    (out / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(dict(arms=verdicts, whole=wh, skips=skips), indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pools", "run"):
        s = sub.add_parser(name)
        for x in ("set", "halves", "out"):
            s.add_argument(x)
        if name == "pools":
            s.add_argument("--drafts", type=int, default=150)
            s.add_argument("--seed", type=int, default=1212)
        else:
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument("--timing", action="store_true")
            s.add_argument("--fmt", default="bo1")
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"pools": das.cmd_pools, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
