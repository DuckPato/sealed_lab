"""Live pick order: one score with a color penalty that grows during the draft, against today's color groups. docs/soft_color/RULE.md

    python scripts/soft_color_sim.py playrates HALVES OUT POOLS_ROOT                  (OUT/playrates.json, from drafts not used below)
    python scripts/soft_color_sim.py pools     SET HALVES OUT STAGE --exclude ROOT [ROOT ...]    (STAGE = dev or test)
    python scripts/soft_color_sim.py run       SET HALVES OUT STAGE [--jobs 8] [--limit N] [--timing]
    python scripts/soft_color_sim.py report    OUT STAGE

HALVES = a split-half tree (homes/SET_A, homes/SET_B, fits/). All homes are scratch copies; the 17Lands files are only read.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_aware_pick_split as das  # noqa: E402
from land_rank_sim import cluster_ci  # noqa: E402
from pick_versatility_sim import pick_bot, seen_pack  # noqa: E402

COLORS = "WUBRG"
SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
FMT = {"SOS": "bo3"}                              # SOS has no Best of 1 Sealed model (its Bo1 games are a themed event, left out)
STAGES = {"dev": dict(drafts=40, seed=1213, starts=(0, 7)), "test": dict(drafts=200, seed=1214, starts=(0, 7, 14))}
KEEP_BASICS = False            # the committed test ran with True: the arm could take a basic land, which Live pick never suggests (see RESULT.md)
BINS = ((0, 3), (3, 7), (7, 14), (14, 21), (21, 28), (28, 42))         # picks already made
# arm name -> (kind, colors by, penalty P, full after N picks)
ARMS = {f"P{p}_N{n}_{c}": ("penalty", c, float(p), n) for p in (1, 2, 4) for n in (14, 28) for c in ("pips", "quality")}
ARMS |= {f"play_{c}": ("play", c, 0.0, 0) for c in ("pips", "quality")}


# ---------------------------------------------------------------- pure parts (unit-tested)
def top_colors(picked: list[dict], by: str, floor: float) -> tuple[str, ...]:
    """The (up to) two colors of the picks so far. `by` = "pips": most colored mana symbols, as today. "quality": the most value above
    `floor` (the weakest spell of a typical deck), a card of several colors split evenly."""
    w = dict.fromkeys(COLORS, 0.0)
    n = dict.fromkeys(COLORS, 0)
    for c in picked:
        cols = c["colors"]
        if c["is_land"] or not cols:
            continue
        for x in cols:
            n[x] += 1
            w[x] += c["pips"].get(x, 1) if by == "pips" else max(0.0, (c["value"] if c["value"] is not None else floor) - floor) / len(cols)
    have = [x for x in COLORS if n[x]]
    return tuple(sorted(have, key=lambda x: (-w[x], -n[x], COLORS.index(x)))[:2])


def completions(top: tuple[str, ...]) -> list[str]:
    """The color pairs the picks so far leave open."""
    pairs = [a + b for i, a in enumerate(COLORS) for b in COLORS[i + 1:]]
    return [p for p in pairs if set(top) <= set(p)]


def score(arm: tuple, fit: int, value: float | None, n_made: int, floor: float, play: dict | None = None) -> float:
    """One number per card. `value` already holds the land adjustment; `fit` 3 on-color / colorless, 2 partial, 1 off-color."""
    if value is None:
        return -99.0
    kind, by, p, full = arm
    if kind == "penalty":
        return value - p * min(1.0, n_made / full) * {3: 0.0, 2: 0.5, 1: 1.0}[fit]
    gain = value - floor
    b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= n_made < hi)
    return play[by][str(fit)][b] * max(0.0, gain) + min(0.0, gain)


# ---------------------------------------------------------------- workers
_C: dict = {}


def _winit(halves: str, sc: str, out: str) -> None:
    from sealed_lab import live_pick as lp

    das._winit(halves, sc, FMT.get(sc, "bo1"))
    _C["play"] = json.loads((Path(out) / "playrates.json").read_text(encoding="utf-8"))["rates"]
    for s in ("A", "B"):
        _C[s] = _cards(lp, das._W[s]["rows"], das._W[s]["shift"])


def _cards(lp, rows: list[dict], shift: float) -> dict[str, dict]:
    """{name: card} with the value Live pick ranks by (lands moved down by the shipped share of `shift`)."""
    out = {}
    for r in rows:
        b = r.get("beta")
        v = None if b is None or b != b else float(b) * lp.PP_SCALE + (shift * lp.LAND_SHIFT_SCALE if r["is_land"] else 0.0)
        out.setdefault(r["name"], dict(name=r["name"], row=r, value=v, is_land=bool(r["is_land"]), pips=lp._card_pips(r),
                                       colors=[c for c in COLORS if c in str(r["colors"] or "")]))
    for c in list(out.values()):
        out.setdefault(c["name"].split(" // ")[0], c)
    return out


@lru_cache(maxsize=None)
def _fit(s: str, name: str, top: tuple[str, ...]) -> int:
    """Live pick's own color reading of the card, in the best pair the picks so far leave open."""
    from sealed_lab import live_pick as lp

    row = _C[s][name]["row"]
    return max(lp.classify_color_fit(row, dict(pool_open=False, top_colors=list(p)))[1] for p in completions(top))


def choose(s: str, arm: tuple | None, pack: list[str], taken: list[str]) -> str:
    """The arm's top card; None = today's Live pick ("Color fit first")."""
    from sealed_lab import live_pick as lp

    W = das._W[s]
    if arm is None:
        r = lp.rank_pack_from_rows(das._W["sc"], W["rows"], pack, taken, fmt=das._W["fmt"], sort="color_fit", provisional=W["prov"],
                                   arena_ids=W["aids"], land_shift_pp=W["shift"] * lp.LAND_SHIFT_SCALE)
        return pick_bot([c["name"] for c in r.get("cards") or []], pack)
    cards = _C[s]
    top = top_colors([cards[x] for x in taken if x in cards], arm[1], W["shift"])
    known = [x for x in dict.fromkeys(pack) if x in cards and (KEEP_BASICS or not lp.is_basic_land(cards[x]["row"], x))]
    if not known:
        return pack[0]
    return max(known, key=lambda x: (score(arm, _fit(s, x, top), cards[x]["value"], len(taken), W["shift"], _C["play"]),
                                     _fit(s, x, top), [-ord(ch) for ch in x]))


def draft(s: str, arm: tuple | None, picks: list[dict], start: int) -> list[str]:
    """42 picks: the drafter's real ones before `start`, the arm's after, from the real packs the drafter saw."""
    real = {q["k"]: q["pick"] for q in picks}
    mine = {k: v for k, v in real.items() if k < start}
    for q in picks:
        k = q["k"]
        if k in mine:
            continue
        pack = seen_pack([nm for nm, c in q["pack"].items() for _ in range(c)], k, real, mine)
        if pack:
            mine[k] = choose(s, arm, pack, [mine[i] for i in sorted(mine)])
    return [mine[i] for i in sorted(mine)]


def _one(job: dict) -> dict:
    t0 = time.time()
    fmt, res, built = das._W["fmt"], {}, {}

    def value(s, o, cards):
        key = (s, tuple(sorted(cards)))
        if key not in built:
            d = das._build(s, das._ids({x: cards.count(x) for x in set(cards)}))
            dd = None if d is None else das._deck_dict(d)
            built[key] = None if dd is None else (das._W[s]["model"].evaluate(dd, fmt).game_wr, das._W[o]["model"].evaluate(dd, fmt).game_wr, d.colors)
        return built[key]

    for s, o in (("A", "B"), ("B", "A")):
        for k0 in job["starts"]:
            base = value(s, o, draft(s, None, job["picks"], k0))
            for name in job["arms"]:
                v = value(s, o, draft(s, ARMS[name], job["picks"], k0))
                if base is not None and v is not None:
                    res[f"{s}|{k0}|{name}"] = [round((v[1] - base[1]) * 100, 4), round((v[0] - base[0]) * 100, 4), v[2], base[2]]
    agree = {}
    for name in [None, *job["arms"]]:
        hit = [choose("A", ARMS[name] if name else None, [nm for nm, c in q["pack"].items() for _ in range(c)],
                      [p["pick"] for p in job["picks"] if p["k"] < q["k"]]) == q["pick"] for q in job["picks"]]
        agree[name or "shipped"] = [sum(hit), len(hit)]
    return dict(draft=job["draft"], draft_time=job["draft_time"], res=res, agree=agree, seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------- commands
def cmd_playrates(a) -> None:
    """How often a taken card made the played deck, by its fit at the time and the picks already made (drafts of an earlier test)."""
    tot = {by: {f: [[0, 0] for _ in BINS] for f in ("1", "2", "3")} for by in ("pips", "quality")}
    n = 0
    for sc in SETS:
        das._winit(a.halves, sc, FMT.get(sc, "bo1"))
        from sealed_lab import live_pick as lp

        _C["A"] = _cards(lp, das._W["A"]["rows"], das._W["A"]["shift"])
        _fit.cache_clear()
        for job in json.loads((Path(a.pools_root) / sc / "pools.json").read_text(encoding="utf-8"))["drafts"]:
            n += 1
            taken: list[dict] = []
            for p in job["picks"]:
                c = _C["A"].get(p["pick"])
                if c is None or c["row"].get("is_basic"):
                    continue
                b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= p["k"] < hi)
                for by in tot:
                    f = _fit("A", c["name"], top_colors(taken, by, das._W["A"]["shift"]))
                    t = tot[by][str(f)][b]
                    t[0] += job["deck"].get(p["pick"], 0) > 0
                    t[1] += 1
                taken.append(c)
    rates = {by: {f: [round(x / max(1, y), 3) for x, y in v] for f, v in d.items()} for by, d in tot.items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "playrates.json").write_text(json.dumps(dict(drafts=n, bins=BINS, rates=rates, counts=tot), indent=1), encoding="utf-8")
    for by in rates:
        for f in ("3", "2", "1"):
            print(by, {"3": "on", "2": "partial", "1": "off"}[f], rates[by][f], [t[1] for t in tot[by][f]])


def cmd_pools(a) -> None:
    sc = a.set.upper()
    old = {d["draft"] for r in a.exclude for d in json.loads((Path(r) / sc / "pools.json").read_text(encoding="utf-8"))["drafts"]}
    want = STAGES[a.stage]["drafts"]
    root = Path(a.out) / a.stage
    das.cmd_pools(argparse.Namespace(set=sc, halves=a.halves, out=str(root), drafts=want + len(old), seed=STAGES[a.stage]["seed"]))
    p = root / sc / "pools.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["drafts"] = [j for j in d["drafts"] if j["draft"] not in old][:want]
    p.write_text(json.dumps(d), encoding="utf-8")
    print(f"{sc} {a.stage}: {len(d['drafts'])} drafts kept, {len(old)} of earlier stages excluded")


def cmd_run(a) -> None:
    sc = a.set.upper()
    out = Path(a.out) / a.stage / sc
    arms = list(ARMS) if a.stage == "dev" else [json.loads((Path(a.out) / "dev" / "result.json").read_text(encoding="utf-8"))["chosen"]]
    if arms == [None]:
        raise SystemExit("the dev stage chose no arm: nothing to test")
    rp = out / ("timing.jsonl" if a.timing else "rows.jsonl")
    done = {json.loads(x)["draft"] for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()} if rp.exists() and not a.timing else set()
    jobs = [dict(j, arms=arms, starts=STAGES[a.stage]["starts"]) for j in json.loads((out / "pools.json").read_text(encoding="utf-8"))["drafts"]
            if j["draft"] not in done][: a.limit or None]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, sc, a.out)) as ex:
        for n, r in enumerate(ex.map(_one, jobs), start=1):
            if a.timing:        # no outcome numbers in timing runs
                r = dict(draft=r["draft"], seconds=r["seconds"], n=len(r["res"]))
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{sc} {a.stage} {n}/{len(jobs)} {time.time() - t0:.0f}s ({r['seconds']}s)", flush=True)


def decide(pooled, per_set: dict, halves: dict, starts: dict) -> tuple[str, dict[str, bool]]:
    lines = dict(gain=pooled[1] > 0, consistent=sum(v[0] > 0 for v in per_set.values()) >= 4, confirmed=all(v[0] > 0 for v in halves.values()),
                 no_start_worse=not any(v[2] < 0 for v in starts.values()))
    return ("PASS" if all(lines.values()) else "FAIL"), lines


def cmd_report(a) -> None:
    root = Path(a.out) / a.stage
    flat, agree = [], {}
    for sc in SETS:
        ds = [json.loads(x) for x in (root / sc / "rows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        mid = sorted(d["draft_time"] for d in ds)[len(ds) // 2]
        for d in ds:
            for k, v in d["res"].items():
                s, k0, arm = k.split("|")
                flat.append(dict(sc=sc, key=f"{sc}:{d['draft']}", half="later" if d["draft_time"] >= mid else "earlier", dir=s,
                                 start=int(k0), arm=arm, out=v[0], inn=v[1], colors=v[2], base=v[3]))
            for k, (h, n) in d["agree"].items():
                t = agree.setdefault(k, [0, 0])
                t[0] += h
                t[1] += n

    def ci(where, key="out"):
        g: dict[str, list[float]] = {}
        for r in flat:
            if where(r):
                g.setdefault(r["key"], []).append(r[key])
        return cluster_ci(g, level=0.95)

    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    ag = lambda k: f"{agree[k][0] / agree[k][1]:.1%}"  # noqa: E731
    starts = STAGES[a.stage]["starts"]
    n_dr = len({r["key"] for r in flat})
    if a.stage == "dev":
        arms = {x: ci(lambda r, x=x: r["arm"] == x) for x in ARMS}
        best = max(arms, key=lambda x: arms[x][0])
        chosen = best if arms[best][0] > 0 else None
        md = ["# Stage 1: choosing the arm", "", f"{n_dr} drafts. Gap = the arm's final deck minus today's Live pick's, scored by the half model that",
              "did not choose (pp of game win rate, 95% intervals). These numbers only choose the arm; they decide nothing.", "",
              f"**Chosen: {chosen or 'none (no arm above 0)'}**", "", "| arm | gap | " + " | ".join(f"from pick {k + 1}" for k in starts) + " | same pick as the drafter |",
              "|---|---:|" + "---:|" * (len(starts) + 1)]
        for x in sorted(arms, key=lambda x: -arms[x][0]):
            md.append(f"| {x} | {f(arms[x])} | " + " | ".join(f"{ci(lambda r, x=x, k=k: r['arm'] == x and r['start'] == k)[0]:+.3f}" for k in starts) + f" | {ag(x)} |")
        md += [f"| today | | " + " | ".join("" for _ in starts) + f" | {ag('shipped')} |"]
        out = dict(chosen=chosen, arms=arms)
    else:
        arm = flat[0]["arm"]
        pooled = ci(lambda r: True)
        per_set = {sc: ci(lambda r, sc=sc: r["sc"] == sc) for sc in SETS}
        halves = {h: ci(lambda r, h=h: r["half"] == h) for h in ("earlier", "later")}
        st = {k: ci(lambda r, k=k: r["start"] == k) for k in starts}
        verdict, lines = decide(pooled, per_set, halves, st)
        ok = lambda x: "pass" if lines[x] else "fail"  # noqa: E731
        md = [f"# Result: {arm} against today's Live pick order", "", f"**Verdict: {verdict}**", "",
              f"{n_dr} drafts. Gap = the arm's final deck minus today's, scored by the half model that did not choose (pp of game win rate,",
              "95% intervals, bootstrap over drafts).", "", "| line | needs | result | |", "|---|---|---|---|",
              f"| 1 gain | pooled low > 0 | {f(pooled)} | {ok('gain')} |",
              f"| 2 consistent | > 0 in >= 4 of 5 sets | {sum(v[0] > 0 for v in per_set.values())} of 5 | {ok('consistent')} |",
              "| 3 confirmed | > 0 in both time halves | " + ", ".join(f"{h} {f(v)}" for h, v in halves.items()) + f" | {ok('confirmed')} |",
              "| 4 no start worse | no start's high < 0 | " + ", ".join(f"pick {k + 1}: {f(v)}" for k, v in st.items()) + f" | {ok('no_start_worse')} |", "",
              "| set | gap |", "|---|---:|", *[f"| {sc} | {f(v)} |" for sc, v in per_set.items()], "",
              f"Same pick as the drafter: today {ag('shipped')}, {arm} {ag(arm)}.", "",
              f"Final deck in other colors than today's: {sum(r['colors'] != r['base'] for r in flat) / len(flat):.0%}.", "",
              f"Scored by the half model that chose (optimistic): {f(ci(lambda r: True, 'inn'))}."]
        out = dict(arm=arm, verdict=verdict, lines=lines, pooled=pooled, per_set=per_set, halves=halves, starts=st, agree=agree)
    (root / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (root / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("playrates")
    for x in ("halves", "out", "pools_root"):
        s.add_argument(x)
    for name in ("pools", "run"):
        s = sub.add_parser(name)
        for x in ("set", "halves", "out"):
            s.add_argument(x)
        s.add_argument("stage", choices=list(STAGES))
        if name == "pools":
            s.add_argument("--exclude", nargs="+", required=True)
        else:
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument("--timing", action="store_true")
    s = sub.add_parser("report")
    s.add_argument("out")
    s.add_argument("stage", choices=list(STAGES))
    a = ap.parse_args()
    {"playrates": cmd_playrates, "pools": cmd_pools, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
