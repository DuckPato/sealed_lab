"""Live pick reading TRK's Anomaly lands as the color their ability needs, against today's default order. docs/anomaly_color/RULE.md

    python scripts/anomaly_color_sim.py pools  HALVES OUT --exclude ROOT [ROOT ...]
    python scripts/anomaly_color_sim.py run    HALVES OUT HELP [--jobs 6] [--limit N]
    python scripts/anomaly_color_sim.py report OUT

HALVES = the split-half tree of docs/land_rank_sim, HELP = the help values of docs/deck_help (HELP/help/TRK_A.json, _B.json).
All homes are scratch copies; the 17Lands files are only read.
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
import deck_help_sim as dhs  # noqa: E402
import soft_color_sim as scs  # noqa: E402
from land_rank_sim import cluster_ci  # noqa: E402
from pick_versatility_sim import seen_pack  # noqa: E402

SC, DRAFTS, SEED, STARTS = "TRK", 600, 1218, (0, 7, 14)
REF_HELP = "L1"                        # Live pick's default since 0.2.15: value + help on spells and lands
COLORS = "WUBRG"


# ---------------------------------------------------------------- pure part (unit-tested)
def arm_row(row: dict, label: str) -> dict | None:
    """The row the arm reads instead of `row`, or None when nothing changes: a nonbasic land read as "Colorless / Land" whose color
    identity holds colors is read as a spell of those colors."""
    ci = [c for c in COLORS if c in str(row.get("color_identity") or "")]
    if not row.get("is_land") or row.get("is_basic") or label != "Colorless / Land" or not ci:
        return None
    return dict(row, is_land=False, colors="".join(ci))


# ---------------------------------------------------------------- the simulated drafts
def _winit(halves: str, help_out: str) -> None:
    dhs._winit(halves, SC, help_out)


@lru_cache(maxsize=None)
def _fit(s: str, name: str, top: tuple[str, ...], arm: bool) -> int:
    from sealed_lab import live_pick as lp

    row = scs._C[s][name]["row"]
    best = 0
    for p in scs.completions(top):
        ps = dict(pool_open=False, top_colors=list(p))
        label, fit, _ = lp.classify_color_fit(row, ps)
        alt = arm_row(row, label) if arm else None
        if alt is not None:
            fit = lp.classify_color_fit(alt, ps)[1]
        best = max(best, fit)
    return best


def changed_cards(s: str) -> list[str]:
    from sealed_lab import live_pick as lp

    out = []
    for name, c in scs._C[s].items():
        if name == c["name"] and arm_row(c["row"], lp.classify_color_fit(c["row"], dict(pool_open=False, top_colors=["W", "U"]))[0]):
            out.append(name)
    return sorted(out)


def choose(s: str, arm: bool, pack: list[str], taken: list[str]) -> str:
    """dhs.choose with arm L1 (today's default order), the color fit read by `_fit` (arm or not)."""
    from sealed_lab import live_pick as lp

    cards, floor = scs._C[s], das._W[s]["shift"]
    top = scs.top_colors([cards[x] for x in taken if x in cards], dhs.BASE[1], floor)
    known = [x for x in dict.fromkeys(pack) if x in cards and not lp.is_basic_land(cards[x]["row"], x)]
    if not known:
        return pack[0]

    def key(x):
        c, fit = cards[x], _fit(s, x, top, arm)
        v = None if c["value"] is None else c["value"] + dhs.arm_help(REF_HELP, c["is_land"], c["help"])
        return scs.score(dhs.BASE, fit, v, len(taken), floor), fit, [-ord(ch) for ch in x]

    return max(known, key=key)


def draft(s: str, arm: bool, picks: list[dict], start: int) -> list[str]:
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
            built[key] = None if dd is None else (das._W[s]["model"].evaluate(dd, fmt).game_wr, das._W[o]["model"].evaluate(dd, fmt).game_wr)
        return built[key]

    for s, o in (("A", "B"), ("B", "A")):
        for k0 in STARTS:
            ref, new = draft(s, False, job["picks"], k0), draft(s, True, job["picks"], k0)
            n_diff = sum(a != b for a, b in zip(ref, new))
            if n_diff == 0:
                res[f"{s}|{k0}"] = [0.0, 0.0, 0]
                continue
            b, v = value(s, o, ref), value(s, o, new)
            if b is not None and v is not None:
                res[f"{s}|{k0}"] = [round((v[1] - b[1]) * 100, 4), round((v[0] - b[0]) * 100, 4), n_diff]
    agree = {}
    for name, arm in (("today", False), ("CI", True)):
        hit = [choose("A", arm, [nm for nm, c in q["pack"].items() for _ in range(c)],
                      [p["pick"] for p in job["picks"] if p["k"] < q["k"]]) == q["pick"] for q in job["picks"]]
        agree[name] = [sum(hit), len(hit)]
    return dict(draft=job["draft"], draft_time=job["draft_time"], res=res, agree=agree, seconds=round(time.time() - t0, 1))


def cmd_pools(a) -> None:
    old = {d["draft"] for r in a.exclude for d in json.loads((Path(r) / SC / "pools.json").read_text(encoding="utf-8"))["drafts"]}
    root = Path(a.out)
    das.cmd_pools(argparse.Namespace(set=SC, halves=a.halves, out=str(root), drafts=DRAFTS + len(old), seed=SEED))
    p = root / SC / "pools.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["drafts"] = [j for j in d["drafts"] if j["draft"] not in old][:DRAFTS]
    p.write_text(json.dumps(d), encoding="utf-8")
    print(f"{SC}: {len(d['drafts'])} drafts kept, {len(old)} used before and left out")


def cmd_run(a) -> None:
    out = Path(a.out) / SC
    rp = out / "rows.jsonl"
    done = {json.loads(x)["draft"] for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()} if rp.exists() else set()
    jobs = [j for j in json.loads((out / "pools.json").read_text(encoding="utf-8"))["drafts"] if j["draft"] not in done][: a.limit or None]
    _winit(a.halves, a.help)
    print("cards read differently:", {s: changed_cards(s) for s in ("A", "B")}, flush=True)
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.halves, a.help)) as ex:
        for n, r in enumerate(ex.map(_one, jobs), start=1):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{SC} {n}/{len(jobs)} {time.time() - t0:.0f}s ({r['seconds']}s)", flush=True)


def cmd_report(a) -> None:
    ds = [json.loads(x) for x in (Path(a.out) / SC / "rows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    mid = sorted(d["draft_time"] for d in ds)[len(ds) // 2]
    flat = []
    for d in ds:
        for k, v in d["res"].items():
            s, k0 = k.split("|")
            flat.append(dict(key=d["draft"], s=s, start=int(k0), half="later" if d["draft_time"] >= mid else "earlier", out=v[0], inn=v[1], n=v[2]))

    def ci(where, key="out"):
        g: dict[str, list[float]] = {}
        for r in flat:
            if where(r):
                g.setdefault(r["key"], []).append(r[key])
        return cluster_ci(g, level=0.95)

    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    pooled = ci(lambda r: True)
    halves = {h: ci(lambda r, h=h: r["half"] == h) for h in ("earlier", "later")}
    dirs = {s: ci(lambda r, s=s: r["s"] == s) for s in ("A", "B")}
    starts = {k: ci(lambda r, k=k: r["start"] == k) for k in STARTS}
    lines = {"1 gain": pooled[1] > 0, "2 confirmed": all(v[0] > 0 for v in halves.values()), "3 both directions": all(v[0] > 0 for v in dirs.values()),
             "4 no start worse": all(v[2] >= 0 for v in starts.values())}
    verdict = "PASS" if all(lines.values()) else "FAIL"
    changed = [r for r in flat if r["n"]]
    agree = {k: [sum(d["agree"][k][0] for d in ds), sum(d["agree"][k][1] for d in ds)] for k in ("today", "CI")}
    md = [f"# Result: Anomaly lands read by their color (TRK) - {verdict}", "",
          f"{len(ds)} held-out TRK Premier Draft drafts, starts at picks {', '.join(str(k + 1) for k in STARTS)}, both directions. Gap = the arm's "
          "final deck minus today's Live pick's, scored by the half model that did not choose (pp of game win rate, 95% intervals).", "",
          "| line | needs | measured | |", "|---|---|---|---|",
          f"| 1 gain | lower bound > 0 | {f(pooled)} | {'pass' if lines['1 gain'] else 'fail'} |",
          f"| 2 confirmed | > 0 in both time halves | earlier {f(halves['earlier'])}, later {f(halves['later'])} | {'pass' if lines['2 confirmed'] else 'fail'} |",
          f"| 3 both directions | > 0 both ways | A chooses {f(dirs['A'])}, B chooses {f(dirs['B'])} | {'pass' if lines['3 both directions'] else 'fail'} |",
          f"| 4 no start worse | no upper bound < 0 | " + ", ".join(f"pick {k + 1} {f(v)}" for k, v in starts.items()) + f" | {'pass' if lines['4 no start worse'] else 'fail'} |",
          "", "## Reported, not decided on", "",
          f"- Simulated drafts where at least one pick changed: {len(changed)} of {len(flat)} ({len(changed) / max(1, len(flat)):.1%}); picks changed in them: "
          f"{sum(r['n'] for r in changed) / max(1, len(changed)):.1f} on average.",
          f"- Gap over those drafts only: {f(ci(lambda r: r['n'] > 0))}; scored by the choosing half itself: {f(ci(lambda r: r['n'] > 0, 'inn'))}.",
          f"- Same pick as the drafter: today {agree['today'][0] / agree['today'][1]:.2%}, arm {agree['CI'][0] / agree['CI'][1]:.2%} "
          f"({agree['CI'][0] - agree['today'][0]:+d} of {agree['today'][1]} picks)."]
    (Path(a.out) / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (Path(a.out) / "result.json").write_text(json.dumps(dict(verdict=verdict, lines=lines, pooled=pooled, halves=halves, dirs=dirs,
                                                             starts={str(k): v for k, v in starts.items()}, agree=agree), indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pools")
    s.add_argument("halves")
    s.add_argument("out")
    s.add_argument("--exclude", nargs="+", required=True)
    s = sub.add_parser("run")
    s.add_argument("halves")
    s.add_argument("out")
    s.add_argument("help")
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"pools": cmd_pools, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
