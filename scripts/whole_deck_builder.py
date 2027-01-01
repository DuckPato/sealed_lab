"""The Deck Builder that judges cards by the whole deck against today's, on real drafted pools: the test of docs/whole_deck/builder/RULE.md.

    python scripts/whole_deck_builder.py fit    SET PART SRC OUT [--jobs N]     (PART = even or odd: model and layer from that part's events only)
    python scripts/whole_deck_builder.py build  OUT --src SRC [--pools 60] [--jobs 4]     (both builders' decks for pools of the other part; no result is read)
    python scripts/whole_deck_builder.py judge  OUT [--drawn RESULT.json]       (both decks under the other part's model and layer)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_first_picks as rf  # noqa: E402

SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
OTHER = dict(even="odd", odd="even")
FMT, PP, SEED, BOOT = "dbo1", 24.75, 1261, 4000


def home_of(out: Path, sc: str, part: str) -> Path:
    return out / "homes" / f"{sc}_{part}"


def cmd_fit(a) -> None:
    import polars as pl

    sc, src = a.set.upper(), Path(a.src).resolve() / "sets" / a.set.upper()
    home = home_of(Path(a.out).resolve(), sc, a.part)
    if home.exists():
        shutil.rmtree(home)
    dst = home / "sets" / sc
    first = pl.read_parquet(src / "corpus" / "games.parquet", columns=["draft_id", "draft_time"]).group_by("draft_id").agg(pl.col("draft_time").min())
    rf.cut_corpus(src / "corpus", dst / "corpus", a.part, int(np.median(first.select(rf._day("draft_time")).to_series().to_numpy())))
    shutil.copytree(src / "cache", dst / "cache", ignore=shutil.ignore_patterns("vcache*", "validation*", "when_to_play*", "creature_support*", "explain_ref*"))
    os.environ["SEALED_LAB_HOME"] = str(home)
    from sealed_lab import deck_fit
    from sealed_lab.model import pipeline

    t0 = time.time()
    pipeline.calculate(sc, progress=lambda f, m: None, n_jobs=a.jobs, **dict(rf.MODEL_OPTS, **pipeline.QUICK_OPTIONS, quick=True, draft_formats=True, draft_boot=2))
    t1 = time.time()
    print(f"{sc} {a.part}: model {t1 - t0:.0f}s, layer {deck_fit.ensure(sc)} {time.time() - t1:.0f}s", flush=True)


def _build(j) -> list[dict]:
    out, sc, values, ids = j
    import polars as pl

    os.environ["SEALED_LAB_HOME"] = str(home_of(Path(out), sc, values))
    from sealed_lab import config, deck_fit
    from sealed_lab.deck import builder as B

    real = deck_fit.for_model
    pools = pl.read_parquet(config.corpus_dir(sc).parent / "pools_other.parquet")
    rows = []
    for did in ids:
        pool = {int(c): int(n) for c, n in pools.filter(pl.col("draft_id") == did).select("card_id", "n").iter_rows()}
        for arm in ("today", "whole"):
            deck_fit.for_model = real if arm == "whole" else (lambda model, fmt=None: None)
            m, t0 = B.load_model(sc), time.time()
            try:
                r = B.build(m, pool, FMT, n_decks=1, families=False).decks[0]
            except ValueError:
                break
            rows.append(dict(set=sc, values=values, id=did, arm=arm, seconds=time.time() - t0, colors=r.colors,
                             deck={int(c.card_id): int(c.count) for c in r.cards if c.card_id is not None}))
    deck_fit.for_model = real
    return rows


def cmd_build(a) -> None:
    import polars as pl

    out, jobs = Path(a.out).resolve(), []
    for sc in SETS:
        src = Path(a.src).resolve() / "sets" / sc / "corpus"
        for values in ("even", "odd"):
            v = home_of(out, sc, values) / "sets" / sc
            used = pl.read_parquet(v / "corpus" / "games.parquet", columns=["draft_id"])["draft_id"].unique()
            ev = pl.read_parquet(src / "games.parquet", columns=["draft_id", "event"]).filter((pl.col("event") == "PremierDraft") & ~pl.col("draft_id").is_in(used.implode()))["draft_id"].unique()
            pools = pl.read_parquet(src / "pools.parquet").filter(pl.col("draft_id").is_in(ev.implode()))
            size = pools.group_by("draft_id").agg(pl.col("n").cast(pl.Int32).sum()).filter(pl.col("n").is_between(38, 50))["draft_id"].sort().to_list()
            pick = [size[i] for i in np.random.default_rng([SEED, SETS.index(sc), values == "odd"]).permutation(len(size))[:a.pools]]
            pools.filter(pl.col("draft_id").is_in(pick)).write_parquet(v / "pools_other.parquet")
            jobs += [(str(out), sc, values, pick[k:k + 10]) for k in range(0, len(pick), 10)]
    t0, rows = time.time(), []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_build, jobs):
            rows += r
    (out / "decks.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} decks in {time.time() - t0:.0f}s; seconds each", {x: round(float(np.mean([r['seconds'] for r in rows if r['arm'] == x])), 2) for x in ("today", "whole")})


def _judge(j) -> list[dict]:
    """Differences whole - today, in points, by the other part's numbers: everything of today's model, fit, speed; and the same by the builder's own."""
    out, sc, values, rows = j
    got = []
    for who in (OTHER[values], values):
        os.environ["SEALED_LAB_HOME"] = str(home_of(Path(out), sc, who))
        from sealed_lab.deck import builder as B
        from sealed_lab.model import artifact

        m = artifact.SetModel.load(sc)
        ca, one = m.card_arrays, {}
        for r in rows:
            d = {int(k): int(v) for k, v in r["deck"].items()}
            total = float(m.logit(d, FMT))
            fit, speed = m.fit(FMT).parts(m.copies(d))
            one[(r["id"], r["arm"])] = dict(plain=total - fit - speed, fit=fit, speed=speed, lands=sum(n for c, n in d.items() if ca.is_land[c]),
                                            creatures=sum(n for c, n in d.items() if ca.is_creature[c] and not ca.is_land[c]), deck=d)
        got.append(one)
        del B
    res = []
    for did in sorted({r["id"] for r in rows}):
        if (did, "whole") not in got[0]:
            continue
        x = dict(set=sc, values=values, id=did)
        for name, one in zip(("out", "in"), got):
            a, b = one[(did, "whole")], one[(did, "today")]
            x |= {f"{name}_{k}": PP * (a[k] - b[k]) for k in ("plain", "fit", "speed")}
        a, b = got[0][(did, "whole")], got[0][(did, "today")]
        x |= dict(lands=a["lands"] - b["lands"], creatures=a["creatures"] - b["creatures"], whole_lands=a["lands"], whole_creatures=a["creatures"],
                  changed=sum(abs(a["deck"].get(c, 0) - b["deck"].get(c, 0)) for c in set(a["deck"]) | set(b["deck"])) / 2)
        res.append(x)
    return res


def cmd_judge(a) -> None:
    out = Path(a.out).resolve()
    rows = json.loads((out / "decks.json").read_text(encoding="utf-8"))
    jobs = [(str(out), sc, v, [r for r in rows if r["set"] == sc and r["values"] == v]) for sc in SETS for v in OTHER]
    with cf.ProcessPoolExecutor(2) as ex:
        R = [x for r in ex.map(_judge, jobs) for x in r]
    d = json.loads(Path(a.drawn).read_text(encoding="utf-8"))
    from sealed_lab.deck_fit import KEEP

    low = {k: max(0.0, min(d[k][s][1] for s in ("newest", "older"))) for k in KEEP}         # the lowest the shuffler test leaves each part at
    f = lambda k: np.array([x[k] for x in R])  # noqa: E731
    gain = f("out_plain") + f("out_fit") + f("out_speed")                                   # (KEEP is already in the layer)
    worst = f("out_plain") + sum(f(f"out_{k}") * low[k] / KEEP[k] for k in KEEP)
    rng, cells = np.random.default_rng(SEED), [np.flatnonzero((f("set") == s) & (f("values") == v)) for s in SETS for v in OTHER]
    ids = [rng.integers(0, len(c), (BOOT, len(c))) for c in cells]

    def mean(v, z=(2.5, 97.5)):
        b = np.mean([v[c][i].mean(1) for c, i in zip(cells, ids)], axis=0)
        return [float(np.mean([v[c].mean() for c in cells])), *(float(x) for x in np.percentile(b, z))]

    per = {s: float(np.mean([gain[(f("set") == s) & (f("values") == v)].mean() for v in OTHER])) for s in SETS}
    dirs = {v: float(np.mean([gain[(f("set") == s) & (f("values") == v)].mean() for s in SETS])) for v in OTHER}
    g, w = mean(gain), mean(worst)
    ok = dict(line1=g[1] > 0, line2=sum(x > 0 for x in per.values()) >= 4, line3=all(x > 0 for x in dirs.values()), line4=w[1] > 0)
    r = dict(pools=len(R), gain=g, lowest=w, low=low, per_set=per, directions=dirs, ok={k: bool(v) for k, v in ok.items()}, passes=bool(all(ok.values())),
             parts={k: mean(f(f"out_{k}")) for k in ("plain", "fit", "speed")}, by_the_builder={k: mean(f(f"in_{k}")) for k in ("plain", "fit", "speed")},
             changed=float(f("changed").mean()), same=float((f("changed") == 0).mean()), lands=float(f("lands").mean()), creatures=float(f("creatures").mean()),
             land_counts=np.bincount(f("whole_lands").astype(int)).tolist())
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    for n in ("set", "part", "src", "out"):
        f.add_argument(n)
    f.add_argument("--jobs", type=int, default=3)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--src", required=True)
    b.add_argument("--pools", type=int, default=60)
    b.add_argument("--jobs", type=int, default=4)
    j = sub.add_parser("judge")
    j.add_argument("out")
    j.add_argument("--drawn", required=True)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
