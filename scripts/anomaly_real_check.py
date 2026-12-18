"""Do off-color Anomalies cost real games? Checks D (dead Anomaly in the deck) and P (the pick itself). docs/anomaly_color/RULE2.md

    python scripts/anomaly_real_check.py d      HALVES OUT [--jobs 6]
    python scripts/anomaly_real_check.py p      HALVES OUT HELP [--jobs 6]
    python scripts/anomaly_real_check.py report OUT

HALVES = the split-half tree of docs/land_rank_sim, HELP = the help values of docs/deck_help. The 17Lands files are only read.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anomaly_color_sim as acs  # noqa: E402
import deck_aware_pick_check as chk  # noqa: E402
import deck_aware_pick_split as das  # noqa: E402

SC = "TRK"
AN = {"Artificial Anomaly": "B", "Gaseous Anomaly": "U", "Spatial Anomaly": "R", "Subspace Anomaly": "W", "Temporal Anomaly": "G"}
EVENTS = ("PremierDraft", "Sealed")
REPS = 2000


# ---------------------------------------------------------------- pure parts (unit-tested)
def deck_group(deck: dict[str, int], main: str, splash: str) -> str | None:
    """'dead': an Anomaly whose color is in neither main nor splash colors and none in color; 'in': in color and none dead; else None."""
    cols = (main or "") + (splash or "")
    kinds = {AN[a] in cols for a, n in deck.items() if a in AN and n > 0}
    if kinds == {False}:
        return "dead"
    if kinds == {True}:
        return "in"
    return None


def strat_effect(units: list[tuple], reps: int = REPS, seed: int = 0) -> dict:
    """units = (stratum, treated: bool, sum, n) per cluster. Mean (sum/n) of treated minus control within each stratum, weighted by the
    treated n of the stratum; strata without both groups are dropped. 95% interval: bootstrap of clusters within stratum x group."""
    import numpy as np

    by: dict = {}
    for s, t, sm, n in units:
        by.setdefault(s, {True: [], False: []})[bool(t)].append((sm, n))
    rng = np.random.default_rng(seed)
    est, boots, w_all, dropped = 0.0, np.zeros(reps), 0.0, 0
    for s, g in by.items():
        if not g[True] or not g[False]:
            dropped += sum(n for _, n in g[True])
            continue
        tt, cc = np.array(g[True], float), np.array(g[False], float)
        w = tt[:, 1].sum()
        est += w * (tt[:, 0].sum() / tt[:, 1].sum() - cc[:, 0].sum() / cc[:, 1].sum())
        it, ic = rng.integers(0, len(tt), (reps, len(tt))), rng.integers(0, len(cc), (reps, len(cc)))
        boots += w * (tt[it, 0].sum(1) / tt[it, 1].sum(1) - cc[ic, 0].sum(1) / cc[ic, 1].sum(1))
        w_all += w
    if not w_all:
        return dict(mean=float("nan"), low=float("nan"), high=float("nan"), n_treated=0, n_control=0, dropped=dropped)
    return dict(mean=100 * est / w_all, low=100 * float(np.quantile(boots / w_all, 0.025)), high=100 * float(np.quantile(boots / w_all, 0.975)),
                n_treated=sum(len(g[True]) for g in by.values()), n_control=sum(len(g[False]) for g in by.values()), dropped=dropped)


# ---------------------------------------------------------------- data
def _game_files() -> dict[str, Path]:
    from sealed_lab.ingest import registry

    return {f.event: Path(f.path) for f in registry.files(SC, include_shared=False) if f.kind == "game" and f.event in EVENTS}


def _games(path: Path, extra: list[str]):
    import polars as pl

    with gzip.open(path, "rb") as fh:
        head = fh.readline().decode("utf-8")
    cols = next(csv.reader([head]))
    keep = ["draft_id", "build_index", "draft_time", "main_colors", "splash_colors", "won", "user_game_win_rate_bucket"] + \
        [c for c in cols if c in extra]
    pos = [cols.index(c) for c in keep]          # by position: polars reads names with escaped quotes differently
    with gzip.open(path, "rb") as fh:
        df = pl.read_csv(fh.read(), columns=pos, infer_schema_length=0)
    df.columns = keep
    return df.with_columns((pl.col("won") == "True").cast(pl.Int8).alias("won"))


# ---------------------------------------------------------------- check D
_E: dict = {}


def _dinit(halves: str) -> None:
    das._winit(halves, SC, "bo1")
    m = das._W["A"]["model"]                     # the pick scripts' name map leaves basics out; real decks have them
    for r in m.cards.filter(m.cards["is_basic"]).select("card_id", "name").iter_rows(named=True):
        das._W["names"].setdefault(r["name"], int(r["card_id"]))


def _expect(deck: dict[str, int]) -> float | None:
    ids = das._ids(deck)
    if sum(ids.values()) < 40:
        return None
    return sum(das._W[h]["model"].evaluate(ids, "bo1").game_wr for h in ("A", "B")) / 2


def cmd_d(a) -> None:
    import polars as pl

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut = json.loads((Path(a.halves) / "fits" / f"{SC}_A.json").read_text(encoding="utf-8"))["cut"]
    rows = []
    for ev, path in _game_files().items():
        with gzip.open(path, "rb") as fh:
            deck_cols = [c for c in next(csv.reader([fh.readline().decode("utf-8")])) if c.startswith("deck_")]
        df = _games(path, deck_cols)
        has = pl.any_horizontal([pl.col(f"deck_{x}").cast(pl.Int16) > 0 for x in AN if f"deck_{x}" in df.columns])
        df = df.filter(has)
        builds = df.unique(["draft_id", "build_index"], keep="first")
        jobs, meta = [], []
        for r in builds.iter_rows(named=True):
            deck = {c[5:]: int(r[c]) for c in deck_cols if r[c] not in (None, "", "0")}
            g = deck_group(deck, r["main_colors"], r["splash_colors"])
            if g:
                jobs.append(deck)
                meta.append((r["draft_id"], r["build_index"], g))
        t0 = time.time()
        with cf.ProcessPoolExecutor(a.jobs, initializer=_dinit, initargs=(a.halves,)) as ex:
            exp = list(ex.map(_expect, jobs, chunksize=64))
        print(f"{ev}: {len(jobs)} builds scored in {time.time() - t0:.0f}s", flush=True)
        e = {(d, b): (g, x) for (d, b, g), x in zip(meta, exp) if x is not None}
        for r in df.select("draft_id", "build_index", "draft_time", "won", "user_game_win_rate_bucket").iter_rows(named=True):
            k = (r["draft_id"], r["build_index"])
            if k in e:
                rows.append(dict(ev=ev, draft=r["draft_id"], held=r["draft_time"] >= cut, bucket=r["user_game_win_rate_bucket"] or "none",
                                 group=e[k][0], won=r["won"], exp=e[k][1]))
    (out / "d_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"check D: {len(rows)} games", flush=True)


# ---------------------------------------------------------------- check P
def _pinit(halves: str, help_out: str) -> None:
    acs._winit(halves, help_out)


def _first_choice(job: tuple) -> dict | None:
    draft, picks = job
    taken: list[str] = []
    for q in picks:
        pack = [nm for nm, c in q["pack"].items() for _ in range(c)]
        if any(x in AN for x in pack):
            ref = acs.choose("A", False, pack, taken)
            if ref in AN:
                new = acs.choose("A", True, pack, taken)
                if new != ref:
                    return dict(draft=draft, k=q["k"], made=len(taken), ref=ref, new=new, pick=q["pick"], bucket=q["bucket"])
        taken.append(q["pick"])
    return None


def _drafts(path: Path, ids: set[str]):
    """Yields (draft_id, picks in order) for drafts in `ids`; the file keeps each draft's rows together (checked)."""
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        ix = {c: i for i, c in enumerate(next(rd))}
        pack_cols = [(c[10:], i) for c, i in ix.items() if c.startswith("pack_card_")]
        cur, rows = None, []
        for row in rd:
            d = row[ix["draft_id"]]
            if d != cur:
                if cur is not None and cur in ids and len(rows) == 42:
                    yield cur, sorted(rows, key=lambda q: q["k"])
                assert d not in seen, f"draft {d} not contiguous"
                seen.add(d)
                cur, rows = d, []
            if d in ids:
                rows.append(dict(k=int(row[ix["pack_number"]]) * 14 + int(row[ix["pick_number"]]), pick=row[ix["pick"]],
                                 bucket=row[ix["user_game_win_rate_bucket"]] or "none",
                                 pack={nm: int(row[i]) for nm, i in pack_cols if row[i] not in ("", "0")}))
        if cur is not None and cur in ids and len(rows) == 42:
            yield cur, sorted(rows, key=lambda q: q["k"])


def cmd_p(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = _games(_game_files()["PremierDraft"], [])
    res = {d: [int(x) for x in w] for d, w in g.group_by("draft_id").agg("won").iter_rows()}
    pick_path, _ = chk._files(SC)
    t0, found, n = time.time(), [], 0
    with cf.ProcessPoolExecutor(a.jobs, initializer=_pinit, initargs=(a.halves, a.help)) as ex:
        for r in ex.map(_first_choice, _drafts(pick_path, set(res)), chunksize=32):
            n += 1
            if r:
                r["games"] = res[r["draft"]]
                found.append(r)
            if n % 5000 == 0:
                print(f"{n} drafts, {len(found)} choice points, {time.time() - t0:.0f}s", flush=True)
    (out / "p_rows.json").write_text(json.dumps(dict(n_drafts=n, rows=found)), encoding="utf-8")
    print(f"check P: {n} drafts, {len(found)} choice points", flush=True)


# ---------------------------------------------------------------- report
def cmd_report(a) -> None:
    out = Path(a.out)
    d = json.loads((out / "d_rows.json").read_text(encoding="utf-8"))
    p = json.loads((out / "p_rows.json").read_text(encoding="utf-8"))

    def d_units(rows):
        cl: dict = {}
        for r in rows:
            k = (r["ev"], r["draft"], r["group"])
            c = cl.setdefault(k, [f"{r['ev']}|{r['bucket']}", r["group"] == "dead", 0.0, 0])
            c[2] += r["won"] - r["exp"]
            c[3] += 1
        return [tuple(v) for v in cl.values()]

    D = strat_effect(d_units(d))
    D_held = strat_effect(d_units([r for r in d if r["held"]]))
    raw = {g: sum(r["won"] for r in d if r["group"] == g) / max(1, sum(r["group"] == g for r in d)) for g in ("dead", "in")}
    exp = {g: sum(r["exp"] for r in d if r["group"] == g) / max(1, sum(r["group"] == g for r in d)) for g in ("dead", "in")}

    rows = p["rows"]
    took = [r for r in rows if r["pick"] in (r["ref"], r["new"])]
    P = strat_effect([(f"{r['bucket']}|{'late' if r['made'] >= 15 else 'early'}", r["pick"] == r["ref"], sum(r["games"]), len(r["games"]))
                      for r in took])
    f = lambda e: f"{e['mean']:+.2f} pp [{e['low']:+.2f}, {e['high']:+.2f}]"  # noqa: E731
    cost = (D["high"] < 0 and P["mean"] <= 0) or (P["high"] < 0 and D["mean"] <= 0)
    verdict = "OFF-COLOR ANOMALIES COST GAMES" if cost else "NO COST FOUND"
    md = [f"# Result 2: off-color Anomalies in real games (TRK) - {verdict}", "",
          "| check | effect (95% interval) | groups |", "|---|---|---|",
          f"| D: dead Anomaly in the deck, vs in color (residual vs the model) | {f(D)} | {D['n_treated']} dead / {D['n_control']} in-color "
          f"draft-groups |",
          f"| P: took the Anomaly today's order wants, vs the card the penalized order wants | {f(P)} | {P['n_treated']} took the Anomaly / "
          f"{P['n_control']} took the other card |", "",
          "## Reported, not decided on", "",
          f"- D on held-out drafts only: {f(D_held)} ({D_held['n_treated']} dead / {D_held['n_control']} in-color).",
          f"- D without the model: raw game win rate dead {raw['dead']:.1%} vs in color {raw['in']:.1%}; expected by the model "
          f"{exp['dead']:.1%} vs {exp['in']:.1%}.",
          f"- P: {p['n_drafts']} drafts read, {len(rows)} with a choice point; the drafter took the Anomaly in "
          f"{sum(r['pick'] == r['ref'] for r in rows)}, the other card in {sum(r['pick'] == r['new'] for r in rows)}, a third card in "
          f"{len(rows) - len(took)}.",
          f"- Units of strata without both groups, left out: D {D['dropped']} games, P {P['dropped']} games."]
    (out / "RESULT2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "result2.json").write_text(json.dumps(dict(verdict=verdict, D=D, D_held=D_held, P=P, raw=raw, exp=exp), indent=1), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("d")
    s.add_argument("halves")
    s.add_argument("out")
    s.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("p")
    s.add_argument("halves")
    s.add_argument("out")
    s.add_argument("help")
    s.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"d": cmd_d, "p": cmd_p, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
