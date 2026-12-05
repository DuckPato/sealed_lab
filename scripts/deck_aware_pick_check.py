"""Deck-aware pick advice, steps 1 and 2 (descriptive; no model or app change). docs/deck_aware_pick/PLAN.md

    python scripts/deck_aware_pick_check.py cheap   SET HOME OUT [--drafts 1000] [--seed 1202]
    python scripts/deck_aware_pick_check.py builds  SET HOME OUT [--drafts 100]  [--seed 1202] [--jobs 10]
    python scripts/deck_aware_pick_check.py report  OUT

HOME is a byte-copied scratch home (SEALED_LAB_HOME is set to it; the real app home is never touched). The 17Lands files are
read where the set's registry points (read only). Format: the Sealed `bo1` model, which is what Live pick ranks with today.

Data per draft: the PremierDraft pick file gives, at every pick, the pack, the pool so far (cards taken BEFORE this pick) and
the card taken; the game file (joined by draft_id) gives the deck the drafter played (the build with the most games) and the
results.

cheap  (step 1a, no deck builds): on every pick of `--drafts` random drafts that have games, Live pick's top card (shipped
       order "Color fit first", the shipped land shift) and the plain-value top card; whether the drafter took it; whether the
       taken card is in the played deck.
builds (step 1b + step 2, `--drafts` random drafts, a subset of cheap's sample):
       1b at the overall picks 14 18 22 25 29 32 36 39 (0-based; 14 = pack 2 pick 1): deck-aware value of every nonbasic card
          in the pack, V(c) = game win rate of the builder's best deck from pool + c minus that from the pool alone (single
          search, draw 0). Compared with Live pick's top card. In-sample: the same model searches and scores, so the size of
          the gap is optimistic (step 3's split-half test is what would decide).
       2  the builder's best deck from the pool at picks 14 and 28 and from the full final pool, against the played deck:
          same main colors, and the share of the played deck's nonland cards that the projected deck also plays.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

BUILD_PICKS = (14, 18, 22, 25, 29, 32, 36, 39)
PROJ_PICKS = (14, 28)


def _setup(home: str) -> None:
    os.environ["SEALED_LAB_HOME"] = str(Path(home).resolve())
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def _files(sc: str) -> tuple[Path, Path]:
    from sealed_lab.ingest import registry

    fs = registry.files(sc, include_shared=False)
    pick = [Path(f.path) for f in fs if f.kind == "draft" and f.event == "PremierDraft"]
    game = [Path(f.path) for f in fs if f.kind == "game" and f.event == "PremierDraft"]
    if len(pick) != 1 or len(game) != 1:
        raise SystemExit(f"{sc}: expected one PremierDraft pick file and one game file, got {pick} {game}")
    return pick[0], game[0]


def _name_map(model) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in model.cards.select("card_id", "name", "front_name", "is_basic").iter_rows(named=True):
        if r["is_basic"]:
            continue
        out[r["name"]] = int(r["card_id"])
        if r["front_name"]:
            out.setdefault(r["front_name"], int(r["card_id"]))
    return out


def played_decks(game_path: Path) -> dict[str, dict]:
    """{draft_id: {deck: {name: n}, colors, games, wins}} - the build with the most games of each draft."""
    import polars as pl

    with gzip.open(game_path, "rb") as fh:
        header = fh.readline().decode("utf-8").rstrip("\r\n").split(",")
    deck_cols = [c for c in header if c.startswith("deck_")]
    cols = ["draft_id", "build_index", "main_colors", "won"] + deck_cols
    with gzip.open(game_path, "rb") as fh:
        df = pl.read_csv(fh.read(), columns=cols, infer_schema_length=0)
    df = df.with_columns(pl.col("build_index").cast(pl.Int32), (pl.col("won") == "True").alias("won"),
                         *[pl.col(c).cast(pl.Int16) for c in deck_cols])
    n = df.group_by("draft_id", "build_index").agg(pl.len().alias("g"))
    best = n.sort(["draft_id", "g", "build_index"], descending=[False, True, False]).unique("draft_id", keep="first")
    first = df.join(best, on=["draft_id", "build_index"]).unique(["draft_id", "build_index"], keep="first")
    tot = df.group_by("draft_id").agg(pl.len().alias("games"), pl.col("won").sum().alias("wins"))
    first = first.join(tot, on="draft_id")
    out = {}
    for r in first.iter_rows(named=True):
        deck = {c[5:]: int(r[c]) for c in deck_cols if r[c]}
        out[r["draft_id"]] = dict(deck=deck, colors=r["main_colors"] or "", games=int(r["games"]), wins=int(r["wins"]))
    return out


def read_drafts(pick_path: Path, ids: set[str]) -> dict[str, list[dict]]:
    """{draft_id: [pick rows in order]} for the drafts in `ids` (streamed; the file is read once)."""
    out: dict[str, list[dict]] = {}
    with gzip.open(pick_path, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        h = next(rd)
        ix = {c: i for i, c in enumerate(h)}
        pack_cols = [(c[10:], i) for c, i in ix.items() if c.startswith("pack_card_")]
        pool_cols = [(c[5:], i) for c, i in ix.items() if c.startswith("pool_")]
        i_id, i_pk, i_pi, i_pick = ix["draft_id"], ix["pack_number"], ix["pick_number"], ix["pick"]
        for row in rd:
            d = row[i_id]
            if d not in ids:
                continue
            pack = {nm: int(row[i]) for nm, i in pack_cols if row[i] not in ("", "0")}
            pool = {nm: int(row[i]) for nm, i in pool_cols if row[i] not in ("", "0")}
            out.setdefault(d, []).append(dict(k=int(row[i_pk]) * 14 + int(row[i_pi]), pick=row[i_pick], pack=pack, pool=pool))
    for d in out:
        out[d].sort(key=lambda r: r["k"])
    return out


def _sample(played: dict, n: int, seed: int) -> list[str]:
    ids = sorted(played)
    random.Random(seed).shuffle(ids)
    return ids[:n]


# ------------------------------------------------------------------------------------------------------------------ cheap
def cmd_cheap(a) -> None:
    _setup(a.home)
    from sealed_lab import live_pick as lp
    from sealed_lab.deck import builder

    sc = a.set.upper()
    model = builder.load_model(sc)
    pick_path, game_path = _files(sc)
    played = played_decks(game_path)
    ids = _sample(played, a.drafts, a.seed)
    drafts = read_drafts(pick_path, set(ids))
    _, rows, prov, aids = lp._load_model_rows(sc, "bo1")
    shift = lp.land_rank_shift_pp(sc, "bo1")
    out = Path(a.out) / sc
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "cheap_rows.jsonl", "w", encoding="utf-8") as fo:
        for n_d, d in enumerate(ids):
            picks = drafts.get(d) or []
            deck = played[d]["deck"]
            taken: list[str] = []
            for p in picks:
                pack = [nm for nm, c in p["pack"].items() for _ in range(c)]
                tops = {}
                for mode in ("color_fit", "value"):
                    r = lp.rank_pack_from_rows(sc, rows, pack, taken, fmt="bo1", sort=mode, provisional=prov, arena_ids=aids,
                                               land_shift_pp=shift)
                    cards = r.get("cards") or []
                    tops[mode] = cards[0]["name"] if cards else None
                    if mode == "color_fit":
                        fit = {c["name"]: c.get("color_fit") for c in cards}
                        val = {c["name"]: c.get("value_pp") for c in cards}
                pick = p["pick"]
                fo.write(json.dumps(dict(
                    draft=d, k=p["k"], pick=pick, top_fit=tops["color_fit"], top_val=tops["value"],
                    took_top_fit=pick == tops["color_fit"], took_top_val=pick == tops["value"],
                    pick_fit=fit.get(pick), pick_val=val.get(pick), top_fit_val=val.get(tops["color_fit"]),
                    pick_in_deck=deck.get(pick, 0) > 0, top_fit_in_deck=deck.get(tops["color_fit"] or "", 0) > 0,
                    top_val_in_deck=deck.get(tops["value"] or "", 0) > 0,
                    n_pick_rows=len(picks), games=played[d]["games"], wins=played[d]["wins"])) + "\n")
                taken.append(pick)
            if n_d % 100 == 99:
                print(f"{sc} cheap {n_d + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    print(f"{sc} cheap done: {len(ids)} drafts, {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------------- builds
_W: dict = {}


def _winit(home: str, sc: str) -> None:
    _setup(home)
    from sealed_lab import live_pick as lp
    from sealed_lab.deck import builder

    m = builder.load_model(sc)
    _, rows, prov, aids = lp._load_model_rows(sc, "bo1")
    _W.update(sc=sc, model=m, names=_name_map(m), rows=rows, prov=prov, aids=aids, shift=lp.land_rank_shift_pp(sc, "bo1"),
              is_land={int(r["card_id"]): bool(r["is_land"]) for r in m.cards.select("card_id", "is_land").iter_rows(named=True)})


def _ids(cards: dict[str, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for nm, n in cards.items():
        cid = _W["names"].get(nm)
        if cid is not None:
            out[cid] = out.get(cid, 0) + n
    return out


def _best(pool: dict[int, int]) -> tuple[float, dict[int, int], str] | None:
    """None when the builder cannot make a legal deck from the pool (e.g. too few cards it recognises)."""
    from sealed_lab.deck import builder

    try:
        res = builder.build(_W["model"], pool, "bo1", n_decks=1, families=False, n_jobs=1)
    except ValueError:
        _W["failed"] = _W.get("failed", 0) + 1
        return None
    d = res.decks[0]
    spells = {cl.card_id: cl.count for cl in d.cards if cl.card_id is not None and not _W["is_land"].get(cl.card_id, False)}
    return float(d.game_wr), spells, d.colors


def _one_draft(job: dict) -> dict:
    from sealed_lab import live_pick as lp

    t0 = time.time()
    picks, deck = job["picks"], job["deck"]
    by_k = {p["k"]: p for p in picks}
    out = dict(draft=job["draft"], rows=[], proj=[])
    taken_before = {p["k"]: [q["pick"] for q in picks if q["k"] < p["k"]] for p in picks}
    for k in BUILD_PICKS:
        p = by_k.get(k)
        if p is None:
            continue
        pool = _ids(p["pool"])
        b0 = _best(pool)
        if b0 is None:
            out.setdefault("skipped", []).append(k)
            continue
        base_wr = b0[0]
        pack = [nm for nm, c in p["pack"].items() for _ in range(c)]
        r = lp.rank_pack_from_rows(_W["sc"], _W["rows"], pack, taken_before[k], fmt="bo1", sort="color_fit",
                                   provisional=_W["prov"], arena_ids=_W["aids"], land_shift_pp=_W["shift"])
        ranked = [c["name"] for c in (r.get("cards") or [])]
        vals = {}
        for nm in dict.fromkeys(ranked):
            cid = _W["names"].get(nm)
            if cid is None:
                continue
            pl2 = dict(pool)
            pl2[cid] = pl2.get(cid, 0) + 1
            b1 = _best(pl2)
            if b1 is not None:
                vals[nm] = round((b1[0] - base_wr) * 100, 4)
        out["rows"].append(dict(k=k, pick=p["pick"], live_top=ranked[0] if ranked else None, live_order=ranked, deck_aware=vals,
                                base_wr=round(base_wr, 5)))
    played_spells = {cid: n for cid, n in _ids(deck).items() if not _W["is_land"].get(cid, False)}
    last = picks[-1] if picks else None
    final_pool = dict(last["pool"]) if last else {}
    if last:
        final_pool[last["pick"]] = final_pool.get(last["pick"], 0) + 1
    for k, src in [(k, by_k[k]["pool"]) for k in PROJ_PICKS if k in by_k] + [("final", final_pool)]:
        b2 = _best(_ids(src))
        if b2 is None:
            out.setdefault("skipped", []).append(k)
            continue
        wr, spells, colors = b2
        inter = sum(min(n, played_spells.get(c, 0)) for c, n in spells.items())
        out["proj"].append(dict(k=k, colors=colors, played_colors=job["colors"],
                                overlap=round(inter / max(1, sum(played_spells.values())), 4), wr=round(wr, 5)))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def cmd_builds(a) -> None:
    _setup(a.home)
    sc = a.set.upper()
    pick_path, game_path = _files(sc)
    played = played_decks(game_path)
    ids = _sample(played, a.drafts, a.seed)                 # the first `--drafts` of the same shuffle as `cheap`
    drafts = read_drafts(pick_path, set(ids))
    jobs = [dict(draft=d, picks=drafts[d], deck=played[d]["deck"], colors=played[d]["colors"]) for d in ids if d in drafts]
    out = Path(a.out) / sc
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    rp = out / "build_rows.jsonl"
    if rp.exists():
        done = {json.loads(line)["draft"] for line in rp.read_text(encoding="utf-8").splitlines() if line.strip()}
    jobs = [j for j in jobs if j["draft"] not in done]
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as fo, cf.ProcessPoolExecutor(a.jobs, initializer=_winit, initargs=(a.home, sc)) as ex:
        for n, res in enumerate(ex.map(_one_draft, jobs), start=1):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            print(f"{sc} builds {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- report
def _ci(xs: list[float], reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    import numpy as np

    x = np.asarray(xs, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def _cluster_ci(groups: dict[str, list[float]], reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    import numpy as np

    keys = [k for k, v in groups.items() if v]
    if not keys:
        return (float("nan"),) * 3
    s = np.array([sum(groups[k]) for k in keys], float)
    n = np.array([len(groups[k]) for k in keys], float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), (reps, len(keys)))
    b = s[ix].sum(1) / n[ix].sum(1)
    return float(s.sum() / n.sum()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def _bucket(k: int) -> str:
    return ("P1p1-5", "P1p6-9", "P1p10-14", "P2p1-5", "P2p6-9", "P2p10-14", "P3p1-5", "P3p6-9", "P3p10-14")[
        (k // 14) * 3 + (0 if k % 14 < 5 else 1 if k % 14 < 9 else 2)]


def cmd_report(a) -> None:
    out = Path(a.out)
    summ: dict = {}
    md = ["# Deck-aware pick advice: steps 1 and 2 (descriptive)", "",
          "Generated by `scripts/deck_aware_pick_check.py report`. Plan and definitions: `docs/deck_aware_pick/PLAN.md`.", ""]
    sets = sorted(p.name for p in out.iterdir() if p.is_dir())
    # ---- 1a
    md += ["## 1a. Live pick's top card and the played deck (no deck builds)", "",
           "Per pick: how often the drafter took Live pick's top card (order \"Color fit first\"), and how often a taken card ended",
           "up in the deck they played. 95% intervals are bootstraps over drafts.", "",
           "| set | drafts | picks | took Live #1 | Live #1 in played deck (when taken) | other taken cards in played deck |",
           "|---|---:|---:|---:|---:|---:|"]
    by_b_all: dict[str, dict[str, list]] = {}
    for sc in sets:
        p = out / sc / "cheap_rows.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [r for r in rows if r["top_fit"] is not None]
        g_took = {}
        g_top_in, g_oth_in = {}, {}
        for r in rows:
            g_took.setdefault(r["draft"], []).append(float(r["took_top_fit"]))
            (g_top_in if r["took_top_fit"] else g_oth_in).setdefault(r["draft"], []).append(float(r["pick_in_deck"]))
            bb = by_b_all.setdefault(_bucket(r["k"]), {"took": [], "top_in": [], "oth_in": []})
            bb["took"].append(float(r["took_top_fit"]))
            bb["top_in" if r["took_top_fit"] else "oth_in"].append(float(r["pick_in_deck"]))
        t, ti, oi = _cluster_ci(g_took), _cluster_ci(g_top_in), _cluster_ci(g_oth_in)
        summ.setdefault(sc, {})["cheap"] = dict(drafts=len(g_took), picks=len(rows), took_top=t, top_in_deck=ti, other_in_deck=oi)
        md.append(f"| {sc} | {len(g_took)} | {len(rows)} | {t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}] | {ti[0]:.1%} [{ti[1]:.1%}, {ti[2]:.1%}] "
                  f"| {oi[0]:.1%} [{oi[1]:.1%}, {oi[2]:.1%}] |")
    md += ["", "By pick (all sets):", "", "| picks | took Live #1 | Live #1 in played deck | other taken cards in played deck |",
           "|---|---:|---:|---:|"]
    order = [_bucket(k) for k in range(0, 42, 1)]
    for b in sorted(by_b_all, key=order.index):
        v = by_b_all[b]
        f = lambda xs: f"{sum(xs) / len(xs):.1%}" if xs else "-"
        md.append(f"| {b} | {f(v['took'])} | {f(v['top_in'])} | {f(v['oth_in'])} |")
    # ---- 1b and 2
    md += ["", "## 1b. Deck-aware ranking against Live pick (builder runs, in-sample)", "",
           "Deck-aware value of a card = win rate of the builder's best deck from pool + card, minus that from the pool alone (pp).",
           "`agree` = the deck-aware top card is Live pick's top card (or ties it within 0.05 pp). `gap` = deck-aware value of the",
           "deck-aware top minus that of Live pick's top: what the model says following Live pick costs at that pick (in-sample:",
           "optimistic, the same model searches and scores).", "",
           "| set | pick | n | agree | gap pp (mean [95% CI]) | gap > 0.5 pp |", "|---|---:|---:|---:|---:|---:|"]
    proj_md = ["", "## 2. How well the pool so far predicts the played deck", "",
               "The builder's best deck from the pool at a pick, against the deck the drafter played: same main colors, and the share",
               "of the played deck's nonland cards the projected deck also plays. `final` = the full 42-card pool (where the builder",
               "and the player use the same cards, so the gap to 100% is builder-vs-player disagreement, not projection).", "",
               "| set | pool at | n | same main colors | overlap with played deck |", "|---|---:|---:|---:|---:|"]
    for sc in sets:
        p = out / sc / "build_rows.jsonl"
        if not p.exists():
            continue
        res = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        s1 = summ.setdefault(sc, {}).setdefault("builds", {})
        for k in BUILD_PICKS + ("all",):
            agree, gaps = {}, {}
            for d in res:
                for r in d["rows"]:
                    if (k != "all" and r["k"] != k) or not r["deck_aware"] or r["live_top"] not in r["deck_aware"]:
                        continue
                    da = r["deck_aware"]
                    best = max(da.values())
                    gap = best - da[r["live_top"]]
                    agree.setdefault(d["draft"], []).append(float(gap <= 0.05))
                    gaps.setdefault(d["draft"], []).append(gap)
            if not gaps:
                continue
            ag, gp = _cluster_ci(agree), _cluster_ci(gaps)
            big = _cluster_ci({kk: [float(x > 0.5) for x in v] for kk, v in gaps.items()})
            n = sum(len(v) for v in gaps.values())
            s1[str(k)] = dict(n=n, agree=ag, gap=gp, big=big)
            lab = "all" if k == "all" else f"{_bucket(k)} (#{k})"
            md.append(f"| {sc} | {lab} | {n} | {ag[0]:.0%} | {gp[0]:+.2f} [{gp[1]:+.2f}, {gp[2]:+.2f}] | {big[0]:.0%} |")
        s2 = summ[sc].setdefault("proj", {})
        for k in list(PROJ_PICKS) + ["final"]:
            same, ov = {}, {}
            for d in res:
                for q in d["proj"]:
                    if q["k"] != k or not q["played_colors"]:
                        continue
                    same.setdefault(d["draft"], []).append(float(sorted(q["colors"]) == sorted(q["played_colors"])))
                    ov.setdefault(d["draft"], []).append(q["overlap"])
            if not ov:
                continue
            sm, o = _cluster_ci(same), _cluster_ci(ov)
            s2[str(k)] = dict(n=len(ov), same_colors=sm, overlap=o)
            proj_md.append(f"| {sc} | {k} | {len(ov)} | {sm[0]:.0%} [{sm[1]:.0%}, {sm[2]:.0%}] | {o[0]:.0%} [{o[1]:.0%}, {o[2]:.0%}] |")
    md += proj_md
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    (out / "RESULT_draft.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cheap", "builds"):
        s = sub.add_parser(name)
        s.add_argument("set")
        s.add_argument("home")
        s.add_argument("out")
        s.add_argument("--drafts", type=int, default=1000 if name == "cheap" else 100)
        s.add_argument("--seed", type=int, default=1202)
        s.add_argument("--jobs", type=int, default=10)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"cheap": cmd_cheap, "builds": cmd_builds, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
