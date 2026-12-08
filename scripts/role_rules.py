"""Golden rules for deck composition by card role and color pair (docs/role_rules/RULE.md).

    python scripts/role_rules.py runs   --out DIR      # per set: one row per run with role counts (no outcomes looked at)
    python scripts/role_rules.py find   --out DIR      # half A candidates, half B confirmation, BH; writes result.json
    python scripts/role_rules.py report --out DIR      # RESULT tables (markdown) from result.json

Reads the app's data home; never writes there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card_roles as cr  # noqa: E402

from sealed_lab import pair_cards as pc  # noqa: E402

SETS = ("FRA", "HOB", "MSH", "SOS", "TRK")
HOME = Path(os.environ["LOCALAPPDATA"]) / "sealed_lab" / "sets"
SEED_TEXT = "role_rules_1207"
MIN_DECKS = 300          # per half, per cell
TOP_TAIL = 0.05          # top bin "k or more" where fewer than 5% of decks have more
SHARE = (0.20, 0.80)     # inside share of a candidate range
N_BOOT = 1000
BH_Q = 0.10
GROUP_ALL = "all"
ROLES = [r for r in cr.ROLES]


def half_of(draft_id: str) -> int:
    return hashlib.sha1((SEED_TEXT + draft_id).encode()).digest()[0] & 1   # 0 = A, 1 = B


# ---------------------------------------------------------------- runs

def _runs_games(sc: str) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    c = HOME / sc / "corpus"
    g = pl.read_parquet(c / "games.parquet", columns=["draft_id", "deck_key", "event", "main_colors", "won", "skill"])
    g = g.filter(pl.col("event") == "PremierDraft")
    runs = (g.group_by("draft_id", "deck_key")
            .agg(wins=pl.col("won").cast(pl.Int64).sum(), losses=(~pl.col("won")).cast(pl.Int64).sum(),
                 skill=pl.col("skill").first(), main_colors=pl.col("main_colors").mode().first()))
    dc = pl.read_parquet(c / "deck_cards.parquet")
    return runs, dc, pl.read_parquet(HOME / sc / "model" / "cards.parquet")


def _runs_picks(sc: str) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    m = HOME / sc / "model"
    runs = pl.read_parquet(m / "pick_decks.parquet").select("draft_id", "deck_key", "wins", "losses", "skill", "main_colors")
    return runs, pl.read_parquet(m / "pick_deck_cards.parquet"), pl.read_parquet(m / "cards.parquet")


def _spread_half_a(sc: str, half: dict[str, int]) -> dict:
    """pair_cards on half A only: per card its spread and per-pair x (effect minus its own average), plus the q75 cut."""
    a = [d for d, h in half.items() if h == 0]
    c = HOME / sc / "corpus"
    if (c / "games.parquet").exists():
        games = pl.read_parquet(c / "games.parquet", columns=["game_key", "draft_id", "fmt", "main_colors", "on_play",
                                                            "num_mulligans", "opp_num_mulligans", "won", "skill"])
        games = games.filter(pl.col("draft_id").is_in(a))
        res = pc.compute(games, pl.scan_parquet(c / "hands.parquet"), pl.read_parquet(c / "cards.parquet"), "draft", sc)
    else:
        m = HOME / sc / "model"
        runs = pl.read_parquet(m / "pick_decks.parquet").filter(pl.col("draft_id").is_in(a))
        res = pc.compute_runs(runs, pl.read_parquet(m / "pick_deck_cards.parquet"), pl.read_parquet(m / "cards.parquet"), sc)
    cut = (res.get("spread_q") or {}).get("q75")
    out = {"cut": cut, "cards": {}}
    for card in res.get("cards", []):
        out["cards"][card["card_id"]] = dict(spread=card["spread"],
                                             x={r["pair"]: r["x"] for r in card["rows"] if not r["splash"] and r["x"] is not None})
    return out


def build_runs(sc: str, out: Path) -> None:
    src = "games" if (HOME / sc / "corpus" / "games.parquet").exists() else "picks"
    runs, dc, cards = (_runs_games if src == "games" else _runs_picks)(sc)
    runs = (runs.with_columns(pair=pl.col("main_colors").fill_null("").map_elements(pc._pair_key, return_dtype=pl.String),
                              n=(pl.col("wins") + pl.col("losses")).cast(pl.Int64))
            .filter(pl.col("pair").is_in(pc.PAIRS) & (pl.col("n") > 0)))
    half = {d: half_of(d) for d in runs["draft_id"].unique().to_list()}
    runs = runs.with_columns(half=pl.col("draft_id").replace_strict(half, return_dtype=pl.Int8))
    sp = _spread_half_a(sc, half)
    roles = cr.role_table(cards)          # synergy here = gold only; the spread part is per deck pair below
    val = cards.select("card_id", value=pl.col("beta_bo1").fill_null(0.0), is_land=pl.col("is_land").fill_null(False),
                       colors=pl.col("color_identity").fill_null(""))
    # per card x pair "archetype card" flag: gold of that pair, or specialized mono card above its own average there
    syn = []
    for r in cards.filter(~pl.col("is_land").fill_null(False)).iter_rows(named=True):
        cols = "".join(c for c in "WUBRG" if c in (r["color_identity"] or ""))
        s = sp["cards"].get(r["card_id"])
        for p in pc.PAIRS:
            flag = (len(cols) == 2 and cols == p) or (
                len(cols) <= 1 and s is not None and s["spread"] is not None and sp["cut"] is not None
                and s["spread"] >= sp["cut"] and (s["x"].get(p) or 0.0) > 0)
            if flag:
                syn.append((r["card_id"], p))
    syn_df = pl.DataFrame(syn, schema=["card_id", "pair"], orient="row").with_columns(syn=pl.lit(1, pl.Int64))
    d = (dc.filter(pl.col("n") > 0).join(runs.select("deck_key", "pair"), on="deck_key")
         .join(val, on="card_id").filter(~pl.col("is_land"))
         .join(roles.drop("name", "synergy"), on="card_id", how="left")
         .join(syn_df.with_columns(pl.col("card_id").cast(dc["card_id"].dtype)), on=["card_id", "pair"], how="left"))
    agg = [pl.col("n").sum().alias("nonland"), ((pl.col("value") * pl.col("n")).sum() / pl.col("n").sum()).alias("quality"),
           (pl.col("syn").fill_null(0) * pl.col("n")).sum().alias("synergy")]
    agg += [(pl.col(k).fill_null(False).cast(pl.Int64) * pl.col("n")).sum().alias(k) for k in ROLES if k != "synergy"]
    deck = d.group_by("deck_key").agg(agg)
    runs = runs.join(deck, on="deck_key")
    p = pc._expected_runs(runs)
    runs = runs.with_columns(exp=pl.Series(p), src=pl.lit(src))
    out.mkdir(parents=True, exist_ok=True)
    runs.write_parquet(out / f"runs_{sc}.parquet")
    roles.write_csv(out / f"roles_{sc}.csv")
    print(sc, src, runs.height, "runs", {h: int((runs["half"] == h).sum()) for h in (0, 1)}, "spread cut", sp["cut"], flush=True)


# ---------------------------------------------------------------- find / confirm

def _bins(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Whole-number bins with the top bin 'k or more' (fewer than 5% of decks above k)."""
    top = int(np.quantile(x, 1 - TOP_TAIL, method="lower"))
    top = max(top, int(x.min()))
    return np.minimum(x, top).astype(int), top


def _candidate(b: np.ndarray, r: np.ndarray, n: np.ndarray, lo_bin: int, top: int):
    """Best contiguous range [a, c] (20-80% of decks) by inside-minus-outside residual win rate (games-weighted)."""
    best = None
    N = len(b)
    for a in range(lo_bin, top + 1):
        for c in range(a, top + 1):
            ins = (b >= a) & (b <= c)
            share = ins.mean()
            if share < SHARE[0] or share > SHARE[1]:
                continue
            gap = r[ins].sum() / n[ins].sum() - r[~ins].sum() / n[~ins].sum()
            if best is None or gap > best[0]:
                best = (gap, a, c, share)
    return best


def _gap(ins: np.ndarray, r: np.ndarray, n: np.ndarray) -> float:
    if ins.all() or (~ins).all():
        return float("nan")
    return r[ins].sum() / n[ins].sum() - r[~ins].sum() / n[~ins].sum()


def _boot(ins, r, n, cl, rng) -> np.ndarray:
    """Cluster bootstrap over drafts of the inside-minus-outside gap."""
    u, inv = np.unique(cl, return_inverse=True)
    k = len(u)
    # per-cluster sums
    ri = np.bincount(inv, r * ins, k); ni = np.bincount(inv, n * ins, k)
    ro = np.bincount(inv, r * ~ins, k); no = np.bincount(inv, n * ~ins, k)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        out[i] = (w @ ri) / max(w @ ni, 1e-9) - (w @ ro) / max(w @ no, 1e-9)
    return out


def find(out: Path) -> None:
    rng = np.random.default_rng(1207)
    cands = []
    profiles = {}
    for sc in SETS:
        f = out / f"runs_{sc}.parquet"
        if not f.exists():
            continue
        runs = pl.read_parquet(f)
        n = runs["n"].to_numpy().astype(float)
        resid = runs["wins"].to_numpy() - n * runs["exp"].to_numpy()
        q = runs["quality"].to_numpy()
        A = runs["half"].to_numpy() == 0
        qa = q[A] - np.average(q[A], weights=n[A])
        slope = float(np.sum(qa * resid[A]) / np.sum(n[A] * qa * qa))    # per game: resid/n ~ slope * quality
        resid_q = resid - n * slope * (q - np.average(q[A], weights=n[A]))
        groups = [(GROUP_ALL, np.ones(runs.height, bool))] + [(p, (runs["pair"] == p).to_numpy()) for p in pc.PAIRS]
        cl = runs["draft_id"].to_numpy()
        wins = runs["wins"].to_numpy()
        profiles[sc] = dict(src=runs["src"][0], slope_per_value=slope, groups={})
        for gname, gm in groups:
            ga, gb = gm & A, gm & ~A
            if ga.sum() < MIN_DECKS or gb.sum() < MIN_DECKS:
                continue
            top6 = gm & (wins >= 6)
            profiles[sc]["groups"][gname] = dict(
                decks=int(gm.sum()), decks_6plus=int(top6.sum()),
                mean_all={k: round(float(runs[k].to_numpy()[gm].mean()), 2) for k in ROLES + ["nonland"]},
                mean_6plus={k: round(float(runs[k].to_numpy()[top6].mean()), 2) if top6.any() else None for k in ROLES + ["nonland"]})
            for role in ROLES:
                x = runs[role].to_numpy()
                ba, top = _bins(x[ga])
                c = _candidate(ba, resid[ga], n[ga], int(ba.min()), top)
                curve = {}
                for v in range(int(ba.min()), top + 1):
                    m = ba == v
                    if m.any():
                        curve[str(v) + ("+" if v == top else "")] = dict(decks=int(m.sum()), d=round(100 * (resid[ga][m].sum() / n[ga][m].sum()), 2))
                if c is None:
                    continue
                gap_a, lo, hi, share_a = c
                xb = np.minimum(x[gb], top)
                ins = (xb >= lo) & (xb <= hi)
                g_b = _gap(ins, resid[gb], n[gb])
                g_bq = _gap(ins, resid_q[gb], n[gb])
                bs = _boot(ins, resid[gb], n[gb], cl[gb], rng)
                bsq = _boot(ins, resid_q[gb], n[gb], cl[gb], rng)
                cands.append(dict(
                    set=sc, group=gname, role=role, lo=lo, hi=hi, top=top, hi_open=bool(hi == top),
                    share_a=round(share_a, 3), share_b=round(float(ins.mean()), 3),
                    gap_a=round(100 * gap_a, 3), gap_b=round(100 * g_b, 3),
                    ci_b=[round(100 * float(np.quantile(bs, .025)), 3), round(100 * float(np.quantile(bs, .975)), 3)],
                    p_b=float((bs <= 0).mean()),
                    gap_bq=round(100 * g_bq, 3),
                    ci_bq=[round(100 * float(np.quantile(bsq, .025)), 3), round(100 * float(np.quantile(bsq, .975)), 3)],
                    p_bq=float((bsq <= 0).mean()), curve_a=curve, descriptive=role.startswith("bomb")))
            print(sc, gname, "done", flush=True)
    for key, flag in (("p_b", "golden"), ("p_bq", "beyond_strength")):
        ps = np.array([c[key] for c in cands])
        order = np.argsort(ps)
        m = len(ps)
        passed = np.zeros(m, bool)
        thr = BH_Q * np.arange(1, m + 1) / m
        ok = np.nonzero(ps[order] <= thr)[0]
        if len(ok):
            passed[order[: ok.max() + 1]] = True
        for c, p_ in zip(cands, passed):
            c[flag] = bool(p_)
    for c in cands:
        c["beyond_strength"] = c["beyond_strength"] and c["golden"]
    (out / "result.json").write_text(json.dumps(dict(candidates=cands, profiles=profiles), indent=1), encoding="utf-8")
    print(len(cands), "candidates;", sum(c["golden"] for c in cands), "golden;",
          sum(c["beyond_strength"] for c in cands), "beyond strength")


def _range(c: dict) -> str:
    lo, hi = c["lo"], c["hi"]
    if c["hi_open"]:
        return f"{lo}+"
    if lo == hi:
        return f"{lo}"
    return f"{lo}-{hi}"


def report(out: Path) -> None:
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    cands = res["candidates"]
    lines = ["| Set | Pair | Role | Rule | Decks inside (B) | Gap A | Gap B [95% CI] | Beyond card strength [95% CI] | Verdict |",
             "|---|---|---|---|---:|---:|---|---|---|"]
    for c in sorted(cands, key=lambda c: (c["set"], c["group"] != GROUP_ALL, c["group"], -c["gap_b"])):
        if not c["golden"]:
            continue
        v = "beyond strength" if c["beyond_strength"] else "skill only"
        if c["descriptive"]:
            v += " (descriptive)"
        lines.append(f"| {c['set']} | {c['group']} | {c['role']} | {_range(c)} | {100 * c['share_b']:.0f}% | {c['gap_a']:+.2f} | "
                     f"{c['gap_b']:+.2f} [{c['ci_b'][0]:+.2f}, {c['ci_b'][1]:+.2f}] | {c['gap_bq']:+.2f} [{c['ci_bq'][0]:+.2f}, {c['ci_bq'][1]:+.2f}] | {v} |")
    (out / "golden.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["runs", "find", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "runs":
        for sc in a.sets.split(","):
            build_runs(sc, out)
    elif a.cmd == "find":
        find(out)
    else:
        report(out)


if __name__ == "__main__":
    main()
