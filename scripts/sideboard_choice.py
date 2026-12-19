"""Played versus benched: the test of docs/sideboard_choice/RULE.md (written before any outcome).

    python scripts/sideboard_choice.py --out OUT_DIR [--sets TRK FRA HOB MSH SOS] [--formats bo1 bo3]

Reads each set's corpus from the app home (point SEALED_LAB_HOME at a scratch copy). Writes OUT_DIR/sideboard_choice.json and prints
the decision per format. Never writes into the home.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import config, play_rates, pool_luck  # noqa: E402
from sealed_lab.model import design, glm  # noqa: E402

SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
FORMATS = ("bo1", "bo3")
SKIP = {("SOS", "bo1")}                 # themed Sealed
MIN_N = 150                             # played and benched events per half
BH_Q = 0.10
BOOT = 2000
MIN_CONFIRMED = 5
MIN_COMBO_EVENTS = 300                  # Part 2a
MIN_LEFT_OUT_N = 100
LEFT_OUT_TOP = 10
Z = 1.959963984540054


def half_of(draft_id: str) -> int:
    return zlib.crc32(("sb" + str(draft_id)).encode("utf-8")) % 2


def color_group(main: str, splash: str) -> int:
    nm, ns = len(set(main)), len(set(splash) - set(main))
    if nm + ns >= 4:
        return 3
    if nm == 3:
        return 2
    if nm == 2 and ns == 1:
        return 1
    if nm == 2:
        return 0
    return 4


# ---------------------------------------------------------------------------------------------
# pieces (unit-tested)
# ---------------------------------------------------------------------------------------------

def card_effect(resid: np.ndarray, played: np.ndarray, stratum: np.ndarray) -> dict:
    """Played minus benched mean residual within strata, weighted by benched events per stratum (RULE.md 'Adjustment').
    One row per event. Returns effect (pp), se (pp), n_played, n_benched (counted in strata holding both groups)."""
    resid, played, stratum = np.asarray(resid, float), np.asarray(played, bool), np.asarray(stratum)
    num = var = wsum = 0.0
    n_p = n_b = 0
    for s in np.unique(stratum):
        m = stratum == s
        rp, rb = resid[m & played], resid[m & ~played]
        if len(rp) == 0 or len(rb) == 0:
            continue
        w = float(len(rb))
        num += w * (rp.mean() - rb.mean())
        vp = rp.var(ddof=1) / len(rp) if len(rp) > 1 else 0.0
        vb = rb.var(ddof=1) / len(rb) if len(rb) > 1 else 0.0
        var += w * w * (vp + vb)
        wsum += w
        n_p += len(rp)
        n_b += len(rb)
    if wsum == 0:
        return dict(effect=float("nan"), se=float("nan"), n_played=0, n_benched=0)
    return dict(effect=100.0 * num / wsum, se=100.0 * math.sqrt(var) / wsum, n_played=n_p, n_benched=n_b)


def bh_select(p: np.ndarray, q: float = BH_Q) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of discoveries at level q."""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    out = np.zeros(n, bool)
    if ok.any():
        out[o[: int(np.nonzero(ok)[0].max()) + 1]] = True
    return out


def spearman_boot(a: np.ndarray, b: np.ndarray, n_boot: int = BOOT, seed: int = 20261218) -> tuple[float, float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho = float(stats.spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        r = stats.spearmanr(a[i], b[i]).statistic
        if np.isfinite(r):
            bs.append(r)
    lo, hi = np.quantile(bs, [0.025, 0.975]) if bs else (float("nan"), float("nan"))
    return rho, float(lo), float(hi)


def decide(rows: list[dict]) -> dict:
    """RULE.md 'Decision' for one format. rows: tested cards with a_effect, a_se, b_effect, b_se."""
    if len(rows) < 3:
        return dict(result="FAIL", reason="fewer than 3 tested cards", n_tested=len(rows), rho=None, rho_lo=None, rho_hi=None,
                    candidates=[], confirmed=[])
    a = np.array([r["a_effect"] for r in rows])
    b = np.array([r["b_effect"] for r in rows])
    rho, lo, hi = spearman_boot(a, b)
    pa = np.array([2 * stats.norm.sf(abs(r["a_effect"] / r["a_se"])) if r["a_se"] > 0 else 1.0 for r in rows])
    cand = bh_select(pa)
    conf = []
    for r, c in zip(rows, cand):
        if not c:
            continue
        blo, bhi = r["b_effect"] - Z * r["b_se"], r["b_effect"] + Z * r["b_se"]
        if (r["a_effect"] > 0 and blo > 0) or (r["a_effect"] < 0 and bhi < 0):
            conf.append(r)
    step1 = lo > 0
    passed = step1 and len(conf) >= MIN_CONFIRMED
    reason = ("step 1: half-A and half-B effects do not agree (correlation's lower bound <= 0)" if not step1 else
              f"{len(conf)} confirmed card(s), {MIN_CONFIRMED} needed" if not passed else "")
    return dict(result="PASS" if passed else "FAIL", reason=reason, n_tested=len(rows), rho=rho, rho_lo=lo, rho_hi=hi,
                candidates=[dict(r, p_a=float(p)) for r, p, c in zip(rows, pa, cand) if c], confirmed=conf)


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

def _oof_pool_scores(cards: pl.DataFrame, g: pl.DataFrame, deck_cards: pl.DataFrame, pools: pl.DataFrame) -> dict[str, float]:
    """Pool luck's out-of-fold pool score per event (same folds, prior and scoring as pool_luck.compute_from_tables)."""
    ev, di = np.unique(g["draft_id"].to_numpy(), return_inverse=True)
    cards_s = cards.sort("card_id")
    nC = int(cards_s["card_id"].max()) + 1
    cols, spell, nonbasic = [""] * nC, np.zeros(nC, bool), np.zeros(nC, bool)
    for r in cards_s.iter_rows(named=True):
        cid = int(r["card_id"])
        cols[cid] = str(r.get("colors") or "")
        spell[cid] = not bool(r.get("is_land"))
        nonbasic[cid] = not bool(r.get("is_basic"))
    fold_ev = np.array([pool_luck.event_fold(x) for x in ev], dtype=np.int64)
    dk, ki = np.unique(g["deck_key"].to_numpy(), return_inverse=True)
    dc = deck_cards.join(pl.DataFrame({"deck_key": dk}), on="deck_key", how="semi")
    D = np.zeros((len(dk), nC), dtype=np.int16)
    D[np.searchsorted(dk, dc["deck_key"].to_numpy()), dc["card_id"].to_numpy()] = dc["n"].to_numpy()
    po = pools.join(pl.DataFrame({"draft_id": ev}), on="draft_id", how="semi")
    P = np.zeros((len(ev), nC), dtype=np.int16)
    P[np.searchsorted(ev, po["draft_id"].to_numpy().astype(ev.dtype)), po["card_id"].to_numpy()] = po["n"].to_numpy()
    y = g["won"].cast(pl.Float64).to_numpy()
    grp = np.array([color_group(m, s) for m, s in zip(g["main_colors"].to_list(), g["splash_colors"].to_list())])
    enc = design.CovEncoder.fit(g)
    C = sp.csr_matrix(enc.transform(g))
    cfg = np.column_stack([(grp == i).astype(float) for i in (1, 2, 3, 4)])
    use = np.nonzero(nonbasic & (D.sum(0) > 0))[0]
    X = sp.hstack([C, sp.csr_matrix(cfg), sp.csr_matrix(D[:, use].astype(float))[ki]], format="csr")
    sig = np.concatenate([np.asarray(enc.sigma, float), np.full(4, 1.0), np.full(len(use), pool_luck.PRIOR_SIGMA)])
    fg = fold_ev[di]
    pts = np.zeros((pool_luck.N_FOLDS, nC))
    for k in range(pool_luck.N_FOLDS):
        tr = fg != k
        pts[k, use] = pool_luck.PT * glm.fit(glm.Problem(y=y[tr], C=X[tr]), np.zeros(len(sig)), sig, maxiter=500).coef[-len(use):]
    ps = np.zeros(len(ev))
    for k in range(pool_luck.N_FOLDS):
        r = np.nonzero(fold_ev == k)[0]
        ps[r] = pool_luck.score_pools_with_points(P[r], pts[k], cols, spell, top_n=pool_luck.POOL_TOP_N)
    has_pool = P.sum(1) >= pool_luck.MIN_POOL_CARDS
    return {str(e): float(s) for e, s, h in zip(ev, ps, has_pool) if h}


def _event_residuals(g: pl.DataFrame, score: dict[str, float]) -> pl.DataFrame:
    """Per-game logistic fit on covariates + color group + main colors + pool score (no card); event residual = mean over its games."""
    g = g.filter(pl.col("draft_id").is_in(list(score)))
    enc = design.CovEncoder.fit(g)
    C = sp.csr_matrix(enc.transform(g))
    grp = np.array([color_group(m, s) for m, s in zip(g["main_colors"].to_list(), g["splash_colors"].to_list())])
    mains = g["main_colors"].to_list()
    levels = sorted(set(mains))
    mi = {m: i for i, m in enumerate(levels)}
    M = sp.csr_matrix((np.ones(len(mains)), (np.arange(len(mains)), [mi[m] for m in mains])), shape=(len(mains), len(levels)))[:, 1:]
    s = np.array([score[d] for d in g["draft_id"].to_list()])
    s = (s - s.mean()) / (s.std() or 1.0)
    cfg = np.column_stack([(grp == i).astype(float) for i in (1, 2, 3, 4)])
    X = sp.hstack([C, sp.csr_matrix(cfg), M, sp.csr_matrix(s[:, None])], format="csr")
    sig = np.concatenate([np.asarray(enc.sigma, float), np.full(4 + M.shape[1] + 1, 1.0)])
    y = g["won"].cast(pl.Float64).to_numpy()
    coef = glm.fit(glm.Problem(y=y, C=X), np.zeros(len(sig)), sig, maxiter=500).coef
    p = 1.0 / (1.0 + np.exp(-(X @ coef)))
    return (g.select("draft_id").with_columns(pl.Series("r", y - p))
            .group_by("draft_id").agg(pl.col("r").mean().alias("resid"), pl.len().alias("games")))


def set_format_rows(sc: str, fmt: str) -> tuple[list[dict], dict]:
    cd = config.corpus_dir(sc)
    d40 = pl.read_parquet(cd / "decks.parquet", columns=["deck_key", "n_cards"]).filter(pl.col("n_cards") == 40).select("deck_key")
    games = pl.read_parquet(cd / "games.parquet").filter(pl.col("fmt") == fmt).join(d40, on="deck_key", how="semi")
    games = games.with_columns(pl.col("main_colors").fill_null(""), pl.col("splash_colors").fill_null(""))
    info = dict(set=sc, fmt=fmt, games=games.height, events=0, cards_tested=0)
    if games.height == 0:
        return [], info
    cards = pl.read_parquet(cd / "cards.parquet")
    deck_cards = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])
    pools = pl.read_parquet(cd / "pools.parquet", columns=["draft_id", "card_id", "n"])

    score = _oof_pool_scores(cards, games, deck_cards, pools)
    res = _event_residuals(games, score)
    runs = play_rates._sealed_runs(games).join(res, on="draft_id", how="inner")
    sv = runs["draft_id"].map_elements(lambda d: score[d], return_dtype=pl.Float64)
    cut = np.quantile(sv.to_numpy(), [0.2, 0.4, 0.6, 0.8])
    runs = runs.with_columns(
        pl.Series("fifth", np.searchsorted(cut, sv.to_numpy())),
        pl.Series("half", [half_of(d) for d in runs["draft_id"].to_list()]),
    ).with_columns((pl.col("main_colors") + ":" + pl.col("fifth").cast(pl.String)).alias("stratum"))
    info["events"] = runs.height

    nonland = cards.filter(~pl.col("is_land").fill_null(False) & ~pl.col("is_basic").fill_null(False)).select(
        pl.col("card_id").cast(pl.Int64), pl.col("colors").fill_null("").cast(pl.String), pl.col("name"))
    p = (pools.filter(pl.col("n") > 0).select(pl.col("draft_id").cast(pl.String), pl.col("card_id").cast(pl.Int64))
         .join(runs, on="draft_id", how="inner")
         .join(deck_cards.select(pl.col("deck_key").cast(pl.Int64), pl.col("card_id").cast(pl.Int64), pl.col("n").alias("deck_n")),
               on=["deck_key", "card_id"], how="left")
         .with_columns(pl.col("deck_n").fill_null(0))
         .join(nonland, on="card_id", how="inner")
         .group_by(["draft_id", "card_id"]).agg(pl.col("deck_n").sum(), pl.col("colors").first(), pl.col("name").first(),
                                                pl.col("main_colors").first(), pl.col("resid").first(), pl.col("stratum").first(),
                                                pl.col("half").first()))
    pairs = p.select("colors", "main_colors").unique()
    ok = [set(c or "") <= set(m or "") for c, m in zip(pairs["colors"].to_list(), pairs["main_colors"].to_list())]
    p = p.join(pairs.with_columns(pl.Series("_e", ok, dtype=pl.Boolean)), on=["colors", "main_colors"]).filter(pl.col("_e"))

    rows = []
    for (cid,), d in p.group_by(["card_id"]):
        e = {}
        for h, tag in ((0, "a"), (1, "b")):
            dh = d.filter(pl.col("half") == h)
            e[tag] = card_effect(dh["resid"].to_numpy(), dh["deck_n"].to_numpy() > 0, dh["stratum"].to_numpy())
        if min(e["a"]["n_played"], e["a"]["n_benched"], e["b"]["n_played"], e["b"]["n_benched"]) < MIN_N:
            continue
        both = card_effect(d["resid"].to_numpy(), d["deck_n"].to_numpy() > 0, d["stratum"].to_numpy())
        rows.append(dict(set=sc, fmt=fmt, card_id=int(cid), name=d["name"][0],
                         a_effect=e["a"]["effect"], a_se=e["a"]["se"], a_played=e["a"]["n_played"], a_benched=e["a"]["n_benched"],
                         b_effect=e["b"]["effect"], b_se=e["b"]["se"], b_played=e["b"]["n_played"], b_benched=e["b"]["n_benched"],
                         effect=both["effect"], se=both["se"], played_rate=float((d["deck_n"] > 0).mean())))
    info["cards_tested"] = len(rows)

    # Part 2a: what each color combination leaves out (description)
    ev_mc = runs.group_by("main_colors").len()
    big = set(ev_mc.filter(pl.col("len") >= MIN_COMBO_EVENTS)["main_colors"].to_list())
    lo = (p.filter(pl.col("main_colors").is_in(list(big)))
          .group_by(["main_colors", "card_id"]).agg(pl.col("name").first(), pl.len().alias("in_color"),
                                                      (pl.col("deck_n") == 0).sum().alias("benched"))
          .filter(pl.col("in_color") >= MIN_LEFT_OUT_N)
          .with_columns((pl.col("benched") / pl.col("in_color")).alias("bench_rate"))
          .sort(["main_colors", "bench_rate"], descending=[False, True]))
    left_out = {mc: d.head(LEFT_OUT_TOP).select("name", "in_color", "benched", "bench_rate").to_dicts()
                for (mc,), d in lo.group_by(["main_colors"], maintain_order=True)}
    info["left_out"] = {mc: dict(events=int(ev_mc.filter(pl.col("main_colors") == mc)["len"][0]), cards=v) for mc, v in left_out.items()}

    # Part 2b: the test within one color combination (strata = pool-score fifth)
    p2 = p.with_columns(pl.col("stratum").str.split(":").list.last().alias("fifth"))
    rows2 = []
    for (cid, mc), d in p2.group_by(["card_id", "main_colors"]):
        e = {}
        for h, tag in ((0, "a"), (1, "b")):
            dh = d.filter(pl.col("half") == h)
            e[tag] = card_effect(dh["resid"].to_numpy(), dh["deck_n"].to_numpy() > 0, dh["fifth"].to_numpy())
        if min(e["a"]["n_played"], e["a"]["n_benched"], e["b"]["n_played"], e["b"]["n_benched"]) < MIN_N:
            continue
        both = card_effect(d["resid"].to_numpy(), d["deck_n"].to_numpy() > 0, d["fifth"].to_numpy())
        rows2.append(dict(set=sc, fmt=fmt, card_id=int(cid), main_colors=mc, name=d["name"][0],
                          a_effect=e["a"]["effect"], a_se=e["a"]["se"], b_effect=e["b"]["effect"], b_se=e["b"]["se"],
                          effect=both["effect"], se=both["se"], played_rate=float((d["deck_n"] > 0).mean()), n=d.height))
    info["units_tested_2b"] = len(rows2)
    info["_rows2"] = rows2
    return rows, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    out = {}
    for fmt in a.formats:
        rows, rows2, infos = [], [], []
        for sc in a.sets:
            if (sc, fmt) in SKIP:
                continue
            r, info = set_format_rows(sc, fmt)
            rows2 += info.pop("_rows2", [])
            print(sc, fmt, {k: v for k, v in info.items() if k != "left_out"}, flush=True)
            rows += r
            infos.append(info)
        dec, dec2 = decide(rows), decide(rows2)
        out[fmt] = dict(sets=infos, decision=dec, rows=rows, decision_2b=dec2, rows_2b=rows2)
        for tag, d in (("part 1", dec), ("part 2b", dec2)):
            print(f"== {fmt} {tag}: {d['result']} {d['reason']} | tested {d['n_tested']}, rho {d['rho']} "
                  f"[{d['rho_lo']}, {d['rho_hi']}], candidates {len(d['candidates'])}, confirmed {len(d['confirmed'])}", flush=True)
    (a.out / "sideboard_choice.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
