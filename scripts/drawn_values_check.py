"""Card values that also use which cards were drawn: split-half test under docs/drawn_values/RULE.md (the spec; do not
change the rule here).

    python scripts/drawn_values_check.py run SET OUT [--halves A B] [--formats bo1 bo3] [--root ROOT]
    python scripts/drawn_values_check.py report OUT

ROOT = the OUT tree of `scripts/split_half_search.py fit` (homes/SET_A, homes/SET_B, splits/SET.json with keys cut, A, B).
SEALED_LAB_HOME is set to a half home only to load that home's model; nothing under a home is written. All output goes to OUT.

Per set / half H / format: arms O (opening-hand copies) and D (opening + drawn copies, turn-bucket covariates) are fitted on the
no-mulligan games of half H's events with offset = model H's deck logit, then combined with beta by precision (RULE.md) and
scored on the hold-out games (event start >= cut). Units of the card tables: win-rate points = logit * 100 * 0.25.

Choices where the rule is silent (kept as-is, see the report of the script author): kappa / tau use every card with exposure
>= 200 (lands included, as handcheck.kappa_and_flags); the recentring mean is over the same no-mulligan training games that were
fitted; the "97.5% CI" is the two-sided 97.5% interval (quantiles 1.25% and 98.75%); hold-out games include mulligan games.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = str(Path(tempfile.gettempdir()) / "deck_shape_1129").replace("\\", "/")
BUCKETS = ("<=5", "6", "7", "8", "9", "10", "11", "12+")
MIN_EXPOSURE = 200.0
PSI_SIGMA = 1.0
NUISANCE_SD = 10.0
WR_PTS = 100.0 * 0.25           # logit -> win-rate points near 50%
BOOT_REPS = 2000
BOOT_SEED = 1204
ARMS = ("O", "D")


# ----------------------------------------------------------------------------------------------------------------- pure parts
def turn_bucket(turns: np.ndarray) -> np.ndarray:
    """Index into BUCKETS: <=5, 6, 7, 8, 9, 10, 11, 12+."""
    return np.clip(np.asarray(turns, dtype=np.int64), 5, 12) - 5


def combine(beta: np.ndarray, se_beta: np.ndarray, psi: np.ndarray, psi_se: np.ndarray, kappa: float, tau: float,
            use: np.ndarray) -> np.ndarray:
    """beta' = (beta/se^2 + kappa psi/v) / (1/se^2 + 1/v), v = (kappa se_psi)^2 + tau^2, on `use` cards; the others keep beta."""
    v = (kappa * psi_se) ** 2 + tau ** 2
    p_b = 1.0 / np.maximum(se_beta ** 2, 1e-12)
    p_v = 1.0 / np.maximum(v, 1e-12)
    new = (beta * p_b + kappa * psi * p_v) / (p_b + p_v)
    return np.where(use, new, beta)


def recentre(delta_train: np.ndarray, delta_hold: np.ndarray) -> np.ndarray:
    """Hold-out deck logit changes minus the mean change over the training games."""
    return delta_hold - float(np.mean(delta_train)) if len(delta_train) else delta_hold


def logloss(y: np.ndarray, logit: np.ndarray) -> np.ndarray:
    from scipy.special import expit

    p = np.clip(expit(logit), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_ci(clusters: np.ndarray, gain: np.ndarray, level: float = 0.95, reps: int = BOOT_REPS, seed: int = BOOT_SEED,
               chunk: int = 100) -> tuple[float, float, float]:
    """(mean, lo, hi) of the per-game mean gain; bootstrap over clusters (events, with replacement), a cluster's weight = its
    game count. Two-sided interval at `level`."""
    gain = np.asarray(gain, dtype=float)
    if len(gain) == 0:
        return (float("nan"),) * 3
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    g = int(inv.max()) + 1
    s = np.bincount(inv, weights=gain, minlength=g)
    n = np.bincount(inv, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, reps, chunk):
        ix = rng.integers(0, g, (min(chunk, reps - i), g))
        out.append(s[ix].sum(1) / n[ix].sum(1))
    b = np.concatenate(out)
    a = (1 - level) / 2
    return float(s.sum() / n.sum()), float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


# ----------------------------------------------------------------------------------------------------------------- run
def _home(root: str, sc: str, h: str) -> str:
    return str(Path(root) / "homes" / f"{sc}_{h}")


def _deck_tables(corpus: Path, keys: np.ndarray):
    """Decks of `keys` as {deck_key: {card_id: copies}}."""
    import polars as pl

    dc = (pl.scan_parquet(corpus / "deck_cards.parquet").filter(pl.col("deck_key").is_in(keys.tolist()))
          .select("deck_key", "card_id", "n").sort("deck_key").collect())
    dk = dc["deck_key"].to_numpy()
    cid = dc["card_id"].to_numpy()
    cn = dc["n"].to_numpy()
    cuts = np.flatnonzero(np.diff(dk)) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(dk)]])
    return {int(dk[s]): {int(c): int(n) for c, n in zip(cid[s:e], cn[s:e])} for s, e in zip(starts, ends)}


def _deck_logits(model, fmt: str, deck_keys: np.ndarray, decks: dict, n_cards: int):
    """Per unique deck: logit (draw 0) and a sparse row of castability weights (the model's own card weights)."""
    import scipy.sparse as sp

    uk = np.unique(deck_keys)
    L = np.zeros(len(uk))
    rows, cols, vals = [], [], []
    t0 = time.time()
    for i, k in enumerate(uk):
        d = decks[int(k)]
        L[i] = model.logit(d, fmt)
        ids, _cnt, w = model.deck_weights(d, fmt)
        rows.append(np.full(len(ids), i))
        cols.append(ids)
        vals.append(np.asarray(w, dtype=float))
        if (i + 1) % 5000 == 0:
            print(f"    decks {i + 1}/{len(uk)} {time.time() - t0:.0f}s", flush=True)
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(uk), n_cards))
    return uk, L, W


def _fit_arm(arm: str, hands, ids_train, off, y, on_play, bucket, n_cards: int):
    """psi, se of the card columns (arm O: opening copies; arm D: opening + drawn copies, turn-bucket covariates)."""
    import polars as pl
    import scipy.sparse as sp

    from sealed_lab.model import glm

    n = len(ids_train)
    gdf = pl.DataFrame({"game_key": ids_train, "row": np.arange(n, dtype=np.int64)})
    h = hands.join(gdf, on="game_key", how="inner")
    cnt = h["opening"].to_numpy().astype(float)
    if arm == "D":
        cnt = cnt + h["drawn"].to_numpy().astype(float)
    cid = h["card_id"].to_numpy().astype(np.int64)
    row = h["row"].to_numpy()
    ok = (cid >= 0) & (cid < n_cards) & (cnt > 0)
    X = sp.csr_matrix((cnt[ok], (row[ok], cid[ok])), shape=(n, n_cards))
    nuis = [np.ones((n, 1)), on_play.astype(float).reshape(-1, 1)]
    if arm == "D":
        B = np.zeros((n, len(BUCKETS)))
        B[np.arange(n), bucket] = 1.0
        nuis.append(B)
    N = np.hstack(nuis)
    C = sp.hstack([sp.csr_matrix(N), X], format="csr")
    prob = glm.Problem(y=y, C=C, offset=off)
    sig = np.concatenate([np.full(N.shape[1], NUISANCE_SD), np.full(n_cards, PSI_SIGMA)])
    res = glm.fit(prob, np.zeros(len(sig)), sig, maxiter=300)
    se = glm.posterior_se(prob, res.coef, sig)
    k = N.shape[1]
    return res.coef[k:], se[k:]


def _one(sc: str, h: str, fmt: str, model, corpus: Path, split: dict, cut, out: Path, tab) -> None:
    import polars as pl

    from sealed_lab.model.handcheck import kappa_and_flags

    stem = f"{sc}_{h}_{fmt}"
    jp, gp = out / f"{stem}.json", out / f"{stem}_games.parquet"
    if jp.exists() and gp.exists():
        print(f"{stem}: done, skipped", flush=True)
        return
    t0 = time.time()
    g, starts = tab["g"], tab["starts"]
    gf = g.filter(pl.col("fmt") == fmt)
    train = gf.filter(pl.col("draft_id").is_in(split[h]) & (pl.col("num_mulligans") == 0))
    hold_ids = starts.filter(pl.col("start") >= cut)["draft_id"]
    hold = gf.filter(pl.col("draft_id").is_in(hold_ids.implode()))
    print(f"{stem}: {train.height} training games, {hold.height} hold-out games", flush=True)
    dr = model._draws[fmt]
    beta = dr["beta"][0].astype(float).copy()
    n_cards = beta.shape[0]
    cards = model.cards
    cid_all = cards["card_id"].to_numpy().astype(np.int64)
    se_b = np.full(n_cards, 1.0)
    expo = np.zeros(n_cards)
    is_land = np.zeros(n_cards, dtype=bool)
    names = [""] * n_cards
    ok = cid_all < n_cards
    se_b[cid_all[ok]] = np.nan_to_num(cards[f"se_{fmt}"].to_numpy().astype(float)[ok], nan=1.0)
    expo[cid_all[ok]] = np.nan_to_num(cards[f"exposure_{fmt}"].to_numpy().astype(float)[ok], nan=0.0)
    is_land[cid_all[ok]] = cards["is_land"].to_numpy()[ok].astype(bool)
    for c, nm in zip(cid_all[ok], cards["name"].to_numpy()[ok]):
        names[int(c)] = nm
    cb = cards[f"beta_{fmt}"].to_numpy().astype(float)[ok]
    assert np.allclose(cb, beta[cid_all[ok]], atol=1e-6, equal_nan=True), "cards beta != draw-0 beta"

    keys = np.unique(np.concatenate([train["deck_key"].to_numpy(), hold["deck_key"].to_numpy()]))
    decks = _deck_tables(corpus, keys)
    uk, L, W = _deck_logits(model, fmt, keys, decks, n_cards)
    t_train = np.searchsorted(uk, train["deck_key"].to_numpy())
    t_hold = np.searchsorted(uk, hold["deck_key"].to_numpy())
    off = L[t_train]
    y = train["won"].to_numpy().astype(float)
    on_play = train["on_play"].fill_null(False).to_numpy()
    bucket = turn_bucket(train["num_turns"].fill_null(8).to_numpy())
    hands = (pl.scan_parquet(corpus / "hands.parquet").filter(pl.col("game_key").is_in(train["game_key"].to_list()))
             .select("game_key", "card_id", "opening", "drawn").collect())
    tk = train["game_key"].to_numpy().astype(np.int64)
    yh = hold["won"].to_numpy().astype(float)
    base_ll = logloss(yh, L[t_hold])
    res = dict(set=sc, half=h, fmt=fmt, n_train=int(train.height), n_hold=int(hold.height), units="win-rate points = logit*100*0.25")
    gains = {"draft_id": hold["draft_id"].to_numpy()}
    for arm in ARMS:
        psi, psi_se = _fit_arm(arm, hands, tk, off, y, on_play, bucket, n_cards)
        kf = kappa_and_flags(beta, se_b, psi, psi_se, expo, MIN_EXPOSURE)
        informative = bool(kf["informative"])
        tau = float(kf.get("tau", 0.0)) if informative else None
        new = beta.copy()
        if informative:
            use = (expo >= MIN_EXPOSURE) & ~is_land
            new = combine(beta, se_b, psi, psi_se, kf["kappa"], tau, use)
        d = new - beta
        d_deck = W @ d
        delta_hold = recentre(d_deck[t_train], d_deck[t_hold])
        gains[f"gain_{arm}"] = base_ll - logloss(yh, L[t_hold] + delta_hold)
        order = np.argsort(-np.abs(d))[:15]
        res[arm] = dict(kappa=kf["kappa"], kappa_se=kf["kappa_se"], informative=informative, tau=tau, spearman=kf["spearman"],
                        n_cards_kappa=int(kf["n"]), n_changed=int((np.abs(d) > 0).sum()),
                        mean_gain=float(gains[f"gain_{arm}"].mean()) if hold.height else None,
                        top_cards=[dict(card_id=int(c), name=names[int(c)], beta_pp=float(beta[c] * WR_PTS),
                                        beta_new_pp=float(new[c] * WR_PTS), psi_pp=float(psi[c] * WR_PTS),
                                        exposure=float(expo[c])) for c in order if abs(d[c]) > 0])
        print(f"  arm {arm}: kappa {kf['kappa']} se {kf['kappa_se']} informative {informative} changed {res[arm]['n_changed']} "
              f"gain {res[arm]['mean_gain']}", flush=True)
    pl.DataFrame(gains).write_parquet(gp)
    res["seconds"] = round(time.time() - t0, 1)
    jp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{stem}: {res['seconds']}s", flush=True)


def cmd_run(a) -> None:
    import polars as pl
    from datetime import datetime

    sc = a.set.upper()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((Path(a.root) / "splits" / f"{sc}.json").read_text(encoding="utf-8"))
    cut = datetime.fromisoformat(split["cut"])
    for h in a.halves:
        done_all = all((out / f"{sc}_{h}_{f}.json").exists() and (out / f"{sc}_{h}_{f}_games.parquet").exists() for f in a.formats)
        if done_all:
            print(f"{sc} {h}: all finished, skipped", flush=True)
            continue
        home = _home(a.root, sc, h)
        os.environ["SEALED_LAB_HOME"] = str(Path(home).resolve())
        from sealed_lab.model.artifact import SetModel
        from sealed_lab.model.design import event_starts

        model = SetModel.load(sc)
        corpus = Path(home) / "sets" / sc / "corpus"
        g = pl.read_parquet(corpus / "games.parquet")
        tab = dict(g=g, starts=event_starts(g))
        for fmt in a.formats:
            if fmt not in model.formats:
                print(f"{sc} {h} {fmt}: the half model lacks this format, skipped", flush=True)
                continue
            _one(sc, h, fmt, model, corpus, split, cut, out, tab)


# ----------------------------------------------------------------------------------------------------------------- report
def _fmt_ci(t) -> str:
    return f"{t[0] * 1e4:+.2f} [{t[1] * 1e4:+.2f}, {t[2] * 1e4:+.2f}]"


def cmd_report(a) -> None:
    import polars as pl

    out = Path(a.out)
    metas, frames = [], []
    for jp in sorted(out.glob("*_*_*.json")):
        if jp.name == "result.json":
            continue
        m = json.loads(jp.read_text(encoding="utf-8"))
        gp = out / f"{jp.stem}_games.parquet"
        if not gp.exists():
            continue
        metas.append(m)
        frames.append(pl.read_parquet(gp).with_columns(pl.lit(m["set"]).alias("set"), pl.lit(m["half"]).alias("half"),
                                                        pl.lit(m["fmt"]).alias("fmt")))
    if not frames:
        raise SystemExit("no results in " + str(out))
    df = pl.concat(frames)
    sets = sorted(df["set"].unique().to_list())
    res: dict = {"n_rows": df.height, "sets": sets, "arms": {}}
    md = ["# Result: card values that also use which cards were drawn", "",
          "Generated by `scripts/drawn_values_check.py report` under `docs/drawn_values/RULE.md`. Gains are log loss per game "
          "(x 1e-4 in the tables); positive = better than the plain model. Intervals: cluster bootstrap over events, "
          f"{BOOT_REPS} replicates, seed {BOOT_SEED}; decision lines use two-sided 97.5% intervals, tables 95%.", ""]

    def ci(sub, arm, level):
        return cluster_ci(sub["draft_id"].to_numpy(), sub[f"gain_{arm}"].to_numpy(), level=level)

    for arm in ARMS:
        pooled = ci(df, arm, 0.975)
        halves = {h: ci(df.filter(pl.col("half") == h), arm, 0.975) for h in ("A", "B") if (df["half"] == h).any()}
        per_set = {sc: float(df.filter(pl.col("set") == sc)[f"gain_{arm}"].mean()) for sc in sets}
        l1 = pooled[1] > 0
        l2 = len(halves) == 2 and all(v[1] > 0 for v in halves.values())
        npos = sum(1 for v in per_set.values() if v > 0)
        l3 = npos >= 3
        verdict = "PASS" if (l1 and l2 and l3) else "FAIL"
        res["arms"][arm] = dict(verdict=verdict, pooled=pooled, halves=halves, per_set_mean=per_set, n_sets_positive=npos,
                                lines=dict(gain=bool(l1), confirmed=bool(l2), consistent=bool(l3)))
        md += [f"## Arm {arm} ({'opening hand' if arm == 'O' else 'drawn, with turn covariates'}): **{verdict}**", "",
               "| line | needs | result (x 1e-4) | |", "|---|---|---|---|",
               f"| 1 gain | pooled 97.5% CI low > 0 | {_fmt_ci(pooled)} | {'pass' if l1 else 'fail'} |",
               "| 2 confirmed | half A and half B each CI low > 0 | " + "; ".join(f"{h}: {_fmt_ci(v)}" for h, v in halves.items())
               + f" | {'pass' if l2 else 'fail'} |",
               f"| 3 consistent | mean gain > 0 in >= 3 of {len(sets)} sets | "
               + ", ".join(f"{s} {v * 1e4:+.2f}" for s, v in per_set.items()) + f" | {'pass' if l3 else 'fail'} |", ""]
    md += ["## Per set, half and format (reported)", "",
           "| set | half | fmt | n train | n hold-out | arm | kappa (se) | informative | spearman | tau | cards changed | gain x1e-4 [95% CI] |",
           "|---|---|---|---:|---:|---|---|---|---:|---:|---:|---|"]
    rows = []
    for m in sorted(metas, key=lambda m: (m["set"], m["half"], m["fmt"])):
        sub = df.filter((pl.col("set") == m["set"]) & (pl.col("half") == m["half"]) & (pl.col("fmt") == m["fmt"]))
        for arm in ARMS:
            r = m[arm]
            c = ci(sub, arm, 0.95)
            rows.append(dict(set=m["set"], half=m["half"], fmt=m["fmt"], arm=arm, gain=c))
            kap = "n/a" if r["kappa"] is None else f"{r['kappa']:.3f} ({r['kappa_se']:.3f})"
            sp_ = "n/a" if r["spearman"] is None else f"{r['spearman']:.3f}"
            tau = "n/a" if r["tau"] is None else f"{r['tau']:.3f}"
            md.append(f"| {m['set']} | {m['half']} | {m['fmt']} | {m['n_train']} | {m['n_hold']} | {arm} | {kap} | "
                      f"{'yes' if r['informative'] else 'no'} | {sp_} | {tau} | {r['n_changed']} | {_fmt_ci(c)} |")
    res["tables"] = rows
    md += ["", "## Cards whose value moves most (win-rate points; beta -> beta', psi = effect in the arm's own units)", ""]
    for m in sorted(metas, key=lambda m: (m["set"], m["half"], m["fmt"])):
        for arm in ARMS:
            tc = m[arm]["top_cards"][:10]
            if not tc:
                continue
            md += [f"**{m['set']} half {m['half']} {m['fmt']} arm {arm}**", "", "| card | beta | beta' | psi | exposure |",
                   "|---|---:|---:|---:|---:|"]
            md += [f"| {c['name']} | {c['beta_pp']:+.2f} | {c['beta_new_pp']:+.2f} | {c['psi_pp']:+.2f} | {c['exposure']:.0f} |" for c in tc]
            md.append("")
    (out / "RESULT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(md[:40]), flush=True)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("set")
    s.add_argument("out")
    s.add_argument("--halves", nargs="+", default=["A", "B"])
    s.add_argument("--formats", nargs="+", default=["bo1", "bo3"])
    s.add_argument("--root", default=ROOT)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
