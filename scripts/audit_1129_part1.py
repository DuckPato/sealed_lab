"""Task T, Part 1: Deck Builder vs real players across TRK, FRA, HOB, MSH, SOS (Bo1 and Bo3).

Builds pools with `api.build_pool(set, text, fmt)` in an isolated child process per pool with `faulthandler.enable(file=...)`,
recording exit code, wall time, warnings, and any native crash stack. Compares builder #1 deck play rates against human
`play_rates`, and compares land count, creature count, mana curve, splash share, and <16 / >18 land decks against human decks.

    python scripts/audit_1129_part1.py OUT_JSON [--pools 200] [--jobs 10] [--cache-dir DIR]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import faulthandler
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import audit_1129_common as cmn  # noqa: E402
from sealed_lab import api, config, play_rates  # noqa: E402
from sealed_lab.model import manasim, structure, validate  # noqa: E402


# ------------------------------------------------------------------------------------------------------ isolated child worker
def _run_child_worker(req_path: Path, resp_path: Path, fault_path: Path) -> int:
    fault_fh = open(fault_path, "w", encoding="utf-8")
    faulthandler.enable(file=fault_fh, all_threads=True)
    t0 = time.time()
    try:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        sc = req["set"]
        fmt = req["fmt"]
        text = req["text"]
        res = api.build_pool(sc, text, fmt)
        decks_out = []
        if res.decks:
            top = res.decks[0]
            deck_map = {int(c.card_id): int(c.count) for c in top.cards if c.card_id is not None and int(c.count) > 0}
            decks_out.append(dict(colors=str(top.colors or ""), deck=deck_map, score=float(top.score), game_wr=float(top.game_wr)))
        payload = dict(
            ok=True,
            draft_id=req["draft_id"],
            seconds=round(time.time() - t0, 3),
            n_decks=len(res.decks),
            warnings=[str(w) for w in (res.warnings or [])],
            top=decks_out[0] if decks_out else None,
        )
        resp_path.write_text(json.dumps(payload), encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback

        payload = dict(
            ok=False,
            draft_id=req.get("draft_id", "") if "req" in locals() else "",
            seconds=round(time.time() - t0, 3),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-3000:],
        )
        resp_path.write_text(json.dumps(payload), encoding="utf-8")
        return 2
    finally:
        fault_fh.flush()
        fault_fh.close()


# ------------------------------------------------------------------------------------------------------ pool sampling
def sample_pools(sc: str, fmt: str, n_pools: int, seed: int = 1129) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample up to `n_pools` pools for `(sc, fmt)`.

    Full sets: from `corpus/pools.parquet` restricted to the latest 25% of events (`validate._holdout_split`).
    TRK: from `model/pick_pools.parquet` restricted to rebuilt runs in `model/pick_decks.parquet`.
    """
    info = api.card_info(sc)
    is_prov = bool(api.set_status(sc).provisional)
    if is_prov:
        pfile = config.model_dir(sc) / "pick_pools.parquet"
        dfile = config.model_dir(sc) / "pick_decks.parquet"
        valid_ids = sorted(pl.read_parquet(dfile, columns=["draft_id"])["draft_id"].unique().to_list())
        rng = np.random.default_rng(seed)
        take = min(n_pools, len(valid_ids))
        chosen = [valid_ids[i] for i in sorted(rng.choice(len(valid_ids), size=take, replace=False).tolist())]
        pdf = pl.read_parquet(pfile).filter(pl.col("draft_id").is_in(chosen))
        meta = dict(source="model/pick_pools.parquet", n_available=len(valid_ids), n_sampled=len(chosen), selection="random_seed_1129")
    else:
        gpath = config.corpus_dir(sc) / "games.parquet"
        g = pl.read_parquet(gpath, columns=["draft_id", "fmt", "draft_time", "game_time"]).filter(pl.col("fmt") == fmt)
        split = validate._holdout_split(g)
        if split is None:
            raise RuntimeError(f"{sc} {fmt}: holdout split returned None")
        hold_ids = sorted(str(x) for x in split[0])
        pfile = config.corpus_dir(sc) / "pools.parquet"
        pdf_all = pl.scan_parquet(pfile).filter(pl.col("draft_id").is_in(hold_ids)).collect()
        avail_ids = sorted(pdf_all["draft_id"].unique().to_list())
        rng = np.random.default_rng(seed + (0 if fmt == "bo1" else 1))
        take = min(n_pools, len(avail_ids))
        chosen = [avail_ids[i] for i in sorted(rng.choice(len(avail_ids), size=take, replace=False).tolist())]
        pdf = pdf_all.filter(pl.col("draft_id").is_in(chosen))
        meta = dict(source="corpus/pools.parquet", holdout_events=len(hold_ids), n_available=len(avail_ids),
                    n_sampled=len(chosen), selection="latest_25pct_events_seed_1129")

    # Map corpus card_ids to model card_ids by name when corpus != model (safe for full sets)
    cpath_corpus = config.corpus_dir(sc) / "cards.parquet"
    id_remap: dict[int, int] | None = None
    if not is_prov and cpath_corpus.exists():
        cc = pl.read_parquet(cpath_corpus, columns=["card_id", "name"])
        mc = pl.read_parquet(config.model_dir(sc) / "cards.parquet", columns=["card_id", "name"])
        m_by_name = {r["name"]: int(r["card_id"]) for r in mc.iter_rows(named=True)}
        id_remap = {int(r["card_id"]): m_by_name[r["name"]] for r in cc.iter_rows(named=True) if r["name"] in m_by_name}

    pools_by_did: dict[str, dict[int, int]] = {}
    for did, cid, n in zip(pdf["draft_id"].to_list(), pdf["card_id"].to_list(), pdf["n"].to_list()):
        cid_i = int(cid)
        if id_remap is not None:
            if cid_i not in id_remap:
                continue
            cid_i = id_remap[cid_i]
        if cid_i in info and int(n) > 0:
            d = pools_by_did.setdefault(str(did), {})
            d[cid_i] = d.get(cid_i, 0) + int(n)

    out = []
    for did in chosen:
        pmap = pools_by_did.get(did)
        if not pmap:
            continue
        text = "\n".join(f"{n} {info[cid]['name']}" for cid, n in sorted(pmap.items()))
        out.append(dict(draft_id=did, pool=pmap, text=text))
    return out, meta


# ------------------------------------------------------------------------------------------------------ deck stats helpers
def _deck_metrics(deck: dict[int, int], ca, is_creature: np.ndarray) -> dict[str, Any]:
    n_lands = 0
    n_creatures = 0
    n_spells = 0
    mv_sum = 0.0
    c_le2 = c_3 = c_4 = c_5p = 0
    for cid, cnt in deck.items():
        if cnt <= 0:
            continue
        if bool(ca.is_land[cid]):
            n_lands += cnt
        else:
            n_spells += cnt
            if bool(is_creature[cid]):
                n_creatures += cnt
            mv = float(ca.mv[cid])
            mv_sum += mv * cnt
            imv = int(round(mv))
            if imv <= 2:
                c_le2 += cnt
            elif imv == 3:
                c_3 += cnt
            elif imv == 4:
                c_4 += cnt
            else:
                c_5p += cnt
    main, splash, _needs = structure.deck_colors(deck, ca)
    return dict(
        n_cards=int(n_lands + n_spells),
        n_lands=int(n_lands),
        n_creatures=int(n_creatures),
        n_spells=int(n_spells),
        mean_spell_mv=float(mv_sum / max(1, n_spells)),
        mv_le2=int(c_le2), mv_3=int(c_3), mv_4=int(c_4), mv_5p=int(c_5p),
        main_colors=str(main),
        has_splash=bool(splash),
        lt16_lands=bool(n_lands < 16),
        gt18_lands=bool(n_lands > 18),
    )


def _summarize_decks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return dict(n_decks=0)
    n = len(rows)
    lands = np.array([r["n_lands"] for r in rows], dtype=float)
    creats = np.array([r["n_creatures"] for r in rows], dtype=float)
    mvs = np.array([r["mean_spell_mv"] for r in rows], dtype=float)
    return dict(
        n_decks=n,
        mean_lands=round(float(lands.mean()), 3),
        sd_lands=round(float(lands.std()), 3),
        mean_creatures=round(float(creats.mean()), 3),
        sd_creatures=round(float(creats.std()), 3),
        mean_spell_mv=round(float(mvs.mean()), 3),
        curve=dict(
            mv_le2=round(float(np.mean([r["mv_le2"] for r in rows])), 2),
            mv_3=round(float(np.mean([r["mv_3"] for r in rows])), 2),
            mv_4=round(float(np.mean([r["mv_4"] for r in rows])), 2),
            mv_5p=round(float(np.mean([r["mv_5p"] for r in rows])), 2),
        ),
        splash_share=round(float(np.mean([r["has_splash"] for r in rows])), 4),
        lt16_lands_count=int(sum(1 for r in rows if r["lt16_lands"])),
        lt16_lands_share=round(float(np.mean([r["lt16_lands"] for r in rows])), 4),
        gt18_lands_count=int(sum(1 for r in rows if r["gt18_lands"])),
        gt18_lands_share=round(float(np.mean([r["gt18_lands"] for r in rows])), 4),
    )


def human_deck_baseline(sc: str, fmt: str) -> dict[str, Any]:
    """Compute land count, creature count, curve, splash share, and <16/>18 lands across human decks."""
    is_prov = bool(api.set_status(sc).provisional)
    if is_prov:
        mdir = config.model_dir(sc)
        cards = pl.read_parquet(mdir / "cards.parquet").sort("card_id")
        runs = pl.read_parquet(mdir / "pick_decks.parquet", columns=["draft_id", "deck_key", "splash_colors"])
        dc = pl.read_parquet(mdir / "pick_deck_cards.parquet", columns=["deck_key", "card_id", "n"])
        ca = manasim.card_arrays(cards)
        is_creat = cards["is_creature"].fill_null(False).to_numpy().astype(bool)
        deck_rows = runs.group_by("deck_key").len().rename({"len": "w"})
    else:
        cdir = config.corpus_dir(sc)
        cards = pl.read_parquet(cdir / "cards.parquet").sort("card_id")
        gcols = [c for c in ("draft_id", "fmt", "deck_key", "build_index", "match_number", "game_number", "main_colors")
                 if c in pl.read_parquet_schema(cdir / "games.parquet")]
        games = pl.read_parquet(cdir / "games.parquet", columns=gcols).filter(pl.col("fmt") == fmt)
        runs = play_rates._sealed_runs(games)
        dc = pl.read_parquet(cdir / "deck_cards.parquet", columns=["deck_key", "card_id", "n"])
        ca = manasim.card_arrays(cards)
        is_creat = cards["is_creature"].fill_null(False).to_numpy().astype(bool)
        deck_rows = runs.group_by("deck_key").len().rename({"len": "w"})

    # Fast vectorized aggregation per unique deck_key, weighted by run count `w`
    c_tbl = pl.DataFrame(dict(
        card_id=np.arange(cards.height, dtype=np.int64),
        is_land=ca.is_land.astype(bool),
        is_creature=is_creat,
        mv=ca.mv.astype(float),
    ))
    dc_j = dc.select(pl.col("deck_key").cast(pl.Int64), pl.col("card_id").cast(pl.Int64), pl.col("n").cast(pl.Int64)).join(
        deck_rows.select(pl.col("deck_key").cast(pl.Int64), pl.col("w").cast(pl.Int64)), on="deck_key", how="inner"
    ).join(c_tbl, on="card_id", how="inner")

    per_dk = dc_j.group_by("deck_key").agg(
        pl.col("w").first(),
        pl.when(pl.col("is_land")).then(pl.col("n")).otherwise(0).sum().alias("n_lands"),
        pl.when(~pl.col("is_land") & pl.col("is_creature")).then(pl.col("n")).otherwise(0).sum().alias("n_creatures"),
        pl.when(~pl.col("is_land")).then(pl.col("n")).otherwise(0).sum().alias("n_spells"),
        pl.when(~pl.col("is_land")).then(pl.col("n") * pl.col("mv")).otherwise(0.0).sum().alias("mv_sum"),
        pl.when(~pl.col("is_land") & (pl.col("mv").round(0) <= 2)).then(pl.col("n")).otherwise(0).sum().alias("mv_le2"),
        pl.when(~pl.col("is_land") & (pl.col("mv").round(0) == 3)).then(pl.col("n")).otherwise(0).sum().alias("mv_3"),
        pl.when(~pl.col("is_land") & (pl.col("mv").round(0) == 4)).then(pl.col("n")).otherwise(0).sum().alias("mv_4"),
        pl.when(~pl.col("is_land") & (pl.col("mv").round(0) >= 5)).then(pl.col("n")).otherwise(0).sum().alias("mv_5p"),
    )

    # Splash share: for TRK from pick_decks.splash_colors; for full sets from games.splash_colors or structure.deck_colors
    if is_prov:
        splash_share = float((runs["splash_colors"].fill_null("") != "").mean())
    else:
        gsp = pl.read_parquet(config.corpus_dir(sc) / "games.parquet", columns=["draft_id", "fmt", "deck_key", "splash_colors"]).filter(pl.col("fmt") == fmt)
        sp_per_run = (gsp.join(runs.select("draft_id", "deck_key"), on=["draft_id", "deck_key"], how="inner")
                      .group_by("draft_id").agg((pl.col("splash_colors").fill_null("") != "").any().alias("sp")))
        splash_share = float(sp_per_run["sp"].mean()) if sp_per_run.height else 0.0

    w = per_dk["w"].to_numpy().astype(float)
    tot = float(w.sum())
    if tot <= 0:
        return dict(n_decks=0)
    lands = per_dk["n_lands"].to_numpy().astype(float)
    creats = per_dk["n_creatures"].to_numpy().astype(float)
    spells = np.maximum(per_dk["n_spells"].to_numpy().astype(float), 1.0)
    mean_mv = per_dk["mv_sum"].to_numpy().astype(float) / spells
    wmean = lambda a: float((a * w).sum() / tot)  # noqa: E731
    wsd = lambda a: float(math.sqrt(max(0.0, ((a - wmean(a)) ** 2 * w).sum() / tot)))  # noqa: E731
    return dict(
        n_decks=int(tot),
        mean_lands=round(wmean(lands), 3),
        sd_lands=round(wsd(lands), 3),
        mean_creatures=round(wmean(creats), 3),
        sd_creatures=round(wsd(creats), 3),
        mean_spell_mv=round(wmean(mean_mv), 3),
        curve=dict(
            mv_le2=round(wmean(per_dk["mv_le2"].to_numpy().astype(float)), 2),
            mv_3=round(wmean(per_dk["mv_3"].to_numpy().astype(float)), 2),
            mv_4=round(wmean(per_dk["mv_4"].to_numpy().astype(float)), 2),
            mv_5p=round(wmean(per_dk["mv_5p"].to_numpy().astype(float)), 2),
        ),
        splash_share=round(splash_share, 4),
        lt16_lands_count=int(w[lands < 16].sum()),
        lt16_lands_share=round(float(w[lands < 16].sum() / tot), 4),
        gt18_lands_count=int(w[lands > 18].sum()),
        gt18_lands_share=round(float(w[lands > 18].sum() / tot), 4),
    )


# ------------------------------------------------------------------------------------------------------ run one pool in child
def _run_one_pool(sc: str, fmt: str, item: dict[str, Any], tmp_root: Path, timeout_s: int = 300) -> dict[str, Any]:
    did = item["draft_id"]
    tag = f"{sc}_{fmt}_{did[:12]}_{threading.get_ident()}"
    req_p = tmp_root / f"req_{tag}.json"
    resp_p = tmp_root / f"resp_{tag}.json"
    fault_p = tmp_root / f"fault_{tag}.log"
    req_p.write_text(json.dumps(dict(set=sc, fmt=fmt, draft_id=did, text=item["text"])), encoding="utf-8")

    env = dict(os.environ)
    env["SEALED_LAB_FAMILY_JOBS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(req_p), str(resp_p), str(fault_p)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, env=env,
        )
        rc = int(proc.returncode)
        stderr_tail = (proc.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        rc = -999
        stderr_tail = f"TimeoutExpired after {timeout_s}s"
    elapsed = round(time.time() - t0, 2)

    fault_txt = fault_p.read_text(encoding="utf-8", errors="replace").strip() if fault_p.exists() else ""
    resp = None
    if resp_p.exists():
        try:
            resp = json.loads(resp_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            resp = None

    for p in (req_p, resp_p, fault_p):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass

    if rc != 0 or resp is None or not resp.get("ok"):
        return dict(
            draft_id=did, ok=False, exit_code=rc, seconds=elapsed,
            error=(resp or {}).get("error") or f"child exit code {rc}",
            traceback=(resp or {}).get("traceback") or "",
            stderr_tail=stderr_tail,
            faulthandler_stack=fault_txt[-4000:],
        )

    return dict(
        draft_id=did, ok=True, exit_code=0, seconds=float(resp.get("seconds", elapsed)),
        wall_seconds=elapsed, n_decks=int(resp.get("n_decks", 0)),
        warnings=list(resp.get("warnings") or []),
        top=resp.get("top"),
    )


# ------------------------------------------------------------------------------------------------------ run one (set, fmt)
def run_cell(sc: str, fmt: str, n_pools: int, jobs: int, cache_dir: Path, tmp_root: Path) -> dict[str, Any]:
    t0 = time.time()
    pools, sample_meta = sample_pools(sc, fmt, n_pools, seed=1129)
    pool_by_did = {p["draft_id"]: p["pool"] for p in pools}

    cache_file = cache_dir / f"{sc}_{fmt}.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cached[rec["draft_id"]] = rec

    todo = [p for p in pools if p["draft_id"] not in cached]
    print(f"[Part 1 {sc} {fmt}] sampled={len(pools)} cached={len(pools) - len(todo)} todo={len(todo)} (jobs={jobs})", flush=True)

    write_lock = threading.Lock()
    done_cnt = len(pools) - len(todo)
    if todo:
        with open(cache_file, "a", encoding="utf-8") as cfh:
            with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
                futs = {ex.submit(_run_one_pool, sc, fmt, item, tmp_root): item["draft_id"] for item in todo}
                for fut in cf.as_completed(futs):
                    res = fut.result()
                    with write_lock:
                        cached[res["draft_id"]] = res
                        cfh.write(json.dumps(res) + "\n")
                        cfh.flush()
                        done_cnt += 1
                        if done_cnt % 25 == 0 or done_cnt == len(pools) or not res["ok"]:
                            tag = "OK" if res["ok"] else f"CRASH(rc={res['exit_code']})"
                            print(f"  [{sc} {fmt}] {done_cnt}/{len(pools)} last={tag} ({res['seconds']:.1f}s) elapsed={time.time()-t0:.0f}s", flush=True)

    results = [cached[p["draft_id"]] for p in pools if p["draft_id"] in cached]

    # Analyze crashes, warnings, deck stats, and builder vs human play rates
    cards_df = pl.read_parquet(config.model_dir(sc) / "cards.parquet").sort("card_id")
    ca = manasim.card_arrays(cards_df)
    is_creat = cards_df["is_creature"].fill_null(False).to_numpy().astype(bool)
    cards_by_id = {int(r["card_id"]): r for r in cards_df.iter_rows(named=True)}

    pr_df = play_rates.play_rates_df(sc)
    human_pr = {int(r["card_id"]): (int(r["played"]), int(r["eligible"]), float(r["played"]) / float(r["eligible"]))
                for r in pr_df.iter_rows(named=True) if int(r["eligible"]) > 0}
    rarely_pills = set(api.card_play_rates(sc).keys())

    crashes = []
    warn_counts: Counter = Counter()
    times = []
    deck_rows = []
    b_elig: Counter = Counter()
    b_play: Counter = Counter()

    for r in results:
        times.append(float(r.get("seconds") or 0.0))
        if not r["ok"]:
            crashes.append(r)
            continue
        for w in r.get("warnings") or []:
            warn_counts[str(w)] += 1
        top = r.get("top")
        if not top or not top.get("deck"):
            continue
        deck = {int(k): int(v) for k, v in top["deck"].items() if int(v) > 0}
        dm = _deck_metrics(deck, ca, is_creat)
        deck_rows.append(dm)
        main_set = set(dm["main_colors"])

        pmap = pool_by_did[r["draft_id"]]
        for cid, pn in pmap.items():
            if pn <= 0:
                continue
            cr = cards_by_id.get(cid)
            if cr is None or bool(cr.get("is_land")) or bool(cr.get("is_basic")):
                continue
            c_cols = set(str(cr.get("colors") or ""))
            if c_cols <= main_set:
                b_elig[cid] += 1
                if deck.get(cid, 0) > 0:
                    b_play[cid] += 1

    beta_col = f"beta_{fmt}"
    se_col = f"se_{fmt}"
    expo_col = f"exposure_{fmt}"
    low_col = f"low_data_{fmt}"

    diff_ge25: list[dict[str, Any]] = []
    diff_ge25_n15: list[dict[str, Any]] = []
    builder30_human15: list[dict[str, Any]] = []

    for cid, elig in sorted(b_elig.items()):
        played = b_play[cid]
        b_rate = played / elig
        h_info = human_pr.get(cid)
        if h_info is None:
            continue
        h_played, h_elig, h_rate = h_info
        cr = cards_by_id[cid]
        beta = cr.get(beta_col)
        se = cr.get(se_col)
        expo = float(cr.get(expo_col) or 0.0) if expo_col in cr else 0.0
        low_data = bool(cr.get(low_col)) if low_col in cr else bool(expo < 2000.0)
        val_pp = None if (beta is None or not math.isfinite(float(beta))) else round(float(beta) * cmn.PP, 2)
        se_pp = None if (se is None or not math.isfinite(float(se))) else round(float(se) * cmn.PP, 2)

        entry = dict(
            card_id=cid,
            name=str(cr["name"]),
            rarity=str(cr.get("rarity") or ""),
            colors=str(cr.get("colors") or ""),
            builder_rate=round(b_rate, 4),
            builder_played=int(played),
            builder_eligible=int(elig),
            human_rate=round(h_rate, 4),
            human_played=int(h_played),
            human_eligible=int(h_elig),
            diff_pp=round((b_rate - h_rate) * 100.0, 1),
            value_pp=val_pp,
            se_pp=se_pp,
            exposure=round(expo, 1),
            low_data=low_data,
            rarely_played_pill=cid in rarely_pills,
        )
        if elig >= 30 and abs(b_rate - h_rate) >= 0.25:
            diff_ge25.append(entry)
        elif elig >= 15 and abs(b_rate - h_rate) >= 0.25:
            diff_ge25_n15.append(entry)
        if b_rate >= 0.30 and h_rate < 0.15:
            builder30_human15.append(entry)

    diff_ge25.sort(key=lambda x: (-abs(x["diff_pp"]), -x["builder_eligible"]))
    diff_ge25_n15.sort(key=lambda x: (-abs(x["diff_pp"]), -x["builder_eligible"]))
    builder30_human15.sort(key=lambda x: (-x["builder_eligible"], -x["builder_rate"], x["human_rate"]))

    b_summary = _summarize_decks(deck_rows)
    h_summary = human_deck_baseline(sc, fmt)
    out = dict(
        set=sc, fmt=fmt,
        sample=sample_meta,
        n_built_ok=len(deck_rows),
        n_crashes=len(crashes),
        crashes=crashes,
        seconds_wall=round(time.time() - t0, 1),
        build_seconds_mean=round(float(np.mean(times)), 2) if times else None,
        build_seconds_max=round(float(np.max(times)), 2) if times else None,
        warning_counts=dict(warn_counts.most_common(20)),
        builder_decks=b_summary,
        human_decks=h_summary,
        findings_diff_ge25_n30=diff_ge25,
        findings_diff_ge25_n15_to_29=diff_ge25_n15,
        findings_builder30_human15=builder30_human15,
    )
    print(f"[Part 1 {sc} {fmt}] DONE ok={len(deck_rows)} crashes={len(crashes)} "
          f"diff>=25(n>=30)={len(diff_ge25)} b>=30&h<15={len(builder30_human15)} "
          f"lands B={b_summary.get('mean_lands')}/H={h_summary.get('mean_lands')} "
          f"creat B={b_summary.get('mean_creatures')}/H={h_summary.get('mean_creatures')} "
          f"splash B={b_summary.get('splash_share')}/H={h_summary.get('splash_share')} "
          f"in {out['seconds_wall']:.0f}s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", nargs=3, metavar=("REQ", "RESP", "FAULT"), help=argparse.SUPPRESS)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--sets", nargs="+", default=cmn.SETS)
    ap.add_argument("--formats", nargs="+", default=list(cmn.FORMATS))
    ap.add_argument("--pools", type=int, default=200)
    ap.add_argument("--full-pools", type=int, default=None, help="override pool count per format for full sets (FRA/HOB/MSH/SOS)")
    ap.add_argument("--trk-pools", type=int, default=None, help="override pool count per format for TRK")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "audit_1129_p1_cache")
    a = ap.parse_args(argv)

    if a.worker:
        return _run_child_worker(Path(a.worker[0]), Path(a.worker[1]), Path(a.worker[2]))

    if a.out is None:
        ap.error("OUT_JSON is required")
    cmn.check_home_not_real()
    cmn.check_out_not_home(a.out)
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = a.cache_dir / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    sets = [s.upper() for s in a.sets]
    fmts = [f.lower() for f in a.formats]
    per_set: dict[str, dict[str, Any]] = {sc: {} for sc in sets}

    for sc in sets:
        n_p = (a.trk_pools if a.trk_pools is not None else a.pools) if sc == "TRK" else (a.full_pools if a.full_pools is not None else a.pools)
        for fmt in fmts:
            per_set[sc][fmt] = run_cell(sc, fmt, n_p, a.jobs, a.cache_dir, tmp_root)

    total_crashes = sum(per_set[sc][f]["n_crashes"] for sc in sets for f in fmts)
    total_diff25 = sum(len(per_set[sc][f]["findings_diff_ge25_n30"]) for sc in sets for f in fmts)
    total_diff25_n15 = sum(len(per_set[sc][f]["findings_diff_ge25_n15_to_29"]) for sc in sets for f in fmts)
    total_b30_h15 = sum(len(per_set[sc][f]["findings_builder30_human15"]) for sc in sets for f in fmts)
    out = dict(
        part="part1_builder",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seconds=round(time.time() - t_all, 1),
        sets=sets,
        formats=fmts,
        pools_requested=dict(TRK=a.trk_pools or a.pools, full_sets=a.full_pools or a.pools),
        jobs=a.jobs,
        total_crashes=total_crashes,
        total_findings_diff_ge25_n30=total_diff25,
        total_findings_diff_ge25_n15_to_29=total_diff25_n15,
        total_findings_builder30_human15=total_b30_h15,
        per_set=per_set,
    )
    cmn.write_json(a.out, out)
    print(f"Wrote {a.out} in {out['seconds']:.1f}s | crashes={total_crashes} diff25={total_diff25} b30h15={total_b30_h15}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
