"""Task T, Part 2: Draft Assistant (Live pick) vs real PremierDraft picks across TRK, FRA, HOB, MSH, SOS.

Replays 300 PremierDraft drafts per set (latest 300 for full sets; seeded random 300 for TRK), ranking every pack with the
exact Live pick logic (`live_pick.rank_pack_from_rows`, verified exact on 50 real picks per set) in both `sort="value"`
(default) and `sort="color_fit"`.

    python scripts/audit_1129_part2.py OUT_JSON [--drafts 300] [--jobs 5]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import math
import multiprocessing
import os
import sys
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
from sealed_lab import api, config, draft_stats, live_pick, provisional as prov  # noqa: E402
from sealed_lab.deck.names import NameIndex  # noqa: E402

BUCKETS = ("P1-5", "P6-9", "P10-14")
TWS_KEY = {"P1-5": "tws_p1_5", "P6-9": "tws_p6_9", "P10-14": "tws_p10_14"}
SEEN_KEY = {"P1-5": "seen_p1_5", "P6-9": "seen_p6_9", "P10-14": "seen_p10_14"}


def _bucket_of(pick_1based: int) -> str:
    if pick_1based <= 5:
        return "P1-5"
    if pick_1based <= 9:
        return "P6-9"
    return "P10-14"


def _pick_file_for(sc: str) -> Path:
    pfiles = prov.pick_files(sc)
    if not pfiles:
        raise FileNotFoundError(f"{sc}: no registered PremierDraft pick file found")
    # Prefer the largest / primary PremierDraft file
    paths = [Path(f.path) for f in pfiles if Path(f.path).exists()]
    if not paths:
        raise FileNotFoundError(f"{sc}: registered PremierDraft pick file missing on disk")
    return max(paths, key=lambda p: p.stat().st_size)


def _load_sample_drafts(path: Path, n_drafts: int, random_sample: bool, seed: int = 1129) -> tuple[pl.DataFrame, list[str], list[str], int]:
    """Read `n_drafts` PremierDraft drafts from `path`: latest drafts (`random_sample=False`) or seeded random sample (`True`)."""
    hdr = pl.read_csv(path, n_rows=0, infer_schema_length=0).columns
    pack_cols = [c for c in hdr if c.startswith("pack_card_")]
    meta_cols = ["draft_id", "draft_time", "pack_number", "pick_number", "pick"]
    for req in meta_cols:
        if req not in hdr:
            raise ValueError(f"{path.name}: missing column {req}")

    # Pass 1: find all drafts and select 300
    d_summary = (
        pl.scan_csv(path, infer_schema_length=0, low_memory=False)
        .select("draft_id", "draft_time")
        .group_by("draft_id")
        .agg(pl.col("draft_time").min().alias("t0"), pl.len().alias("n_rows"))
        .filter(pl.col("n_rows") >= 30)
        .collect()
    )
    total_drafts = int(d_summary.height)
    if random_sample:
        ids_all = sorted(d_summary["draft_id"].to_list())
        rng = np.random.default_rng(seed)
        take = min(n_drafts, len(ids_all))
        chosen = [ids_all[i] for i in sorted(rng.choice(len(ids_all), size=take, replace=False).tolist())]
    else:
        chosen = (
            d_summary.sort(["t0", "draft_id"], descending=[True, True])
            .head(n_drafts)["draft_id"]
            .to_list()
        )

    # Pass 2: materialize only the chosen 300 drafts
    ov = {c: pl.Float32 for c in pack_cols}
    df = (
        pl.scan_csv(path, infer_schema_length=0, schema_overrides=ov, low_memory=False)
        .filter(pl.col("draft_id").is_in(chosen))
        .select(meta_cols + pack_cols)
        .with_columns(
            pl.col("pack_number").cast(pl.Int32, strict=False),
            pl.col("pick_number").cast(pl.Int32, strict=False),
        )
        .filter(pl.col("pack_number").is_not_null() & pl.col("pick_number").is_not_null())
        .sort(["draft_id", "pack_number", "pick_number"])
        .collect()
    )
    return df, pack_cols, chosen, total_drafts


class _FastRanker:
    """Pre-indexed equivalent of `live_pick.rank_pack_from_rows` (avoids rebuilding NameIndex 60,000 times)."""

    def __init__(self, sc: str, rows: list[dict[str, Any]], is_prov: bool, arena_ids: dict[int, str]):
        self.sc = sc
        self.rows = rows
        self.is_prov = is_prov
        self.arena_ids = arena_ids
        self.by_id: dict[int, dict[str, Any]] = {int(r["card_id"]): r for r in rows}
        idx_df = pl.DataFrame({
            "card_id": [int(r["card_id"]) for r in rows],
            "name": [str(r["name"]) for r in rows],
            "is_basic": [bool(r.get("is_basic")) for r in rows],
        })
        self.name_index = NameIndex(idx_df)
        self._cache: dict[str, tuple[dict[str, Any] | None, str, bool]] = {}
        # Precompute static per-card value_pp / se_pp / low_data exactly as live_pick.rank_pack_from_rows
        self._static: dict[int, dict[str, Any]] = {}
        for r in rows:
            cid = int(r["card_id"])
            beta = r.get("beta")
            se = r.get("se")
            expo = float(r.get("exposure") or 0.0)
            val_pp = float(beta) * live_pick.PP_SCALE if (beta is not None and math.isfinite(float(beta))) else None
            se_pp = float(se) * live_pick.PP_SCALE if (se is not None and math.isfinite(float(se)) and float(se) >= 0.0) else None
            self._static[cid] = dict(
                card_id=cid,
                name=str(r["name"]),
                colors=str(r.get("colors") or ""),
                mana_value=float(r.get("mana_value") or 0.0),
                rarity=str(r.get("rarity") or ""),
                is_land=bool(r.get("is_land")),
                is_basic=bool(r.get("is_basic")),
                value_pp=None if val_pp is None else round(val_pp, 2),
                se_pp=None if se_pp is None else round(se_pp, 2),
                exposure=round(expo, 1),
                low_data=bool(expo < live_pick.LOW_DATA_EXPOSURE),
            )

    def resolve(self, raw_name: str) -> tuple[dict[str, Any] | None, str, bool]:
        hit = self._cache.get(raw_name)
        if hit is not None:
            return hit
        q = live_pick._clean_card_query(raw_name)
        row = None
        disp = q or raw_name
        if q:
            m = self.name_index.match(q)
            if m.ok and m.card_id in self.by_id:
                row = self.by_id[m.card_id]
                disp = str(row["name"])
        is_bas = live_pick.is_basic_land(row, disp)
        res = (row, disp, is_bas)
        self._cache[raw_name] = res
        return res

    def rank(self, pack_names: list[str], picked_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int, bool]:
        """Return `(pool_summary, ranked_value, ranked_color_fit, skipped_basics, only_basics_left)`."""
        pool_summary = live_pick.summarize_picked_colors(picked_rows)
        items: list[dict[str, Any]] = []
        skipped_basics = 0
        seen_nonempty = 0
        for raw in pack_names:
            if not raw:
                continue
            row, disp, is_bas = self.resolve(raw)
            if not disp:
                continue
            seen_nonempty += 1
            if is_bas:
                skipped_basics += 1
                continue
            if row is None:
                items.append(dict(
                    card_id=None, name=disp, colors="", mana_value=None, rarity="", is_land=False, is_basic=False,
                    value_pp=None, se_pp=None, exposure=0.0, low_data=True,
                    color_fit="Unknown", fit_score=0, color_fit_detail="Card not found in this set's model", known=False,
                ))
                continue
            st = self._static[int(row["card_id"])]
            fit_label, fit_score, fit_detail = live_pick.classify_color_fit(row, pool_summary)
            items.append({**st, "color_fit": fit_label, "fit_score": fit_score, "color_fit_detail": fit_detail, "known": True})

        def _key_val(c: dict[str, Any]):
            known = 1 if (c["known"] and c["value_pp"] is not None) else 0
            val = float(c["value_pp"]) if c["value_pp"] is not None else -1e9
            return (-known, -val, -int(c["fit_score"]), c["name"])

        def _key_fit(c: dict[str, Any]):
            known = 1 if (c["known"] and c["value_pp"] is not None) else 0
            val = float(c["value_pp"]) if c["value_pp"] is not None else -1e9
            return (-known, -int(c["fit_score"]), -val, c["name"])

        r_val = sorted(items, key=_key_val)
        r_fit = sorted(items, key=_key_fit)
        only_basics = bool(seen_nonempty > 0 and skipped_basics == seen_nonempty and not items)
        return pool_summary, r_val, r_fit, skipped_basics, only_basics


def _mode_accum() -> dict[str, Any]:
    return dict(
        n_eval=0, n_nontrivial=0,
        top1=0, top3=0,
        top1_nt=0, top3_nt=0,
        by_bucket={b: dict(n=0, n_nt=0, top1=0, top3=0, top1_nt=0, top3_nt=0) for b in BUCKETS},
        by_pack={p: dict(n=0, n_nt=0, top1=0, top3=0, top1_nt=0, top3_nt=0) for p in (1, 2, 3)},
        # Findings
        top_is_land=0, top_is_land_after_p1=0,
        top_offcolor_after_p1=0, top_partial_after_p1=0,
        n_picks_after_p1=0,
        top_tws_lt10=0, top_tws_lt10_eligible=0,
        examples=dict(
            top_is_land=[],
            top_offcolor_after_p1=[],
            top_partial_after_p1=[],
            top_tws_lt10=[],
        ),
        # Per-card counters (keyed by card name)
        suggested_1st=Counter(),
        taken_when_1st=Counter(),
        taken_total=Counter(),
        taken_in_top3=Counter(),
        taken_rank_sum=Counter(),
        taken_nontrivial=Counter(),
        taken_nontrivial_top3=Counter(),
    )


def _example_dict(did: str, pack_1b: int, pick_1b: int, top: dict, human_name: str,
                  pack_names: list[str], picked_names: list[str], top_colors: list[str],
                  tws_b: float | None) -> dict[str, Any]:
    return dict(
        draft_id=did,
        pack=pack_1b,
        pick=pick_1b,
        top_suggestion=top["name"],
        top_value_pp=top["value_pp"],
        top_color_fit=top["color_fit"],
        top_is_land=top["is_land"],
        top_tws_bucket=tws_b,
        human_pick=human_name,
        top_colors=top_colors,
        n_picks_so_far=len(picked_names),
        picks_so_far=picked_names[-12:],
        pack_size=len(pack_names),
        pack_cards=pack_names,
    )


def _finalize_mode(acc: dict[str, Any], ds_by_name: dict[str, dict], card_meta: dict[str, dict]) -> dict[str, Any]:
    n = max(1, acc["n_eval"])
    n_nt = max(1, acc["n_nontrivial"])
    n_ap1 = max(1, acc["n_picks_after_p1"])
    n_tws = max(1, acc["top_tws_lt10_eligible"])

    def _rates(d: dict) -> dict:
        dn = max(1, d["n"])
        dnt = max(1, d["n_nt"])
        return dict(
            n=d["n"], n_nontrivial=d["n_nt"],
            top1_rate=round(d["top1"] / dn, 4), top3_rate=round(d["top3"] / dn, 4),
            top1_nontrivial=round(d["top1_nt"] / dnt, 4), top3_nontrivial=round(d["top3_nt"] / dnt, 4),
        )

    # 20 cards most often suggested first but rarely taken (human take rate when #1 < 25%, or sorted by non-taken #1 count)
    sugg_rare: list[dict[str, Any]] = []
    for nm, cnt in acc["suggested_1st"].items():
        if cnt < 5:
            continue
        tk = acc["taken_when_1st"][nm]
        rate = tk / cnt
        if rate < 0.25:
            ds = ds_by_name.get(nm) or {}
            cm = card_meta.get(nm) or {}
            sugg_rare.append(dict(
                name=nm, rarity=cm.get("rarity", ""), colors=cm.get("colors", ""), is_land=bool(cm.get("is_land")),
                value_pp=cm.get("value_pp"),
                times_suggested_1st=int(cnt), times_taken_when_1st=int(tk),
                take_rate_when_1st=round(rate, 4),
                missed_1st=int(cnt - tk),
                draft_stats_ata=ds.get("ata"), draft_stats_tws=ds.get("tws"),
            ))
    sugg_rare.sort(key=lambda x: (-x["missed_1st"], x["take_rate_when_1st"], -x["times_suggested_1st"]))

    # 20 cards most often taken (in packs of >= 4 cards) but rarely suggested in top 3 (< 35% top-3 rate)
    taken_rare_top3: list[dict[str, Any]] = []
    for nm, cnt in acc["taken_nontrivial"].items():
        if cnt < 5:
            continue
        t3 = acc["taken_nontrivial_top3"][nm]
        rate3 = t3 / cnt
        if rate3 < 0.35:
            ds = ds_by_name.get(nm) or {}
            cm = card_meta.get(nm) or {}
            tot = max(1, acc["taken_total"][nm])
            taken_rare_top3.append(dict(
                name=nm, rarity=cm.get("rarity", ""), colors=cm.get("colors", ""), is_land=bool(cm.get("is_land")),
                value_pp=cm.get("value_pp"),
                times_taken_p4plus=int(cnt), times_in_top3=int(t3),
                top3_rate=round(rate3, 4),
                missed_top3=int(cnt - t3),
                mean_rank_when_taken=round(acc["taken_rank_sum"][nm] / tot, 2),
                draft_stats_ata=ds.get("ata"), draft_stats_tws=ds.get("tws"),
            ))
    taken_rare_top3.sort(key=lambda x: (-x["missed_top3"], x["top3_rate"], -x["times_taken_p4plus"]))

    return dict(
        n_picks_evaluated=acc["n_eval"],
        n_picks_nontrivial=acc["n_nontrivial"],
        agreement=dict(
            overall=dict(
                top1_rate=round(acc["top1"] / n, 4), top3_rate=round(acc["top3"] / n, 4),
                top1_nontrivial=round(acc["top1_nt"] / n_nt, 4), top3_nontrivial=round(acc["top3_nt"] / n_nt, 4),
            ),
            by_bucket={b: _rates(acc["by_bucket"][b]) for b in BUCKETS},
            by_pack={f"pack_{p}": _rates(acc["by_pack"][p]) for p in (1, 2, 3)},
        ),
        findings=dict(
            top_is_land=dict(count=acc["top_is_land"], rate=round(acc["top_is_land"] / n, 4),
                             after_p1_count=acc["top_is_land_after_p1"],
                             after_p1_rate=round(acc["top_is_land_after_p1"] / n_ap1, 4),
                             examples=acc["examples"]["top_is_land"]),
            top_offcolor_after_p1=dict(count=acc["top_offcolor_after_p1"], n_after_p1=acc["n_picks_after_p1"],
                                       rate=round(acc["top_offcolor_after_p1"] / n_ap1, 4),
                                       examples=acc["examples"]["top_offcolor_after_p1"]),
            top_partial_after_p1=dict(count=acc["top_partial_after_p1"], n_after_p1=acc["n_picks_after_p1"],
                                      rate=round(acc["top_partial_after_p1"] / n_ap1, 4),
                                      examples=acc["examples"]["top_partial_after_p1"]),
            top_tws_lt10=dict(count=acc["top_tws_lt10"], n_checked=acc["top_tws_lt10_eligible"],
                              rate=round(acc["top_tws_lt10"] / n_tws, 4),
                              examples=acc["examples"]["top_tws_lt10"]),
            top20_suggested_first_rarely_taken=sugg_rare[:20],
            top20_taken_rarely_top3=taken_rare_top3[:20],
        ),
    )


def run_set(sc: str, n_drafts: int = 300) -> dict[str, Any]:
    t0 = time.time()
    pfile = _pick_file_for(sc)
    random_sample = (sc == "TRK")
    df, pack_cols, chosen_ids, total_drafts = _load_sample_drafts(pfile, n_drafts, random_sample=random_sample, seed=1129)
    col_card_names = [draft_stats.normalize_header_card(c) for c in pack_cols]

    _, lp_rows, is_prov, arena_ids = live_pick._load_model_rows(sc, "bo1")
    ranker = _FastRanker(sc, lp_rows, is_prov, arena_ids)
    card_meta = {v["name"]: v for v in ranker._static.values()}

    ds = api.draft_stats(sc, "bo1")
    ds_by_name = {c["name"]: c for c in (ds.get("cards") or [])} if ds.get("available") is not False else {}

    # Extract numpy arrays for fast iteration over the 300 drafts
    dids = df["draft_id"].to_list()
    pnums = df["pack_number"].to_numpy()
    knums = df["pick_number"].to_numpy()
    picks = df["pick"].to_list()
    pmat = df.select(pack_cols).fill_null(0).to_numpy()  # (N_rows, N_pack_cols)

    acc_val = _mode_accum()
    acc_fit = _mode_accum()

    exact_checks = 0
    basic_ranked_violations = 0
    packs_with_basics = 0
    packs_only_basics = 0
    direct_basic_checks = 0
    n_total_picks = len(dids)
    human_picked_basic = 0

    cur_did = None
    picked_rows: list[dict[str, Any]] = []
    picked_names: list[str] = []

    for i in range(n_total_picks):
        did = dids[i]
        if did != cur_did:
            cur_did = did
            picked_rows = []
            picked_names = []
        pack_1b = int(pnums[i]) + 1
        pick_1b = int(knums[i]) + 1
        human_raw = str(picks[i] or "")
        h_row, h_name, h_is_basic = ranker.resolve(human_raw)

        # Reconstruct pack cards from pack_card_* counts
        nz = np.nonzero(pmat[i] > 0)[0]
        pack_names: list[str] = []
        for j in nz.tolist():
            cnt = int(round(float(pmat[i, j])))
            if cnt > 0:
                pack_names.extend([col_card_names[j]] * cnt)

        pool_summary, r_val, r_fit, skipped_bas, only_bas = ranker.rank(pack_names, picked_rows)

        if skipped_bas > 0:
            packs_with_basics += 1
        if only_bas:
            packs_only_basics += 1

        # Verify exactness against live_pick.rank_pack_from_rows on first 50 picks + first 20 packs with basics
        if exact_checks < 50 or (skipped_bas > 0 and direct_basic_checks < 20):
            ref_v = live_pick.rank_pack_from_rows(sc, lp_rows, pack_names, picked_names, fmt="bo1", sort="value", provisional=is_prov, arena_ids=arena_ids)
            ref_f = live_pick.rank_pack_from_rows(sc, lp_rows, pack_names, picked_names, fmt="bo1", sort="color_fit", provisional=is_prov, arena_ids=arena_ids)
            assert [(c["name"], c["value_pp"], c["color_fit"]) for c in ref_v["cards"]] == [(c["name"], c["value_pp"], c["color_fit"]) for c in r_val], f"{sc}: value rank mismatch at row {i}"
            assert [(c["name"], c["value_pp"], c["color_fit"]) for c in ref_f["cards"]] == [(c["name"], c["value_pp"], c["color_fit"]) for c in r_fit], f"{sc}: color_fit rank mismatch at row {i}"
            if any(live_pick.is_basic_land(c, c["name"]) for c in ref_v["cards"]):
                basic_ranked_violations += 1
            if exact_checks < 50:
                exact_checks += 1
            if skipped_bas > 0 and direct_basic_checks < 20:
                direct_basic_checks += 1

        # Always check Task R invariant on every pick
        if any(live_pick.is_basic_land(c, c["name"]) for c in r_val):
            basic_ranked_violations += 1

        if h_is_basic:
            human_picked_basic += 1
        elif r_val:
            bucket = _bucket_of(pick_1b)
            n_ranked = len(r_val)
            is_nt = n_ranked >= 2
            is_p4 = n_ranked >= 4
            h_cid = int(h_row["card_id"]) if h_row is not None else None
            top_cols = list(pool_summary.get("top_colors") or [])

            for acc, ranked in ((acc_val, r_val), (acc_fit, r_fit)):
                top = ranked[0]
                # Find human's 1-based rank in `ranked`
                h_rank = None
                for r_idx, c in enumerate(ranked, 1):
                    if (h_cid is not None and c["card_id"] == h_cid) or (h_cid is None and c["name"] == h_name):
                        h_rank = r_idx
                        break
                in1 = (h_rank == 1)
                in3 = (h_rank is not None and h_rank <= 3)

                acc["n_eval"] += 1
                acc["top1"] += int(in1)
                acc["top3"] += int(in3)
                if is_nt:
                    acc["n_nontrivial"] += 1
                    acc["top1_nt"] += int(in1)
                    acc["top3_nt"] += int(in3)

                bk = acc["by_bucket"][bucket]
                bk["n"] += 1
                bk["top1"] += int(in1)
                bk["top3"] += int(in3)
                if is_nt:
                    bk["n_nt"] += 1
                    bk["top1_nt"] += int(in1)
                    bk["top3_nt"] += int(in3)

                if pack_1b in acc["by_pack"]:
                    pk = acc["by_pack"][pack_1b]
                    pk["n"] += 1
                    pk["top1"] += int(in1)
                    pk["top3"] += int(in3)
                    if is_nt:
                        pk["n_nt"] += 1
                        pk["top1_nt"] += int(in1)
                        pk["top3_nt"] += int(in3)

                # Findings
                ds_top = ds_by_name.get(top["name"]) or {}
                tws_b = ds_top.get(TWS_KEY[bucket])
                seen_b = int(ds_top.get(SEEN_KEY[bucket]) or 0)

                if top["is_land"]:
                    acc["top_is_land"] += 1
                    if pack_1b >= 2:
                        acc["top_is_land_after_p1"] += 1
                    if len(acc["examples"]["top_is_land"]) < 3 and is_nt:
                        acc["examples"]["top_is_land"].append(
                            _example_dict(did, pack_1b, pick_1b, top, h_name, pack_names, picked_names, top_cols, tws_b))

                if pack_1b >= 2:
                    acc["n_picks_after_p1"] += 1
                    if top["color_fit"] == "Off-color":
                        acc["top_offcolor_after_p1"] += 1
                        if len(acc["examples"]["top_offcolor_after_p1"]) < 3 and is_nt:
                            acc["examples"]["top_offcolor_after_p1"].append(
                                _example_dict(did, pack_1b, pick_1b, top, h_name, pack_names, picked_names, top_cols, tws_b))
                    elif top["color_fit"] == "Partial / Splash":
                        acc["top_partial_after_p1"] += 1
                        if len(acc["examples"]["top_partial_after_p1"]) < 3 and is_nt:
                            acc["examples"]["top_partial_after_p1"].append(
                                _example_dict(did, pack_1b, pick_1b, top, h_name, pack_names, picked_names, top_cols, tws_b))

                if tws_b is not None and seen_b >= 30 and is_nt:
                    acc["top_tws_lt10_eligible"] += 1
                    if tws_b < 0.10:
                        acc["top_tws_lt10"] += 1
                        if len(acc["examples"]["top_tws_lt10"]) < 3:
                            acc["examples"]["top_tws_lt10"].append(
                                _example_dict(did, pack_1b, pick_1b, top, h_name, pack_names, picked_names, top_cols, tws_b))

                # Per-card stats (only non-trivial packs where assistant had a real choice)
                if is_nt:
                    acc["suggested_1st"][top["name"]] += 1
                    if in1:
                        acc["taken_when_1st"][top["name"]] += 1
                if h_rank is not None:
                    acc["taken_total"][h_name] += 1
                    acc["taken_rank_sum"][h_name] += h_rank
                    if in3:
                        acc["taken_in_top3"][h_name] += 1
                    if is_p4:
                        acc["taken_nontrivial"][h_name] += 1
                        if in3:
                            acc["taken_nontrivial_top3"][h_name] += 1

        # Append human pick to picks_so_far AFTER ranking
        if h_row is not None:
            picked_rows.append(h_row)
            picked_names.append(h_name)

    res = dict(
        set=sc,
        provisional=bool(is_prov),
        pick_file=pfile.name,
        sampling="random_seed_1129" if random_sample else "latest_300",
        total_drafts_in_file=total_drafts,
        drafts_replayed=len(chosen_ids),
        total_picks_in_sample=n_total_picks,
        human_picked_basic=human_picked_basic,
        packs_with_basics=packs_with_basics,
        packs_only_basics=packs_only_basics,
        basic_ranked_violations=basic_ranked_violations,
        exact_ranker_checks_passed=exact_checks,
        direct_basic_checks_passed=direct_basic_checks,
        seconds=round(time.time() - t0, 1),
        sort_value=_finalize_mode(acc_val, ds_by_name, card_meta),
        sort_color_fit=_finalize_mode(acc_fit, ds_by_name, card_meta),
    )
    sv = res["sort_value"]
    sf = res["sort_color_fit"]
    print(f"[Part 2 {sc}] {res['drafts_replayed']} drafts ({n_total_picks} picks) in {res['seconds']:.1f}s | "
          f"value top1/3={sv['agreement']['overall']['top1_nontrivial']:.1%}/{sv['agreement']['overall']['top3_nontrivial']:.1%} "
          f"offcol_p23={sv['findings']['top_offcolor_after_p1']['rate']:.1%} land={sv['findings']['top_is_land']['rate']:.1%} "
          f"tws<10%={sv['findings']['top_tws_lt10']['rate']:.1%} | "
          f"fit top1/3={sf['agreement']['overall']['top1_nontrivial']:.1%}/{sf['agreement']['overall']['top3_nontrivial']:.1%} "
          f"offcol_p23={sf['findings']['top_offcolor_after_p1']['rate']:.1%} | basic_viol={basic_ranked_violations}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", nargs="+", default=cmn.SETS)
    ap.add_argument("--drafts", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args(argv)
    cmn.check_home_not_real()
    cmn.check_out_not_home(a.out)

    t0 = time.time()
    sets = [s.upper() for s in a.sets]
    per_set: dict[str, dict] = {}
    n_workers = max(1, min(a.jobs, len(sets)))
    if n_workers == 1:
        for sc in sets:
            per_set[sc] = run_set(sc, a.drafts)
    else:
        ctx = multiprocessing.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = {ex.submit(run_set, sc, a.drafts): sc for sc in sets}
            for f in cf.as_completed(futs):
                r = f.result()
                per_set[r["set"]] = r
    per_set = {sc: per_set[sc] for sc in sets}
    out = dict(
        part="part2_draft",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seconds=round(time.time() - t0, 1),
        sets=sets,
        drafts_per_set=a.drafts,
        per_set=per_set,
    )
    cmn.write_json(a.out, out)
    print(f"Wrote {a.out} in {out['seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
