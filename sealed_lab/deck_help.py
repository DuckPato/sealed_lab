"""Per-card mana and curve help for Live pick's default order (docs/deck_help/RULE.md).

Computes, for every nonbasic card of a set's model, how much the card adds to the whole-deck score
beyond its own card value (`beta`), averaged over up to 60 40-card decks that played the card in
its main colors (no splashes), with 3 random in-deck swaps per deck (nonbasic lands swapped with a
basic land of the deck; spells swapped with another spell of the deck) and shrinkage `n / (n + 20)`.

The method and constants (`N_DECKS=60`, `N_SWAPS=3`, `SHRINK=20`, `SEED=1215`, `PP=24.75`) match
`scripts/deck_help_sim.py` (`cmd_help`) exactly, including the order of random draws. Speed comes
purely from sharing work across formats, deduplicating repeated decks / mana-simulator classes,
reusing valid on-disk `phi_cache*.npz` rows, skipping redundant castability calls when neither
swapped spell is a mana source, and running chunks across processes via `model/glm.run_parallel`.

Stored per set as `sets/<SET>/model/deck_help.parquet` (`card_id`, and `help_<fmt>`, `n_<fmt>` for
every format of the model) plus a portable stamp sidecar `sets/<SET>/model/deck_help.json`.

The deck-theme term of the draft formats (`model/decktheme.py`) is left out on purpose: Live pick's order is the one that was tested without it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from sealed_lab import config
from sealed_lab.ingest import registry
from sealed_lab.types import Cancelled, SetBusy

log = logging.getLogger(__name__)

PP = 24.75
N_DECKS = 60
N_SWAPS = 3
SHRINK = 20
SEED = 1215
COLORS = "WUBRG"

VERSION = 1
HELP_FILE = "deck_help.parquet"
STAMP_FILE = "deck_help.json"
WORKING_NOTE = "Still working out how much each card helps mana and curve; the order may change."

_LOCK = threading.RLock()
_MEM_CACHE: dict[str, tuple[tuple | None, pl.DataFrame]] = {}
_BUSY_LOCKS: dict[str, threading.Lock] = {}
_CHUNK_MANASIM = 600
_CHUNK_CAST = 600
_CHUNK_STRUCT = 2000


# =============================================================================================
# Pure helpers (unit-tested)
# =============================================================================================

def swap_help(logit: Callable[[dict[int, int]], float], beta, deck: dict[int, int], card: int, other: int) -> float:
    """Points of whole-deck score that `card` adds over `other` in this deck beyond the difference of their card values."""
    alt = dict(deck)
    alt[card] -= 1
    if not alt[card]:
        del alt[card]
    alt[other] = alt.get(other, 0) + 1
    return PP * ((logit(deck) - logit(alt)) - (float(beta[card]) - float(beta[other])))


def shrink(vals: Sequence[float]) -> float:
    """Mean over decks, pulled toward 0 as `n / (n + SHRINK)` when few decks play the card."""
    n = len(vals)
    return 0.0 if n == 0 else (sum(vals) / n) * n / (n + SHRINK)


def forget(set_code: str | None = None) -> None:
    """Clear in-memory cached `deck_help` tables (one set or all sets)."""
    with _LOCK:
        if set_code is None:
            _MEM_CACHE.clear()
        else:
            _MEM_CACHE.pop(set_code.upper(), None)


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _effective_jobs(n_jobs: int | None) -> int:
    """Worker count respecting explicit `n_jobs`, CPU count, and available RAM (`model/memory`)."""
    from sealed_lab.model import memory

    cpus = max(1, os.cpu_count() or 1)
    req = cpus if n_jobs is None else max(1, int(n_jobs))
    if req == 1:
        return 1
    avail = memory.available_bytes()
    per_worker = int(memory.WORKER_BASE + 50 * memory.MB)
    mem_cap = max(1, int((avail - memory.COMMIT_RESERVE) // per_worker))
    return max(1, min(req, cpus, mem_cap))


# =============================================================================================
# Parallel chunk workers (top-level for Windows spawn multiprocessing)
# =============================================================================================

def _manasim_chunk_worker(task: dict) -> tuple[int, np.ndarray]:
    """Compute the 5 `manasim.STAT_NAMES` for a chunk of decks encoded as CSR arrays."""
    from sealed_lab.model import manasim

    ca = task["ca"]
    off, cid, cn = task["offsets"], task["card_ids"], task["counts"]
    version = int(task["version"])
    regime = task["regime"]
    n_trials = int(task["n_trials"])
    m = len(off) - 1
    out = np.empty((m, len(manasim.STAT_NAMES)), dtype=float)
    stat_names = manasim.STAT_NAMES
    for idx in range(m):
        a, b = int(off[idx]), int(off[idx + 1])
        d = dict(zip(cid[a:b].tolist(), cn[a:b].tolist()))
        sim = manasim.simulate(d, ca, n_trials, version=version, regime=regime)
        for j, name in enumerate(stat_names):
            out[idx, j] = sim[name]
    return int(task["start"]), out


def _struct_chunk_worker(task: dict) -> tuple[int, np.ndarray]:
    """Compute `structure.structure_counts` for a chunk of decks encoded as CSR arrays."""
    from sealed_lab.model import structure

    ca = task["ca"]
    off, cid, cn = task["offsets"], task["card_ids"], task["counts"]
    m = len(off) - 1
    out = np.empty((m, structure.N_STRUCT), dtype=float)
    for idx in range(m):
        a, b = int(off[idx]), int(off[idx + 1])
        d = dict(zip(cid[a:b].tolist(), cn[a:b].tolist()))
        out[idx] = structure.structure_counts(d, ca)
    return int(task["start"]), out


def _cast_chunk_worker(task: dict) -> tuple[int, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Compute castability (`dead`, per-format `beta @ weights`, and `p` for original decks) on a CSR chunk."""
    from sealed_lab.model import castability

    cc = task["cc"]
    off, cid, cn = task["offsets"], task["card_ids"], task["counts"]
    regime = task["regime"]
    n_trials = int(task["n_trials"])
    betas = task["betas"]                 # (n_fmts, n_cards) float64
    need_p = task["need_p"]               # bool array length m
    m = len(off) - 1
    n_fmts = betas.shape[0]
    dead = np.zeros(m, dtype=float)
    card_dots = np.zeros((m, n_fmts), dtype=float)
    p_orig: dict[int, np.ndarray] = {}
    cache: dict = {}
    for idx in range(m):
        a, b = int(off[idx]), int(off[idx + 1])
        ids = cid[a:b]
        cnt = cn[a:b]
        r = castability.analyze(ids, cnt, cc, regime, n_trials, cache=cache)
        dead[idx] = float(r.dead)
        w = r.weights
        if len(ids):
            card_dots[idx] = betas[:, ids] @ w
        if need_p[idx]:
            p_orig[idx] = np.asarray(r.p, dtype=float)
    return int(task["start"]), dead, card_dots, p_orig


# =============================================================================================
# Core computation (exact match to scripts/deck_help_sim.py::cmd_help)
# =============================================================================================

def _card_manasim_keys(ca, v2: bool) -> np.ndarray:
    """Per-card integer class key matching `manasim.deck_classes` (decks with the same key multiset give identical sim)."""
    land = ca.is_land
    pb = ca.pbits
    pips = ca.pips
    hyb = ca.hybrid & ((pips > 0).sum(1) > 1)
    colored = np.where(hyb, pips.max(1), pips.sum(1))
    mvf = np.maximum(np.rint(ca.mv), colored)
    mvi = np.clip(mvf, 0, 15).astype(np.int64)
    pl_ = np.clip(pips, 0, 15)
    spell = ~land
    key = (
        (spell.astype(np.int64) << 40)
        | (np.where(spell, mvi, 0) << 32)
        | (np.where(spell | land, pb, 0) << 24)
        | (np.where(spell, hyb, False).astype(np.int64) << 20)
        | np.where(
            spell,
            (pl_[:, 0] << 16) | (pl_[:, 1] << 12) | (pl_[:, 2] << 8) | (pl_[:, 3] << 4) | pl_[:, 4],
            0,
        )
    )
    if v2:
        dn_ = np.where(spell, np.clip(ca.draw_arr, 0, 3), 0).astype(np.int64)
        fe_ = np.where(spell, np.clip(ca.fetch_arr, 0, 3), 0).astype(np.int64)
        key = key | (dn_ << 42) | (fe_ << 45) | (np.where(spell, ca.is_creature, False).astype(np.int64) << 48)
    return key


def _pack_csr(decks_list: list[tuple[tuple[int, int], ...]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of `((cid, cnt), ...)` decks into CSR `(offsets, card_ids, counts)` arrays."""
    offsets = np.empty(len(decks_list) + 1, dtype=np.int64)
    offsets[0] = 0
    total = 0
    for idx, items in enumerate(decks_list):
        total += len(items)
        offsets[idx + 1] = total
    cids = np.empty(total, dtype=np.int64)
    cnts = np.empty(total, dtype=np.int64)
    pos = 0
    for items in decks_list:
        for c, n in items:
            cids[pos] = c
            cnts[pos] = n
            pos += 1
    return offsets, cids, cnts


def _load_phi_cache_mana(
    cache_dir: Path | None,
    corpus_dir: Path,
    model,
    used_keys: list[int],
    version: int,
    regime,
) -> dict[int, np.ndarray]:
    """Read precomputed `mana` stats (5 floats) from `cache/phi_cache*.npz` for original corpus decks when valid."""
    if cache_dir is None or not used_keys:
        return {}
    decks_path = corpus_dir / "decks.parquet"
    if not decks_path.exists():
        return {}
    from sealed_lab.model import pipeline, structure

    cpath = pipeline.phi_cache_path(cache_dir, version, regime)
    if not cpath.exists():
        return {}
    try:
        sig = structure.cards_signature(model.cards, version, regime)
        with np.load(cpath, allow_pickle=False) as z:
            if str(z["sig"]) != sig:
                return {}
            ch = z["hashes"]
            cp = z["phi"]
        if len(ch) == 0:
            return {}
        d_df = pl.read_parquet(decks_path, columns=["deck_key", "deck_hash"]).filter(
            pl.col("deck_key").is_in(used_keys)
        )
        if d_df.height == 0:
            return {}
        dk = d_df["deck_key"].to_numpy()
        dh = d_df["deck_hash"].to_numpy()
        order = np.argsort(ch)
        ch_s = ch[order]
        pos = np.searchsorted(ch_s, dh)
        pos = np.minimum(pos, len(ch_s) - 1)
        hit = ch_s[pos] == dh
        out: dict[int, np.ndarray] = {}
        ns, nf = structure.N_STRUCT, structure.N_FEATURES
        for k_val, row_idx in zip(dk[hit].tolist(), order[pos[hit]].tolist()):
            row = cp[row_idx, ns:nf]
            if np.all(np.isfinite(row)):
                out[int(k_val)] = np.asarray(row, dtype=float)
        return out
    except Exception:  # noqa: BLE001 - cache miss falls back cleanly to simulation
        log.debug("phi cache lookup skipped for %s", model.set_code, exc_info=True)
        return {}


def _prepare_swap_plan(
    model,
    corpus_dir: Path,
    before: str | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list[dict], dict[int, bool], dict[int, dict[int, int]], dict[int, list[tuple[int, tuple[int, ...]]]]]:
    """Select eligible 40-card decks and draw swaps in the EXACT RNG order of `scripts/deck_help_sim.py::cmd_help`."""
    _check_cancel(cancel)
    games_path = corpus_dir / "games.parquet"
    dc_path = corpus_dir / "deck_cards.parquet"
    cards = model.cards.select("card_id", "name", "colors", "is_land", "is_basic").sort("card_id").to_dicts()
    land = {int(c["card_id"]): bool(c["is_land"]) for c in cards}
    basic = {int(c["card_id"]): bool(c["is_basic"]) for c in cards}
    nonbasics = [int(c["card_id"]) for c in cards if not basic[int(c["card_id"])]]

    if not games_path.exists() or not dc_path.exists():
        return cards, land, {}, {i: [] for i in nonbasics}

    cols = ["deck_key", "main_colors"] + (["draft_time"] if before is not None else [])
    g = pl.read_parquet(games_path, columns=cols)
    if before is not None:
        g = g.filter(pl.col("draft_time").cast(pl.Utf8).str.slice(0, 19) < before)
    g = g.group_by("deck_key").agg(pl.col("main_colors").first())
    if g.height == 0:
        return cards, land, {}, {i: [] for i in nonbasics}
    _check_cancel(cancel)

    mains = dict(g.iter_rows())
    dc = (
        pl.read_parquet(dc_path, columns=["deck_key", "card_id", "n"])
        .filter(pl.col("n") > 0)
        .join(g.select("deck_key"), on="deck_key", how="semi")
    )
    size = dc.group_by("deck_key").agg(pl.col("n").sum().alias("t")).filter(pl.col("t") == 40)
    dc = dc.join(size.select("deck_key"), on="deck_key", how="semi")
    if dc.height == 0:
        return cards, land, {}, {i: [] for i in nonbasics}
    _check_cancel(cancel)

    by_card = {
        int(k[0]): sorted(v["deck_key"].to_list())
        for k, v in dc.select("card_id", "deck_key").partition_by("card_id", as_dict=True).items()
    }
    rng = np.random.default_rng(SEED)
    pick: dict[int, list] = {}
    for c in cards:
        i = int(c["card_id"])
        if basic[i]:
            continue
        need = {x for x in str(c["colors"] or "") if x in COLORS}
        ks = [k for k in by_card.get(i, []) if need <= set(mains[k] or "")]
        pick[i] = [ks[j] for j in rng.permutation(len(ks))[:N_DECKS]]

    used = {k for v in pick.values() for k in v}
    decks: dict[int, dict[int, int]] = {}
    if used:
        for k, i, n in (
            dc.filter(pl.col("deck_key").is_in(list(used)))
            .sort("deck_key", "card_id")
            .select("deck_key", "card_id", "n")
            .iter_rows()
        ):
            decks.setdefault(k, {})[int(i)] = int(n)
    _check_cancel(cancel)

    plan: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for c in cards:
        i = int(c["card_id"])
        if i not in pick:
            continue
        entries: list[tuple[int, tuple[int, ...]]] = []
        for k in pick[i]:
            d = decks[k]
            if land[i]:
                pool = [x for x in d if basic[x]]
            else:
                pool = [x for x in d if not land[x] and x != i]
            if not pool:
                continue
            p = np.array([d[x] for x in pool], float)
            o = rng.choice(pool, N_SWAPS, p=p / p.sum())
            entries.append((k, tuple(int(x) for x in o)))
        plan[i] = entries
    return cards, land, decks, plan


def compute_formats(
    model,
    corpus_dir: str | Path,
    formats: Sequence[str],
    before: str | None = None,
    *,
    n_jobs: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[int, dict]]:
    """Compute unrounded `{card_id: {"help": float, "n": int}}` for all `formats` at once, sharing deck work across formats."""
    from sealed_lab.model import castability, glm, manasim, memory, structure

    corpus_path = Path(corpus_dir)
    cache_path = Path(cache_dir) if cache_dir is not None else None
    fmts = [str(f) for f in formats]
    for f in fmts:
        model._check_fmt(f)

    def _prog(frac: float, msg: str) -> None:
        if progress is not None:
            progress(min(1.0, max(0.0, float(frac))), msg)

    _prog(0.02, "Preparing decks for mana and curve help")
    cards, land, decks, plan = _prepare_swap_plan(model, corpus_path, before=before, cancel=cancel)
    nonbasics = [int(c["card_id"]) for c in cards if not bool(c["is_basic"])]
    if not fmts:
        return {}
    if not any(plan.values()):
        _prog(1.0, "Mana and curve help done")
        return {f: {i: {"help": 0.0, "n": 0} for i in nonbasics} for f in fmts}

    workers = _effective_jobs(n_jobs)
    ca = model._ca
    cast_on = bool(model.cast_applied)
    cc = model.cast_cards if cast_on else None
    n_beta = min(model._draws[f]["beta"].shape[1] for f in fmts)

    # Deduplicate all original and swapped decks across all cards and formats.
    used_keys = sorted({k for entries in plan.values() for k, _ in entries})
    u_decks: list[tuple[tuple[int, int], ...]] = []
    u_index: dict[tuple[tuple[int, int], ...], int] = {}
    orig_u: dict[int, int] = {}

    def _intern(d: dict[int, int]) -> int:
        key = tuple(sorted((int(c), int(v)) for c, v in d.items() if v > 0))
        idx = u_index.get(key)
        if idx is None:
            idx = len(u_decks)
            u_index[key] = idx
            u_decks.append(key)
        return idx

    for k in used_keys:
        orig_u[k] = _intern(decks[k])

    swap_u: dict[tuple[int, int, int], int] = {}
    cast_need_swaps: set[int] = set()
    for i, entries in plan.items():
        for k, others in entries:
            d = decks[k]
            for x in others:
                trip = (k, i, x)
                if trip in swap_u:
                    continue
                alt = dict(d)
                alt[i] -= 1
                if not alt[i]:
                    del alt[i]
                alt[x] = alt.get(x, 0) + 1
                u = _intern(alt)
                swap_u[trip] = u
                if cast_on:
                    # Non-source spell swaps keep exact same mana sources and target castabilities as original deck `d`.
                    in_range = (0 <= i < cc.n and 0 <= x < cc.n and i < n_beta and x < n_beta)
                    if not (in_range and not land[i] and not land[x] and cc.src_idx[i] < 0 and cc.src_idx[x] < 0):
                        cast_need_swaps.add(u)
    _check_cancel(cancel)

    # Open one shared pool (with memory budget) for all parallel phases if no outer shared pool is active.
    with contextlib.ExitStack() as pool_stack:
        if workers > 1 and glm._SHARED is None:
            if memory.current() is None:
                pool_stack.enter_context(memory.budget())
            pool_stack.enter_context(glm.shared_pool(workers))

        # ------------------------------------------------------------------ Phase 1: structure counts (shared across all formats)
        _prog(0.06, "Computing deck structure features")
        n_u = len(u_decks)
        struct_arr = np.empty((n_u, structure.N_STRUCT), dtype=float)
        if workers <= 1 or n_u <= _CHUNK_STRUCT:
            for idx, items in enumerate(u_decks):
                if idx % 2048 == 0:
                    _check_cancel(cancel)
                struct_arr[idx] = structure.structure_counts(dict(items), ca)
        else:
            off, cids, cnts = _pack_csr(u_decks)
            s_tasks = []
            for s in range(0, n_u, _CHUNK_STRUCT):
                e = min(n_u, s + _CHUNK_STRUCT)
                a, b = int(off[s]), int(off[e])
                s_tasks.append(dict(ca=ca, offsets=off[s:e + 1] - a, card_ids=cids[a:b], counts=cnts[a:b], start=s))
            for s, arr in glm.run_parallel(_struct_chunk_worker, s_tasks, workers, cancel=cancel):
                struct_arr[s:s + len(arr)] = arr
        _check_cancel(cancel)

        # ------------------------------------------------------------------ Phase 2: manasim (grouped by unique sim_spec)
        sim_groups: dict[str, tuple[int, Any, list[str]]] = {}
        for f in fmts:
            v, rg = model.sim_spec(f)
            lbl = manasim.sim_label(v, rg)
            if lbl not in sim_groups:
                sim_groups[lbl] = (v, rg, [])
            sim_groups[lbl][2].append(f)

        mana_by_sim: dict[str, np.ndarray] = {}
        n_sim_groups = len(sim_groups)
        sim_prog_lo, sim_prog_hi = 0.10, (0.68 if cast_on else 0.94)
        for g_idx, (lbl, (ver, rg, _gfmts)) in enumerate(sim_groups.items()):
            ckey = _card_manasim_keys(ca, v2=(int(ver) == 2))
            cached_orig = _load_phi_cache_mana(cache_path, corpus_path, model, used_keys, ver, rg)

            # Map each unique deck to its manasim class signature (order-independent multiset of class keys).
            msig_of_u: list[tuple[tuple[int, int], ...]] = []
            sig_to_id: dict[tuple[tuple[int, int], ...], int] = {}
            sig_rep_u: list[int] = []
            for u, items in enumerate(u_decks):
                agg: dict[int, int] = {}
                for cid, cnt in items:
                    ck = int(ckey[cid])
                    agg[ck] = agg.get(ck, 0) + cnt
                sig = tuple(sorted(agg.items()))
                msig_of_u.append(sig)
                if sig not in sig_to_id:
                    sig_to_id[sig] = len(sig_rep_u)
                    sig_rep_u.append(u)

            n_sigs = len(sig_rep_u)
            sig_mana = np.full((n_sigs, len(manasim.STAT_NAMES)), np.nan, dtype=float)
            for k, row in cached_orig.items():
                sid = sig_to_id[msig_of_u[orig_u[k]]]
                sig_mana[sid] = row

            todo_sids = [sid for sid in range(n_sigs) if np.isnan(sig_mana[sid, 0])]
            if todo_sids:
                todo_decks = [u_decks[sig_rep_u[sid]] for sid in todo_sids]
                off, cids, cnts = _pack_csr(todo_decks)
                m_tasks = []
                for s in range(0, len(todo_sids), _CHUNK_MANASIM):
                    e = min(len(todo_sids), s + _CHUNK_MANASIM)
                    a, b = int(off[s]), int(off[e])
                    m_tasks.append(
                        dict(
                            ca=ca,
                            offsets=off[s:e + 1] - a,
                            card_ids=cids[a:b],
                            counts=cnts[a:b],
                            version=ver,
                            regime=rg,
                            n_trials=manasim.DEFAULT_TRIALS,
                            start=s,
                        )
                    )
                g_lo = sim_prog_lo + (sim_prog_hi - sim_prog_lo) * (g_idx / n_sim_groups)
                g_hi = sim_prog_lo + (sim_prog_hi - sim_prog_lo) * ((g_idx + 1) / n_sim_groups)
                done = 0
                tot_todo = len(todo_sids)
                for s, arr in glm.run_parallel(_manasim_chunk_worker, m_tasks, workers, cancel=cancel):
                    for j in range(len(arr)):
                        sig_mana[todo_sids[s + j]] = arr[j]
                    done += len(arr)
                    _prog(g_lo + (g_hi - g_lo) * (done / tot_todo), f"Mana simulation {done}/{tot_todo} decks")
            _check_cancel(cancel)
            u_mana = np.empty((n_u, len(manasim.STAT_NAMES)), dtype=float)
            for u, sig in enumerate(msig_of_u):
                u_mana[u] = sig_mana[sig_to_id[sig]]
            mana_by_sim[lbl] = u_mana

        # ------------------------------------------------------------------ Phase 3: castability (grouped by cast_regime)
        cast_res_by_rg: dict[str, dict[str, Any]] = {}
        if cast_on:
            cast_groups: dict[str, tuple[Any, list[str]]] = {}
            for f in fmts:
                rg = model.cast_regime(f)
                rkey = castability.regime_key(rg)
                if rkey not in cast_groups:
                    cast_groups[rkey] = (rg, [])
                cast_groups[rkey][1].append(f)

            orig_u_set = set(orig_u.values())
            cast_u_list = sorted(orig_u_set | cast_need_swaps)

            # Sort cast decks by their mana-source composition so identical source tables land in the same worker chunk.
            def _src_sort_key(u: int):
                src = []
                for cid, cnt in u_decks[u]:
                    if cid < cc.n:
                        si = int(cc.src_idx[cid])
                        if cc.is_land[cid] or si >= 0:
                            src.append((si, cnt))
                return tuple(sorted(src))

            cast_u_list.sort(key=_src_sort_key)
            cast_u_pos = {u: idx for idx, u in enumerate(cast_u_list)}

            # Filter card ids to `< n_beta` just as SetModel._parts does before calling `self.cast`.
            cast_decks_filtered = [
                tuple((c, n) for c, n in u_decks[u] if 0 <= c < n_beta) for u in cast_u_list
            ]
            off_c, cids_c, cnts_c = _pack_csr(cast_decks_filtered)
            need_p_all = np.array([u in orig_u_set for u in cast_u_list], dtype=bool)
            n_cast_groups = len(cast_groups)
            c_prog_lo, c_prog_hi = 0.68, 0.94

            for g_idx, (rkey, (rg, gfmts)) in enumerate(cast_groups.items()):
                betas_g = np.stack([model._draws[f]["beta"][0].astype(float) for f in gfmts], axis=0)
                c_tasks = []
                n_c = len(cast_u_list)
                for s in range(0, n_c, _CHUNK_CAST):
                    e = min(n_c, s + _CHUNK_CAST)
                    a, b = int(off_c[s]), int(off_c[e])
                    c_tasks.append(
                        dict(
                            cc=cc,
                            offsets=off_c[s:e + 1] - a,
                            card_ids=cids_c[a:b],
                            counts=cnts_c[a:b],
                            regime=rg,
                            n_trials=int(model.cast_trials),
                            betas=betas_g,
                            need_p=need_p_all[s:e],
                            start=s,
                        )
                    )
                dead_arr = np.zeros(n_c, dtype=float)
                dots_arr = np.zeros((n_c, len(gfmts)), dtype=float)
                orig_p_map: dict[int, dict[int, float]] = {}
                g_lo = c_prog_lo + (c_prog_hi - c_prog_lo) * (g_idx / n_cast_groups)
                g_hi = c_prog_lo + (c_prog_hi - c_prog_lo) * ((g_idx + 1) / n_cast_groups)
                done = 0
                for s, d_chunk, dot_chunk, p_chunk in glm.run_parallel(_cast_chunk_worker, c_tasks, workers, cancel=cancel):
                    dead_arr[s:s + len(d_chunk)] = d_chunk
                    dots_arr[s:s + len(d_chunk)] = dot_chunk
                    for local_idx, p_vec in p_chunk.items():
                        u_id = cast_u_list[s + local_idx]
                        d_items = cast_decks_filtered[s + local_idx]
                        orig_p_map[u_id] = {c: float(pv) for (c, _n), pv in zip(d_items, p_vec.tolist())}
                    done += len(d_chunk)
                    _prog(g_lo + (g_hi - g_lo) * (done / max(1, n_c)), f"Castability {done}/{n_c} decks")
                _check_cancel(cancel)
                cast_res_by_rg[rkey] = dict(
                    fmts=gfmts,
                    u_pos=cast_u_pos,
                    dead=dead_arr,
                    dots=dots_arr,
                    orig_p=orig_p_map,
                )

    # ------------------------------------------------------------------ Phase 4: assemble logits & card help per format
    _prog(0.95, "Combining card help scores")
    mu = model.mu
    sd = model.sd
    n_struct = model._n_struct
    out: dict[str, dict[int, dict]] = {}

    for fmt in fmts:
        _check_cancel(cancel)
        dr = model._draws[fmt]
        beta0 = dr["beta"][0].astype(float)
        theta0 = dr["theta"][0].astype(float)
        ref0 = float(dr["ref"][0])
        has_extra = fmt in model._extra_fmts
        has_mull = model.has_mull(fmt)

        v, rg = model.sim_spec(fmt)
        u_mana = mana_by_sim[manasim.sim_label(v, rg)]

        # Precompute linear feature score `theta @ ((phi - mu) / sd)` for the 19 structure + manasim features.
        n_base_feat = structure.N_FEATURES
        th_scaled = theta0[:n_base_feat] / sd[:n_base_feat]
        th_offset = -float(np.dot(th_scaled, mu[:n_base_feat]))
        struct_mana_score = (
            struct_arr @ th_scaled[:n_struct]
            + u_mana @ th_scaled[n_struct:n_base_feat]
            + th_offset
        )

        # Mulligan cost depends only on `(n_lands, n_cards)` (all decks here have 40 cards).
        mull_score = np.zeros(n_u, dtype=float)
        if has_mull:
            m_coef = np.asarray(dr["mull"][0], dtype=float)
            mull_by_nl: dict[int, float] = {}
            nl_arr = np.rint(struct_arr[:, 0]).astype(int)
            for nl in np.unique(nl_arr).tolist():
                p1, p2 = model.mull_probs(int(nl), 40, fmt)
                mull_by_nl[int(nl)] = float(m_coef[0] * p1 + m_coef[1] * p2)
            mull_score = np.array([mull_by_nl[int(nl)] for nl in nl_arr], dtype=float)

        # Extra terms (pair + archetype-conditional) if deployed for this format.
        extra_score = np.zeros(n_u, dtype=float)
        if has_extra:
            for u, items in enumerate(u_decks):
                pt, at = model._extra_terms(dict(items), fmt, False)
                extra_score[u] = float(pt[0] + at[0])

        base_no_cards = ref0 + struct_mana_score + mull_score + extra_score

        if cast_on:
            rkey = castability.regime_key(model.cast_regime(fmt))
            cres = cast_res_by_rg[rkey]
            f_col = cres["fmts"].index(fmt)
            u_pos = cres["u_pos"]
            dead_arr = cres["dead"]
            dots_arr = cres["dots"]
            orig_p = cres["orig_p"]
            th_dead = float(theta0[n_base_feat]) / float(sd[n_base_feat])
            mu_dead = float(mu[n_base_feat])

            def _dead_term(dead_val: float) -> float:
                return th_dead * (dead_val - mu_dead)

            orig_L: dict[int, float] = {}
            for k in used_keys:
                u = orig_u[k]
                pos = u_pos[u]
                orig_L[k] = float(base_no_cards[u] + dots_arr[pos, f_col] + _dead_term(float(dead_arr[pos])))

            fmt_out: dict[int, dict] = {}
            for i in nonbasics:
                entries = plan.get(i) or []
                vals: list[float] = []
                for k, others in entries:
                    u0 = orig_u[k]
                    pos0 = u_pos[u0]
                    L0 = orig_L[k]
                    p0 = orig_p[u0]
                    dead0 = float(dead_arr[pos0])
                    cards0 = float(dots_arr[pos0, f_col])
                    tot = 0.0
                    for x in others:
                        u1 = swap_u[(k, i, x)]
                        pos1 = u_pos.get(u1)
                        if pos1 is not None:
                            L1 = float(base_no_cards[u1] + dots_arr[pos1, f_col] + _dead_term(float(dead_arr[pos1])))
                        else:
                            # Exact O(1) castability update for non-source spell swaps.
                            pi = p0[i]
                            px = p0[x]
                            cards1 = cards0 - beta0[i] * pi + beta0[x] * px
                            dead1 = dead0 + pi - px
                            L1 = float(base_no_cards[u1] + cards1 + _dead_term(dead1))
                        tot += PP * ((L0 - L1) - (beta0[i] - beta0[x]))
                    vals.append(tot / N_SWAPS)
                fmt_out[i] = {"help": float(shrink(vals)), "n": len(vals)}
        else:
            # No castability: cards term is plain `beta @ cnt`.
            cards_score = np.zeros(n_u, dtype=float)
            for u, items in enumerate(u_decks):
                cards_score[u] = sum(beta0[c] * n for c, n in items if 0 <= c < len(beta0))
            full_L = base_no_cards + cards_score
            fmt_out = {}
            for i in nonbasics:
                entries = plan.get(i) or []
                vals = []
                for k, others in entries:
                    L0 = float(full_L[orig_u[k]])
                    tot = 0.0
                    for x in others:
                        L1 = float(full_L[swap_u[(k, i, x)]])
                        tot += PP * ((L0 - L1) - (beta0[i] - beta0[x]))
                    vals.append(tot / N_SWAPS)
                fmt_out[i] = {"help": float(shrink(vals)), "n": len(vals)}

        out[fmt] = fmt_out

    _prog(1.0, "Mana and curve help done")
    return out


def compute(
    model,
    corpus_dir: str | Path,
    fmt: str,
    before: str | None = None,
    *,
    n_jobs: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
    cache_dir: str | Path | None = None,
) -> dict[int, dict]:
    """Compute unrounded `{card_id: {"help": float, "n": int}}` for `model` and `fmt`.

    Matches `scripts/deck_help_sim.py::cmd_help` with constants `N_DECKS=60`, `N_SWAPS=3`, `SHRINK=20`,
    `SEED=1215`, and identical random draw order.
    """
    return compute_formats(
        model,
        corpus_dir,
        [fmt],
        before=before,
        n_jobs=n_jobs,
        progress=progress,
        cancel=cancel,
        cache_dir=cache_dir,
    )[fmt]


# =============================================================================================
# Per-set storage, portable stamp, and cache access (`sets/<SET>/model/deck_help.parquet`)
# =============================================================================================

def _constants_stamp() -> list[int]:
    return [VERSION, N_DECKS, N_SWAPS, SHRINK, SEED]


def _model_stamp(set_code: str) -> tuple[str, list[str]] | None:
    """Portable model stamp `(stamp_str, formats)` or None if no non-provisional model exists."""
    mdir = config.model_dir(set_code)
    meta_path = mdir / "meta.json"
    draws_path = mdir / "draws.npz"
    cards_path = mdir / "cards.parquet"
    if not (meta_path.exists() and draws_path.exists() and cards_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("provisional"):
            return None
        formats = _formats(meta.get("formats"))
        if not formats:
            return None
        built_at = str(meta.get("built_at") or "")
        h = hashlib.sha1()
        h.update(draws_path.read_bytes())
        h.update(cards_path.read_bytes())
        return f"{built_at}|{','.join(sorted(formats))}|{h.hexdigest()[:16]}", formats
    except (OSError, ValueError):
        return None


def _formats(formats) -> list[str]:
    """The formats Live pick can score with (not "bo1c": those events have no draft)."""
    return [f for f in formats or [] if f != config.COMPETITIVE_FMT]


def _corpus_stamp(set_code: str) -> str | None:
    """Portable corpus stamp (independent of mtimes), or None when no game corpus is present."""
    cdir = config.corpus_dir(set_code)
    req = (cdir / "games.parquet", cdir / "deck_cards.parquet")
    if not all(p.exists() for p in req):
        return None
    man_path = cdir / "manifest.json"
    if man_path.exists():
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            built = str(man.get("built_at") or "")
            tabs = man.get("tables") or {}
            if built:
                return f"{built}:{tabs.get('games', '')}:{tabs.get('deck_cards', '')}"
        except (OSError, ValueError):
            pass
    try:
        return "sizes:" + ",".join(str(p.stat().st_size) for p in req)
    except OSError:
        return None


def _stamp_matches_disk(mdir: Path, set_code: str) -> bool:
    """True when `deck_help.parquet` on disk matches the current model (and corpus when present)."""
    pq = mdir / HELP_FILE
    if not pq.exists():
        return False
    ms = _model_stamp(set_code)
    if ms is None:
        return False
    cs = _corpus_stamp(set_code)
    sp = mdir / STAMP_FILE
    if not sp.exists():
        # Ready-made / bundled model without a corpus may carry deck_help.parquet without a stamp sidecar.
        return cs is None
    try:
        saved = json.loads(sp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(saved, dict):
        return False
    if saved.get("constants") != _constants_stamp():
        return False
    if saved.get("model_stamp") != ms[0]:
        return False
    if cs is not None and saved.get("corpus_stamp") != cs:
        return False
    return True


def _to_dataframe(by_fmt: dict[str, dict[int, dict]], formats: Sequence[str]) -> pl.DataFrame:
    cids = sorted({cid for m in by_fmt.values() for cid in m})
    cols: dict[str, Any] = {"card_id": pl.Series("card_id", cids, dtype=pl.Int64)}
    for f in formats:
        fm = by_fmt.get(f) or {}
        cols[f"help_{f}"] = pl.Series(f"help_{f}", [float(fm.get(c, {}).get("help", 0.0)) for c in cids], dtype=pl.Float64)
        cols[f"n_{f}"] = pl.Series(f"n_{f}", [int(fm.get(c, {}).get("n", 0)) for c in cids], dtype=pl.Int64)
    return pl.DataFrame(cols)


def _write_cache(dest: Path, df: pl.DataFrame, model_stamp: str, corpus_stamp: str | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / (HELP_FILE + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(dest / HELP_FILE)
    stamp_obj = {
        "constants": _constants_stamp(),
        "model_stamp": model_stamp,
        "corpus_stamp": corpus_stamp or "",
    }
    tmp_j = dest / (STAMP_FILE + ".tmp")
    tmp_j.write_text(json.dumps(stamp_obj), encoding="utf-8")
    tmp_j.replace(dest / STAMP_FILE)


def read_cached_df(set_code: str) -> pl.DataFrame | None:
    """Return cached `deck_help.parquet` DataFrame if valid for the current model (and corpus if present), else None.

    Never computes; cheap enough to call on every pack rank or pick review.
    """
    sc = set_code.upper()
    ms = _model_stamp(sc)
    if ms is None:
        return None
    cs = _corpus_stamp(sc)
    key = (tuple(_constants_stamp()), ms[0], cs)
    mdir = config.model_dir(sc)
    with _LOCK:
        hit = _MEM_CACHE.get(sc)
        if hit is not None and hit[0] == key:
            return hit[1]
        if not _stamp_matches_disk(mdir, sc):
            return None
        try:
            df = pl.read_parquet(mdir / HELP_FILE)
            if "card_id" not in df.columns:
                return None
        except Exception:  # noqa: BLE001
            log.warning("read_cached_df: failed, carrying on without it", exc_info=True)
            return None
        _MEM_CACHE[sc] = (key, df)
        return df


def read_cached(set_code: str, fmt: str) -> dict[int, float] | None:
    """Return `{card_id: help_pp}` for `fmt` from disk/memory cache if valid, else `None` (never computes)."""
    df = read_cached_df(set_code)
    col = f"help_{fmt}"
    if df is None or col not in df.columns:
        return None
    return {
        int(cid): float(h)
        for cid, h in zip(df["card_id"].to_list(), df[col].to_list())
        if h is not None and np.isfinite(float(h))
    }


def needs_compute(set_code: str, fmt: str | None = None) -> bool:
    """True when `set_code` has a non-provisional model and a game corpus, yet lacks a valid `deck_help` file.

    Returns False for provisional sets, sets without a model, and ready-made sets without a corpus.
    """
    sc = set_code.upper()
    ms = _model_stamp(sc)
    if ms is None:
        return False
    cs = _corpus_stamp(sc)
    if cs is None:
        return False
    df = read_cached_df(sc)
    if df is None:
        return True
    if fmt is not None and f"help_{fmt}" not in df.columns:
        return True
    return False


def _set_busy_lock(set_code: str) -> threading.Lock:
    sc = set_code.upper()
    with _LOCK:
        lk = _BUSY_LOCKS.get(sc)
        if lk is None:
            lk = _BUSY_LOCKS[sc] = threading.Lock()
        return lk


def _can_run_corpus(set_code: str) -> bool:
    """True when the set's corpus parquet schemas actually hold `games` and `deck_cards` columns."""
    cdir = config.corpus_dir(set_code)
    gp, dp = cdir / "games.parquet", cdir / "deck_cards.parquet"
    if not (gp.exists() and dp.exists()):
        return False
    try:
        gs = set(pl.read_parquet_schema(gp))
        ds = set(pl.read_parquet_schema(dp))
        return {"deck_key", "main_colors"} <= gs and {"deck_key", "card_id", "n"} <= ds
    except Exception:  # noqa: BLE001
        log.warning("_can_run_corpus: failed, carrying on without it", exc_info=True)
        return False


def ensure_deck_help(
    set_code: str,
    *,
    refresh: bool = False,
    n_jobs: int | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
    write_dir: Path | None = None,
    use_calc_lock: bool = True,
) -> pl.DataFrame | None:
    """Compute (if missing, stale, or `refresh=True`) and persist `deck_help.parquet` + stamp for `set_code`.

    - Provisional sets and sets without a corpus return `None` without writing.
    - When `write_dir` is given (`tools/bundle_sets.py`), writes directly there without touching `APP_HOME`
      (reusing an already-valid disk cache if present and not `refresh`).
    - Respects `registry.calc_lock` when `use_calc_lock=True` and `write_dir is None` (raises `SetBusy` if
      the set is currently being calculated).
    """
    from sealed_lab import api as _api
    from sealed_lab.model.artifact import SetModel

    sc = set_code.upper()
    ms = _model_stamp(sc)
    if ms is None:
        return None
    model_stamp, formats = ms
    cs = _corpus_stamp(sc)

    if write_dir is not None:
        if not refresh:
            cached = read_cached_df(sc)
            if cached is not None and all(f"help_{f}" in cached.columns for f in formats):
                _write_cache(Path(write_dir), cached, model_stamp, cs)
                return cached
        if cs is None or not _can_run_corpus(sc):
            return None
        model = SetModel.load(sc)
        by_fmt = compute_formats(
            model,
            config.corpus_dir(sc),
            _formats(model.formats),
            n_jobs=n_jobs,
            progress=progress,
            cancel=cancel,
            cache_dir=config.cache_dir(sc),
        )
        df = _to_dataframe(by_fmt, _formats(model.formats))
        _write_cache(Path(write_dir), df, model_stamp, cs)
        return df

    if cs is None or not _can_run_corpus(sc):
        return None

    with _set_busy_lock(sc):
        if not refresh:
            cached = read_cached_df(sc)
            if cached is not None and all(f"help_{f}" in cached.columns for f in formats):
                return cached
        if use_calc_lock and sc in _api.calculating_sets():
            raise SetBusy(f"{sc} is being calculated right now")

        def _run() -> pl.DataFrame:
            model = SetModel.load(sc)
            by_fmt = compute_formats(
                model,
                config.corpus_dir(sc),
                _formats(model.formats),
                n_jobs=n_jobs,
                progress=progress,
                cancel=cancel,
                cache_dir=config.cache_dir(sc),
            )
            df = _to_dataframe(by_fmt, _formats(model.formats))
            _write_cache(config.model_dir(sc), df, model_stamp, cs)
            key = (tuple(_constants_stamp()), model_stamp, cs)
            with _LOCK:
                _MEM_CACHE[sc] = (key, df)
            return df

        if use_calc_lock:
            with registry.calc_lock(sc):
                return _run()
        return _run()
