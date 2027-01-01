"""Fake backend implementing the ``sealed_lab.api`` facade with plausible data (development and tests).

Enable in the app with ``SEALED_LAB_FAKE_API=1``. ``SEALED_LAB_FAKE_DELAY`` scales sleeps (seconds per step,
default 0.04; ``calculate_set`` takes ~40 steps).
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import re
import tempfile
import zlib
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from sealed_lab.types import (
    BuildResult,
    Cancelled,
    CardLine,
    DeckEval,
    FileInfo,
    ScoreResult,
    SetBusy,
    SetStatus,
)

IS_FAKE = True

_COLORS = "WUBRG"
_BASICS = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
_lock = threading.Lock()


def _delay() -> float:
    try:
        return float(os.environ.get("SEALED_LAB_FAKE_DELAY", "0.04"))
    except ValueError:
        return 0.04


# --------------------------------------------------------------------------- fake card universe

def _make_cards() -> dict[int, dict]:
    rng = random.Random(7)
    creature_words = ["Knight", "Drake", "Ghoul", "Goblin", "Elf", "Sphinx", "Golem", "Warden", "Hydra", "Raider",
                      "Cleric", "Wraith"]
    spell_words = ["Bolt", "Ward", "Surge", "Rite", "Gambit", "Verdict", "Snare", "Bloom", "Eruption", "Charm"]
    adj = {"W": "Dawn", "U": "Tide", "B": "Grave", "R": "Ember", "G": "Thorn", "": "Iron"}
    cards: dict[int, dict] = {}
    cid = 0
    for col in list(_COLORS) + [""]:
        for i in range(10 if col else 6):
            is_creature = i < 6 or not col
            word = (creature_words if is_creature else spell_words)[(i + _COLORS.find(col) * 2) % 10]
            name = f"{adj[col]} {word}" + (" of Aldra" if i >= 8 else "")
            cards[cid] = {"name": name, "mana_value": float(rng.choice([1, 2, 2, 3, 3, 4, 4, 5, 6])),
                          "is_creature": is_creature, "is_land": False, "colors": col}
            cid += 1
    # a few special names exercising punctuation/accents
    cards[cid] = {"name": "Fire // Ice", "mana_value": 2.0, "is_creature": False, "is_land": False, "colors": "RU"}
    cid += 1
    cards[cid] = {"name": "Jötun's Rage, the Unbowed", "mana_value": 5.0, "is_creature": True, "is_land": False,
                  "colors": "R"}
    cid += 1
    cards[cid] = {"name": "Scoured Crossroads", "mana_value": 0.0, "is_creature": False, "is_land": True,
                  "colors": ""}
    cid += 1
    for col in _COLORS:
        cards[cid] = {"name": _BASICS[col], "mana_value": 0.0, "is_creature": False, "is_land": True, "colors": col}
        cid += 1
    return cards


_CARDS = _make_cards()
_BY_NAME = {d["name"].casefold(): i for i, d in _CARDS.items()}
_DUAL_ID = _BY_NAME["scoured crossroads"]
_BASIC_ID = {col: _BY_NAME[_BASICS[col].casefold()] for col in _COLORS}


def card_info(set_code: str) -> dict[int, dict]:
    """Grouping info: {card_id: {name, mana_value, is_creature, is_land, colors, rarity, types, cost, is_basic, produces}}."""
    out = {}
    for i, d in _CARDS.items():
        e = dict(d)
        basic = d["is_land"] and d["name"] in _BASICS.values()
        mv = int(d["mana_value"])
        cols = d["colors"]
        e.update(rarity=("rare" if i % 9 == 0 else "uncommon" if i % 4 == 0 else "common") if not d["is_land"] else "common",
                 types=("Basic Land" if basic else "Land") if d["is_land"] else ("Creature - Fake" if d["is_creature"] else "Instant"),
                 cost="" if d["is_land"] else (str(max(mv - len(cols), 0)) if mv > len(cols) or not cols else "") + cols,
                 is_basic=basic, produces=(cols if basic else ("WU" if d["is_land"] else "")))
        out[i] = e
    return out


def _beta(cid: int) -> float:
    return random.Random(f"beta{cid}").gauss(0.02, 0.05)


_deck_help_pending: set[str] = set()


def _fake_deck_help(set_code: str, fmt: str) -> dict[int, float]:
    """Deterministic made-up mana and curve help (pp) for the invented TST set (used in fake_api and tests)."""
    info = card_info(set_code)
    out: dict[int, float] = {}
    for cid, d in info.items():
        if d["is_basic"]:
            continue
        if cid == _DUAL_ID:
            h = 0.42
        elif cid == 2:
            h = 0.54
        elif cid == 11:
            h = -0.29
        elif cid % 6 == 0:
            h = 0.0
        else:
            h = round(random.Random(f"deck_help_{cid}_{fmt}").gauss(0.02, 0.28), 4)
        out[cid] = h
    return out


def ensure_deck_help(set_code: str, progress: Callable[[float, str], None] | None = None,
                     cancel: threading.Event | None = None, n_jobs: int | None = None) -> bool:
    """Fake background deck_help computation: clears `set_code` from `_deck_help_pending` after a short step."""
    sc = set_code.upper()
    _guard(sc)
    m = _models.get(sc)
    if m is None or m.get("provisional"):
        return False
    for step in range(1, 5):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        time.sleep(_delay())
        if progress is not None:
            progress(step / 4.0, f"Computing mana and curve help ({step}/4)")
    _deck_help_pending.discard(sc)
    return True


def card_values(set_code: str, fmt: str = "bo3", deck: dict[int, int] | None = None, cids: list[int] | None = None) -> dict[int, dict]:
    _guard(set_code)
    out = {i: dict(beta=_beta(i), low_data=i % 7 == 0) for i, d in _CARDS.items()
           if d["name"] not in _BASICS.values() and (cids is None or i in cids)}
    if deck:
        for i, v in out.items():
            v.update(value_pp=100.0 * v["beta"] / 4.0, castable=None, contrib=v["beta"])
    return out


def card_play_rates(set_code: str) -> dict[int, dict]:
    """Synthetic rarely-played notes for a few nonland cards in fake_api (factual wording only)."""
    from sealed_lab import play_rates

    _guard(set_code)
    out: dict[int, dict] = {}
    for cid in (3, 13, 23, 33, 43):
        d = _CARDS.get(cid)
        if d and not d["is_land"]:
            played, eligible = 45, 505
            out[cid] = dict(
                eligible=eligible,
                played=played,
                rate=played / eligible,
                marker=play_rates.MARKER_TEXT,
                tip=play_rates.format_tooltip(played, eligible),
            )
    return out


def mulligan_summary(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Synthetic opening-hand keep/mulligan summary for fake_api (ECL and FRA simulate no replay data)."""
    from sealed_lab import mulligan_summary as M

    sc = set_code.upper()
    _guard(sc)
    if sc in ("ECL", "FRA"):
        return dict(
            version=M.SUMMARY_VERSION,
            available=False,
            set_code=sc,
            fmt=fmt,
            min_hands=M.MIN_HANDS,
            reason=f"No replay data is available for {sc}.",
            n_hands=0,
            n_cards_qualifying=0,
            most_kept=[],
            most_mulliganed=[],
        )
    rng = random.Random(f"mull_{sc}_{fmt}")
    base_keep = 0.89 if fmt == "bo1" else 0.77
    n_hands = 18_400 if fmt == "bo1" else 6_200
    nk_tot = int(round(n_hands * base_keep))
    nm_tot = n_hands - nk_tot
    bk_lo, bk_hi = M.wilson_interval(nk_tot, n_hands)
    bm_lo, bm_hi = M.wilson_interval(nm_tot, n_hands)
    info = card_info(sc)
    rows = []
    for cid, d in _CARDS.items():
        if d["is_land"] or d["name"] in _BASICS.values():
            continue
        n = rng.randint(220, 950)
        rate = min(0.97, max(0.55, base_keep + rng.gauss(0.0, 0.045)))
        nk = int(round(n * rate))
        nm = n - nk
        k_lo, k_hi = M.wilson_interval(nk, n)
        m_lo, m_hi = M.wilson_interval(nm, n)
        rows.append(
            dict(
                card_id=cid,
                name=d["name"],
                colors=d["colors"],
                mana_value=float(d["mana_value"]),
                rarity=info[cid]["rarity"],
                n=n,
                n_kept=nk,
                n_mull=nm,
                keep_rate=nk / n,
                keep_lo=k_lo,
                keep_hi=k_hi,
                mull_rate=nm / n,
                mull_lo=m_lo,
                mull_hi=m_hi,
            )
        )
    most_kept = sorted(rows, key=lambda r: (-r["keep_rate"], -r["n"], r["name"]))[: M.TOP_N]
    most_mull = sorted(rows, key=lambda r: (-r["mull_rate"], -r["n"], r["name"]))[: M.TOP_N]
    return dict(
        version=M.SUMMARY_VERSION,
        available=True,
        set_code=sc,
        fmt=fmt,
        reason="",
        n_hands=n_hands,
        n_kept=nk_tot,
        n_mull=nm_tot,
        base_keep_rate=nk_tot / n_hands,
        base_keep_lo=bk_lo,
        base_keep_hi=bk_hi,
        base_mull_rate=nm_tot / n_hands,
        base_mull_lo=bm_lo,
        base_mull_hi=bm_hi,
        min_hands=M.MIN_HANDS,
        n_cards_qualifying=len(rows),
        most_kept=most_kept,
        most_mulliganed=most_mull,
    )


def draft_sleepers(set_code: str, refresh: bool = False) -> dict:
    """Synthetic Draft value-vs-pick-position summary for fake_api (`NOPK` and `ECL` simulate no PremierDraft pick file)."""
    from sealed_lab import draft_insights as D

    sc = set_code.upper()
    _guard(sc)
    m = _models.get(sc) or {}
    provisional = bool(m.get("provisional"))
    if sc in ("NOPK", "ECL"):
        return dict(
            version=D.VERSION,
            available=False,
            set_code=sc,
            provisional=provisional,
            model_built_at=str(m.get("built_at") or ""),
            pick_fingerprints=[],
            reason=f"No PremierDraft pick file is available for {sc}.",
            cached=False,
        )
    rng = random.Random(f"ds_{sc}")
    info = card_info(sc)
    nonbasics = [
        (cid, d, info[cid]["rarity"])
        for cid, d in _CARDS.items()
        if not d["is_land"] and d["name"] not in _BASICS.values()
    ]
    nonbasics.sort(key=lambda t: t[0])

    def _mk_row(cid: int, d: dict, rar: str, ata: float, val: float, exp: float, se: float = 0.28) -> dict:
        resid = val - exp
        exp_se = 0.22
        gap_se = (se ** 2 + exp_se ** 2) ** 0.5
        return dict(
            card_id=cid,
            name=d["name"],
            rarity=rar,
            rgroup=D.GROUPS.get(rar, "common"),
            colors=d["colors"],
            mana_value=float(d["mana_value"]),
            ata=round(ata, 3),
            tws=round(max(0.05, min(0.85, 0.55 - 0.04 * ata)), 4),
            takes=rng.randint(1200, 6500),
            seen=rng.randint(8000, 32000),
            exposure=float(rng.randint(3500, 14000)),
            value_pp=round(val, 3),
            se_pp=round(se, 3),
            ci_lo=round(val - 1.96 * se, 3),
            ci_hi=round(val + 1.96 * se, 3),
            expected=round(exp, 3),
            exp_se=round(exp_se, 3),
            resid=round(resid, 3),
            gap_se=round(gap_se, 3),
            gap_ci_lo=round(resid - 1.96 * gap_se, 3),
            gap_ci_hi=round(resid + 1.96 * gap_se, 3),
            z=round(resid / gap_se, 2),
            r0=round(resid * 0.92, 3),
            r1=round(resid * 1.08, 3),
        )

    sleepers = []
    overdrafted = []
    for idx, (cid, d, rar) in enumerate(nonbasics[:5]):
        ata = 6.2 + idx * 0.8
        exp = -0.4 - idx * 0.25
        val = exp + (2.4 - idx * 0.22)
        sleepers.append(_mk_row(cid, d, rar, ata, val, exp))
    for idx, (cid, d, rar) in enumerate(nonbasics[5:10]):
        ata = 2.6 + idx * 0.5
        exp = 1.6 - idx * 0.2
        val = exp - (2.3 - idx * 0.2)
        overdrafted.append(_mk_row(cid, d, rar, ata, val, exp))

    earlier = []
    later = []
    for idx, (cid, d, rar) in enumerate(nonbasics[10:14]):
        ae = 7.4 + idx * 0.5
        al = ae - (1.8 - idx * 0.25)
        earlier.append(
            dict(
                card_id=cid,
                name=d["name"],
                rarity=rar,
                rgroup=D.GROUPS.get(rar, "common"),
                colors=d["colors"],
                value_pp=round(1.4 - idx * 0.2, 3),
                ata_early=round(ae, 2),
                ata_late=round(al, 2),
                d_ata=round(al - ae, 2),
                takes_early=600 + idx * 90,
                takes_late=1200 + idx * 140,
                resid_early=round(1.6 - idx * 0.2, 2),
                resid_late=round(0.4 - idx * 0.1, 2),
            )
        )
    for idx, (cid, d, rar) in enumerate(nonbasics[14:18]):
        ae = 3.2 + idx * 0.4
        al = ae + (1.7 - idx * 0.22)
        later.append(
            dict(
                card_id=cid,
                name=d["name"],
                rarity=rar,
                rgroup=D.GROUPS.get(rar, "common"),
                colors=d["colors"],
                value_pp=round(-0.8 + idx * 0.1, 3),
                ata_early=round(ae, 2),
                ata_late=round(al, 2),
                d_ata=round(al - ae, 2),
                takes_early=700 + idx * 80,
                takes_late=950 + idx * 110,
                resid_early=round(-1.5 + idx * 0.2, 2),
                resid_late=round(-0.3 + idx * 0.1, 2),
            )
        )

    early_late = dict(
        available=True,
        first_day="2026-06-23",
        last_day="2026-07-21",
        early_end="2026-07-06",
        early_days=D.EARLY_DAYS,
        min_takes_period=D.MIN_TAKES_PERIOD,
        n_both_periods=len(nonbasics),
        corr_resid_early_vs_dATA=dict(n=len(nonbasics), pearson=-0.42, spearman=-0.45),
        n_early_sleepers=6,
        early_sleepers_mean_dATA=-0.95,
        early_sleepers_median_dATA=-0.88,
        early_sleepers_frac_moved_earlier=0.83,
        biggest_earlier=earlier,
        biggest_later=later,
        early_sleepers_list=earlier,
    )
    return dict(
        version=D.VERSION,
        available=True,
        set_code=sc,
        provisional=provisional,
        value_source="provisional" if provisional else "draft",
        halves_source="bootstrap_draws" if provisional else "draft_games",
        model_built_at=str(m.get("built_at") or "2026-10-20 18:42"),
        pick_fingerprints=[["PremierDraft", f"fake_{sc}"]],
        n_eligible=len(nonbasics),
        n_picks=240_000,
        n_draft_games=0 if provisional else 95_000,
        first_day="2026-06-23",
        last_day="2026-07-21",
        min_expo=D.MIN_EXPO,
        min_takes=D.MIN_TAKES,
        min_half_pp=D.MIN_HALF_PP,
        early_days=D.EARLY_DAYS,
        min_takes_period=D.MIN_TAKES_PERIOD,
        by_rarity={
            "common": dict(n_eligible=60, corr_ata=dict(n=60, pearson=-0.78, spearman=-0.76), corr_tws=dict(n=60, pearson=0.72, spearman=0.74), resid_sd=0.85, half_resid_corr=dict(n=60, pearson=0.88, spearman=0.86), n_robust_sleepers=3, n_robust_overdrafted=3),
            "uncommon": dict(n_eligible=60, corr_ata=dict(n=60, pearson=-0.74, spearman=-0.72), corr_tws=dict(n=60, pearson=0.69, spearman=0.71), resid_sd=0.92, half_resid_corr=dict(n=60, pearson=0.84, spearman=0.82), n_robust_sleepers=2, n_robust_overdrafted=2),
            "rare+mythic": dict(n_eligible=40, corr_ata=dict(n=40, pearson=-0.71, spearman=-0.68), corr_tws=dict(n=40, pearson=0.66, spearman=0.67), resid_sd=1.10, half_resid_corr=dict(n=40, pearson=0.80, spearman=0.79), n_robust_sleepers=0, n_robust_overdrafted=0),
            "mythic": dict(n_eligible=10, corr_ata=dict(n=10, pearson=-0.65, spearman=-0.62), corr_tws=dict(n=10, pearson=0.61, spearman=0.60), resid_sd=1.05, half_resid_corr=dict(n=10, pearson=0.76, spearman=0.74), n_robust_sleepers=0, n_robust_overdrafted=0),
        },
        sleepers_robust=sleepers,
        overdrafted_robust=overdrafted,
        sleepers_top_all=sleepers,
        overdrafted_top_all=overdrafted,
        early_late=early_late,
        cached=False,
    )


def pool_luck(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Synthetic descriptive Pool luck summary for fake_api (TST Bo1 available with skill comparison; Bo3 available without 100+ skill)."""
    from sealed_lab import pool_luck as PL

    sc = set_code.upper()
    _guard(sc)
    if fmt not in PL.FORMATS:
        raise ValueError(f"format must be one of {PL.FORMATS}")
    if fmt == "bo1":
        by_fifth = [53.2, 55.1, 56.7, 58.3, 60.8]
        n_games_each = [8240, 8310, 8450, 8620, 8880]
        n_events_each = [1560, 1560, 1560, 1560, 1560]
        est, se = 5.20, 0.56
        f100 = dict(
            events=1620,
            games=9100,
            pool=[6.10, 1.35],
            pool_lo=6.10 - 1.96 * 1.35,
            pool_hi=6.10 + 1.96 * 1.35,
            skill=[17.20, 1.45],
            skill_lo=17.20 - 1.96 * 1.45,
            skill_hi=17.20 + 1.96 * 1.45,
            pool_steps=[[1.2, 1.4], [2.8, 1.4], [4.3, 1.4], [6.10, 1.35]],
        )
    else:
        by_fifth = [54.6, 55.9, 56.8, 58.0, 59.1]
        n_games_each = [3210, 3290, 3340, 3410, 3490]
        n_events_each = [440, 440, 440, 440, 440]
        est, se = 3.10, 0.98
        f100 = None
    fifths = [
        dict(fifth=i + 1, label=PL.FIFTH_LABELS[i], wr_pct=by_fifth[i], n_games=n_games_each[i], n_events=n_events_each[i])
        for i in range(5)
    ]
    return dict(
        version=PL.POOL_LUCK_VERSION,
        stamp=f"fake|c|{fmt}",
        available=True,
        too_few=False,
        set_code=sc,
        fmt=fmt,
        reason="",
        n_games=sum(n_games_each),
        n_events=sum(n_events_each),
        n_pool_games=sum(n_games_each),
        n_pool_events=sum(n_events_each),
        wr_pct=float(sum(w * n for w, n in zip(by_fifth, n_games_each)) / sum(n_games_each)),
        pool_cuts=[8.6, 10.0, 11.3, 12.8],
        by_fifth=by_fifth,
        fifths=fifths,
        pool_top_bottom=[est, se],
        pool_top_bottom_lo=est - 1.96 * se,
        pool_top_bottom_hi=est + 1.96 * se,
        fifths_100=f100,
        min_events=PL.MIN_EVENTS,
        min_skill_100_events=PL.MIN_SKILL_100_EVENTS,
        note=PL.POOL_LUCK_NOTE,
        cached=False,
    )


def splash_economics(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Synthetic splash economics by fixer count for fake_api."""
    from sealed_lab import report as R
    from sealed_lab import splash_economics as SE

    sc = set_code.upper()
    _guard(sc)
    n_no_sp = 6400 if fmt == "bo1" else 1600
    n_sp = 1600 if fmt == "bo1" else 1300
    scale = 1.0 if fmt == "bo1" else 1.35

    def band(key: str, label: str, nd: int, eff: float, se: float) -> dict:
        z = eff / se
        return dict(
            key=key,
            label=label,
            n_decks=nd,
            n_games=nd * 4,
            share_of_splash=nd / n_sp,
            raw_wr=0.52 + eff / 100.0,
            mean_ns_quality=0.05,
            hidden=False,
            effect_pp=eff,
            se_pp=se,
            ci_lo=eff - 1.96 * se,
            ci_hi=eff + 1.96 * se,
            z=z,
            badge=R.badge_of(z),
            range=R.range_text(eff, se),
        )

    b0 = band("0_2", "0–2 fixers", int(n_sp * 0.45), -1.8, 0.55 * scale)
    b1 = band("3", "3 fixers", int(n_sp * 0.28), 0.3, 0.70 * scale)
    b2 = band("4_plus", "4+ fixers", n_sp - int(n_sp * 0.45) - int(n_sp * 0.28), 1.9, 0.65 * scale)
    ov_eff, ov_se = -0.2, 0.45 * scale
    ov_z = ov_eff / ov_se
    fixer_cards = [
        dict(
            card_id=_DUAL_ID,
            name="Scoured Crossroads",
            category="land: dual (enters tapped)",
            is_land=True,
            n_decks=int(n_sp * 0.32),
            n_games=int(n_sp * 0.32) * 4,
            n_decks_h0=int(n_sp * 0.16),
            n_decks_h1=int(n_sp * 0.16),
            n_games_h0=int(n_sp * 0.16) * 4,
            n_games_h1=int(n_sp * 0.16) * 4,
            halves_pp=[1.3, 1.7],
            halves_se_pp=[0.75 * scale, 0.75 * scale],
            effect_pp=1.5,
            se_pp=0.55 * scale,
            ci_lo=1.5 - 1.96 * 0.55 * scale,
            ci_hi=1.5 + 1.96 * 0.55 * scale,
            z=1.5 / (0.55 * scale),
            badge=R.badge_of(1.5 / (0.55 * scale)),
            range=R.range_text(1.5, 0.55 * scale),
        )
    ]
    return dict(
        version=SE.SPLASH_ECON_VERSION,
        stamp=f"fake|c|{fmt}",
        available=True,
        too_few=False,
        set_code=sc,
        fmt=fmt,
        reason="",
        n_decks=n_no_sp + n_sp,
        n_games=(n_no_sp + n_sp) * 4,
        n_splash_decks=n_sp,
        n_splash_games=n_sp * 4,
        n_no_splash_decks=n_no_sp,
        n_no_splash_games=n_no_sp * 4,
        no_splash_raw_wr=0.52,
        no_splash_mean_ns_quality=0.05,
        overall_splash=dict(
            n_decks=n_sp,
            n_games=n_sp * 4,
            share_of_decks=n_sp / (n_no_sp + n_sp),
            effect_pp=ov_eff,
            se_pp=ov_se,
            ci_lo=ov_eff - 1.96 * ov_se,
            ci_hi=ov_eff + 1.96 * ov_se,
            z=ov_z,
            badge=R.badge_of(ov_z),
            range=R.range_text(ov_eff, ov_se),
        ),
        bands=[b0, b1, b2],
        fixer_cards=fixer_cards,
        n_fixers_tested=4,
        n_fixers_replicated=len(fixer_cards),
        min_band_decks=SE.MIN_BAND_DECKS,
        min_fixer_decks=SE.MIN_FIXER_DECKS,
        min_fixer_half_decks=SE.MIN_FIXER_HALF_DECKS,
        half_min_pp=SE.HALF_MIN_PP,
        note=SE.OBSERVED_NOTE,
        cached=False,
    )


def pair_cards(set_code: str, fmt: str = "draft", refresh: bool = False) -> dict:
    """Synthetic 'Cards by color pair' data for fake_api: the toy card universe over the two-color pairs, a few splash rows,
    Sealed Bo3 is a thin format (effects near 0) and Sealed Bo1 has no data for the pair RG."""
    from sealed_lab import pair_cards as PC

    sc = set_code.upper()
    _guard(sc)
    picks = _is_pick_set(sc)
    if picks:                                     # a pick-file set: Draft numbers from its rebuilt runs once it has a provisional model
        from sealed_lab import provisional

        if not (_models.get(sc) or {}).get("provisional"):
            raise ValueError(provisional.UNAVAILABLE)
        if fmt != "draft":
            return dict(available=False, set_code=sc, fmt=fmt, source="picks", reason=f"{sc} has only 17Lands pick files so far "
                        "(Premier Draft): Sealed numbers come with its game files.  Choose Draft.", note=PC.NOTE_PICKS, pairs=[], cards=[])
    if fmt in _no_sealed(sc):
        return dict(available=False, set_code=sc, fmt=fmt, source="games", reason=_no_sealed(sc)[fmt], note=PC.NOTE, pairs=[], cards=[])
    rng = random.Random(f"pair_cards_{sc}_{fmt}")
    thin = fmt == "bo3"
    scale = 0.12 if thin else 1.0
    pairs_all = [p for p in PC.PAIRS if not (fmt == "bo1" and p == "RG")]
    rarities = ["common", "common", "common", "uncommon", "uncommon", "rare", "mythic"]
    cards: list[dict] = []
    for cid, d in sorted(_CARDS.items()):
        if d["is_land"]:
            continue
        cols = "".join(c for c in _COLORS if c in d["colors"])
        skill = rng.gauss(0, 2.2) * scale
        rows = []
        for pk in pairs_all:
            fits = all(c in pk for c in cols)
            splash = not fits
            if splash and (len(cols) > 1 or rng.random() > 0.18):
                continue
            n = int(rng.uniform(60, 400) if splash else rng.uniform(40, 1400) * (1.6 if len(cols) <= 1 else 1.0))
            if fmt != "draft":
                n = int(n * 0.3)
            if n < PC.MIN_ROW_GAMES:
                continue
            raw = skill + rng.gauss(0, 1.8) * scale
            eff = raw * n / (n + 250)
            rows.append(dict(pair=pk, splash=splash, n=n, wr=round(55.0 + eff, 2), eff=round(eff, 3), eff_raw=round(raw, 3),
                             se=round(40.0 / (n ** 0.5), 3), x=None))
        if not rows:
            continue
        fit_rows = [r for r in rows if not r["splash"]] or rows
        tot = sum(r["n"] for r in fit_rows)
        mean = sum(r["eff"] * r["n"] for r in fit_rows) / tot
        for r in rows:
            r["x"] = None if len(fit_rows) < 2 or r["n"] < 45 else round(r["eff"] - mean, 3)
        n_all = sum(r["n"] for r in rows)
        cards.append(dict(card_id=cid, name=d["name"], rarity=rarities[cid % len(rarities)], colors=d["colors"], n_all=n_all,
                          wr_all=round(55.0 + mean, 2), eff_avg=round(mean, 3), rows=rows))
    pairs = []
    for pk in pairs_all:
        g = sum(r["n"] for c in cards for r in c["rows"] if r["pair"] == pk and not r["splash"])
        pairs.append(dict(key=pk, games=g, wr=55.0, gih_wr=round(55.5 + rng.uniform(-1.5, 1.5), 2)))
    return dict(available=True, set_code=sc, fmt=fmt, source="picks" if picks else "games", measure="in deck" if picks else "in hand",
                note=PC.NOTE_PICKS if picks else PC.NOTE, n_games=sum(p["games"] for p in pairs) // 8, tau=0.004 if thin else 0.021,
                thin=thin, min_row_games=PC.MIN_ROW_GAMES, pairs=pairs, cards=cards)


def format_compare(set_code: str, pair: str = "bo1", refresh: bool = False) -> dict:
    """Synthetic 'Sealed vs Draft' table for fake_api: Best of 1 has a few clearly different cards (tau > 0), Best of 3 only luck
    (tau = 0, every certainty 0.5); a pick-file set has no games and NEO has no Traditional Draft games."""
    from sealed_lab import format_compare as FC

    sc = set_code.upper()
    _guard(sc)
    fs, ev = FC.PAIRS[pair]
    base = dict(version=FC.VERSION, set_code=sc, pair=pair, formats=[fs, ev], note=FC.NOTE, headline="", n_cards=0, n_clear=0, rows=[])
    if _is_pick_set(sc):
        return dict(base, available=False, reason=f"{sc} needs game data: this comparison is made from games, and the set has only pick files so far.")
    if pair == "bo3" and sc == "NEO":
        return dict(base, available=False, reason=f"{sc} has no Draft games for this comparison.")
    if pair in _no_sealed(sc):
        return dict(base, available=False, reason=_no_sealed(sc)[pair])
    rng = random.Random(f"format_compare_{sc}_{pair}")
    real = pair == "bo1"
    raw = []
    rng_se: dict[int, tuple[float, float]] = {}
    for cid, d in sorted(_CARDS.items()):
        if d["is_land"] or cid % 7 == 3:
            continue
        s_se, d_se = rng.uniform(0.8, 2.5), rng.uniform(0.4, 1.2)
        true = (4.0 if cid % 13 == 0 else rng.gauss(0, 0.6)) if real else 0.0
        vd = rng.gauss(0, 3.0)
        vs = vd + true + rng.gauss(0, math.hypot(s_se, d_se))
        rng_se[cid] = (s_se, d_se)
        raw.append((cid, d, vs, vd, s_se ** 2 + d_se ** 2, rng.randint(250, 5000), rng.randint(600, 20000)))
    diffs = [r[2] - r[3] for r in raw]
    mean = sum(diffs) / len(diffs)
    var = sum((x - mean) ** 2 for x in diffs) / (len(diffs) - 1)
    tau2 = max(0.0, var - sum(r[4] for r in raw) / len(raw)) if real else 0.0
    rows = []
    for (cid, d, vs, vd, v, ns, nd), diff in zip(raw, diffs):
        ds = diff * tau2 / (tau2 + v) if tau2 > 0 else 0.0
        s_se, d_se = rng_se[cid]
        sd = math.sqrt(tau2 * v / (tau2 + v)) if tau2 > 0 else 0.0
        cert = FC.phi(abs(ds) / sd) if tau2 > 0 else 0.5
        rows.append(dict(card_id=cid, name=d["name"], rarity="common", colors=d["colors"], sealed=round(vs, 2), draft=round(vd, 2),
                         sealed_se=round(s_se, 2), draft_se=round(d_se, 2), likely_sd=round(sd, 2),
                         wr_sealed=round(55 + vs, 2), wr_draft=round(55 + vd, 2), n_sealed=ns, n_draft=nd, diff=round(diff, 2),
                         likely=round(ds, 2), certainty=cert, clear=bool(tau2 > 0 and cert >= FC.CLEAR_AT)))
    rows.sort(key=lambda r: (-abs(r["likely"]), -abs(r["diff"]), r["name"]))
    n_clear = sum(r["clear"] for r in rows)
    n = len(rows)
    raw95 = sum(FC.phi(abs(x) / math.sqrt(r[4])) >= 0.95 for x, r in zip(diffs, raw))
    head = (f"Small real differences exist: a typical card plays about ±{math.sqrt(tau2):.1f} points differently in Sealed than in Draft. With this much data, {n_clear} cards clearly differ; for the others the data cannot say which format is better." if tau2 > 0 else
            FC.HEAD_NONE + f" {raw95} cards look 95% different on their own, about the {round(0.1 * n)} that luck alone gives when {n} cards are compared.")
    time.sleep(_delay())
    return dict(base, available=True, reason="", headline=head, n_cards=n, n_clear=n_clear, tau=round(math.sqrt(tau2), 3), n_raw95=raw95,
                expected_raw95=round(0.1 * n), rows=rows)


def pair_specialists(set_code: str, fmt: str = "draft", refresh: bool = False) -> dict:
    """Synthetic 'Pair specialists' table for fake_api: post-processes the synthetic pair_cards data (Draft has a few planted
    specialists, Bo3 is thin, a set without Sealed Bo1 says why)."""
    from sealed_lab import pair_specialists as PS

    sc = set_code.upper()
    pc = pair_cards(sc, fmt)
    if pc.get("available"):
        rng = random.Random(f"pair_specialists_{sc}_{fmt}")
        if fmt == "draft":                                    # plant a few real specialists: one pair far better than the rest
            for c in pc["cards"][::9]:
                rows = [r for r in c["rows"] if not r["splash"]]
                if rows:
                    rng.choice(rows)["eff_raw"] += 7.0
    return PS.compute(pc, sc, fmt)


def deck_themes(set_code: str, refresh: bool = False) -> dict:
    """Synthetic 'Theme cards' data: a few creatures that count on a kind of card (one of them hurt by it)."""
    from sealed_lab import deck_theme_stats as DT
    from sealed_lab.themes import kind_label

    sc = set_code.upper()
    _guard(sc)
    if _is_pick_set(sc):
        return DT._unavailable(sc, "This set has no 17Lands game data on this computer.")
    rng = random.Random(f"deck_themes_{sc}")
    kinds = ["artifact creature", "noncreature", "Dwarf", "legendary"]
    rows = []
    for j, (cid, d) in enumerate([(c, d) for c, d in sorted(_CARDS.items()) if not d["is_land"]][::4]):
        kind, usual = kinds[j % len(kinds)], round(rng.uniform(5, 11), 1)
        few, many = int(usual - 4), int(usual + 5)
        per5, se = round(-0.8 if j == 3 else rng.uniform(0.3, 2.4), 2), round(rng.uniform(0.3, 0.8), 2)
        own = round(rng.uniform(-1.5, 2.5), 2)
        rows.append(dict(card_id=cid, name=d["name"], own_pp=own, worth_from=DT.worth_from(own, per5, usual, few, many), rarity=d.get("rarity", ""), colors="".join(c for c in _COLORS if c in d["colors"]), kind=kind,
                         label=kind_label(kind), text=f"Other {kind_label(kind)} you control get +1/+1", usual=usual, few=few, many=many,
                         few_pp=round(per5 * (few - usual) / 5, 2), many_pp=round(per5 * (many - usual) / 5, 2), per5=per5, per5_se=se,
                         clear=abs(per5) > 1.96 * se, n=int(rng.uniform(600, 20000))))
    rows.sort(key=lambda r: -(r["many_pp"] - r["few_pp"]))
    return dict(version=DT.VERSION, available=True, reason="", set_code=sc, note=f"{DT.NOTE} {DT.use_text(sc, dict(applied=True))}", n_games=200000, tau=0.05, rows=rows,
                headline=DT.headline(sc, rows))


def when_to_play(set_code: str, refresh: bool = False) -> dict:
    """Synthetic 'When to play it' data: a few cards with one or two reasons (one of them "few other ..."), the rest without."""
    from sealed_lab import play_limits as PL
    from sealed_lab import when_to_play as WP

    sc = set_code.upper()
    _guard(sc)
    if _is_pick_set(sc):
        return WP._unavailable(sc, "This set has no 17Lands game data on this computer.")
    rng = random.Random(f"when_to_play_{sc}")
    kinds = [("artifact creature", 1, 11, 0.03, 0.97), ("kinds of land", 3, 9, 0.18, 0.91), ("Dwarf", 1, 8, 0.31, 0.88), ("mana value 0-2", 5, 11, 0.66, 0.41)]
    rows, others = [], []
    for j, (cid, d) in enumerate((c, d) for c, d in sorted(_CARDS.items()) if not d["is_land"]):
        base = dict(card_id=cid, name=d["name"], colors="".join(c for c in _COLORS if c in d["colors"]), rarity=d.get("rarity", ""), events=int(rng.uniform(900, 9000)),
                    played=round(rng.uniform(0.3, 0.8), 3))
        if j % 3:
            why = ("none", "one_sided", "few")[j % 5 % 3]
            others.append(dict(base, why=why, played=None if why == "few" else 0.97 if why == "one_sided" else base["played"], events=120 if why == "few" else base["events"]))
            continue
        rs = []
        for t, few, many, a, b in [kinds[j // 3 % 4]] + ([kinds[3]] if j // 3 % 4 == 0 else []):
            a, b = (round(v + rng.uniform(-0.02, 0.02), 3) for v in (a, b))
            up = b > a
            rs.append(dict(trait=t, kind="text" if up else "enough", more=up, label=WP.trait_label(t) if up else f"few other {WP.trait_label(t)}", few=float(few), many=float(many),
                           played_few=a, played_many=b, lock=min(a, b) <= WP.LOCK[0] and max(a, b) >= WP.LOCK[1], per=3, gain=None if j == 6 else round(rng.uniform(-0.4, 2.5), 2),
                           gain_se=None if j == 6 else round(rng.uniform(0.3, 0.9), 2),
                           curve=[dict(lo=few + k, hi=few + k if k < 5 else many + 4, n=base["events"] // 6, played=round(a + (b - a) * k / 5, 3)) for k in range(6)]))
        if j % 4 == 1 or j % 5 == 0:
            mates = [d2["name"] for c2, d2 in sorted(_CARDS.items()) if not d2["is_land"] and c2 != cid][j % 7:j % 7 + 1 + j % 3]
            rs.append(dict(trait="partners", kind="card", more=True, label=", ".join(mates[:-1]) + " or " + mates[-1] if len(mates) > 1 else mates[0], cards=mates,
                           each=[[0.2, 0.8, 700]] * len(mates), few=0.0, many=1.1, played_few=0.18, played_many=0.82, lock=True, per=1, gain=1.4, gain_se=0.8, below=[-2.4, 0.8],
                           curve=[dict(lo=0, hi=0, n=base["events"] // 2, played=0.18), dict(lo=1, hi=3, n=base["events"] // 2, played=0.82)]))
        rows.append(dict(base, lock=any(r["lock"] for r in rs), reasons=rs))
    for k, r in enumerate([r for r in others if r["why"] == "none"][:3]):                      # (nobody knows why; the wins: agree, disagree, too few games)
        r["hints"] = [dict(trait="Dwarf", kind="none", more=True, label="Dwarves", few=1.0, many=8.0, played_few=0.2 + k / 50, played_many=0.85, lock=False, per=1, gain=None, gain_se=None,
                           curve=[dict(lo=0, hi=2, n=400, played=0.2 + k / 50), dict(lo=3, hi=9, n=400, played=0.85)], **([dict(below=[-3.0, 0.8]), dict(below=[2.0, 0.9]), {}][k]))]
    check = PL.to_check(rows + others)
    rows.sort(key=lambda r: (-abs(r["reasons"][0]["played_many"] - r["reasons"][0]["played_few"]), r["name"]))
    n = len(rows) + sum(r["why"] == "none" for r in others)
    return dict(version=WP.VERSION, available=True, reason="", set_code=sc, note=WP.NOTE, n_events=42000, n_cards=n, rows=rows, others=others, check=check, headline=WP.headline(sc, rows, n))


_ask_words: dict[str, tuple] = {}


def _ask_tables(sc: str) -> tuple:
    """(words, tables, card links) of invented games for the Ask page: 1,500 decks, a win rate that rises with the creatures of a deck."""
    import numpy as np
    import polars as pl

    from sealed_lab import ask as A
    from sealed_lab import ask_data

    if sc in _ask_words:
        return _ask_words[sc]
    rng = np.random.default_rng(int.from_bytes(sc.encode()[:4], "little"))
    info = card_info(sc)
    cards = pl.DataFrame([dict(card_id=i, name=d["name"], rarity=d["rarity"] if not d["is_basic"] else "basic", colors="".join(c for c in _COLORS if c in d["colors"]) if not d["is_land"] else "",
                               mana_value=d["mana_value"], types=d["types"].replace("Fake", d["name"].split(" ")[1].split(",")[0]) if d["is_creature"] else d["types"], is_land=d["is_land"], is_basic=d["is_basic"],
                               is_creature=d["is_creature"], oracle_text="Other creatures you control with flying get +1/+1." if d["name"] == "Dawn Drake" else "", keywords="flying" if i % 5 == 0 and d["is_creature"] else "", power=float(1 + i % 5))
                          for i, d in info.items()])
    pairs = ["WU", "WB", "WR", "UB", "UR", "WUB"]
    dc, games, hands = [], [], []
    start = datetime(2026, 11, 10)
    key = 0
    for d in range(1500):
        cols = pairs[int(rng.integers(len(pairs)))]
        pool = [i for i, x in info.items() if not x["is_land"] and all(c in cols for c in x["colors"])]
        lands = int(rng.choice([16, 17, 17, 17, 18]))
        w = np.array([float(rng.uniform(0.3, 2.0)) if info[i]["is_creature"] else 1.0 for i in pool])
        deck = rng.choice(pool, size=min(40 - lands, len(pool)), replace=False, p=w / w.sum())
        dc += [(d, int(c), 1) for c in deck] + [(d, _BASIC_ID[cols[k]], lands // 2 + (lands % 2 if k == 0 else 0)) for k in range(2)]
        cre = sum(info[int(c)]["is_creature"] for c in deck)
        event, skill = ("Sealed", "PremierDraft", "TradSealed")[d % 3], float(np.clip(rng.normal(0.55, 0.06), 0.3, 0.8))
        for n in range(6):
            play = bool(rng.random() < 0.5)
            p = 0.52 + 0.04 * (cre - 14) + (0.04 if play else -0.04) + 0.5 * (skill - 0.55)
            games.append(dict(game_key=key, event=event, draft_id=f"d{d}", deck_key=d, game_time=start + timedelta(days=(d % 35), minutes=n), rank=None if event != "PremierDraft" else ("gold", "platinum", "mythic")[d % 9 // 3], main_colors=cols,
                              splash_colors="G" if d % 11 == 0 else "", opp_colors=pairs[int(rng.integers(5))], on_play=play, num_mulligans=int(rng.random() < 0.12), num_turns=int(rng.integers(5, 13)), won=bool(rng.random() < p), skill=round(skill, 2),
                              n_games_bucket=100.0))
            hands += [(key, int(c), int(k < 5), int(k >= 5)) for k, c in enumerate(rng.choice(deck, size=9, replace=False))]
            key += 1
    g = pl.DataFrame(games)
    if "bo1" not in (_models.get(sc) or {}).get("formats", ["bo1"]):                  # (add_no_bo1_set)
        g = g.filter(pl.col("event") != "Sealed")
    t = ask_data.Tables(g.lazy(), pl.DataFrame(dc, schema=["deck_key", "card_id", "n"], orient="row").lazy(),
                        pl.DataFrame(hands, schema=["game_key", "card_id", "opening", "drawn"], orient="row").lazy(), cards)
    plays = {i: 100 - i for i in info}
    v = A.Vocab(sc, cards, plays, {s: s for s in _models}, tuple(g["event"].unique().to_list()))
    _ask_words[sc] = (v, t, ask_data.links(cards, v))
    return _ask_words[sc]


def ask(set_code: str, question: str, fmt: str = "bo1") -> dict:
    """The Ask page's answers, by the app's own reader and numbers on invented games."""
    from sealed_lab import ask_data

    sc = set_code.upper()
    _guard(sc)
    time.sleep(_delay())
    if _is_pick_set(sc):
        return dict(ok=False, set_code=sc, question=question, read_as="", unread=[], message=f"{sc} has no 17Lands game data on this computer: questions need the games.", notes=[], counted=[], others=[], next=[])
    v, t, card_links = _ask_tables(sc)
    return ask_data.answer(question, v, t, fmt, card_links)


def ask_examples(set_code: str, fmt: str = "bo1") -> list[str]:
    from sealed_lab import ask_data

    sc = set_code.upper()
    _guard(sc)
    if _is_pick_set(sc):
        return []
    v, _t, card_links = _ask_tables(sc)
    return ask_data.examples(v, card_links, ask_data.default_format(fmt, v.events))


# --------------------------------------------------------------------------- Format Discovery (PLAN.md section 5)

_DISCOVERY_LABELS: list[tuple[str, str, str, str]] = [
    ("WU", "WU (Azorius)", "WU", "pair"),
    ("WB", "WB (Orzhov)", "WB", "pair"),
    ("WR", "WR (Boros)", "WR", "pair"),
    ("WG", "WG (Selesnya)", "WG", "pair"),
    ("UB", "UB (Dimir)", "UB", "pair"),
    ("UR", "UR (Izzet)", "UR", "pair"),
    ("UG", "UG (Simic)", "UG", "pair"),
    ("BR", "BR (Rakdos)", "BR", "pair"),
    ("BG", "BG (Golgari)", "BG", "pair"),
    ("RG", "RG (Gruul)", "RG", "pair"),
    ("WUB", "WUB (Esper)", "WUB", "triad"),
    ("UBR", "UBR (Grixis)", "UBR", "triad"),
    ("WBG", "WBG (Abzan)", "WBG", "triad"),
]

_FAKE_ROLE_POOL = ("removal", "card_advantage", "flyer", "offense_early", "defense_early", "late_payoff", "trick", "token_maker")


def _fake_card_roles(cid: int, d: dict) -> list[str]:
    if d.get("is_land"):
        return []
    roles: list[str] = []
    mv = float(d.get("mana_value") or 0)
    if d.get("is_creature"):
        roles.append("creature")
        if mv <= 2:
            roles.append("offense_early" if cid % 2 == 0 else "defense_early")
        elif mv >= 5:
            roles.append("late_payoff")
        if cid % 3 == 0:
            roles.append("flyer")
        if cid % 5 == 0:
            roles.append("token_maker")
    else:
        roles.append("removal" if cid % 2 == 0 else "trick")
        if cid % 4 == 1:
            roles.append("card_advantage")
    return roles[:4]


def _discovery_fmt_label(fmt: str) -> str:
    return {"draft": "Premier Draft", "bo1": "Sealed Bo1", "bo3": "Sealed Bo3"}.get(fmt, fmt)


def discovery(set_code: str, fmt: str = "draft", refresh: bool = False) -> dict:
    """Synthetic Format Discovery bundle implementing the exact contract in docs/format_discovery/PLAN.md section 5.

    Includes 10 pairs + 3 triads, 6 weeks, profiles for every archetype, thin-week null effects,
    WU with variants.found = True, WBG with winners = None, and realistic card movers.
    """
    sc = (set_code or "").upper()
    _guard(sc)
    time.sleep(max(0.0, _delay() * 1.5))
    fmt = str(fmt or "draft").lower()
    if fmt not in ("draft", "bo1", "bo3"):
        raise ValueError(f"Unknown format: {fmt!r}")

    if fmt in _no_sealed(sc):
        return dict(
            available=False,
            reason=_no_sealed(sc)[fmt],
            set_code=sc,
            fmt=fmt,
            fmt_label=_discovery_fmt_label(fmt),
            stamp="",
            n_games=0,
            n_decks=0,
            date_from="",
            date_to="",
            notes=[_no_sealed(sc)[fmt]],
            archetypes=[],
            weeks=[],
            history={},
            profiles={},
            movers=[],
        )
    if _is_pick_set(sc) and fmt != "draft":
        reason = f"Not enough games of this format: {sc} has only 17Lands pick files (Premier Draft) so far."
        return dict(
            available=False,
            reason=reason,
            set_code=sc,
            fmt=fmt,
            fmt_label=_discovery_fmt_label(fmt),
            stamp="",
            n_games=0,
            n_decks=0,
            date_from="",
            date_to="",
            notes=[reason],
            archetypes=[],
            weeks=[],
            history={},
            profiles={},
            movers=[],
        )

    rng = random.Random(f"discovery_{sc}_{fmt}")
    scale = {"draft": 1.0, "bo1": 0.42, "bo3": 0.16}[fmt]

    # 6 weeks with realistic slight mean_skill drift upward over the set's life
    week_dates = [
        ("2026-10-01", "2026-10-07"),
        ("2026-10-08", "2026-10-14"),
        ("2026-10-15", "2026-10-21"),
        ("2026-10-22", "2026-10-28"),
        ("2026-10-29", "2026-11-04"),
        ("2026-11-05", "2026-11-11"),
    ]
    week_weights = [0.24, 0.21, 0.18, 0.15, 0.12, 0.10]
    base_decks = int(round(18500 * scale))
    base_games = int(round(base_decks * (6.2 if fmt != "bo3" else 5.8)))
    weeks: list[dict] = []
    for wi, ((d0, d1), wt) in enumerate(zip(week_dates, week_weights)):
        wd = max(80, int(round(base_decks * wt)))
        wg = max(450, int(round(base_games * wt)))
        weeks.append({
            "from": d0,
            "to": d1,
            "n_games": wg,
            "n_decks": wd,
            "mean_skill": round(0.548 + 0.0036 * wi + rng.uniform(-0.001, 0.001), 4),
        })

    # Archetype base specs: (key, share_wt, effect_pp, se_pp, badge, category, trend_verdict)
    # Exercises all 5 categories, filled vs hollow (badge=None), rising/falling/steady/too_few
    specs = [
        ("WU", 0.132, 1.9, 0.35, "strong", "popular_strong", "rising"),
        ("BG", 0.124, 1.5, 0.38, "strong", "popular_strong", "steady"),
        ("WR", 0.118, -1.6, 0.39, "strong", "popular_weak", "falling"),
        ("UB", 0.106, 0.3, 0.42, None, "unclear", "steady"),
        ("UR", 0.098, -1.3, 0.44, "likely", "popular_weak", "falling"),
        ("WG", 0.091, 0.2, 0.45, None, "unclear", "steady"),
        ("BR", 0.084, 1.4, 0.48, "likely", "niche_strong", "rising"),
        ("WB", 0.075, -0.4, 0.51, "weak", "unclear", "steady"),
        ("UG", 0.064, 1.2, 0.52, "likely", "niche_strong", "rising"),
        ("RG", 0.052, -1.8, 0.56, "strong", "niche_weak", "falling"),
        ("WUB", 0.024, 1.1, 0.72, "likely", "niche_strong", "too_few"),
        ("UBR", 0.018, -0.5, 0.88, None, "unclear", "too_few"),
        ("WBG", 0.014, -2.1, 0.92, "likely", "niche_weak", "too_few"),
    ]
    fmt_shift = {"draft": 0.0, "bo1": 0.25, "bo3": -0.2}[fmt]
    tot_wt = sum(s[1] for s in specs)
    label_map = {k: (lbl, cols, kind) for k, lbl, cols, kind in _DISCOVERY_LABELS}
    nonland_cards = [(cid, d) for cid, d in sorted(_CARDS.items()) if not d["is_land"]]

    archetypes: list[dict] = []
    history: dict[str, list[dict]] = {}
    profiles: dict[str, dict] = {}

    for key, swt, eff0, se0, badge, cat, tverdict in specs:
        label, colors, kind = label_map[key]
        share = swt / tot_wt
        nd = max(45, int(round(base_decks * share)))
        ng = max(250, int(round(nd * (6.2 if fmt != "bo3" else 5.8))))
        share_se = math.sqrt(max(share * (1.0 - share), 1e-6) / max(base_decks, 1))
        share_lo = max(0.0, round(share - 1.96 * share_se, 4))
        share_hi = min(1.0, round(share + 1.96 * share_se, 4))

        eff = round(eff0 + (fmt_shift if kind == "pair" else -fmt_shift), 2)
        se = round(se0 / math.sqrt(max(scale, 0.2)), 2)
        lo = round(eff - 1.96 * se, 2)
        hi = round(eff + 1.96 * se, 2)
        raw_wr = round(min(0.72, max(0.38, 0.554 + eff / 100.0 + rng.uniform(-0.004, 0.004))), 4)

        if tverdict == "rising":
            sch, ech = round(rng.uniform(1.6, 3.2), 2), round(rng.uniform(0.3, 1.2), 2)
        elif tverdict == "falling":
            sch, ech = round(-rng.uniform(1.5, 3.0), 2), round(-rng.uniform(0.3, 1.1), 2)
        elif tverdict == "steady":
            sch, ech = round(rng.uniform(-0.4, 0.4), 2), round(rng.uniform(-0.3, 0.3), 2)
        else:
            sch, ech = round(rng.uniform(-0.6, 0.6), 2), round(rng.uniform(-0.8, 0.8), 2)
        s_hw = round(0.7 if kind == "pair" else 1.2, 2)
        e_hw = round(0.9 if kind == "pair" else 1.8, 2)

        archetypes.append({
            "key": key,
            "label": label,
            "colors": colors,
            "kind": kind,
            "n_decks": nd,
            "n_games": ng,
            "share": round(share, 4),
            "share_lo": share_lo,
            "share_hi": share_hi,
            "effect_pp": eff,
            "lo_pp": lo,
            "hi_pp": hi,
            "badge": badge,
            "raw_wr": raw_wr,
            "category": cat,
            "trend": {
                "verdict": tverdict,
                "share_change_pp": sch,
                "share_lo_pp": round(sch - s_hw, 2),
                "share_hi_pp": round(sch + s_hw, 2),
                "effect_change_pp": ech,
                "effect_lo_pp": round(ech - e_hw, 2),
                "effect_hi_pp": round(ech + e_hw, 2),
            },
        })

        # Weekly history (triads and late thin weeks intentionally include None effects)
        hist_rows: list[dict] = []
        slope_s = (sch / 100.0) / 5.0
        slope_e = ech / 5.0
        for wi, wk in enumerate(weeks):
            w_share = max(0.005, share + slope_s * (wi - 2.5) + rng.uniform(-0.004, 0.004))
            w_nd = max(8, int(round(wk["n_decks"] * w_share)))
            w_se_s = math.sqrt(max(w_share * (1.0 - w_share), 1e-6) / max(wk["n_decks"], 1))
            thin_week = (kind == "triad" and wi in (0, 4, 5)) or (key == "RG" and wi == 5)
            if thin_week:
                weff = wlo = whi = None
            else:
                weff = round(eff + slope_e * (wi - 2.5) + rng.uniform(-0.35, 0.35), 2)
                whw = round(se * 1.45, 2)
                wlo = round(weff - whw, 2)
                whi = round(weff + whw, 2)
            hist_rows.append({
                "week": wi,
                "share": round(w_share, 4),
                "share_lo": max(0.0, round(w_share - 1.96 * w_se_s, 4)),
                "share_hi": min(1.0, round(w_share + 1.96 * w_se_s, 4)),
                "effect_pp": weff,
                "lo_pp": wlo,
                "hi_pp": whi,
                "n_decks": w_nd,
            })
        history[key] = hist_rows

        # Build profile for this archetype using real fake cards matching its colors
        in_color = [
            (cid, d) for cid, d in nonland_cards
            if (not d["colors"]) or all(c in colors for c in d["colors"])
        ]
        rng_p = random.Random(f"profile_{sc}_{fmt}_{key}")
        rng_p.shuffle(in_color)

        has_model_vals = not (fmt == "draft" and "dbo1" not in ((_models.get(sc) or {}).get("formats") or []))
        v_basis = "model" if has_model_vals else "pair"

        def _card_entry(cid: int, d: dict, base_pr: float, base_val: float, base_lift: float) -> dict:
            val = round(base_val + rng_p.uniform(-0.35, 0.35), 2)
            hw = round(rng_p.uniform(0.45, 0.95), 2)
            pr = round(min(0.96, max(0.08, base_pr + rng_p.uniform(-0.08, 0.08))), 3)
            return {
                "name": d["name"],
                "play_rate": pr,
                "n_decks": max(15, int(round(nd * pr))),
                "value_basis": v_basis,
                "value_pp": val,
                "lo_pp": round(val - hw, 2),
                "hi_pp": round(val + hw, 2),
                "lift": round(base_lift + rng_p.uniform(-0.15, 0.25), 2),
                "roles": _fake_card_roles(cid, d),
            }

        core_cards = [_card_entry(cid, d, 0.78 - 0.06 * i, 1.8 - 0.2 * i, 1.35) for i, (cid, d) in enumerate(in_color[:5])]
        sig_cards = [_card_entry(cid, d, 0.62 - 0.05 * i, 1.3 - 0.15 * i, 2.4 - 0.2 * i) for i, (cid, d) in enumerate(in_color[3:8])]
        best_cards = [_card_entry(cid, d, 0.55 - 0.04 * i, 2.7 - 0.3 * i, 1.5) for i, (cid, d) in enumerate(in_color[1:6])]
        avoid_cards = [_card_entry(cid, d, 0.42 - 0.04 * i, -1.6 + 0.18 * i, 0.95) for i, (cid, d) in enumerate(in_color[-5:])]

        # Deck structure: mix of clearly different (>=0.5 cards / >=0.1 MV) and close-to-average rows
        aggro_bias = -0.35 if key in ("WR", "BR", "RG") else 0.30 if key in ("UB", "UG", "WUB", "UBR") else 0.0
        wu_shift = 0.9 if key == "WU" else 0.0
        struct_rows = [
            {"name": "Creatures", "mean": round(15.1 + wu_shift - aggro_bias * 2.4, 2),
             "p25": round(13.5 + wu_shift - aggro_bias * 2.4, 1),
             "p75": round(17.0 + wu_shift - aggro_bias * 2.4, 1), "format_mean": 15.1},
            {"name": "Lands", "mean": round(16.9 + aggro_bias * 0.4, 2), "p25": 16.0, "p75": 17.0, "format_mean": 16.9},
            {"name": "Average mana value", "mean": round(3.08 - (0.18 if key == "WU" else 0.0) + aggro_bias * 0.55, 2),
             "p25": round(2.8 - (0.18 if key == "WU" else 0.0) + aggro_bias * 0.5, 2),
             "p75": round(3.3 - (0.18 if key == "WU" else 0.0) + aggro_bias * 0.5, 2), "format_mean": 3.08},
            {"name": "Removal", "mean": round(4.4 + aggro_bias * 1.4, 2), "p25": 3.0, "p75": 6.0, "format_mean": 4.3},
            {"name": "Card advantage", "mean": round(2.3 + aggro_bias * 1.6, 2), "p25": 1.0, "p75": 3.0, "format_mean": 2.2},
            {"name": "Flyers", "mean": round(3.8 if "U" in colors or "W" in colors else 1.4, 2),
             "p25": 2.0 if "U" in colors else 0.0, "p75": 5.0 if "U" in colors else 2.0, "format_mean": 2.5},
        ]
        fmt_curve = [("1", 1.8), ("2", 5.6), ("3", 5.4), ("4", 4.1), ("5", 2.7), ("6+", 1.6)]
        curve_rows = [
            {
                "mv": mv_lbl,
                "mean": round(max(0.4, fm + ((-aggro_bias) if mv_lbl in ("1", "2") else aggro_bias) * 1.1), 2),
                "format_mean": fm,
            }
            for mv_lbl, fm in fmt_curve
        ]

        # Winners section: WBG intentionally has winners = None per contract/brief
        if key == "WBG":
            winners_obj = None
        else:
            n_strong = max(25, int(round(nd * 0.24)))
            n_weak = max(25, int(round(nd * 0.28)))
            more_list = [
                {"name": in_color[i][1]["name"], "diff": round(18 - 3 * i, 1),
                 "lo": round(8 - 2 * i, 1), "hi": round(28 - 3 * i, 1), "clear": True}
                for i in range(min(3, len(in_color)))
            ]
            fewer_list = [
                {"name": in_color[-1 - i][1]["name"], "diff": round(-16 + 3 * i, 1),
                 "lo": round(-26 + 3 * i, 1), "hi": round(-6 + 2 * i, 1), "clear": True}
                for i in range(min(3, len(in_color)))
            ]
            shape_list = [
                {"key": "lands", "label": "Lands", "is_pct": False, "strong_mean": 16.55, "weak_mean": 16.92,
                 "diff": -0.37, "ci_lo": -0.58, "ci_hi": -0.16, "clear": True},
                {"key": "two_drops", "label": "2-drops", "is_pct": False, "strong_mean": 6.15, "weak_mean": 5.38,
                 "diff": 0.77, "ci_lo": 0.34, "ci_hi": 1.20, "clear": True},
                {"key": "creatures", "label": "Creatures", "is_pct": False, "strong_mean": 15.30, "weak_mean": 15.18,
                 "diff": 0.12, "ci_lo": -0.35, "ci_hi": 0.59, "clear": False},
                {"key": "avg_mv", "label": "Average mana value", "is_pct": False, "strong_mean": 3.01, "weak_mean": 3.05,
                 "diff": -0.04, "ci_lo": -0.11, "ci_hi": 0.03, "clear": False},
            ]
            sd = "2+ match wins" if fmt == "bo3" else "5+ wins"
            wd = "0 match wins" if fmt == "bo3" else "0-2 wins"
            winners_obj = {
                "n_strong": n_strong,
                "n_weak": n_weak,
                "strong_def": sd,
                "weak_def": wd,
                "more": more_list,
                "fewer": fewer_list,
                "shape": shape_list,
            }

        # How it wins: UBR intentionally has how_it_wins = None (no "Best in"); WU leans long, WR leans short, BG steady
        if key == "UBR":
            how_obj = None
        else:
            if key == "WU":
                short_eff, long_eff = round(eff - 0.8, 2), round(eff + 0.9, 2)
            else:
                short_eff = round(eff + (-2.4 * aggro_bias), 2)
                long_eff = round(eff + (2.4 * aggro_bias), 2)
            how_obj = {
                "short": {"effect_pp": short_eff, "lo_pp": round(short_eff - 1.1, 2), "hi_pp": round(short_eff + 1.1, 2),
                          "n_games": max(80, int(round(ng * 0.30)))},
                "long": {"effect_pp": long_eff, "lo_pp": round(long_eff - 1.1, 2), "hi_pp": round(long_eff + 1.1, 2),
                         "n_games": max(80, int(round(ng * 0.28)))},
            }

        # Variants: WU has variants.found = True with 2 clear clusters; others found = False
        if key == "WU":
            c_names = [d["name"] for _, d in in_color[:6]]
            variants_obj = {
                "found": True,
                "text": "Two repeatable sub-styles split WU decks cleanly across random halves of the data.",
                "clusters": [
                    {
                        "name": "Tempo Flyers",
                        "share": 0.58,
                        "effect_pp": round(eff + 0.7, 2),
                        "lo_pp": round(eff + 0.1, 2),
                        "hi_pp": round(eff + 1.3, 2),
                        "cards": c_names[:3],
                    },
                    {
                        "name": "Late-Game Control",
                        "share": 0.42,
                        "effect_pp": round(eff - 0.5, 2),
                        "lo_pp": round(eff - 1.2, 2),
                        "hi_pp": round(eff + 0.2, 2),
                        "cards": c_names[3:6],
                    },
                ],
            }
        else:
            variants_obj = {
                "found": False,
                "text": f"No separate sub-archetypes replicated for {key}; decks form one continuous spectrum.",
                "clusters": [],
            }

        profiles[key] = {
            "structure": {"n_decks": nd, "rows": struct_rows, "curve": curve_rows},
            "cards": {"core": core_cards, "signature": sig_cards, "best": best_cards, "avoid": avoid_cards},
            "winners": winners_obj,
            "how_it_wins": how_obj,
            "variants": variants_obj,
        }

    # Card play-rate movers (first half vs second half of the set)
    movers: list[dict] = []
    for idx, (cid, d) in enumerate(nonland_cards[:8]):
        up = idx < 4
        early = round(0.32 + 0.05 * (idx % 4), 3)
        delta = round((7.4 - idx * 1.1) if up else -(6.8 - (idx - 4) * 1.0), 2)
        late = round(min(0.95, max(0.05, early + delta / 100.0)), 3)
        movers.append({
            "name": d["name"],
            "early_rate": early,
            "late_rate": late,
            "change_pp": delta,
            "lo_pp": round(delta - 1.6, 2),
            "hi_pp": round(delta + 1.6, 2),
        })

    has_model_vals = not (fmt == "draft" and "dbo1" not in ((_models.get(sc) or {}).get("formats") or []))
    notes = [
        f"{_discovery_fmt_label(fmt)} games only; other formats are never mixed in.",
        "Effects are estimates adjusted for player skill, against the average deck of the format; win rates marked observed are not adjusted.",
        "Matchups between archetypes are not shown: 17Lands records only the colors an opponent showed during the game, "
        "and that depends on how the game went (short games show fewer colors).",
    ]
    if not has_model_vals:
        notes.append(
            f"{sc} has no {_discovery_fmt_label(fmt)} model, so card numbers are each card's effect in that color pair, "
            "measured in these games. Turn on Also build draft models on the Sets tab and recalculate for model values and pair estimates."
        )

    return {
        "available": True,
        "card_values": "model" if has_model_vals else "pair",
        "set_code": sc,
        "fmt": fmt,
        "fmt_label": _discovery_fmt_label(fmt),
        "stamp": f"fake_{sc}_{fmt}_v1",
        "n_games": base_games,
        "n_decks": base_decks,
        "date_from": week_dates[0][0],
        "date_to": week_dates[-1][1],
        "notes": notes,
        "archetypes": archetypes,
        "weeks": weeks,
        "history": history,
        "profiles": profiles,
        "movers": movers,
    }


def card_relations(set_code: str, fmt: str = "draft", name: str = "") -> dict:
    """Synthetic per-card relations implementing the exact contract in docs/format_discovery/PLAN.md section 5."""
    sc = (set_code or "").upper()
    _guard(sc)
    time.sleep(max(0.0, _delay()))
    fmt = str(fmt or "draft").lower()
    if fmt not in ("draft", "bo1", "bo3"):
        raise ValueError(f"Unknown format: {fmt!r}")
    if fmt in _no_sealed(sc):
        return {
            "available": False,
            "reason": _no_sealed(sc)[fmt],
            "name": name,
            "roles": [],
            "n_games": 0,
            "by_archetype": [],
            "played_with": [],
            "pairs": [],
            "pairs_note": _no_sealed(sc)[fmt],
        }

    cid = _BY_NAME.get((name or "").strip().casefold())
    if cid is None:
        # Match by partial prefix or fail cleanly
        return {
            "available": False,
            "reason": f"Card {name!r} was not found in {sc} ({_discovery_fmt_label(fmt)}).",
            "name": name,
            "roles": [],
            "n_games": 0,
            "by_archetype": [],
            "played_with": [],
            "pairs": [],
            "pairs_note": "No pair data available for this card.",
        }

    d = _CARDS[cid]
    cols = "".join(c for c in _COLORS if c in d["colors"])
    rng = random.Random(f"card_rel_{sc}_{fmt}_{d['name']}")
    scale = {"draft": 1.0, "bo1": 0.42, "bo3": 0.16}[fmt]

    fit_keys = [k for k, _, cstr, _ in _DISCOVERY_LABELS if (not cols) or all(c in cstr for c in cols)]
    by_arch: list[dict] = []
    total_games = 0
    for k in fit_keys:
        ng = max(60, int(round(rng.uniform(220, 2400) * scale)))
        total_games += ng
        eff = round(rng.uniform(-1.8, 2.9), 2)
        hw = round(min(2.6, 26.0 / math.sqrt(ng)), 2)
        by_arch.append({
            "key": k,
            "effect_pp": eff,
            "lo_pp": round(eff - hw, 2),
            "hi_pp": round(eff + hw, 2),
            "n_games": ng,
        })
    by_arch.sort(key=lambda r: -r["effect_pp"])

    others = [
        (ocid, od) for ocid, od in sorted(_CARDS.items())
        if ocid != cid and not od["is_land"] and ((not cols) or (not od["colors"]) or any(c in cols for c in od["colors"]))
    ]
    rng.shuffle(others)

    played_with = [
        {
            "name": od["name"],
            "both_decks": max(20, int(round(rng.uniform(90, 950) * scale))),
            "lift": round(rng.uniform(1.18, 2.35), 2),
        }
        for _, od in others[:6]
    ]
    played_with.sort(key=lambda r: -r["lift"])

    # PLAN 3.4: No pair beats chance in any of the 5 newest sets; intervals cross zero after shrinkage.
    # For the first card ("Dawn Knight", cid == 0) return empty pairs to explicitly test the no-reliable-pairs state too.
    if cid == 0:
        pairs: list[dict] = []
        pairs_note = (
            "No reliable card pairs were found for this card in this set: none beat chance after shrinkage, "
            "so no pair is labeled a synergy."
        )
    else:
        pairs = []
        for _, od in others[6:10]:
            ng = max(50, int(round(rng.uniform(140, 850) * scale)))
            delta = round(rng.uniform(-0.45, 0.55), 2)
            hw = round(max(abs(delta) + 0.45, rng.uniform(0.95, 1.65)), 2)  # crosses 0 after shrinkage
            pairs.append({
                "name": od["name"],
                "delta_pp": delta,
                "lo_pp": round(delta - hw, 2),
                "hi_pp": round(delta + hw, 2),
                "n_games": ng,
            })
        pairs_note = (
            "No pair in this set beat chance after shrinkage: every interval crosses zero. "
            "These estimates are shown for reference only and are not proven synergies."
        )

    return {
        "available": True,
        "name": d["name"],
        "roles": _fake_card_roles(cid, d),
        "n_decks": max(20, int(round(total_games / 5.8))),
        "n_games": total_games,
        "by_archetype": by_arch,
        "played_with": played_with,
        "pairs": pairs,
        "pairs_note": pairs_note,
    }


def archetype_wins(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Synthetic 'How each archetype wins' profile for fake_api (ECL and FRA simulate no replay data)."""
    from sealed_lab import archetype_wins as AW

    sc = set_code.upper()
    _guard(sc)
    if sc in ("ECL", "FRA"):
        return dict(
            version=AW.SUMMARY_VERSION,
            available=False,
            set_code=sc,
            fmt=fmt,
            reason=f"No replay data is available for {sc}.",
            note=AW.OBSERVED_NOTE,
            min_games=AW.MIN_GAMES,
            min_regime_games=AW.MIN_REGIME_GAMES,
            short_max_turns=AW.SHORT_MAX_TURNS,
            long_min_turns=AW.LONG_MIN_TURNS,
            n_games=0,
            n_short=0,
            n_long=0,
            overall={},
            rows=[],
        )
    rng = random.Random(f"arch_wins_{sc}_{fmt}")
    scale = 2.6 if fmt == "bo1" else 1.0
    specs = [
        ("WR", 0.64, 0.49, 8.3, 7.1, 15.8, 3.8, 2.15, 1650),
        ("WB", 0.62, 0.51, 8.5, 6.9, 16.0, 3.8, 2.05, 1820),
        ("RG", 0.60, 0.52, 8.7, 6.8, 16.7, 3.9, 1.98, 1100),
        ("BG", 0.57, 0.55, 9.0, 6.6, 17.5, 4.0, 1.88, 2100),
        ("WU", 0.55, 0.56, 9.1, 6.4, 18.0, 4.1, 1.74, 1340),
        ("UG", 0.53, 0.59, 9.3, 6.1, 19.2, 4.4, 1.66, 1280),
        ("UR", 0.51, 0.58, 9.4, 6.0, 19.6, 4.5, 1.52, 1720),
        ("UB", 0.50, 0.57, 9.5, 5.9, 19.0, 4.3, 1.48, 1190),
        ("UBG", 0.49, 0.61, 9.6, 5.9, 19.8, 4.5, 1.50, 920),
        ("WUR", 0.47, 0.60, 9.8, 5.6, 20.1, 4.6, 1.32, 640),
    ]
    rows = []
    tot_games = sum(int(round(s[-1] * scale)) for s in specs)
    tot_short = tot_long = 0
    for key, swr, lwr, mwt, m14, m5, m5pt, ct4, base_n in specs:
        ng = int(round(base_n * scale))
        ns = int(round(ng * 0.28))
        nl = int(round(ng * 0.26))
        tot_short += ns
        tot_long += nl
        sw = min(0.85, max(0.25, swr + rng.gauss(0.0, 0.01)))
        lw = min(0.85, max(0.25, lwr + rng.gauss(0.0, 0.01)))
        sse = 0.018 if fmt == "bo1" else 0.026
        lse = 0.019 if fmt == "bo1" else 0.028
        slo, shi = AW._logit_ci(sw, sse)
        llo, lhi = AW._logit_ci(lw, lse)
        diff = 100.0 * (sw - lw)
        dse = 100.0 * (sse ** 2 + lse ** 2) ** 0.5
        nw = int(round(ng * 0.55))
        mwt_se = 0.07 if fmt == "bo1" else 0.11
        rows.append(
            dict(
                key=key,
                colors=key,
                kind="pair" if len(key) == 2 else "triad",
                triad=AW.TRIAD_NAMES.get(key, ""),
                label=AW.group_label(key),
                n_games=ng,
                share=ng / tot_games,
                n_short=ns,
                short_wr=sw,
                short_se=sse,
                short_lo=slo,
                short_hi=shi,
                short_wr_raw=sw,
                n_long=nl,
                long_wr=lw,
                long_se=lse,
                long_lo=llo,
                long_hi=lhi,
                long_wr_raw=lw,
                short_minus_long_pp=diff,
                short_minus_long_se_pp=dse,
                short_minus_long_lo_pp=diff - 1.96 * dse,
                short_minus_long_hi_pp=diff + 1.96 * dse,
                n_wins=nw,
                mean_win_turn=mwt,
                mean_win_turn_se=mwt_se,
                mean_win_turn_lo=mwt - 1.96 * mwt_se,
                mean_win_turn_hi=mwt + 1.96 * mwt_se,
                mana_t1_4=m14,
                mana_t1_4_se=0.05,
                mana_t1_4_per_turn=m14 / 4.0,
                n_t4=int(ng * 0.96),
                mana_t5_plus=m5,
                mana_t5_plus_per_turn=m5pt,
                mana_t5_plus_per_turn_se=0.04,
                n_t5=int(ng * 0.92),
                creatures_by_t4=ct4,
                creatures_by_t4_se=0.03,
                n_cre_t4=int(ng * 0.96),
            )
        )
    rows.sort(key=lambda r: (r["mean_win_turn"], -r["n_games"], r["key"]))
    return dict(
        version=AW.SUMMARY_VERSION,
        available=True,
        set_code=sc,
        fmt=fmt,
        reason="",
        note=AW.OBSERVED_NOTE,
        min_games=AW.MIN_GAMES,
        min_regime_games=AW.MIN_REGIME_GAMES,
        short_max_turns=AW.SHORT_MAX_TURNS,
        long_min_turns=AW.LONG_MIN_TURNS,
        n_games=tot_games,
        n_short=tot_short,
        n_long=tot_long,
        overall=dict(
            n_games=tot_games,
            n_short=tot_short,
            n_long=tot_long,
            mean_win_turn=9.0,
            mana_t1_4=6.4,
            mana_t5_plus=17.9,
            mana_t5_plus_per_turn=4.1,
            creatures_by_t4=1.78,
        ),
        rows=rows,
    )


def color_commitment(set_code: str, refresh: bool = False) -> dict:
    """Synthetic PremierDraft color commitment curve for fake_api (ECL and NOPK simulate no pick file)."""
    from sealed_lab import color_commitment as CC

    sc = set_code.upper()
    _guard(sc)
    if sc in ("ECL", "NOPK"):
        return dict(
            version=CC.COMMITMENT_VERSION,
            available=False,
            set_code=sc,
            reason=f"No PremierDraft pick file is registered for {sc}.",
            observed_note=CC.OBSERVED_NOTE,
            n_drafts=0,
            n_total_drafts=0,
            n_picks=0,
            picks_per_pack=0,
            curve=[],
            checkpoints=[],
            contrast=None,
            contrasts={},
        )

    ppp = 14
    n_picks = 42
    curve = []
    for i in range(n_picks):
        t = i + 1
        pack = i // ppp + 1
        pip_in = i % ppp + 1
        # Plausible PremierDraft profile: C(t) starts near 1.0, dips toward end of Pack 1, stabilizes ~0.78
        if t <= 2:
            c_mean = 1.0
        elif t <= 14:
            c_mean = 0.96 - 0.18 * ((t - 2) / 12.0)
        elif t <= 21:
            c_mean = 0.78 + 0.02 * ((t - 14) / 7.0)
        else:
            c_mean = 0.80 - 0.02 * ((t - 21) / 21.0)
        spread = 0.03 if t <= 3 else 0.075
        c_p25 = max(0.40, c_mean - spread)
        c_p50 = min(1.00, c_mean + 0.005)
        c_p75 = min(1.00, c_mean + spread)
        # Final-pair lock-in L(t) rises steadily from ~0.58 at P1p1 to ~0.78 at P3p14
        l_mean = min(c_mean, 0.56 + 0.22 * ((t - 1) / float(n_picks - 1)))
        l_p25 = max(0.0, l_mean - 0.12)
        l_p50 = l_mean
        l_p75 = min(1.0, l_mean + 0.10)
        curve.append(
            dict(
                pick=t,
                pack=pack,
                pick_in_pack=pip_in,
                label=f"P{pack}p{pip_in}",
                n_valid=12_400,
                c_mean=round(c_mean, 4),
                c_p25=round(c_p25, 4),
                c_p50=round(c_p50, 4),
                c_p75=round(c_p75, 4),
                l_mean=round(l_mean, 4),
                l_p25=round(l_p25, 4),
                l_p50=round(l_p50, 4),
                l_p75=round(l_p75, 4),
            )
        )
    checkpoints = [dict(curve[pk - 1]) for pk in (5, 8, 14, 21, 28, 42)]
    p1p8 = dict(
        available=True,
        checkpoint="P1p8",
        pick=8,
        n_drafts=12_400,
        n_games=64_200,
        n_commit_early=4_150,
        n_stay_open=4_120,
        cut_low=0.78,
        cut_high=0.90,
        mean_c_stay_open=0.71,
        mean_c_commit_early=0.95,
        raw_stay_open_wr=0.556,
        raw_commit_early_wr=0.548,
        raw_diff_pp=-0.8,
        commit_early_minus_stay_open_pp=-1.1,
        se_pp=0.45,
        ci95_lo=-1.1 - 1.96 * 0.45,
        ci95_hi=-1.1 + 1.96 * 0.45,
        z=-1.1 / 0.45,
        badge="likely",
        range="likely between -2.0 and -0.2 points",
        slope_pp_per_10pct=-0.45,
        slope_se_pp=0.18,
        slope_z=-2.5,
        slope_badge="likely",
        halves_pp=[-1.0, -1.2],
        replicated=True,
        verdict="stay open",
        skill_adjusted=True,
        quality_adjusted=True,
        week_adjusted=True,
    )
    p1p14 = dict(
        p1p8,
        checkpoint="P1p14",
        pick=14,
        cut_low=0.72,
        cut_high=0.83,
        commit_early_minus_stay_open_pp=-0.5,
        se_pp=0.46,
        ci95_lo=-0.5 - 1.96 * 0.46,
        ci95_hi=-0.5 + 1.96 * 0.46,
        z=-0.5 / 0.46,
        badge="weak",
        range="likely between -1.4 and +0.4 points",
        halves_pp=[-0.6, -0.4],
        replicated=True,
        verdict="no clear difference",
    )
    return dict(
        version=CC.COMMITMENT_VERSION,
        available=True,
        set_code=sc,
        reason="",
        observed_note=CC.OBSERVED_NOTE,
        n_drafts=12_400,
        n_total_drafts=12_415,
        n_picks=n_picks,
        picks_per_pack=ppp,
        n_pick_files=1,
        curve=curve,
        checkpoints=checkpoints,
        contrast=p1p8,
        contrasts={"P1p8": p1p8, "P1p14": p1p14},
    )


def draft_rank_picks(set_code: str, refresh: bool = False) -> dict:
    """Synthetic Diamond+ vs Bronze–Gold picking summary for fake_api (ECL and NOPK simulate no PremierDraft pick data)."""
    import math
    from sealed_lab import draft_rank_picks as DRP

    sc = set_code.upper()
    _guard(sc)
    if sc in ("ECL", "NOPK"):
        return dict(
            version=DRP.RANK_PICKS_VERSION,
            available=False,
            set_code=sc,
            reason=f"No PremierDraft pick file is available for {sc}.",
            disclaimer=DRP.DISCLAIMER,
            min_seen=DRP.MIN_SEEN,
            n_rows=0,
            n_drafts=dict(low=0, plat=0, dp=0),
            n_weeks=0,
            n_eligible_cards=0,
            n_replicated_more=0,
            n_replicated_less=0,
            half_corr=None,
            se_inflation=None,
            more_readily=[],
            less_readily=[],
            cards=[],
            group_summary={},
        )
    rng = random.Random(f"drp_{sc}")
    info = card_info(sc)
    rows = []
    for cid, d in _CARDS.items():
        if d["name"] in _BASICS.values():
            continue
        inf = info[cid]
        # Make synthetic Diamond+ tendencies: blue / noncreature / dual land skew positive, some big/flashy skew negative
        bias = 0.0
        if "U" in d["colors"] or (not d["is_creature"] and not d["is_land"]) or d["is_land"]:
            bias += 0.25
        elif d["mana_value"] >= 5 or inf["rarity"] == "rare":
            bias -= 0.25
        lor = bias + rng.gauss(0.0, 0.28)
        se = rng.uniform(0.045, 0.095)
        z = lor / se
        lor0 = lor + rng.gauss(0.0, se * 0.5)
        lor1 = lor + rng.gauss(0.0, se * 0.5)
        rep = bool(lor0 * lor1 > 0 and lor * lor0 > 0 and abs(lor) >= DRP.MIN_REPLICATED_LOG_OR and abs(z) >= DRP.MIN_REPLICATED_Z)
        seen_dp = rng.randint(650, 9500)
        seen_low = int(seen_dp * rng.uniform(2.1, 2.7))
        ata_low = round(rng.uniform(3.2, 10.5), 2)
        d_ata = round(-lor * 1.4, 2)
        ata_dp = round(max(1.0, min(14.0, ata_low + d_ata)), 2)
        rows.append(
            dict(
                name=d["name"],
                card_id=cid,
                rarity=inf["rarity"],
                colors=d["colors"],
                mana_value=float(d["mana_value"]),
                or_mh=round(math.exp(lor), 4),
                log_or=round(lor, 4),
                se=round(se, 4),
                se_naive=round(se / 1.05, 4),
                ci_lo=round(math.exp(lor - 1.96 * se), 4),
                ci_hi=round(math.exp(lor + 1.96 * se), 4),
                z=round(z, 3),
                log_or_h0=round(lor0, 4),
                log_or_h1=round(lor1, 4),
                replicated=rep,
                seen_low=seen_low,
                seen_dp=seen_dp,
                seen_low_strat=seen_low,
                seen_dp_strat=seen_dp,
                taken_low=int(seen_low * rng.uniform(0.12, 0.38)),
                taken_dp=int(seen_dp * rng.uniform(0.12, 0.38)),
                ata_low=ata_low,
                ata_dp=ata_dp,
                d_ata=round(ata_dp - ata_low, 2),
                d_ata_week_adj=round(ata_dp - ata_low, 2),
            )
        )
    rep_more = [r for r in rows if r["replicated"] and r["or_mh"] > 1.0]
    rep_less = [r for r in rows if r["replicated"] and r["or_mh"] < 1.0]
    more_readily = sorted(rep_more, key=lambda r: (-r["log_or"], -r["seen_dp"], r["name"]))[: DRP.TOP_N]
    less_readily = sorted(rep_less, key=lambda r: (r["log_or"], -r["seen_dp"], r["name"]))[: DRP.TOP_N]
    return dict(
        version=DRP.RANK_PICKS_VERSION,
        available=True,
        set_code=sc,
        reason="",
        disclaimer=DRP.DISCLAIMER,
        min_seen=DRP.MIN_SEEN,
        n_rows=1_820_000,
        n_drafts=dict(low=22_400, plat=19_100, dp=8_600),
        n_weeks=8,
        n_eligible_cards=len(rows),
        n_replicated_more=len(rep_more),
        n_replicated_less=len(rep_less),
        half_corr=0.86,
        se_inflation=1.05,
        more_readily=more_readily,
        less_readily=less_readily,
        cards=sorted(rows, key=lambda r: (-abs(r["log_or"]), r["name"])),
        group_summary=dict(
            card_types=dict(
                creature=dict(dp_share=0.531, low_share=0.556, diff_share=-0.025, se_share=0.002, n_cards=35, mean_log_or=-0.06, mean_or=0.942, ci_log_or=[-0.10, -0.02]),
                noncreature_spell=dict(dp_share=0.392, low_share=0.378, diff_share=0.014, se_share=0.002, n_cards=21, mean_log_or=0.08, mean_or=1.083, ci_log_or=[0.03, 0.13]),
                land=dict(dp_share=0.077, low_share=0.066, diff_share=0.011, se_share=0.001, n_cards=1, mean_log_or=0.19, mean_or=1.209, ci_log_or=[0.11, 0.27]),
            ),
            rarities={},
            colors=dict(
                early_picks=dict(
                    W=dict(dp=0.20, low=0.21, diff=-0.01, ci95=[-0.02, 0.0]),
                    U=dict(dp=0.24, low=0.20, diff=0.04, ci95=[0.03, 0.05]),
                    B=dict(dp=0.19, low=0.20, diff=-0.01, ci95=[-0.02, 0.0]),
                    R=dict(dp=0.18, low=0.19, diff=-0.01, ci95=[-0.02, 0.0]),
                    G=dict(dp=0.18, low=0.19, diff=-0.01, ci95=[-0.02, 0.0]),
                    colorless=dict(dp=0.05, low=0.05, diff=0.0, ci95=[-0.01, 0.01]),
                )
            ),
            highlights=[
                "Creatures vs non-creature spells: Diamond+ drafters take fewer creatures (53.1% vs 55.6% of picks, -2.5 pp) and more non-creature spells (+1.4 pp).",
                "Nonbasic lands: 7.7% of Diamond+ picks vs 6.6% of Bronze–Gold picks (+1.1 pp).",
                "Early-pick (P1p1–p5) blue share: 24.0% in Diamond+ vs 20.0% in Bronze–Gold (+4.0 pp, week-adjusted).",
            ],
        ),
    )


def draft_provisional_insights(set_code: str, refresh: bool = False) -> dict:
    """Synthetic provisional Draft insights for fake_api, supporting Stage 1 (`picks_only`) and Stage 2 (`provisional_model`)."""
    from sealed_lab import draft_provisional as DP

    sc = set_code.upper()
    _guard(sc)
    time.sleep(_delay())
    with _lock:
        fs = list(_files.get(sc, []))
        m = dict(_models[sc]) if sc in _models else None
    has_picks = any(f.kind == "draft" and f.event == "PremierDraft" for f in fs)
    if not has_picks:
        return dict(
            version=DP.INSIGHTS_VERSION,
            available=False,
            set_code=sc,
            mode="unavailable",
            values_available=False,
            provisional=bool(m and m.get("provisional")) or m is None,
            value_label="",
            banner="",
            reason=f"No PremierDraft pick file is available for {sc}.",
            built_at=(m or {}).get("built_at") or "",
            n_picks=0,
            n_drafts=0,
            n_cards=0,
            n_flagged_later=0,
            n_flagged_earlier=0,
            date_from="",
            date_to="",
            min_exposure=DP.MIN_EXPOSURE,
            min_takes=DP.MIN_TAKES,
            min_gap_pp=DP.MIN_GAP_PP,
            cards=[],
        )

    has_model = m is not None
    is_prov = (not has_model) or bool(m.get("provisional"))
    info = card_info(sc)
    rng = random.Random(f"prov_draft_{sc}")
    rows: list[dict] = []
    nonbasic = [(cid, d) for cid, d in _CARDS.items() if d["name"] not in _BASICS.values()]
    for idx, (cid, d) in enumerate(nonbasic):
        rar = info[cid]["rarity"]
        base_ata = {"rare": 2.4, "uncommon": 5.2, "common": 8.1}.get(rar, 7.5)
        ata = round(min(13.8, max(1.1, base_ata + rng.uniform(-1.5, 3.2))), 3)
        takes = rng.randint(650, 4200)
        seen = max(takes, int(takes / rng.uniform(0.18, 0.72)))
        tws = round(min(1.0, takes / seen), 4)
        tws_1_5 = round(min(1.0, max(0.02, tws + rng.uniform(-0.15, 0.2))), 4)
        tws_6_9 = round(min(1.0, max(0.02, tws + rng.uniform(-0.1, 0.15))), 4)
        tws_10_14 = round(min(1.0, max(0.02, tws + rng.uniform(-0.08, 0.12))), 4)
        n_opened = rng.randint(800, 3000)
        wheel = round(min(0.95, max(0.02, (ata - 1.0) / 14.0)), 4)
        n_wheeled = int(round(n_opened * wheel))
        if has_model:
            exp_pp = round(max(-1.0, 2.2 - 0.25 * ata), 3)
            if idx in (2, 7, 14):
                resid = round(1.3 + 0.15 * (idx % 3), 3)
                flag = "later"
            elif idx in (4, 11, 18):
                resid = round(-1.2 - 0.15 * (idx % 3), 3)
                flag = "earlier"
            else:
                resid = round(rng.uniform(-0.35, 0.35), 3)
                flag = ""
            val_pp = round(exp_pp + resid, 3)
            se_pp = 0.28
            ci_lo = round(resid - 1.96 * se_pp, 3)
            ci_hi = round(resid + 1.96 * se_pp, 3)
            expo = 6500.0
        else:
            val_pp = se_pp = expo = exp_pp = resid = ci_lo = ci_hi = None
            flag = ""
        rows.append(
            dict(
                name=d["name"],
                rarity=rar,
                colors=d["colors"],
                mana_value=float(d["mana_value"]),
                takes=takes,
                seen=seen,
                ata=ata,
                tws=tws,
                tws_p1_5=tws_1_5,
                tws_p6_9=tws_6_9,
                tws_p10_14=tws_10_14,
                wheel_prob=wheel,
                n_opened=n_opened,
                n_wheeled=n_wheeled,
                value_pp=val_pp,
                se_pp=se_pp,
                exposure=expo,
                expected_pp=exp_pp,
                resid_pp=resid,
                gap_ci_lo=ci_lo,
                gap_ci_hi=ci_hi,
                pick_flag=flag,
            )
        )
    rows.sort(key=lambda r: (r["ata"], r["name"]))
    mode = "picks_only" if not has_model else ("provisional_model" if is_prov else "full_model")
    banner = (
        DP.BANNER_PICKS_ONLY if not has_model
        else (DP.BANNER_PROVISIONAL_MODEL if is_prov else DP.BANNER_FULL_MODEL)
    )
    return dict(
        version=DP.INSIGHTS_VERSION,
        available=True,
        set_code=sc,
        mode=mode,
        values_available=has_model,
        provisional=is_prov,
        value_label=("Provisional values" if (has_model and is_prov) else ("Model values" if has_model else "")),
        banner=banner,
        reason="",
        built_at=(m or {}).get("built_at") or "",
        n_picks=sum(r["takes"] for r in rows),
        n_drafts=12_400,
        n_cards=len(rows),
        n_flagged_later=sum(1 for r in rows if r["pick_flag"] == "later"),
        n_flagged_earlier=sum(1 for r in rows if r["pick_flag"] == "earlier"),
        date_from="2026-11-10",
        date_to="2026-11-26",
        min_exposure=DP.MIN_EXPOSURE,
        min_takes=DP.MIN_TAKES,
        min_gap_pp=DP.MIN_GAP_PP,
        cards=rows,
    )


def draft_stats(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Synthetic descriptive PremierDraft pick statistics + model card values (unavailable for ECL or sets without pick files)."""
    from sealed_lab import draft_stats as D

    sc = set_code.upper()
    _guard(sc)
    if fmt not in D.FORMATS:
        raise ValueError(f"format must be one of {D.FORMATS}")
    time.sleep(_delay())
    with _lock:
        sfiles = list(_files.get(sc, []))
        has_pick_file = any(f.kind == "draft" and f.event == "PremierDraft" for f in sfiles)
        m = _models.get(sc)
    if sc == "ECL" or (sc in _files and not has_pick_file):
        return dict(
            version=D.DRAFT_STATS_VERSION,
            available=False,
            set_code=sc,
            fmt=fmt,
            value_fmt=None,
            available_formats=[],
            provisional=False,
            sleepers_source="none",
            reason=f"No PremierDraft pick data is available for {sc}.",
            n_picks=0,
            n_drafts=0,
            date_from="",
            date_to="",
            n_cards=0,
            n_later=0,
            n_earlier=0,
            cards=[],
        )

    rng = random.Random(f"draft_stats_{sc}")
    info = card_info(sc)
    avail_fmts = list(m["formats"]) if m else ["bo1", "bo3"]
    val_fmt = fmt if fmt in avail_fmts else (avail_fmts[0] if avail_fmts else None)
    cards = []
    n_later = 0
    n_earlier = 0
    nonbasics = [(cid, d) for cid, d in _CARDS.items() if d["name"] not in _BASICS.values()]
    for idx, (cid, d) in enumerate(nonbasics):
        ci = info[cid]
        base_v = _beta(cid) * D.PP
        v_pp = round(base_v + (0.25 if val_fmt == "bo3" and cid % 2 == 0 else (-0.2 if val_fmt == "bo3" else 0.0)), 4)
        se_pp = round(rng.uniform(0.28, 0.55), 4)
        expo = round(rng.uniform(3000.0, 22000.0), 1)
        # Correlate ATA inversely with value, then plant clear sleepers ("later") and overdrafted ("earlier") cards
        ata = max(1.2, min(13.2, 6.8 - 1.1 * base_v + rng.gauss(0.0, 1.3)))
        pick_flag = ""
        expected_pp = round(max(-3.0, min(4.0, (7.0 - ata) * 0.45)), 4)
        if idx in (1, 7, 15):
            ata = round(rng.uniform(7.5, 10.5), 4)
            v_pp = round(2.3 + 0.3 * (idx % 3) + (0.15 if val_fmt == "bo3" else 0.0), 4)
            expected_pp = round(-0.5, 4)
            pick_flag = "later"
        elif idx in (2, 11, 19):
            ata = round(rng.uniform(2.0, 4.2), 4)
            v_pp = round(-1.8 - 0.25 * (idx % 3) - (0.15 if val_fmt == "bo3" else 0.0), 4)
            expected_pp = round(1.1, 4)
            pick_flag = "earlier"
        resid_pp = round(v_pp - expected_pp, 4)
        z = round(resid_pp / max(se_pp, 0.2), 4)
        if pick_flag == "later":
            n_later += 1
        elif pick_flag == "earlier":
            n_earlier += 1
        ata = round(ata, 4)
        n_opened = rng.randint(450, 2800)
        wheel_prob = max(0.01, min(0.95, (ata - 1.5) / 11.5 + rng.gauss(0.0, 0.05)))
        n_wheeled = min(n_opened, max(0, int(round(n_opened * wheel_prob))))
        wheel_prob = round(n_wheeled / n_opened, 4)
        comeback = [wheel_prob] + [
            round(max(0.004, min(0.996, wheel_prob * (0.90 ** k) + (0.04 if ata > 9.0 else 0.0) * k)), 4)
            for k in range(1, 6)
        ]
        s1 = rng.randint(600, 3500)
        t1 = min(s1, max(1, int(round(s1 * max(0.03, min(0.95, (10.0 - ata) / 11.0))))))
        s2 = rng.randint(500, 3000)
        t2 = min(s2, max(1, int(round(s2 * max(0.05, min(0.90, (12.0 - ata) / 12.0))))))
        s3 = rng.randint(250, 2000)
        t3 = min(s3, max(1, int(round(s3 * max(0.08, min(0.85, (14.5 - ata) / 13.0))))))
        takes = t1 + t2 + t3
        seen = s1 + s2 + s3
        cards.append(
            dict(
                card_id=cid,
                name=d["name"],
                colors=d["colors"],
                rarity=ci["rarity"],
                mana_value=float(d["mana_value"]),
                is_land=bool(d["is_land"]),
                is_creature=bool(d["is_creature"]),
                types=ci["types"],
                takes=takes,
                seen=seen,
                ata=ata,
                tws=round(takes / seen, 4),
                takes_p1_5=t1,
                seen_p1_5=s1,
                tws_p1_5=round(t1 / s1, 4),
                takes_p6_9=t2,
                seen_p6_9=s2,
                tws_p6_9=round(t2 / s2, 4),
                takes_p10_14=t3,
                seen_p10_14=s3,
                tws_p10_14=round(t3 / s3, 4),
                n_opened=n_opened,
                n_wheeled=n_wheeled,
                wheel_prob=wheel_prob,
                comeback=comeback,
                value_pp=v_pp,
                se_pp=se_pp,
                exposure=expo,
                expected_pp=expected_pp,
                resid_pp=resid_pp,
                z=z,
                pick_flag=pick_flag,
            )
        )
    return dict(
        version=D.DRAFT_STATS_VERSION,
        available=True,
        set_code=sc,
        fmt=fmt,
        value_fmt=val_fmt,
        available_formats=avail_fmts,
        provisional=bool(m and m.get("provisional")),
        sleepers_source="isotonic",
        reason="",
        n_picks=672_000,
        n_drafts=16_000,
        date_from="2026-09-15",
        date_to="2026-10-19",
        n_cards=len(cards),
        n_later=n_later,
        n_earlier=n_earlier,
        cards=cards,
    )


def set_report(set_code: str, fmt: str = "bo3", refresh: bool = False, progress=None, cancel=None) -> dict:
    """A plausible synthetic Set report (the real one is `sealed_lab.report.compute_report`; the card lists use its own builder)."""
    import polars as pl

    from sealed_lab import report as R

    _guard(set_code)
    _need_format(set_code, fmt)
    time.sleep(_delay())
    if progress:
        progress(0.5, "Color pairs (adjusted for pilot skill)")
    rng = random.Random(f"report{fmt}")
    n_decks, n_games = (15_300, 61_000) if fmt == "bo1" else (2_900, 7_500)
    pair_keys = ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG"]
    pair_shares = [rng.uniform(0.04, 0.09) for _ in pair_keys]
    tri_share_tot, mono_share = 0.33, 0.01
    tot = sum(pair_shares) + tri_share_tot + mono_share
    rows = []
    for k, sh in zip(pair_keys, pair_shares):
        nd = int(n_decks * sh / tot)
        eff, se = rng.gauss(0.0, 1.2), rng.uniform(0.5, 1.0) * (1.0 if fmt == "bo1" else 2.2)
        z = eff / se
        rows.append(dict(key=k, kind="pair", label=R.group_label(k), colors=k, share=nd / n_decks, n_decks=nd, n_games=nd * 4,
                         splash_share=rng.uniform(0.2, 0.7), effect_pp=eff, se_pp=se, z=z, badge=R.badge_of(z), range=R.range_text(eff, se),
                         hidden=nd < R.MIN_PAIR_DECKS))
    # Preserve rng sequence for downstream _fake_archetypes / _fake_details while splitting the 33% 3+c share into named triads + other.
    _tri_eff, _tri_se, _tri_sp = rng.gauss(0.0, 1.2), rng.uniform(0.5, 1.0) * (1.0 if fmt == "bo1" else 2.2), rng.uniform(0.2, 0.7)
    nd_mono = int(n_decks * mono_share / tot)
    eff_m, se_m = rng.gauss(0.0, 1.2), rng.uniform(0.5, 1.0) * (1.0 if fmt == "bo1" else 2.2) * 7.0
    z_m = eff_m / se_m
    sp_m = rng.uniform(0.2, 0.7)
    tri_rng = random.Random(f"report_tri_{fmt}")
    tri_specs = [("URG", 0.30, 1.15), ("UBG", 0.25, -0.45), ("WBG", 0.18, 0.60), ("WUR", 0.14, -1.25), ("WBR", 0.10, 0.20), ("other", 0.03, -0.80)]
    tri_rows = []
    for tk, frac, eff_t in tri_specs:
        nd = max(1, int(n_decks * (tri_share_tot * frac) / tot))
        se_t = tri_rng.uniform(0.55, 0.95) * (1.0 if fmt == "bo1" else 2.1)
        z_t = eff_t / se_t
        tr = dict(key=tk, kind="triad" if len(tk) == 3 else "other", label=R.group_label(tk), colors=tk if len(tk) == 3 else "",
                  share=nd / n_decks, n_decks=nd, n_games=nd * 4, splash_share=tri_rng.uniform(0.05, 0.25),
                  effect_pp=eff_t, se_pp=se_t, z=z_t, badge=R.badge_of(z_t), range=R.range_text(eff_t, se_t),
                  hidden=nd < R.MIN_PAIR_DECKS)
        rows.append(tr)
        if len(tk) == 3:
            tri_rows.append(tr)
    tri_rows.sort(key=lambda r: (-r["n_games"], -r["n_decks"], r["key"]))
    rows.append(dict(key="mono", kind="mono", label=R.group_label("mono"), colors="", share=nd_mono / n_decks, n_decks=nd_mono, n_games=nd_mono * 4,
                     splash_share=sp_m, effect_pp=eff_m, se_pp=se_m, z=z_m, badge=R.badge_of(z_m), range=R.range_text(eff_m, se_m),
                     hidden=nd_mono < R.MIN_PAIR_DECKS))
    spl = dict(share=0.42, n_decks=int(n_decks * 0.42), effect_pp=-1.0, se_pp=0.4, z=-2.5, badge="likely", range=R.range_text(-1.0, 0.4))
    se_scale = 1.0 if fmt == "bo1" else 2.0
    sf_two_nd = int(n_decks * 0.48)
    sf_two_sp_nd = int(n_decks * 0.26)
    sf_tri_fix_nd = int(n_decks * 0.21)
    sf_fix_nd = sf_two_sp_nd + sf_tri_fix_nd
    sf_unfix_nd = int(n_decks * 0.03)
    sf_four_nd = max(1, n_decks - sf_two_nd - sf_fix_nd - sf_unfix_nd)
    sf_rows = [
        dict(key="two_color", label=R.SPLASH_FIXED_LABELS["two_color"], share=sf_two_nd / n_decks, n_decks=sf_two_nd, n_games=sf_two_nd * 4,
             mean_fixers=1.4, effect_pp=0.45, se_pp=0.22 * se_scale, z=0.45 / (0.22 * se_scale),
             badge=R.badge_of(0.45 / (0.22 * se_scale)), range=R.range_text(0.45, 0.22 * se_scale), hidden=sf_two_nd < R.MIN_PAIR_DECKS),
        dict(key="splash_fixed", label=R.SPLASH_FIXED_LABELS["splash_fixed"], share=sf_fix_nd / n_decks, n_decks=sf_fix_nd, n_games=sf_fix_nd * 4,
             mean_fixers=3.2, n_two_plus_splash=sf_two_sp_nd, n_tri_fixed=sf_tri_fix_nd,
             effect_pp=-0.25, se_pp=0.20 * se_scale, z=-0.25 / (0.20 * se_scale),
             badge=R.badge_of(-0.25 / (0.20 * se_scale)), range=R.range_text(-0.25, 0.20 * se_scale), hidden=sf_fix_nd < R.MIN_PAIR_DECKS),
        dict(key="unfixed_tri", label=R.SPLASH_FIXED_LABELS["unfixed_tri"], share=sf_unfix_nd / n_decks, n_decks=sf_unfix_nd, n_games=sf_unfix_nd * 4,
             mean_fixers=0.0, effect_pp=-2.8, se_pp=0.95 * se_scale, z=-2.8 / (0.95 * se_scale),
             badge=R.badge_of(-2.8 / (0.95 * se_scale)), range=R.range_text(-2.8, 0.95 * se_scale), hidden=sf_unfix_nd < R.MIN_PAIR_DECKS),
        dict(key="four_plus", label=R.SPLASH_FIXED_LABELS["four_plus"], share=sf_four_nd / n_decks, n_decks=sf_four_nd, n_games=sf_four_nd * 4,
             mean_fixers=4.6, effect_pp=-0.9, se_pp=1.1 * se_scale, z=-0.9 / (1.1 * se_scale),
             badge=R.badge_of(-0.9 / (1.1 * se_scale)), range=R.range_text(-0.9, 1.1 * se_scale), hidden=sf_four_nd < R.MIN_PAIR_DECKS),
    ]
    splash_fixed = dict(n_decks=n_decks, n_games=n_games, min_decks=R.MIN_PAIR_DECKS, rows=sf_rows,
                        summary=sf_rows[1], text=R.splash_fixed_text(sf_rows), note=R.BUILDER_USES["pairs"])
    pairs = dict(n_decks=n_decks, n_games=n_games, min_decks=R.MIN_PAIR_DECKS, rows=rows, triads=tri_rows, splash=spl, splash_fixed=splash_fixed)
    pairs["text"] = R.pairs_text(pairs)
    triads_sec = dict(rows=tri_rows, other=next((r for r in rows if r["key"] == "other"), None),
                      min_decks=R.MIN_PAIR_DECKS, min_games=R.MIN_TRIAD_GAMES, splash_fixed=splash_fixed, note=R.BUILDER_USES["pairs"])
    rar = {"common": 0.0, "uncommon": 0.0, "rare": 0.0}
    tab = []
    for i, d in _CARDS.items():
        if d["name"] in _BASICS.values():
            continue
        r = random.Random(f"rep{i}")
        info = card_info(set_code)[i]
        pr = min(max(r.gauss(0.6 if info["rarity"] != "common" else 0.5, 0.25), 0.02), 0.99)
        nse = 320 + 5 * i if d["colors"] else 0
        nsp = int(nse * min(0.35, max(0.01, 0.04 + (0.14 if info["rarity"] == "rare" else 0.02)))) if nse else 0
        tab.append(dict(card_id=i, name=d["name"], rarity=info["rarity"], colors=d["colors"], is_land=d["is_land"], is_basic=False,
                        beta=_beta(i) * 1.6 - 0.02 * pr, se=0.012, exposure=300.0 if i % 11 == 0 else 4000.0, n_elig=900 + 10 * i,
                        n_played=int(pr * (900 + 10 * i)), copies=int(pr * (900 + 10 * i) * 1.1),
                        n_splash_elig=nse, n_splashed=nsp,
                        beta_o=_beta(i) * 1.6 - 0.02 * pr + (0.05 if i % 17 == 0 else 0.0), se_o=0.012, exposure_o=300.0 if i % 13 == 0 else 3000.0,
                        copies_o=int(pr * (900 + 10 * i) * 1.1)))
    for row in [t for t in tab if t["rarity"] == "rare"][:2]:                  # a trap rare for the GUI: played almost always, clearly negative
        row.update(beta=-0.09, se=0.012, exposure=4000.0, n_elig=1500, n_played=1450, copies=1500)
    cards = R.build_card_lists(pl.DataFrame(tab), fmt, keep_rows=True)
    card_rows = cards.pop("_rows", [])
    glance = dict(n_games=n_games, n_decks=n_decks, n_drafts=n_decks // 3, n_pools=n_decks // 3, median_turns=10.0, mulligan_rate=0.10,
                  play_n_games=n_games, on_play=dict(wr_play=0.585, wr_draw=0.549, diff_pp=3.6, se_pp=0.5, z=7.2, badge="strong",
                                                     range=R.range_text(3.6, 0.5)))
    glance["text"] = R.glance_text(glance, fmt)
    stamp = f"fake|{fmt}"
    arch, shape = _fake_archetypes(set_code, fmt, rows, card_rows, rng)
    extra = _fake_details(fmt, rows, cards, card_rows, shape, rng, n_games, n_decks)
    return dict(extra, version=R.REPORT_VERSION, set_code=set_code.upper(), fmt=fmt, built_at="2026-10-20 18:42", stamp=stamp, computed_at="", notes=dict(R.BUILDER_USES),
                glance=glance, pairs=pairs, triads=triads_sec, cards=cards, archetypes=arch, shape=shape, seconds=0.1, cached=False)


def _fake_details(fmt: str, pair_rows: list[dict], cards: dict, card_rows: list[dict], shape: dict, rng: random.Random, n_games: int, n_decks: int) -> dict:
    """Synthetic "More detail" sections (pair details, shape details, evolution, Bo1-vs-Bo3, data notes) in the real report's format."""
    from sealed_lab import report as R

    def eff(e: float, se: float) -> dict:
        z = e / se
        return dict(effect_pp=e, se_pp=se, z=z, badge=R.badge_of(z), range=R.range_text(e, se))

    pairs = [r for r in pair_rows if len(r["key"]) == 2 and not r["hidden"]]
    rows = []
    for r in sorted(pairs, key=lambda r: -r["effect_pp"]):
        d3 = rng.uniform(-1, 6)
        op = dict(wr_play=0.55 + d3 / 200, wr_draw=0.55 - d3 / 200, diff_pp=d3, se_pp=1.2, z=d3 / 1.2, badge=R.badge_of(d3 / 1.2), range=R.range_text(d3, 1.2))
        spl = [dict(color=c, label=R.COLOR_NAMES[c], n_decks=80 + 20 * j, share=0.05, **eff(rng.uniform(-3, 3), 1.4))
               for j, c in enumerate(c for c in R.COLORS if c not in r["key"][:2])][:3]
        d = dict(key=r["key"], label=r["label"], colors=r["key"], n_decks=r["n_decks"], n_games=r["n_games"], median_turns=9.0 + rng.random(),
                 mulligan_rate=0.09 + rng.random() * 0.03, on_play=op, splash=spl)
        rows.append(d)
    pair_details = dict(rows=rows, min_splash_decks=60, typical_turns=9.5, typical_mulligan=0.1,
                        note="Observed only: the builder does not use these figures.  Play / draw uses first games only and is adjusted for skill; game length and mulligan rate are plain figures.")
    lands = [dict(key="L16", label="16 or fewer lands", n_decks=900, share=0.1, hidden=False, **eff(0.4, 0.6)),
             dict(key="L17", label="17 lands", n_decks=int(n_decks * 0.85), share=0.85, hidden=False, **eff(-0.05, 0.1)),
             dict(key="L18", label="18 or more lands", n_decks=60, share=0.01, hidden=True, effect_pp=None, se_pp=None, z=None, badge="weak", range="")]
    cre = [dict(key="C1", label="13 or fewer creatures", n_decks=4000, share=0.4, hidden=False, **eff(0.3, 0.3)),
           dict(key="C2", label="14-15 creatures", n_decks=4000, share=0.4, hidden=False, **eff(0.2, 0.3)),
           dict(key="C3", label="16 or more creatures", n_decks=2000, share=0.2, hidden=False, **eff(-1.0, 0.4))]
    shape["details"] = dict(min_band_decks=100, note="For reference: the builder handles curve and land count through the model, these figures are not used by it.",
                            lands=lands, creatures=cre,
                            text=["Win rate does not clearly depend on the land count once pilot skill is taken into account.",
                                  "Decks with 16 or more creatures (20% of decks): -1.0 points of win rate against an average deck (likely)."])
    th = [dict(name="early", n_drafts=900, n_games=n_games // 3, **{"from": "2026-06-23", "to": "2026-06-25"}),
          dict(name="middle", n_drafts=900, n_games=n_games // 3, **{"from": "2026-06-25", "to": "2026-07-01"}),
          dict(name="late", n_drafts=900, n_games=n_games // 3, **{"from": "2026-07-01", "to": "2026-07-21"})]
    evp = []
    for i, r in enumerate(sorted(pairs, key=lambda r: r["key"])):
        e0, ch = rng.uniform(-2, 2), (3.4 if i == 0 else -3.4 if i == 1 else rng.uniform(-1, 1))
        v = "better" if i == 0 else "worse" if i == 1 else "stable"
        evp.append(dict(key=r["key"], label=r["label"], colors=r["key"], effect=[e0, e0 + ch / 2, e0 + ch], se=[1.0, 1.0, 1.0], n_decks=[300, 300, 300],
                        change=ch, change_se=1.4, change_z=ch / 1.4, change_badge=R.badge_of(ch / 1.4), halves=[ch * 0.8, ch * 1.2], replicated=True,
                        verdict=v, range=R.range_text(ch, 1.4)))
    evp.sort(key=lambda p: (p["verdict"] == "stable", -abs(p["change"])))
    named = [c for c in card_rows if c["badge"] != "weak"] or card_rows

    def evc(c: dict, up: bool) -> dict:
        ch = 22.0 if up else -18.0
        return dict(card_id=c["card_id"], name=c["name"], group=c["group"], rarity=c["rarity"], pr_early=0.4 if up else 0.7, pr_middle=0.5, pr_late=0.4 + ch / 100 if up else 0.52,
                    change_pp=ch, se_pp=4.0, z=ch / 4.0, badge="strong", halves_pp=[ch * 0.9, ch * 1.1], n_early=400, n_late=400, value_pp=c["value_pp"],
                    value_badge=c["badge"], learned=(up == (c["value_pp"] > 0)) if c["badge"] != "weak" else None, range="likely between +12 and +32 points of decks")

    cs = dict(up=[evc(c, True) for c in named[:3]], down=[evc(c, False) for c in named[3:6]], n_up=3, n_down=3, n_learned=3, n_against=2, min_elig=100, min_change=0.05)
    evolution = dict(n_drafts=2700, thirds=th, pairs=evp, min_elig=100, cards=cs, note="Observed only: the builder does not use these figures.")
    from sealed_lab import report_detail as D

    evolution["text"] = D.evolution_text(evolution)
    cmp_rows = []
    for r in pairs:
        b1, b3 = r["effect_pp"], r["effect_pp"] + rng.uniform(-2, 2)
        cmp_rows.append(dict(key=r["key"], label=r["label"], colors=r["key"], bo1=b1, bo1_se=0.8, bo1_badge=r["badge"], bo3=b3, bo3_se=1.5, bo3_badge="weak",
                             **{"diff_" + k: v for k, v in eff(b3 - b1, 1.7).items()}))
    cmp_rows.sort(key=lambda r: -abs(r["diff_z"]))
    compare = dict(pairs=cmp_rows, text=["No color pair clearly does better in one format than in the other."], cards=cards.get("compare_cards", []))
    notes = dict(n_games=n_games, n_decks=n_decks, n_drafts=n_decks // 3, date_from="2026-06-23", date_to="2026-07-21", min_eligible=150, min_exposure=500,
                 thin_exposure=2000, min_pair_decks=40, min_splash_decks=60, min_band_decks=100)
    for d in rows:
        d["text"] = D.pair_text(d, 9.5, 0.1)
    return dict(pair_details=pair_details, evolution=evolution, compare=compare, data_notes=notes)


FAKE_WRITTEN_OUTDATED = False          # tests flip this to see the "outdated" banner
FAKE_WRITTEN_NONE = False              # tests flip this to see a set without a written report
_FAKE_WRITTEN_FACTS = dict(
    set="TST", stamps={"bo1": "fake|bo1"},
    facts={"PLAY.bo1": dict(id="PLAY.bo1", fmt="bo1", text="playing first wins 3.6 points more often (range +2.6 to +4.6)", nums=[3.6, 2.6, 4.6], badge="strong"),
           "PAIR.bo1.WU": dict(id="PAIR.bo1.WU", fmt="bo1", text="White-Blue: +2.2 points (range +0.9 to +3.5)", nums=[2.2, 0.9, 3.5], badge="likely")},
    noclear={"PAIR.bo1.rest": dict(id="PAIR.bo1.rest", fmt="bo1", text="the other pairs: no clear difference")})
for _id, _fmt, _text, _nums, _badge in (        # facts of the other sections (a click on their sentences jumps there)
        ("GLANCE.bo3", "bo3", "typical game 9 turns", [9], "descriptive"),
        ("CARD.bo3.tide_ghoul", "bo3", "Tide Ghoul (blue) overrated common, -0.8 points per copy (range -1.3 to -0.3)", [0.8], "strong"),
        ("CARD.bo1.dawn_knight", "bo1", "Dawn Knight (white) top common, +0.6 points per copy (range +0.2 to +1.0)", [0.6], "likely"),
        ("SPEC.bo1.UB", "bo1", "UB: the lower-curve end beats the higher-curve end by 1.4 points (range +0.5 to +2.3)", [1.4], "likely"),
        ("SHAPEDET.bo3.lands.L17", "bo3", "decks with 17 lands +0.9 points against an average deck (range +0.3 to +1.5)", [17, 0.9], "likely"),
        ("EVOL.bo3.PAIR.WU", "bo3", "White-Blue decks got better over the format by 1.9 points (range +0.8 to +3.0)", [1.9], "likely"),
        ("BUILDER.bo1.lands", "bo1", "builder plays 16.4 lands on average, players with the same pools 16.9 (0.5 fewer; 400 pools)", [16.4, 16.9, 0.5, 400], "likely")):
    _FAKE_WRITTEN_FACTS["facts"][_id] = dict(id=_id, fmt=_fmt, text=_text, nums=_nums, badge=_badge)
FAKE_WRITTEN_TEXT = """## Headlines

- In Best of 1, playing first wins about 3.6 points more often than playing second.<!--F:PLAY.bo1-->
- White-Blue is the best pair, at +2.2 points against an average deck.<!--F:PAIR.bo1.WU-->
- For the other pairs there is no clear difference from an average deck.<!--F:PAIR.bo1.rest-->

## The cards

- In Best of 3, Tide Ghoul is overrated: players love it, but it loses 0.8 points per copy.<!--F:CARD.bo3.tide_ghoul-->
- In Best of 1, Dawn Knight is a top common, at +0.6 points per copy.<!--F:CARD.bo1.dawn_knight-->

## The decks

- Blue-Black decks range from a lower-curve end to a higher-curve end, and the lower-curve end beats the other by 1.4 points.<!--F:SPEC.bo1.UB-->
- In Best of 3, decks with 17 lands did 0.9 points better than an average deck.<!--F:SHAPEDET.bo3.lands.L17-->
- White-Blue decks got better over the format, by 1.9 points in Best of 3.<!--F:EVOL.bo3.PAIR.WU-->
- The builder plays 0.5 fewer lands than players with the same pools in Best of 1.<!--F:BUILDER.bo1.lands-->
- The typical game lasts 9 turns in Best of 3.<!--F:GLANCE.bo3-->

## How to build

Count your lands and keep the curve low; *this paragraph* has no numbers, so it needs no tag.
"""


def synthetic_facts(code: str, claims=(), noclear=(), formats=("bo1", "bo3"), mulligan=(10.0, 21.0), turns=(8.0, 9.0)) -> dict:
    """Per-set facts (the structure of `report_facts.facts_from_reports`, only the fields `sealed_lab.cross_set` reads) for tests and the fake backend.
    claims: (id, badge, value[, extra dict]) - kind "card_trap" for ids starting CARD; noclear: ids.  A GLANCE fact per format is added."""
    facts: dict = {}
    for fmt, mu, tu in zip(formats, mulligan, turns):
        fid = f"GLANCE.{fmt}"
        facts[fid] = dict(id=fid, fmt=fmt, kind="glance", text="glance", nums=[mu, tu], badge="descriptive", builder_uses="observed", mulligan_pct=mu, median_turns=tu)
    for c in claims:
        fid, badge, value, extra = (tuple(c) + ({},))[:4]
        kind = "card_trap" if fid.startswith("CARD") else "claim"
        facts[fid] = dict(id=fid, fmt=fid.split(".")[1], kind=kind, text=f"{fid} {value:+}", nums=[value], badge=badge, builder_uses="observed", value=value, **extra)
    return dict(version=2, report_version=7, set=code, formats=list(formats), stamps={f: f"{code}|{f}" for f in formats}, builder_available=True,
                facts=facts, noclear={i: dict(id=i, fmt=i.split(".")[1], text=i) for i in noclear})


def fake_cross_per_set() -> dict[str, dict]:
    """Three small sets with a pattern (playing first, Bo1), a mixed result (splash, Bo1), a rare one (Bo3 play) and a few more."""
    spec = lambda w, o: dict(ends=dict(a="x", b="y", winner="x", winner_avg_mv=w, other_avg_mv=o))
    return {
        "AAA": synthetic_facts("AAA", [("PLAY.bo1", "strong", 5.0), ("PLAY.bo3", "likely", 3.0), ("SPLASH.bo1", "strong", -1.5), ("PAIR.bo1.WU", "likely", 2.0),
                                        ("PAIR.bo1.UB", "likely", -2.5), ("SPEC.bo1.WU", "likely", 2.7, spec(2.8, 3.1)),
                                        ("CARD.bo1.big_dragon", "strong", -1.0, dict(name="Big Dragon")), ("BUILDER.bo1.lands", "likely", -0.6)],
                                ["SPLASH.bo3", "PAIR.bo3.WU", "PAIR.bo3.UB", "BUILDER.bo3.lands", "BUILDERCHECK.bo1", "SHAPEDET.bo1.lands"]),
        "BBB": synthetic_facts("BBB", [("PLAY.bo1", "likely", 4.0), ("SPLASH.bo1", "likely", 1.0), ("PAIR.bo1.WU", "strong", 2.5), ("PAIR.bo1.UB", "likely", -3.0),
                                        ("SPEC.bo1.WU", "likely", 3.5, spec(3.4, 3.0)), ("CARD.bo1.odd_elf", "likely", -0.8, dict(name="Odd Elf")),
                                        ("BUILDER.bo1.lands", "likely", -0.4), ("SHAPEDET.bo1.lands.L16", "likely", 1.0)],
                                ["PLAY.bo3", "SPLASH.bo3", "PAIR.bo3.WU", "PAIR.bo3.UB", "BUILDER.bo3.lands", "BUILDERCHECK.bo1"]),
        "CCC": synthetic_facts("CCC", [("PLAY.bo1", "strong", 6.0), ("PAIR.bo1.WU", "likely", 1.8), ("PAIR.bo1.UB", "strong", -1.5), ("CARD.bo3.old_wall", "likely", -0.7, dict(name="Old Wall")),
                                        ("BUILDER.bo1.lands", "likely", -0.9), ("PAIR.bo3.UB", "weak", -1.0), ("SPLASH.bo1", "weak", 0.2)],
                                ["PLAY.bo3", "SPLASH.bo3", "PAIR.bo3.WU", "BUILDER.bo3.lands", "BUILDERCHECK.bo1"], mulligan=(12.0, 23.0), turns=(9.0, 9.0)),
    }


FAKE_CROSS_TEXT = """## Headlines

- In Best of 1, playing first did better in a clear way in 3 of 3 sets, a pattern.<!--F:XSET.bo1.PLAY-->
- White-Blue decks were clearly above an average deck in 3 of 3 Best of 1 sets, a pattern.<!--F:XSET.bo1.PAIR.WU-->
- Splashing gave mixed results in Best of 1.<!--F:XSET.bo1.SPLASH-->
- In Best of 3 there is no clear pattern for playing first.<!--F:XSET.bo3.PLAY-->
"""


def written_report(set_code: str | None = None) -> dict:
    """A short sample written report for TST and for "ALL" (the real ones are stored under <app home>/written_reports)."""
    out: dict = dict(text=None, meta=None, outdated=False, available=[] if FAKE_WRITTEN_NONE else ["ALL", "TST"])
    if set_code and set_code.upper() == "TST" and not FAKE_WRITTEN_NONE:
        out.update(text=FAKE_WRITTEN_TEXT, meta=dict(set="TST", stamp=dict(_FAKE_WRITTEN_FACTS["stamps"]), written_at="2026-10-21T09:00:00+00:00",
                                                    facts=_FAKE_WRITTEN_FACTS), outdated=FAKE_WRITTEN_OUTDATED)
    if set_code and set_code.upper() == "ALL" and not FAKE_WRITTEN_NONE:
        from sealed_lab import cross_set as X

        facts = X.cross_from_facts(fake_cross_per_set())["facts"]
        out.update(text=FAKE_CROSS_TEXT, meta=dict(set="ALL", stamp=dict(facts["stamps"]), written_at="2026-10-21T09:00:00+00:00", facts=facts),
                   outdated=FAKE_WRITTEN_OUTDATED)
    return out


def cross_set(sets=None, refresh: bool = False, progress=None) -> dict:
    """The cross-set lessons of the three synthetic sets (the real one is `sealed_lab.cross_set.build_cross`)."""
    from sealed_lab import cross_set as X

    time.sleep(_delay())
    if progress:
        progress(0.5, "Facts of the sets")
    return X.cross_from_facts(fake_cross_per_set())


def cheat_sheet(set_code: str, fmt: str = "bo3") -> str:
    """The one-page cheat sheet of the fake set (same assembly as the real api)."""
    from sealed_lab import cheatsheet

    _guard(set_code)
    _need_format(set_code, fmt)
    return cheatsheet.cheat_sheet_html(set_code.upper(), fmt, set_report(set_code, fmt), card_info(set_code), card_values(set_code, fmt))


def export_set_html(set_code: str) -> str:
    """The export page of the fake set (written report + both synthetic analyses)."""
    from sealed_lab import export_html

    _guard(set_code)
    written = written_report(set_code)
    reports = {f: set_report(set_code, f) for f in ("bo1", "bo3") if f not in _no_sealed(set_code)}
    return export_html.export_set_html(set_code.upper(), written, reports, (written.get("meta") or {}).get("facts"))


def export_archetype_dossier(set_code: str, fmt: str = "bo3") -> str:
    """Standalone, printable per-archetype HTML dossier built from synthetic data (GUI & tests)."""
    from sealed_lab import dossier

    _guard(set_code)
    _need_format(set_code, fmt)
    rep = set_report(set_code, fmt)
    data = dossier.synthetic_dossier_data(set_code.upper(), fmt, rep, card_info(set_code))
    return dossier.render_dossier_html(data)


def _fake_archetypes(set_code: str, fmt: str, pair_rows: list[dict], card_rows: list[dict], rng: random.Random) -> tuple[dict, dict]:
    """Synthetic archetype and deck-shape sections: three pairs (the first with a splash) get two sub-archetypes, the others none."""
    from sealed_lab import report as R
    from sealed_lab import report_arch as A

    info = card_info(set_code)
    names = {c: [(i, d["name"]) for i, d in info.items() if not d["is_land"] and set(d["colors"]) <= set(c)] for c in R.design.PAIRS}
    pairs = []
    n_decks = sum(r["n_decks"] for r in pair_rows)
    mu = {"WU": dict(best=dict(vs="BR", vs_label="Black-Red", effect_pp=4.1, se_pp=1.4, z=2.9, badge="likely", range=R.range_text(4.1, 1.4), n_games=310)),
          "UB": dict(worst=dict(vs="WG", vs_label="White-Green", effect_pp=-5.0, se_pp=1.8, z=-2.8, badge="likely", range=R.range_text(-5.0, 1.8), n_games=260))}         if fmt == "bo3" else {}
    for r in sorted((r for r in pair_rows if len(r["key"]) == 2 and not r["hidden"]), key=lambda r: -r["n_decks"]):
        p = r["key"]
        pool = names.get(p, []) or [(0, "Card")]
        pick = lambda k: [dict(card_id=i, name=n, rate=rng.uniform(0.25, 0.7), ref_rate=rng.uniform(0.05, 0.2)) for i, n in rng.sample(pool, min(k, len(pool)))]
        vals = [c for c in card_rows if set(c["colors"]) <= set(p) and c["value_pp"] > 0][:5]
        best = [dict(card_id=c["card_id"], name=c["name"], rarity=c["rarity"], value_pp=c["value_pp"], z=c["z"], badge=c["badge"], range=c["range"],
                     thin=False, play_rate=rng.uniform(0.15, 0.6), reason=f"In 40% of these decks; {R.signed(c['value_pp'])} points of win rate per copy.") for c in vals]
        splash_share = r["splash_share"]
        shape = dict(lands=17.0, creatures=float(rng.choice([14, 15, 16])), two_drops=float(rng.choice([3, 4, 5])), avg_mv=rng.uniform(2.7, 3.2),
                     splash_cards=float(rng.choice([0, 1, 2])), splash_share=splash_share)
        splash_cols = {"WU": ["R"], "UB": ["R", "G"], "BG": ["U"]}.get(p, [])
        pair = dict(key=p, label=r["label"], code=A.code_of(p, splash_cols), splashy=bool(splash_cols), splash_cols=splash_cols,
                    splash_col_shares={c: 0.3 for c in splash_cols}, splash_share=splash_share,
                    splash_top="R" if "R" not in p else "G", splash_top_label="Red" if "R" not in p else "Green", splash_top_share=0.4, n_decks=r["n_decks"],
                    share=r["share"], effect_pp=r["effect_pp"], se_pp=r["se_pp"], z=r["z"], badge=r["badge"], range=r["range"], signature=pick(3), shape=shape,
                    best_cards=best, matchups=mu.get(p, {}), subs=[])
        split_wanted = p in ("WU", "UB", "BG")
        tried = [dict(k=2, ari=0.71 if split_wanted else 0.12, aris=[0.7, 0.71, 0.74], min_share=0.4, min_decks=int(0.4 * r["n_decks"]), silhouette=0.31 if split_wanted else 0.11,
                      silhouette_needed=0.14, replicates=split_wanted, distinct=split_wanted or None, accepted=split_wanted,
                      why="" if split_wanted else "clusters do not match across halves")]
        pair["spectrum"] = _fake_spectrum(p, pick, rng)
        pair["split"] = dict(k=2 if split_wanted else 1, ari=0.71 if split_wanted else None, silhouette=0.31 if split_wanted else None, tried=tried, why="")
        if split_wanted:
            for j, (style, words, d_eff) in enumerate((("aggro", ["lower curve", "more creatures"], 1.6), ("control", ["higher curve", "more removal", "more card draw"], -1.2))):
                share_p = 0.58 if j == 0 else 0.42
                e = r["effect_pp"] + d_eff
                se = r["se_pp"] * 1.4
                sub = dict(key=f"{p}#{j + 1}", name=f"{p} {style}", style=style, words=words, n_decks=int(r["n_decks"] * share_p), share_of_pair=share_p,
                           share=r["share"] * share_p, signature=pick(3), shape=dict(shape, creatures=shape["creatures"] + (1 if j == 0 else -2),
                           avg_mv=shape["avg_mv"] + (-0.25 if j == 0 else 0.3), two_drops=shape["two_drops"] + (1 if j == 0 else -1)),
                           best_cards=best[: 4 - j], style_diff=dict(dmv=-0.25 if j == 0 else 0.3, dcre=0.04, drem=0.0, ddraw=0.0, dfly=0.0, dcheap=0.0))
                sub.update(A.effect_fields(e, se))
                sub.update(A.effect_fields(d_eff, se * 0.8, "vs_pair_"))
                sub["text"] = A.sub_text(sub, pair)
                pair["subs"].append(sub)
        pair["text"] = A.pair_text(pair)
        pairs.append(pair)
    arch = dict(note=A.BUILDER_NOTE, splash_x=A.SPLASH_COLOR_X, axis_min_corr=A.AXIS_MIN_CORR, pairs=pairs, n_decks=n_decks,
                n_with_subs=sum(1 for a in pairs if a["subs"]), n_with_spectrum=sum(1 for a in pairs if a["spectrum"].get("shown")),
                params=dict(ari_min=A.ARI_MIN, min_cluster_share=A.MIN_CLUSTER_SHARE, min_cluster_decks=A.MIN_CLUSTER_DECKS, k_max=A.K_MAX, n_splits=A.N_SPLITS))
    metric_base = dict(lands=(16, 17, 17), creatures=(13, 15, 16), two_drops=(3, 4, 5), avg_mv=(2.7, 2.95, 3.2), splash_cards=(0, 1, 3))

    def rng_of(vals, shift=0.0):
        return dict(lo=vals[0] + shift, med=vals[1] + shift, hi=vals[2] + shift)

    rows = []
    for key, label in [("all", "All decks")] + [(a["key"], a["label"]) for a in pairs]:
        nd = n_decks if key == "all" else next(a["n_decks"] for a in pairs if a["key"] == key)
        strong = nd // 5
        metrics = {m: dict(all=rng_of(v), strong=rng_of(v, 0.0 if m in ("lands",) else (-0.1 if m == "avg_mv" else 0.0)) if strong >= A.STRONG_MIN_DECKS else None)
                   for m, v in metric_base.items()}
        rows.append(dict(key=key, label=label, n_decks=nd, n_strong=strong, metrics=metrics))
    sdef = "won 5 or more games" if fmt == "bo1" else "won 3 or more matches"
    shape = dict(rows=rows, metrics=[dict(key=k, label=l) for k, l in A.SHAPE_METRICS], strong_def=sdef, strong_min_decks=A.STRONG_MIN_DECKS,
                 percentiles=list(A.SHAPE_PCT), note=A.SHAPE_NOTE,
                 text=["Most decks (the middle half) play 16-17 lands, 13-16 creatures and 3-5 two-drops.",
                       f"\"Strong results\" means the deck {sdef}. Skill is not adjusted here, so this shows what such decks look like, not what causes wins."])
    return arch, shape


def _fake_spectrum(p: str, pick, rng: random.Random) -> dict:
    """Synthetic style spectrum: UB (and WR) with a win-rate finding, WU / BG with "no clear difference", RG with an axis that does not replicate."""
    from sealed_lab import report as R
    from sealed_lab import report_arch as A

    if p == "RG":
        return dict(shown=False, why="the main style axis does not replicate", corr=0.41, corrs=[0.4, 0.41, 0.5], min_corr=A.AXIS_MIN_CORR)
    if p not in ("UB", "WU", "BG", "WR"):
        return dict(shown=False, why="too few decks")
    finding = p in ("UB", "WR")
    words = {"UB": (["lower curve", "more removal"], ["more fliers", "more card draw"], "removal / low curve", "fliers / card draw"),
             "WU": (["lower curve", "more 2-drops"], ["higher curve", "more fliers"], "low curve / 2-drops", "high curve / fliers"),
             "BG": (["more removal", "lower curve"], ["more creatures", "higher curve"], "removal / low curve", "creatures / high curve"),
             "WR": (["more 2-drops", "lower curve"], ["more removal", "higher curve"], "2-drops / low curve", "removal / high curve")}[p]
    def end(w, label, effect, n=300):
        return dict(label=label, words=w, description=A._join_words(w), n_decks=n, signature=pick(3), avg_mv=3.0,
                    **A.effect_fields(effect, 1.1))
    a, b = end(words[0], words[2], 1.8 if finding else 0.3), end(words[1], words[3], -1.6 if finding else 0.1)
    d, se = (3.4, 1.2) if finding else (0.4, 1.3)
    win = dict(**A.effect_fields(-d if p == "UB" else d, se), finding=finding, replicated=finding, halves=[-d * 0.8, -d * 1.2] if p == "UB" else [d * 0.8, d * 1.2])
    if not finding:
        win["halves"] = [0.9, -0.3]
    return dict(shown=True, corr=0.93, corrs=[0.9, 0.93, 0.95], min_corr=A.AXIS_MIN_CORR, a=a, b=b, win=win, differences={},
                text=A.spectrum_texts(p, a, b, win))


def card_image(set_code: str, name: str, fetch: bool = True) -> str | None:
    return None  # the GUI draws placeholders


_INTERCEPT = -0.25          # toy baseline logit (the average toy deck then wins about 55%)
_anchors: list[tuple[dict[int, int], float]] = []   # generated decks: (cards, logit offset) so that re-evaluating an
                                                    # unedited generated deck gives its generated win rate


def _anchor_offset(deck: dict[int, int]) -> float:
    """Logit offset of the generated deck that `deck` is closest to (>= 30 shared cards), else 0."""
    best, off = 0, 0.0
    for cnt, o in _anchors:
        shared = sum(min(n, cnt.get(i, 0)) for i, n in deck.items())
        if shared > best:
            best, off = shared, o
    return off if best >= 30 else 0.0


def _register_anchor(counts: dict[int, int], wr: float) -> None:
    import math

    wr = min(max(wr, 1e-4), 1 - 1e-4)
    base = _INTERCEPT + sum(_beta(i) * n for i, n in counts.items() if not _CARDS.get(i, {}).get("is_land"))
    lands = sum(n for i, n in counts.items() if _CARDS.get(i, {}).get("is_land"))
    _anchors.append((dict(counts), math.log(wr / (1 - wr)) - (base - 0.08 * abs(lands - 17))))


def _sources(deck: dict[int, int]) -> dict[str, int]:
    """Cards of the deck that make each color (basics and the dual land)."""
    src = {c: 0 for c in _COLORS}
    for i, n in deck.items():
        d = _CARDS.get(i)
        if d and d["is_land"]:
            for c in (d["colors"] if d["name"] in _BASICS.values() else "WU"):
                src[c] += n
    return src


def _castable(deck: dict[int, int], cid: int) -> float | None:
    """Toy P(castable on time): 1 - exp(-0.32 * sources) per color of the card, multiplied; colorless cards 0.98."""
    import math

    d = _CARDS.get(cid)
    if d is None or d["is_land"]:
        return None
    src = _sources(deck)
    p = 0.98
    for c in d["colors"]:
        p *= 1 - math.exp(-0.32 * src.get(c, 0))
    return round(p, 3)


def _support(deck: dict[int, int], fmt: str) -> list[str]:
    """Toy 'outside what real decks look like' reasons: odd land counts, colors without sources, three main colors."""
    lands = sum(n for i, n in deck.items() if _CARDS.get(i, {}).get("is_land"))
    out: list[str] = []
    if lands < 15 or lands > 18:
        share = "0.8%" if lands < 15 else "1.5%"
        out.append(f"{lands} lands: only {share} of real {fmt.upper()} decks play {'fewer than 15' if lands < 15 else 'more than 18'}")
    src = _sources(deck)
    cols: dict[str, int] = {}
    for i, n in deck.items():
        d = _CARDS.get(i)
        if d and not d["is_land"]:
            for c in d["colors"]:
                cols[c] = cols.get(c, 0) + n
    for c, n in sorted(cols.items()):
        if n >= 3 and src[c] < 2:
            out.append(f"{n} {_COLOR_WORD[c]} cards but only {src[c]} {_COLOR_WORD[c]} source(s): real decks with that many have at least 2")
    if sum(1 for n in cols.values() if n >= 8) >= 3:
        out.append("three colors with eight or more cards each: only about 3% of real decks do this")
    return out


_COLOR_WORD = {"W": "white", "U": "blue", "B": "black", "R": "red", "G": "green"}


def _with_field(d: DeckEval) -> DeckEval:
    """The two halves of the made-up score, and a made-up card quality."""
    d.vs_players = round(min(100.0, d.score + (100.0 - d.score) * 0.6), 1)
    d.vs_best = round(max(0.0, 2 * d.score - d.vs_players), 1)
    vals = [(c.value_pp, c.count) for c in d.cards if c.value_pp is not None]
    d.quality_pp = round(sum(v * n for v, n in vals) / max(1, sum(n for _, n in vals)), 2)
    d.quality_rank = round(min(98.0, max(2.0, 50.0 + 40.0 * d.quality_pp)), 1)
    slow = max(-1.0, min(1.0, 0.1 * (sum(c.count for c in d.cards if _CARDS.get(c.card_id, {}).get("is_land")) - 17)))
    d.speed = dict(label=("Fast" if slow < 0 else "Slow" if slow > 0 else "Medium-speed"), turns=9.0 + slow, average=9.0,
                   first=(8.0 - 4 * slow, 6.5 - 4 * slow, 9.5 - 4 * slow))
    return d


def evaluate_deck(set_code: str, deck: dict[int, int], fmt: str = "bo3") -> DeckEval:
    """Deterministic toy evaluation: logit = _INTERCEPT + sum of card betas - 0.08 * |lands - 17|."""
    import math

    _guard(set_code)
    if not deck:
        raise ValueError("the deck is empty")
    lands = sum(n for i, n in deck.items() if _CARDS.get(i, {}).get("is_land"))
    L = _toy_logit(deck)
    wr = 1 / (1 + math.exp(-L))
    cards = [_line(i, _CARDS[i]["name"], n, None if _CARDS[i]["name"] in _BASICS.values()
                   else round(100 * (wr - 1 / (1 + math.exp(-(L - _beta(i))))), 2), i % 7 == 0, castable=_castable(deck, i))
             for i, n in deck.items() if i in _CARDS]
    n = sum(deck.values())
    se = 0.021
    sc = 100 * min(0.98, max(0.02, (wr - 0.44) / 0.2))
    return _with_field(DeckEval(cards=cards, colors="WU", splash="", game_wr=wr, game_wr_lo=wr - 1.28 * se, game_wr_hi=wr + 1.28 * se,
                    match_wr=wr * wr * (3 - 2 * wr) if fmt in ("bo3", "dbo3") else None,
                    score=round(sc, 1), score_lo=max(0.0, round(sc - 9, 1)), score_hi=min(100.0, round(sc + 8, 1)),
                    exp_wins=2.0, p_max_wins=0.1,
                    breakdown={"intercept": _INTERCEPT, "cards": L - _INTERCEPT - (-0.08 * abs(lands - 17)),
                               "structure": -0.08 * abs(lands - 17), "mana": 0.0},
                    mana={"p_screw": 0.08, "p_flood": 0.07, "p_color_screw": 0.05, "mana_spent": 0.72, "mull_rate": 0.09},
                    warnings=[] if n == 40 else [f"deck has {n} cards (the model is fitted on 40-card decks)"],
                    support=_support(deck, fmt)))


# --------------------------------------------------------------------------- registry state

def _fi(path: str, kind: str, set_code: str | None, event: str | None, fmt: str | None, size_mb: float,
        note: str = "") -> FileInfo:
    fp = hashlib.sha1(f"{path}|{size_mb}".encode()).hexdigest()[:16]
    return FileInfo(path=path, kind=kind, set_code=set_code, event=event, fmt=fmt, size=int(size_mb * 1e6),
                    fingerprint=fp, note=note)


_files: dict[str, list[FileInfo]] = {}
_models: dict[str, dict] = {}
_folders: dict[str, str] = {}              # per-set folders (set_set_folder)
_missing: dict[str, list[str]] = {}        # registered files "gone from disk" (tests: mark_missing)
_scan_seen: dict[str, tuple[int, int]] = {}    # folder-scan cache: path -> (size, mtime_ns)
_calc: dict[str, int] = {}                 # sets being calculated right now (readers raise SetBusy)
untracked_remote: list[dict] = []          # sets on "17lands' list" that are not tracked (tests fill it)
scan_calls: list[dict] = []                # arguments of every scan_data_folders call (tests)
calc_fail: dict[str, str] = {}             # tests: set -> error message raised by calculate_set
_options: dict[str, dict] = {}             # per-set options (set_option / get_option), as the real api's sets/<SET>/settings.json
calc_options: list[dict] = []              # tests: the keyword arguments of every calculate_set call (draft_formats, ...)
_live_wheel = False                        # tests: True -> the synthetic live read is a wheel pick (Pack 1 Pick 9) with missing cards


fake_deck_draft_missing: set[str] = set()
fake_deck_draft_delay: float = 0.0


def reset() -> None:
    """Restore the initial fake state (tests)."""
    global _live_wheel, fake_deck_draft_delay
    _live_wheel = False
    fake_deck_draft_delay = 0.0
    fake_deck_draft_missing.clear()
    with _lock:
        _anchors.clear()
        _ask_words.clear()
        _files.clear()
        _models.clear()
        _folders.clear()
        _missing.clear()
        _scan_seen.clear()
        _calc.clear()
        untracked_remote.clear()
        scan_calls.clear()
        calc_fail.clear()
        _options.clear()
        calc_options.clear()
        _files["TST"] = [
            _fi("/data/game_data_public.TST.PremierDraft.csv.gz", "game", "TST", "PremierDraft", "draft", 412.3),
            _fi("/data/game_data_public.TST.TradSealed.csv.gz", "game", "TST", "TradSealed", "bo3", 18.4),
            _fi("/data/game_data_public.TST.Sealed.csv.gz", "game", "TST", "Sealed", "bo1", 46.9),
            _fi("/data/draft_data_public.TST.PremierDraft.csv.gz", "draft", "TST", "PremierDraft", "draft", 98.0,
                "registered, not used"),
        ]
        _files["NEO"] = [
            _fi("/data/game_data_public.NEO.PremierDraft.csv.gz", "game", "NEO", "PremierDraft", "draft", 205.0),
        ]
        _models["TST"] = {"formats": ["bo3", "bo1"], "n_games": {"draft": 601_204, "bo1": 49_977, "bo3": 20_310},
                          "built_at": "2026-10-20 18:42", "stale": False, "pending": [],
                          "warnings": ["bo3: only 20,310 games - card values lean on the Bo1/draft prior"]}


reset()


def _status(code: str) -> SetStatus:
    m = _models.get(code)
    files = list(_files.get(code, []))
    prov = bool(m and m.get("provisional"))
    has_game = any(f.kind == "game" for f in files)
    stale = bool(m and m["stale"]) or (m is None and has_game) or (prov and has_game)
    pending = list(m.get("pending") or []) if m else (["data never used yet: no model has been calculated for this set"] if stale else [])
    if m and not stale and not prov and get_option(code, "draft_formats") and not any(f in ("dbo1", "dbo3") for f in m["formats"]) \
            and not m.get("draft_asked"):
        stale = True                                  # as the real set_status: the option was switched on after the last calculation
        pending = ["the draft models are requested for this set (\"Also build draft models\") but not built yet: calculate again"]
    if prov and has_game and not pending:
        pending = ["game data arrived: Calculate builds the normal model from it and replaces the provisional one"]
    if stale and not pending:
        pending = ["the data changed since the model was built"]
    return SetStatus(
        set_code=code, files=files, has_corpus=m is not None and not prov, has_model=m is not None, provisional=prov,
        stale=stale, formats=list(m["formats"]) if m else [],
        n_games=dict(m["n_games"]) if m else {}, built_at=m["built_at"] if m else None,
        warnings=list(m["warnings"]) if m else [], pending=pending if stale else [], missing=list(_missing.get(code, [])),
        folder=_folders.get(code, ""), note=str((m or {}).get("note") or ""),
        left_out=list((m or {}).get("left_out") or []), no_sealed=dict((m or {}).get("no_sealed") or {}))


def add_bundled_set(code: str = "BND", built_at: str = "2026-10-15 12:00") -> str:
    """Tests: a ready-made (bundled) set that ships with a model and no local dataset files."""
    sc = code.upper()
    with _lock:
        _files[sc] = []
        _models[sc] = {
            "formats": ["bo3", "bo1"],
            "n_games": {"draft": 310_000, "bo1": 35_000, "bo3": 14_000},
            "built_at": built_at,
            "stale": False,
            "pending": [],
            "warnings": [],
            "note": f"Ready-made model from Limited Lab (built {built_at[:10]})",
        }
    return sc


NO_BO1_REASON = ("{c} has no regular Sealed Best of 1 games: the ones in the data were Factionalized Sealed (college-themed pools) "
                 "(Apr 21 - May 15, 2026), a themed event whose pools are built differently from normal packs, so they are left out.")


def add_no_bo1_set(code: str = "SOS") -> str:
    """Tests: a calculated set whose Sealed Bo1 games were all a themed event left out (config.THEMED_SEALED): Premier Draft + Bo3 games
    and a Bo3 model only, the "Left out" line, no Bo1 anywhere."""
    with _lock:
        _files[code] = [
            _fi(f"/data/game_data_public.{code}.PremierDraft.csv.gz", "game", code, "PremierDraft", "draft", 300.0),
            _fi(f"/data/game_data_public.{code}.TradSealed.csv.gz", "game", code, "TradSealed", "bo3", 14.2),
            _fi(f"/data/game_data_public.{code}.Sealed.csv.gz", "game", code, "Sealed", "bo1", 40.1),
        ]
        _models[code] = {"formats": ["bo3"], "n_games": {"draft": 412_000, "bo3": 15_480}, "built_at": "2026-12-01 10:00", "stale": False,
                         "pending": [], "warnings": [],
                         "left_out": ["Left out: 42,403 Sealed Best of 1 games of Factionalized Sealed (Apr 21 - May 15, 2026): themed pools, not regular Sealed."],
                         "no_sealed": {"bo1": NO_BO1_REASON.format(c=code)}}
    return code


def _no_sealed(set_code: str) -> dict:
    """{"bo1": reason} for a fake set whose Sealed Bo1 is left out (`add_no_bo1_set`), else {}."""
    return dict((_models.get(set_code.upper()) or {}).get("no_sealed") or {})


def _need_format(set_code: str, fmt: str) -> None:
    """The real api raises for a Sealed format the set has no model of."""
    if fmt in _no_sealed(set_code):
        raise ValueError(f"{set_code.upper()} has no {fmt} model")


def get_option(set_code: str, key: str, default=None):
    v = _options.get(set_code.upper(), {}).get(key)
    return ({"draft_formats": False}.get(key) if default is None else default) if v is None else v


def set_option(set_code: str, key: str, value) -> None:
    with _lock:
        _options.setdefault(set_code.upper(), {})[key] = value


def add_pick_only_set(code: str = "PRV", calculated: bool = False) -> str:
    """Tests: a set with a PremierDraft pick file only (no game file); `calculated`: it already has a provisional model."""
    with _lock:
        _files[code] = [_fi(f"/data/draft_data_public.{code}.PremierDraft.csv.gz", "draft", code, "PremierDraft", "draft", 37.4)]
        _models.pop(code, None)
        if calculated:
            _models[code] = {"formats": ["bo3", "bo1"], "n_games": {"draft": 120_000}, "built_at": "2026-11-27 10:00", "stale": False,
                             "pending": [], "warnings": [], "provisional": dict(n_runs=21_000, n_games=120_000)}
    return code


def mark_missing(set_code: str, path: str) -> None:
    """Tests: a registered file of the set vanished from disk."""
    with _lock:
        _missing.setdefault(set_code, []).append(path)


def _guard(set_code: str) -> None:
    if _calc.get(set_code.upper()):
        raise SetBusy(f"{set_code.upper()} is being recalculated: its model is available again when the calculation finishes")


def calculating_sets() -> list[str]:
    return sorted(c for c, n in _calc.items() if n)


def untrack_set(set_code: str) -> None:
    sc = set_code.upper()
    _guard(sc)
    with _lock:
        _files.pop(sc, None)
        _models.pop(sc, None)
        _missing.pop(sc, None)


def list_sets() -> list[SetStatus]:
    time.sleep(_delay())
    with _lock:
        return [_status(c) for c in sorted(_files)]


_NAME_RE = re.compile(r"(game|draft|replay)_data_public\.([A-Za-z0-9]+)\.([A-Za-z]+)\.csv(\.gz)?$")


def _detect(path: Path) -> FileInfo:
    size = path.stat().st_size if path.exists() else 0
    fp = hashlib.sha1(f"{path}|{size}".encode()).hexdigest()[:16]
    m = _NAME_RE.search(path.name)
    if not m:
        return FileInfo(str(path), "unknown", None, None, None, size, fp, "could not detect file type")
    kind, code, event = m.group(1), m.group(2).upper(), m.group(3)
    fmt = "bo3" if event == "TradSealed" else "bo1" if event == "Sealed" else "draft"
    note = "registered, not used" if kind != "game" else ""
    return FileInfo(str(path), kind, code, event, fmt, size, fp, note)


def add_files(paths: list[str]) -> list[FileInfo]:
    time.sleep(_delay() * 3)
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(x for x in p.rglob("*") if x.is_file())
        else:
            found.append(p)
    out = []
    with _lock:
        for p in found:
            fi = _detect(p)
            out.append(fi)
            if fi.set_code:
                lst = _files.setdefault(fi.set_code, [])
                lst[:] = [x for x in lst if not (x.kind == fi.kind and x.event == fi.event)] + [fi]
                if fi.set_code in _models:
                    _note_new_file(fi.set_code, fi)
    return out


def _note_new_file(code: str, fi: FileInfo) -> None:
    m = _models[code]
    m["stale"] = True
    names = m.setdefault("new_files", [])
    if Path(fi.path).name not in names:
        names.append(Path(fi.path).name)
    m["pending"] = [f"{len(names)} new or changed file{'s' if len(names) != 1 else ''}: " + ", ".join(names[:2])
                    + (" …" if len(names) > 2 else "")]


def remove_file(set_code: str, fingerprint: str) -> None:
    time.sleep(_delay())
    with _lock:
        _files[set_code] = [f for f in _files.get(set_code, []) if f.fingerprint != fingerprint]
        if set_code in _models:
            _models[set_code]["stale"] = True
            _models[set_code]["pending"] = ["1 file the model was computed from was replaced or removed"]
        if not _files[set_code]:
            del _files[set_code]
            _models.pop(set_code, None)


def set_status(set_code: str) -> SetStatus:
    with _lock:
        return _status(set_code)


_STAGES = [
    (0.00, "Scanning source files"), (0.12, "Ingesting game data (parquet cache)"),
    (0.35, "Fetching Scryfall card data"), (0.42, "Fitting draft prior (5-fold CV)"),
    (0.58, "Fitting Bo1 stage"), (0.70, "Fitting Bo3 stage"), (0.80, "Bootstrap replicates"),
    (0.90, "Validation report"), (0.97, "Writing model artifact"),
]


def calculate_set(set_code: str, progress: Callable[[float, str], None] | None = None, cancel=None,
                  n_jobs: int | None = None, n_boot: int = 16, fetch_scryfall: bool = True,
                  recency: str = "auto", attributes: str = "auto", crossset: str = "auto", synergy: str = "auto",
                  archcond: str = "auto", matchups: str = "pooled", manasim: str = "auto", castability: str = "auto",
                  extra_draft: str = "auto", quick: bool = False, draft_formats: bool = False, draft_boot: int = 16) -> SetStatus:
    calc_options.append(dict(set_code=set_code, n_boot=n_boot, draft_formats=draft_formats, draft_boot=draft_boot))
    steps = 40
    with _lock:
        _calc[set_code.upper()] = _calc.get(set_code.upper(), 0) + 1
    try:
        if calc_fail.get(set_code):
            raise RuntimeError(calc_fail[set_code])
        for i in range(steps + 1):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            frac = i / steps
            msg = [m for f, m in _STAGES if f <= frac][-1]
            if not fetch_scryfall and msg.startswith("Fetching"):
                msg = "Skipping Scryfall (offline)"
            if progress:
                progress(frac, msg)
            time.sleep(_delay())
        with _lock:
            fs = _files.get(set_code, [])
            if not any(f.kind == "game" for f in fs) and any(f.kind == "draft" and f.event == "PremierDraft" for f in fs):
                _models[set_code] = {                      # a provisional model from the pick file (the real one: sealed_lab/provisional.py)
                    "formats": ["bo3", "bo1"], "n_games": {"draft": 120_000}, "built_at": time.strftime("%Y-%m-%d %H:%M"),
                    "stale": False, "pending": [], "warnings": [], "provisional": dict(n_runs=21_000, n_games=120_000),
                }
                return _status(set_code)
            _models[set_code] = {
                "formats": ["bo3", "bo1"] + (["dbo3", "dbo1"] if draft_formats else []), "draft_asked": bool(draft_formats), "n_games": {"draft": 601_204, "bo1": 49_977, "bo3": 20_310},
                "built_at": time.strftime("%Y-%m-%d %H:%M"), "stale": False, "pending": [],
                "warnings": [f"{n_boot} bootstrap replicates: intervals are rough"] if n_boot < 20 else [],
            }
            return _status(set_code)
    finally:
        with _lock:
            _calc[set_code.upper()] -= 1


def calculate_set_isolated(set_code: str, progress: Callable[[float, str], None] | None = None, cancel=None,
                           retries: int = 1, **options) -> SetStatus:
    """The real one runs `calculate_set` in a child process; the fake runs it in place (same signature)."""
    return calculate_set(set_code, progress=progress, cancel=cancel, **options)


def calibration_note(set_code: str, fmt: str) -> dict | None:
    return None                      # (no hold-out in the fake: the real one returns None for such a format too)


def prefetch_images(set_code: str, names: list[str]) -> int:
    return 0                         # (the fake draws placeholders)


fake_set_meta: dict[str, dict] = {
    "TST": {"name": "Test Set", "released_at": "2026-10-01", "icon_svg_uri": ""},
}
fake_set_icons: dict[str, bytes] = {}


def set_release_dates(codes) -> dict[str, str]:
    return {}                        # (the real one is offline-safe: unknown sets have no date)


def set_metadata(codes=None, fetch: bool = False) -> dict[str, dict]:
    if codes is None:
        return {k: dict(v) for k, v in fake_set_meta.items()}
    want = {str(c).upper() for c in codes if c}
    return {c: dict(fake_set_meta[c]) for c in want if c in fake_set_meta}


def set_icon_svg(set_code: str, url: str = "", fetch: bool = False) -> bytes | None:
    return fake_set_icons.get(str(set_code or "").upper())


def report_path(set_code: str) -> Path | None:
    if set_code not in _models:
        return None
    p = Path(tempfile.gettempdir()) / f"sealed_lab_fake_report_{set_code}.html"
    p.write_text(f"<html><body><h1>Fake report for {set_code}</h1><p>Generated by the fake backend.</p></body></html>",
                 encoding="utf-8")
    return p


# --------------------------------------------------------------------------- parsing helpers

_LINE_RE = re.compile(r"^\s*(\d+)\s+(.+?)(?:\s+\([A-Za-z0-9]+\)\s+\S+)?\s*$")


def _parse(text: str) -> tuple[dict[str, int], dict[str, int]]:
    main: dict[str, int] = {}
    side: dict[str, int] = {}
    cur = main
    saw_header = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if main and not saw_header:
                cur = side
            continue
        low = line.lower()
        if low in ("deck", "main", "maindeck"):
            cur, saw_header = main, True
            continue
        if low == "sideboard":
            cur, saw_header = side, True
            continue
        m = _LINE_RE.match(line)
        if m:
            cur[m.group(2)] = cur.get(m.group(2), 0) + int(m.group(1))
    return main, side


# --------------------------------------------------------------------------- fake evaluation

def _line(cid: int | None, name: str, count: int, value: float | None, low: bool, note: str = "",
          castable: float | None = None) -> CardLine:
    return CardLine(card_id=cid, name=name, count=count, value_pp=value, low_data=low, note=note, castable=castable)


def _fake_deck(seed: int, colors: str, splash: str, base_wr: float, names: dict[str, int] | None = None,
               fmt: str = "bo3") -> DeckEval:
    rng = random.Random(seed)
    pool_ids = [i for i, d in _CARDS.items()
                if not d["is_land"] and (d["colors"] == "" or all(c in colors + splash for c in d["colors"]))]
    rng.shuffle(pool_ids)
    cards: list[CardLine] = []
    if names:  # a user deck: use as given
        for nm, n in names.items():
            cid = _BY_NAME.get(nm.casefold())
            if cid is None:
                cards.append(_line(None, nm, n, None, False, "unmatched"))
            elif _CARDS[cid]["is_land"] and nm in _BASICS.values():
                cards.append(_line(cid, _CARDS[cid]["name"], n, None, False))
            else:
                r = random.Random(f"{seed}{cid}")
                cards.append(_line(cid, _CARDS[cid]["name"], n, round(r.gauss(0.5, 1.1), 2), r.random() < 0.12))
    else:
        spells = pool_ids[:23]
        for cid in spells:
            r = random.Random(f"{seed}{cid}")
            sp = bool(splash) and _CARDS[cid]["colors"] == splash
            cards.append(_line(cid, _CARDS[cid]["name"], 1, round(r.gauss(0.6, 1.2), 2), r.random() < 0.15,
                               "splash" if sp else ""))
        main_cols = list(colors) or ["W"]
        n_dual = 1 if len(main_cols) > 1 else 0
        n_splash = 3 if splash else 0
        basics = 17 - n_dual - n_splash
        splits = [basics // len(main_cols) + (1 if i < basics % len(main_cols) else 0) for i in range(len(main_cols))]
        for col, n in zip(main_cols, splits):
            cards.append(_line(_BASIC_ID[col], _BASICS[col], n, None, False))
        for col in splash:
            cards.append(_line(_BASIC_ID[col], _BASICS[col], n_splash, None, False))
        if n_dual:
            cards.append(_line(_DUAL_ID, "Scoured Crossroads", 1, round(rng.gauss(0.1, 0.2), 2), False))
    counts = {c.card_id: c.count for c in cards if c.card_id is not None}
    for c in cards:
        if c.card_id is not None:
            c.castable = _castable(counts, c.card_id)
    if names is None:
        _register_anchor(counts, base_wr)
    wr = base_wr
    se = 0.021
    mw = wr * wr * (3 - 2 * wr) if fmt in ("bo3", "dbo3") else None
    return _with_field(DeckEval(
        cards=cards, colors=colors, splash=splash, game_wr=wr, game_wr_lo=wr - 1.28 * se, game_wr_hi=wr + 1.28 * se,
        match_wr=mw, score=round(100 * min(0.98, max(0.02, (wr - 0.44) / 0.2)), 1),
        score_lo=max(0.0, round(100 * (wr - 0.44) / 0.2 - 9, 1)), score_hi=min(100.0, round(100 * (wr - 0.44) / 0.2 + 8, 1)),
        exp_wins=round(2.0 + (wr - 0.5) * 9, 2), p_max_wins=round(0.12 + (wr - 0.5) * 1.6, 3),
        breakdown={"intercept": 0.08, "cards": round(0.55 + (wr - 0.57) * 6, 3), "structure": 0.06,
                   "mana": round(-0.07 + rng.random() * 0.06, 3)},
        mana={"p_screw": 0.081 + rng.random() * 0.02, "p_flood": 0.074 + rng.random() * 0.02,
              "p_color_screw": 0.046 + rng.random() * 0.03, "mana_spent": 0.71 + rng.random() * 0.05,
              "mull_rate": 0.087 + rng.random() * 0.01},
        warnings=["3 cards have little data (low_data); their values lean on the prior"] if names is None else [],
        support=_support(counts, fmt) if names is not None else [],
    ))


def _check(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _own_deck(text: str) -> bool:
    """True for an Arena deck export with a Deck AND a Sideboard section (the Deck is the user's own build)."""
    from sealed_lab.deck.arena import parse_arena_full

    p = parse_arena_full(text)
    return bool(p.had_headers and p.main and p.side)


def build_pool(set_code: str, text: str, fmt: str = "bo3", n_decks: int = 3, min_diff: int = 10,
               progress=None, cancel=None, locked=None, excluded=None, name_overrides=None) -> BuildResult:
    from sealed_lab.deck.names import apply_overrides

    _guard(set_code)
    if not text.strip():
        raise ValueError("The pool is empty.")
    main, side = _parse(text)
    main, side = apply_overrides(main, name_overrides), apply_overrides(side, name_overrides)
    unmatched = [n for n in {**main, **side} if n.casefold() not in _BY_NAME and n not in _BASICS.values()]
    for i in range(10):
        _check(cancel)
        if progress:
            progress(i / 10, ["Matching card names", "Enumerating configurations", "Solving MILPs",
                              "Local search"][min(3, i // 3)])
        time.sleep(_delay())
    if locked or excluded:
        pool_ids: dict[int, int] = {}
        for nm, n in {**main, **side}.items():
            cid = _BY_NAME.get(nm.casefold())
            if cid is not None and nm not in _BASICS.values():
                pool_ids[cid] = pool_ids.get(cid, 0) + n
        return build_from_pool(set_code, pool_ids, fmt, n_decks=n_decks, progress=progress, cancel=cancel,
                               locked=locked, excluded=excluded)
    plans = [("WU", "R", 0.573), ("WB", "", 0.568), ("UG", "", 0.554)][:max(1, n_decks)]
    decks = [_fake_deck(zlib.crc32(f"{set_code}{fmt}{i}".encode()) & 0xffff, c, s, wr, fmt=fmt) for i, (c, s, wr) in enumerate(plans)]
    if progress:
        progress(1.0, "Done")
    pool: dict[int, int] = {}
    for nm, n in {**main, **side}.items():
        cid = _BY_NAME.get(nm.casefold())
        if cid is not None and nm not in _BASICS.values():
            pool[cid] = pool.get(cid, 0) + n
    p_best = [0.56, 0.31, 0.08][:len(decks)]
    fams = [_fake_family(d, i, p_best[i], decks[0].game_wr, pool) for i, d in enumerate(decks)]
    user = None
    user_unmatched: list[str] = []
    if _own_deck(text):
        user = _fake_deck(11, "WU", "", 0.548, names=main, fmt=fmt)
        user_unmatched = [n_ for n_ in main if n_.casefold() not in _BY_NAME and n_ not in _BASICS.values()]
    meta = dict(n_draws=16, n_candidates=187, n_families=9, n_shown=len(decks), n_hidden=9 - len(decks), cut=7.0, show_p_best=0.05,
                show_gap_pp=1.0, max_families=n_decks, jobs=12, seconds=11.2, step=1 / 16)
    return BuildResult(set_code=set_code, fmt=fmt, decks=decks, p_best=p_best,
                       diffs=[0, 12, 15][:len(decks)], pool_unmatched=sorted(unmatched),
                       warnings=["Pool has only 2 cards in green: UG build is weak"], pool=pool, families=fams, family_meta=meta,
                       user_deck=user, user_unmatched=user_unmatched)


def _fake_family(deck: DeckEval, rank: int, p_best: float, top_wr: float, pool: dict[int, int]) -> dict:
    """Family details consistent with a fake deck: first 15 spells are core, the next 4 flex (with alternatives from the pool)."""
    spells = [c for c in deck.cards if c.card_id is not None and not _CARDS[c.card_id]["is_land"]]
    core = [dict(card_id=c.card_id, name=c.name, count=c.count) for c in spells[:15]]
    in_deck = {c.card_id for c in deck.cards}
    outside = [i for i in sorted(pool) if i not in in_deck and not _CARDS[i]["is_land"]
               and all(ch in deck.colors + deck.splash for ch in _CARDS[i]["colors"])]
    flex = []
    for k, c in enumerate(spells[15:19]):
        alts = [dict(card_id=i, name=_CARDS[i]["name"], freq=round(0.3 - 0.1 * j, 2)) for j, i in enumerate(outside[2 * k:2 * k + 2])]
        flex.append(dict(card_id=c.card_id, name=c.name, count=c.count, core_count=0, freq=round(0.8 - 0.15 * k, 2), alts=alts))
    gap = 100 * (top_wr - deck.game_wr)
    return dict(rank=rank, colors=deck.colors, splash=deck.splash, archetype="" if rank else "Fake Fliers", p_best=p_best, wr=deck.game_wr,
                gap_pp=gap, gap_lo_pp=gap - 1.4 if rank else 0.0, gap_hi_pp=gap + 1.9 if rank else 0.0, p_beats_top=0.0 if not rank else 0.19,
                n_members=40 - 9 * rank, why="best deck under the full-data fit" if rank == 0 else f"best deck in {p_best:.0%} of the model refits",
                diff_to_top=[0, 12, 15][rank], core=core, flex=flex,
                extra=[dict(card_id=i, name=_CARDS[i]["name"], freq=0.25) for i in outside[:2]], n_decks=16)


def score_deck(set_code: str, text: str, fmt: str = "bo3", name_overrides=None, search: bool = True) -> ScoreResult:
    from sealed_lab.deck.names import apply_overrides

    _guard(set_code)
    time.sleep(_delay() * 3)
    if not text.strip():
        raise ValueError("The deck is empty.")
    main, side = _parse(text)
    main, side = apply_overrides(main, name_overrides), apply_overrides(side, name_overrides)
    n = sum(main.values())
    deck = _fake_deck(11, "WU", "", 0.548, names=main, fmt=fmt)
    unmatched = [n_ for n_ in main if n_.casefold() not in _BY_NAME]
    warns = [f"Deck has {n} cards (expected 40)"] if n != 40 else []
    eff = alt = None
    if side and search:
        eff = -1.84
        alt = _fake_deck(5, "WU", "R", 0.566, fmt=fmt)
    pool: dict[int, int] = {}
    for nm, k in {**main, **side}.items():
        cid = _BY_NAME.get(nm.casefold())
        if cid is not None and nm not in _BASICS.values():
            pool[cid] = pool.get(cid, 0) + k
    return ScoreResult(set_code=set_code, fmt=fmt, deck=deck, efficiency_pp=eff, best_alternative=alt,
                       unmatched=unmatched, warnings=warns, pool=pool)


def export_arena(deck: DeckEval, sideboard: dict[str, int] | None = None, set_code: str | None = None) -> str:
    lines = ["Deck"] + [f"{c.count} {c.name}" for c in deck.cards]
    if sideboard:
        lines += ["", "Sideboard"] + [f"{n} {name}" for name, n in sideboard.items()]
    return "\n".join(lines) + "\n"


def sample_pool_text() -> str:
    """A pasteable pool for demos/tests."""
    rows = [f"1 {d['name']}" for i, d in _CARDS.items() if not d["is_land"]][:60]
    return "Deck\n" + "\n".join(rows) + "\n1 Unknown Card Name\n"


def sample_deck_text(with_side: bool = False) -> str:
    rows = [f"1 {_CARDS[i]['name']}" for i in range(0, 60) if _CARDS[i]["colors"] in ("W", "U", "")][:23]
    txt = "Deck\n" + "\n".join(rows) + "\n9 Plains\n8 Island\n"
    if with_side:
        txt += "\nSideboard\n1 Ember Bolt\n1 Grave Ward\n"
    return txt


# --------------------------------------------------------------------------- locks, explanation, swaps, Arena log

def _ids_of(spec) -> dict[int, int]:
    if not spec:
        return {}
    if isinstance(spec, (str, int)):
        spec = [spec]
    items = spec.items() if isinstance(spec, dict) else ((c, 1) for c in spec)
    out: dict[int, int] = {}
    for c, n in items:
        cid = c if isinstance(c, int) else _BY_NAME.get(str(c).casefold())
        if cid is not None:
            out[int(cid)] = out.get(int(cid), 0) + int(n)
    return out


def build_from_pool(set_code: str, pool: dict[int, int], fmt: str = "bo3", n_decks: int = 1, min_diff: int = 10,
                    progress=None, cancel=None, locked=None, excluded=None, colors=None) -> BuildResult:
    """Fake builder honouring locks / exclusions / colors: locked cards first, then the best remaining spells by toy beta."""
    _guard(set_code)
    if colors:
        pool = {i: n for i, n in pool.items() if i in _CARDS and set(_CARDS[i]["colors"]) <= set(colors)}
    lk, ex = _ids_of(locked), set(_ids_of(excluded))
    clash = [i for i in lk if i in ex]
    if clash:
        raise ValueError(f"{_CARDS[clash[0]]['name']!r} is both locked and excluded")
    for i in range(6):
        _check(cancel)
        if progress:
            progress(i / 6, "Solving MILPs" if i < 4 else "Local search")
        time.sleep(_delay())
    spells = {i: min(n, 4) for i, n in pool.items() if i in _CARDS and not _CARDS[i]["is_land"] and i not in ex}
    deck: dict[int, int] = {i: min(n, spells.get(i, 0)) for i, n in lk.items() if i in spells}
    for i in sorted(spells, key=lambda c: -_beta(c)):
        while deck.get(i, 0) < spells[i] and sum(deck.values()) < 23:
            deck[i] = deck.get(i, 0) + 1
    cols = (colors or "WU") + (colors or "WU")
    deck[_BASIC_ID[cols[0]]] = 9
    deck[_BASIC_ID[cols[1]]] = deck.get(_BASIC_ID[cols[1]], 0) + 40 - sum(deck.values())
    ev = evaluate_deck(set_code, deck, fmt)
    ev.colors = colors or "WU"
    if progress:
        progress(1.0, "Done")
    warns = [f"{sum(lk.values())} locked card copies in every deck"] if lk else []
    return BuildResult(set_code=set_code, fmt=fmt, decks=[ev], p_best=[1.0], diffs=[0], pool_unmatched=[], warnings=warns,
                       pool={int(k): int(v) for k, v in pool.items() if k in _CARDS and _CARDS[k]["name"] not in _BASICS.values()})


def compare_color_pairs(set_code: str, pool: dict[int, int], fmt: str = "bo3", progress=None, cancel=None, locked=None, excluded=None,
                        on_row=None) -> list:
    """The fake builder once per color pair; a pair with fewer than 3 cards of its own has no deck."""
    from sealed_lab.deck import pairs

    rows = []
    for k, p in enumerate(pairs.PAIRS):
        if progress:
            progress(k / 10, f"{p} ({k + 1} of 10)")
        r = pairs.PairRow(p, playable_count(set_code, pool, p))
        if sum(n for i, n in pool.items() if i in _CARDS and not _CARDS[i]["is_land"] and set(_CARDS[i]["colors"]) & set(p)) < 3:
            r.note = "too few cards"
        else:
            r.deck = build_from_pool(set_code, pool, fmt, cancel=cancel, locked=locked, excluded=excluded, colors=p).decks[0]
        rows.append(r)
        if on_row:
            on_row(r)
    done = [r for r in rows if r.deck is not None]
    for r in done:
        r.p_best = 1.0 / len(done)
    return pairs.ordered(rows)


def playable_count(set_code: str, pool: dict[int, int], colors: str) -> int:
    return sum(n for i, n in pool.items() if i in _CARDS and not _CARDS[i]["is_land"] and set(_CARDS[i]["colors"]) <= set(colors or "WUBRG"))


def _toy_logit(deck: dict[int, int]) -> float:
    lands = sum(n for i, n in deck.items() if _CARDS.get(i, {}).get("is_land"))
    return (_INTERCEPT + sum(_beta(i) * n for i, n in deck.items() if not _CARDS.get(i, {}).get("is_land"))
            - 0.08 * abs(lands - 17) + _anchor_offset(deck))


def explain_deck(set_code: str, deck: dict[int, int], fmt: str = "bo3"):
    """Toy waterfall consistent with `evaluate_deck`'s toy logit; steps add up exactly."""
    _guard(set_code)
    import math

    from sealed_lab.deck.explain import DeckExplanation, WaterfallStep

    b_avg, n_avg = 0.02, 23
    start = _INTERCEPT + n_avg * b_avg + _anchor_offset(deck)
    rows = [(i, _CARDS[i]["name"], n, n * (_beta(i) - b_avg)) for i, n in deck.items()
            if i in _CARDS and not _CARDS[i]["is_land"]]
    n_sp = sum(r[2] for r in rows)
    lands = sum(n for i, n in deck.items() if _CARDS.get(i, {}).get("is_land"))
    rows.sort(key=lambda r: -abs(r[3]))
    top = sorted(rows[:8], key=lambda r: -r[3])
    rest = rows[8:]
    raw = [(f"{r[1]}" + (f" ×{r[2]}" if r[2] > 1 else ""), "card", r[3], r[0], []) for r in top]
    if rest:
        raw.append((f"{len(rest)} other cards", "cards", sum(r[3] for r in rest), None, [(r[1], r[3]) for r in rest[:12]]))
    raw.append(("Nonbasic lands", "lands", 0.0, None, []))
    d_slot = (n_sp - n_avg) * b_avg
    d_land = -0.08 * abs(lands - 17)
    raw.append(("Land count", "structure", d_land + d_slot,
                None, [("lands", d_land), ("spell slots (land swapped for an average spell)", d_slot)]))
    for lab in ("Creatures / spells", "Curve", "Colors & splash", "Mana simulation"):
        raw.append((lab, "structure", 0.0, None, []))

    def sig(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    steps = [WaterfallStep("Average build", "start", 0.0, 0.0, sig(start))]
    L = start
    for lab, kind, d, cid, det in raw:
        steps.append(WaterfallStep(lab, kind, d, 100 * (sig(L + d) - sig(L)), sig(L + d), cid, det))
        L += d
    steps.append(WaterfallStep("This deck", "end", 0.0, 0.0, sig(L)))
    return DeckExplanation(fmt=fmt, start_wr=sig(start), end_wr=sig(L), steps=steps, card_steps=rows, n_builds=1234)


def swap_analysis(set_code: str, deck: dict[int, int], pool: dict[int, int], fmt: str = "bo3", locked=None, excluded=None,
                  cancel=None, on_partial=None):
    """Toy swap analysis: gain of replacing a deck spell by a sideboard spell from the toy logit."""
    _guard(set_code)
    import math

    from sealed_lab.deck.explain import Swap, SwapAnalysis

    ex = set(excluded or ())
    lk = dict(locked or {})
    side = {i: n - deck.get(i, 0) for i, n in pool.items() if i in _CARDS and n - deck.get(i, 0) > 0
            and not _CARDS[i]["is_land"] and i not in ex}
    outs = [i for i in deck if i in _CARDS and not _CARDS[i]["is_land"]]

    def sig(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    L0 = _toy_logit(deck)
    res = SwapAnalysis(base_wr=sig(L0))
    pairs: dict[tuple[int, int], Swap] = {}
    for o in outs:
        _check(cancel)
        for i in side:
            if i != o:
                d = dict(deck)
                d[o] -= 1
                if d[o] <= 0:
                    del d[o]
                d[i] = d.get(i, 0) + 1
                g = 100 * (sig(_toy_logit(d)) - sig(L0))
                p = min(1.0, max(0.0, 0.5 + g * 1.2))
                pairs[(o, i)] = Swap(o, i, g, round(p * 16) / 16)
    for (o, i), s in pairs.items():
        if o not in res.deck_best or s.gain_pp > res.deck_best[o].gain_pp:
            res.deck_best[o] = s
        if i not in res.side_best or s.gain_pp > res.side_best[i].gain_pp:
            res.side_best[i] = s
    res.var_pp = {o: -s.gain_pp for o, s in res.deck_best.items()}
    uo: set[int] = set()
    ui: set[int] = set()
    for s in sorted(pairs.values(), key=lambda s: -s.gain_pp):
        if s.gain_pp <= 1e-4 or len(res.suggestions) >= 3:
            break
        if s.out_id in uo or s.in_id in ui or s.out_id in lk:
            continue
        uo.add(s.out_id)
        ui.add(s.in_id)
        res.suggestions.append(s)
    res.n_eval = len(pairs)
    return res


matchups_mode = "ok"       # tests switch it: "ok" | "not_supported"
synergy_mode = "ok"        # "ok" | "off"


def model_components(set_code: str) -> dict:
    return {"synergy": dict(mode="auto", applied=synergy_mode == "ok", reason="fake", gain={}),
            "archcond": dict(mode="auto", applied=False, reason="fake", gain={}),
            "matchups": dict(mode="pooled", applied=matchups_mode == "ok", reason="fake", gain={}, applied_formats=["bo3"], source={"bo3": "pooled"}),
            "manasim": dict(mode="auto", applied=False, reason="fake", gain={}, version=1),
            "extra_draft": dict(mode="auto", available=False, applied=False, reason="fake", gain={})}


fit_mode = "ok"            # "ok" | "off"


def deck_fit_view(set_code: str, deck: dict[int, int], pool: dict[int, int] | None = None, fmt: str = "bo3"):
    """Toy `fitview.FitView`: some deterministic cards fit the deck well or badly; five made-up nearest decks."""
    _guard(set_code)
    from sealed_lab import config
    from sealed_lab.deck.fitview import FitRow, FitView, NearDeck

    if fit_mode != "ok":
        return FitView("off", "This set has too few drafts to say which cards go together.")
    counted = config.is_draft_format(fmt)
    out = FitView("ok", counted=counted)
    spells = sorted(i for i in deck if i in _CARDS and not _CARDS[i]["is_land"])
    for c in sorted({*spells, *(i for i in (pool or {}) if i in _CARDS and not _CARDS[i]["is_land"])}):
        usual, gap = 0.35 + 0.05 * (c * 7 % 11), 0.04 * (c * 5 % 9 - 4)
        others = [s for s in spells if s != c]
        out.rows[c] = FitRow(card=c, in_deck=c in deck, chance=min(max(usual + gap, 0.02), 0.98), usual=usual, pp=6 * gap if counted else None,
                             good=others[c % 3:c % 3 + 2], bad=others[-2:])
    out.near = [NearDeck(shared=14 - k, spells=len(spells), colors="WU", event="PremierDraft" if counted else "Sealed", wins=7 - k, losses=min(k + 1, 3), missing=[]) for k in range(5)]
    return out


def synergies(set_code: str, deck: dict[int, int], pool: dict[int, int] | None = None, fmt: str = "bo3"):
    """Toy synergy view: some deterministic pairs of deck spells are 'reliable'; sideboard cards complete some of them."""
    _guard(set_code)
    from sealed_lab.deck.insight import SynergyView, SynRow

    if synergy_mode != "ok":
        return SynergyView(status="off", message="Pair synergies are not used: the hold-out could not show a gain (fake).")
    out = SynergyView(status="ok", n_reliable=7)
    spells = sorted(i for i in deck if i in _CARDS and not _CARDS[i]["is_land"])
    side = sorted(i for i, n in (pool or {}).items() if i in _CARDS and not _CARDS[i]["is_land"] and n - deck.get(i, 0) > 0)

    def row(a: int, b: int, scale: float) -> SynRow:
        h = (a * 31 + b * 17) % 7
        c = (0.35 + 0.1 * h) * scale
        return SynRow(a=a, b=b, pp=c, coef_pp=c, lo_pp=c - 0.25, hi_pp=c + 0.25, p_pos=0.93 if c > 0 else 0.07, games=1200.0 + 50 * h)
    for x in range(len(spells)):
        for y in range(x + 1, len(spells)):
            if (spells[x] * 31 + spells[y] * 17) % 11 == 0:
                r = row(spells[x], spells[y], 1.0 if (spells[x] + spells[y]) % 5 else -1.0)
                out.present.append(r)
                out.by_card.setdefault(r.a, []).append(r)
                out.by_card.setdefault(r.b, []).append(r)
    for s_ in side:
        for p_ in spells:
            if (s_ * 31 + p_ * 17) % 13 == 0:
                r = row(p_, s_, 1.0)
                out.candidates.append(r)
                out.by_card.setdefault(s_, []).append(r)
    return out


def archetype_of(set_code: str, deck: dict[int, int], fmt: str = "bo3"):
    _guard(set_code)
    from sealed_lab.deck.insight import ArchetypeMatch

    cols: dict[str, int] = {}
    for i, n in deck.items():
        d = _CARDS.get(i)
        if d and not d["is_land"] and len(d["colors"]) == 1:
            cols[d["colors"]] = cols.get(d["colors"], 0) + n
    top = [c for c, _ in sorted(cols.items(), key=lambda kv: -kv[1])[:2]]
    grp = "".join(c for c in _COLORS if c in top) or "W"
    sig = [i for i, d in _CARDS.items() if not d["is_land"] and d["colors"] in tuple(top)][:3]
    absent = [i for i, d in _CARDS.items() if not d["is_land"] and d["colors"] in tuple(top) and i not in deck][:3]
    miss = [dict(card_id=i, name=_CARDS[i]["name"], rate=0.4 - 0.05 * k, ref=0.15) for k, i in enumerate(absent)]
    return ArchetypeMatch(status="ok", index=0, label=f"{grp}: {_CARDS[sig[0]]['name'] if sig else 'Iron'} / {_CARDS[sig[1]]['name'] if len(sig) > 1 else 'Surge'}",
                          group=grp, similarity=0.83, n_decks=4210,
                          rates={fmt: dict(games=1840, wins=1040, wr=0.565, shrunk=0.561, lo=0.541, hi=0.581)},
                          rate=dict(games=1840, wins=1040, wr=0.565, shrunk=0.561, lo=0.541, hi=0.581), rate_fmt=fmt,
                          missing=miss, runner_up=("UB: Tide Drake / Grave Ward", 0.61))


def deck_archetype(set_code: str, fmt: str, deck: dict[int, int]) -> dict:
    """Plausible synthetic archetype line: the deck's two most common colors; the style third follows the deck's average mana value."""
    from sealed_lab import archetype_link as L
    from sealed_lab import report as R

    _guard(set_code)
    if fmt in ("dbo1", "dbo3"):
        return dict(available=False, reason="The archetype line (it links to the set report) is Sealed-only: not available for draft.")
    if (_models.get(set_code) or {}).get("provisional"):          # (the real one reads the stored analysis, which a provisional set has none of)
        return dict(available=False, reason="The analysis of this set and format has not been computed yet.")
    cols: dict[str, int] = {}
    mv_sum = n_sp = 0
    for i, n in deck.items():
        d = _CARDS.get(i)
        if d and not d["is_land"]:
            n_sp += n
            mv_sum += n * float(d.get("mana_value", 3) or 3)
            for c in d["colors"]:
                cols[c] = cols.get(c, 0) + n
    top = [c for c, _ in sorted(cols.items(), key=lambda kv: -kv[1])[:2]]
    key = R.pair_group("".join(c for c in _COLORS if c in top))
    if key is None or len(key) != 2:
        return dict(available=False, reason="The deck has no clear pair of main colors.")
    rep = set_report(set_code, fmt)
    a = next((x for x in rep["archetypes"]["pairs"] if x["key"] == key), None)
    if a is None:
        return dict(available=False, reason="Too few decks in this pair.")
    avg = mv_sum / max(n_sp, 1)
    third = 0 if avg < 2.9 else 2 if avg > 3.3 else 1
    return L.compose(a, key, third if a["spectrum"].get("shown") else None, avg)


def sideboard_plan(set_code: str, deck: dict[int, int], pool: dict[int, int], fmt: str = "bo3", locked=None, excluded=None,
                   cancel=None):
    """Toy plan: the two best-valued sideboard spells replace the two worst-valued main-deck spells against UB and WG."""
    _guard(set_code)
    from sealed_lab.deck.matchups import PlanSwap, SideboardPlan

    if matchups_mode != "ok":
        return SideboardPlan(status="not_supported", fmt=fmt, message="The data do not support opponent-specific plans for this "
                             "set: card x opponent-color interactions did not improve held-out predictions. Nothing is marked.")
    if fmt != "bo3":
        return SideboardPlan(status="off", fmt=fmt, message=("Sideboard advice is for Sealed Bo3 only." if fmt == "dbo3"
                                                             else "Sideboarding only matters in Bo3."))
    _check(cancel)
    outs = sorted((i for i in deck if i in _CARDS and not _CARDS[i]["is_land"]), key=_beta)
    ins = sorted((i for i, n in pool.items() if i in _CARDS and not _CARDS[i]["is_land"] and n - deck.get(i, 0) > 0),
                 key=lambda c: -_beta(c))
    plan = SideboardPlan(status="ok", fmt=fmt, opponents=["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG"], encoding="pair",
                         base_wr={o: 0.56 for o in ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG"]})
    for k, opp in enumerate(("UB", "WG")):
        picked = []
        for j in range(2):
            if j < len(outs) and j < len(ins):
                ps = PlanSwap(opp=opp, out_id=outs[j + k], in_id=ins[j + k] if j + k < len(ins) else ins[j], gain_pp=0.9 - 0.2 * j,
                              p_better=0.94, gain_avg_pp=-0.3, delta_in_pp=1.1 - 0.2 * j, delta_out_pp=-0.2, p_delta_in=0.95,
                              reliable=True)
                picked.append(ps)
                plan.chips.setdefault(ps.in_id, []).append(ps)
        if picked:
            plan.swaps[opp] = picked
    return plan


arena_log_mode = "ok"      # tests switch it: "ok" | "not_found" | "detailed_off" | "no_pool" | "unknown_cards" | "draft" | "draft_trad"


def import_arena_log(set_code: str | None = None, log_dir: str | None = None, include_draft: bool = False,
                     course_key: tuple | None = None):
    from sealed_lab.deck import arenalog

    time.sleep(_delay())
    if arena_log_mode == "not_found":
        raise arenalog.LogNotFound("Arena log not found in C:/fake/MTGA.")
    if arena_log_mode == "detailed_off":
        raise arenalog.DetailedLogsOff("Arena is not writing detailed logs. Enable Options > Account > 'Detailed Logs "
                                       "(Plugin Support)' in Arena.")
    if arena_log_mode == "no_pool":
        raise arenalog.NoSealedPool("No sealed pool found in the Arena log.")
    if arena_log_mode == "unknown_cards":
        raise arenalog.UnknownCards("Could not translate the 84 card ids to names.")
    if include_draft and arena_log_mode in ("draft", "draft_trad"):
        trad = arena_log_mode == "draft_trad"
        return arenalog.ArenaPool(event=("TradDraft" if trad else "PremierDraft") + "_TST_20261030", timestamp="2026-10-30T19:20:11",
                                  text=sample_pool_text(), n_cards=60, set_code=(set_code or "TST").upper(), source="Player.log",
                                  unknown_ids=[], warnings=[], kind="draft", draft_fmt="dbo3" if trad else "dbo1")
    return arenalog.ArenaPool(event="Sealed_TST_20261024", timestamp="2026-10-24T11:03:43", text=sample_pool_text(),
                              n_cards=60, set_code=(set_code or "TST").upper(), source="Player.log",
                              unknown_ids=[], warnings=[])


my_events_mode = "ok"      # tests switch it: "ok" | "empty" | "not_found" | "detailed_off"


def _fake_my_event(key: str, event: str, kind: str, fmt: str, when: str, wins, losses, completed: bool, score, n_pool: int) -> dict:
    from sealed_lab import my_events as me

    spells = [d["name"] for d in _CARDS.values() if not d["is_land"]]
    main = [dict(name=n, n=1) for n in spells[:23]] + [dict(name="Plains", n=9), dict(name="Island", n=8)]
    rest = [dict(name=n, n=1) for n in spells[23:n_pool - 17 + 23]] if n_pool > 40 else []
    pool_text = "Deck\n" + "\n".join(f"{c['n']} {c['name']}" for c in main + rest) + "\n"
    return dict(key=key, event=event, set="TST", kind=kind, fmt=fmt, first_seen=when, last_seen=when, pool=list(range(n_pool)),
                main={i: 1 for i in range(40)}, side={}, wins=wins, losses=losses, completed=completed, picks=None, names={},
                label=me.event_label(event, "TST"), n_cards=n_pool, main_cards=main, rest_cards=rest, pool_text=pool_text, builder_text=pool_text,
                model_score=score)


def my_events() -> list[dict]:
    time.sleep(_delay())
    if my_events_mode in ("empty", "not_found", "detailed_off"):
        return []
    return [
        _fake_my_event("c3", "PremierDraft_TST_20261105", "draft", "dbo1", "2026-11-05T20:14:00", None, None, False, None, 42),
        _fake_my_event("c2", "TradDraft_TST_20261101", "draft", "dbo3", "2026-11-01T18:30:00", 2, 1, False, 61.0, 42),
        _fake_my_event("c1", "Sealed_TST_20261024", "sealed", "bo1", "2026-10-24T11:03:43", 7, 2, True, 74.0, 84),
    ]


def my_event_review(key: str) -> dict:
    """Fake pick review: "c3" has picks (3 packs of 14, a few unknown cards, some picks below the best), "c2" has none stored."""
    from sealed_lab import api as real_api
    from sealed_lab import live_pick

    time.sleep(_delay())
    out: dict = dict(available=False, reason="", rows=[], values_from="", note=live_pick.PICK_REVIEW_NOTE,
                     set_code="", values_fmt="", deck_help_pending=False)
    ev = next((e for e in my_events() if e["key"] == key), None)
    if ev is None:
        out["reason"] = "This event is not in your journal."
        return out
    if ev["kind"] != "draft":
        out["reason"] = "Only draft events have picks."
        return out
    if key != "c3":
        out["reason"] = real_api.NO_PICKS_REASON
        return out
    info = card_info("TST")
    rows = [dict(card_id=cid, name=d["name"], colors=d["colors"], mana_value=float(d["mana_value"]), rarity=d["rarity"],
                 is_land=bool(d["is_land"]), is_basic=bool(d["is_basic"]), produces=d.get("produces") or "", beta=_beta(cid),
                 se=0.011, exposure=4800.0) for cid, d in info.items()]
    spells = sorted(cid for cid, d in info.items() if not d["is_land"])
    picks = []
    for p in (1, 2, 3):
        for k in range(1, 15):
            rng = random.Random(f"fakepick{p}-{k}")
            pack: list = rng.sample(spells, 15 - k)
            if k % 5 == 2:
                pack += [7000 + p * 20 + k]                      # a card of the set the model does not know
            by_val = sorted(pack, key=lambda c: -_beta(c) if c in info else 1.0)
            known = [c for c in by_val if c in info]
            picked = known[min(len(known) - 1, 2 if k % 4 == 0 else 0)]
            picks.append(dict(pack=p, pick=k, pack_cards=pack, picked=picked, time=f"2026-11-05T20:{p:02d}:{k:02d}"))
    names = {7000 + p * 20 + k: f"Unreleased Card {p}{k}" for p in (1, 2, 3) for k in range(1, 15)}
    pending = "TST" in _deck_help_pending
    help_map = None if pending else _fake_deck_help("TST", "bo1")
    rev = live_pick.pick_review_from_rows("TST", "bo1", picks, rows, arena_ids=names, floor_pp=-1.5, help_pp=help_map)
    has_draft = "dbo1" in ((_models.get("TST") or {}).get("formats") or [])        # as the real pick_review: the draft values when the model has them
    from_label = "Draft Bo1" if has_draft else "Sealed Bo1 (no draft model)"
    known_ids = set(info)
    for r, e in zip(rev, picks):
        r["n_known"] = sum(1 for c in e["pack_cards"] if c in known_ids)
        r["n_unknown"] = len(e["pack_cards"]) - r["n_known"]
        r["values_from"] = from_label
        r["values_fmt"] = "dbo1" if has_draft else "bo1"
    out.update(available=True, rows=rev, values_from=from_label, set_code="TST",
               values_fmt="dbo1" if has_draft else "bo1", deck_help_pending=pending)
    return out


def refresh_my_events(log_dir: str | None = None) -> dict:
    time.sleep(_delay())
    n = len(my_events()) if my_events_mode == "ok" else 0
    warns = []
    if my_events_mode == "not_found":
        warns = ["Arena log not found. Start Arena once with Detailed Logs (Plugin Support) enabled (Options > Account)."]
    if my_events_mode == "detailed_off":
        warns = ["Arena is not writing detailed logs: enable Options > Account > Detailed Logs (Plugin Support)."]
    return dict(added=0, updated=0, total=n, warnings=warns, log_found=my_events_mode != "not_found",
                detailed_logs=False if my_events_mode == "detailed_off" else True, last_refresh="2026-11-05T20:20:00")


# ---------------------------------------------------------------------------------------------
# replay analysis (fake data with the real schema of model/replaystats.replay_summary)
# ---------------------------------------------------------------------------------------------

def _fake_cmp(real: float, sim: float, n: int, half: float) -> dict:
    return dict(n=n, real=real, lo=real - half, hi=real + half, sim=sim, diff=real - sim, diff_lo=real - sim - half,
                diff_hi=real - sim + half, raw=real, play_share=0.5)


def replay_summary(set_code: str, progress: Callable[[float, str], None] | None = None, cancel=None,
                   n_jobs: int | None = None, refresh: bool = False) -> dict:
    """Plausible fake `replay_summary` (same keys as the real one; the numbers are invented)."""
    time.sleep(_delay())
    if progress:
        progress(1.0, "Replay analysis (fake)")
    events = [("TradSealed", "bo3", "Bo3 TradSealed", 7000), ("Sealed", "bo1", "Bo1 Sealed", 50000)]
    rows, calib, keep, bias = [], {}, {}, {}
    for ev, fmt, _lab, n in events:
        for L, sim_s in ((16, 0.0885), (17, 0.0695), (None, 0.075)):
            real_s = sim_s * (0.6 if fmt == "bo3" else 0.2)
            rows.append(dict(
                event=ev, fmt=fmt, n_lands=L, n_games=n // 4,
                mull=_fake_cmp(0.19 if fmt == "bo3" else 0.097, 0.12, n // 4, 0.01),
                screw=dict(_fake_cmp(real_s, sim_s, n // 4, 0.006), rule=sim_s * 0.85),
                screw_hand=_fake_cmp(real_s, real_s + 0.027, n // 5, 0.006),
                screw_hand_nd=_fake_cmp(real_s, real_s + 0.02, n // 5, 0.006),
                mana4=_fake_cmp(6.5, 7.8, 1200, 0.15), mana4_long=_fake_cmp(6.45, 7.8, 1000, 0.16),
                mana7=_fake_cmp(0.64, 0.655, n // 5, 0.006),
                flood16=dict(_fake_cmp(0.11, 0.138, n // 10, 0.01), unconditional=0.134, sim_model=0.142, mean_lands=6.7,
                             expected_lands=6.8),
                first7=_fake_cmp(2.97, 2.975, n // 4, 0.03),
                first7_tail=dict(_fake_cmp(0.12 if fmt == "bo3" else 0.001, 0.12, n // 4, 0.01), exact=0.1215)))
        calib[ev] = dict(
            n_games=n, n_decks=n // 3,
            screw=dict(n=n, slope=dict(est=1.3, se=0.2, lo=0.9, hi=1.7), intercept=dict(est=0.0, se=0.1, lo=-0.2, hi=0.2),
                       n_clusters=500, sd_sim=0.03),
            sim_sd_within_lands=0.0,
            mana7_slope=dict(n=n // 5, slope=dict(est=0.7, se=0.03, lo=0.64, hi=0.76),
                             intercept=dict(est=3.0, se=0.5, lo=2.0, hi=4.0), sd_sim=1.1))
        keep[ev] = [dict(on_play=p, lands=k, n=500, p_mull=pm, ci=[pm - 0.03, pm + 0.03])
                    for p in (True, False) for k, pm in enumerate([1.0, 0.9, 0.17, 0.06, 0.06, 0.2, 0.75])]
        bias[ev] = [dict(lands_in_hand=k, n=3000, real=0.45 - 0.035 * (k - 2), lo=0.43, hi=0.47, sim=0.455 - 0.0303 * (k - 2),
                         diff=0.0, diff_lo=-0.02, diff_hi=0.02, raw=0.45, play_share=0.5) for k in (2, 3, 4)]
    tempo, preds = {}, {}

    def eff(c, lo, hi):
        return dict(coef=dict(est=c / 25, se=0.01, lo=lo / 25, hi=hi / 25), ame_pp=[c, lo, hi])

    for ev, _f, _l, n in events:
        tempo[ev] = dict(
            n_games=n, win_rate=0.6, mean_mana4=6.5, share_full_curve=0.4,
            by_mana4=[dict(bin=b, n=n // 7, raw=0.45 + 0.04 * i, adj=0.46 + 0.039 * i, adj_lo=0.45 + 0.039 * i, adj_hi=0.47 + 0.039 * i)
                      for i, b in enumerate(["<=3", "4", "5", "6", "7", "8", "9+"])],
            by_hits=[dict(hits=h, n=n // 4, raw=0.38 + 0.09 * h, adj=0.39 + 0.09 * h, adj_lo=0.38 + 0.09 * h, adj_hi=0.40 + 0.09 * h)
                     for h in range(4)],
            effects=dict(mana4_per_point=eff(3.0, 2.6, 3.4), full_curve=eff(8.5, 7.0, 10.0), per_curve_turn=eff(6.8, 5.7, 8.0),
                         mana4_given_lands=eff(2.6, 2.2, 3.0),
                         lands4_ge4_vs_le2=dict(ame_pp=[35.0, 30.0, 40.0], share_le2=0.02),
                         within_build=dict(mana4_per_point=dict(pp=3.4, lo=3.0, hi=3.8), full_curve=dict(pp=9.3, lo=7.5, hi=11.0),
                                           per_curve_turn=dict(pp=8.0, lo=7.0, hi=9.0), n_games=n, n_builds=n // 3)))
        preds[ev] = dict(
            n_games=n, p_full=0.4, mean_mana4=6.5,
            rows=[dict(feature=f, mean=m, full_curve_pp=[a, a - 0.5, a + 0.5], mana4=[b, b - 0.03, b + 0.03])
                  for f, m, a, b in (("n_lands", 16.9, 3.0, 0.1), ("curve_le1", 2.3, 2.5, 0.1), ("curve_2", 6.8, 4.8, 0.1),
                                     ("curve_3", 6.7, 1.7, 0.05), ("n_creatures", 14.7, 3.0, 0.16))],
            by_lands=[dict(n_lands=16, n=n // 5, full_curve=0.43, lo=0.41, hi=0.45, mana4=6.7),
                      dict(n_lands=17, n=n // 2, full_curve=0.40, lo=0.39, hi=0.41, mana4=6.6)])
    names = [(i, d["name"], d["mana_value"]) for i, d in list(_CARDS.items()) if not d.get("is_land")][:10]

    def lst(key_val):
        return [dict(card_id=i, name=nm, mana_value=mv, value=key_val(j), n=300 - 10 * j, open_cast_rate=0.9 - 0.04 * j,
                     wr_cast_shrunk=0.62, wr_deck_nocast_shrunk=0.55, cast_rate=0.8)
                for j, (i, nm, mv) in enumerate(names[:8])]
    hl = dict(min_seen=40, n_cards=len(names), slow_open=lst(lambda j: 7.5 - 0.3 * j), fast_open=lst(lambda j: 1.2 + 0.1 * j),
              low_cast=lst(lambda j: 0.05 + 0.02 * j), cast_gap_high=lst(lambda j: 0.15 - 0.01 * j), cast_gap_low=lst(lambda j: -0.05),
              gih_top=lst(lambda j: 0.70 - 0.01 * j), gih_bottom=lst(lambda j: 0.50 + 0.01 * j))
    return dict(
        available=True, set_code=set_code.upper(), version=1, signature="fake", built_at="2026-10-24T12:00:00",
        events=[dict(event=ev, fmt=f, label=lab, n_games=n, n_turn3=n - 50, n_turn4=n - 200, n_turn7=n // 2, win_rate=0.6,
                     on_play_share=0.5) for ev, f, lab, n in events],
        link=dict(n_replay_games=57000, n_linked=57000, n_with_phi=57000),
        idmap=dict(n_ids=1386, n_mapped=1358, mass_mapped=0.99998),
        simulator=dict(rows=rows, calibration=calib, keep_rules=keep, draw_bias=bias, n_trials=2000, land_bins=[15, 16, 17, 18]),
        tempo=tempo, curve_predictors=preds,
        cards={"bo3": dict(events=["TradSealed"], highlights=hl, n_cards=len(names)),
               "bo1": dict(events=["Sealed"], highlights=hl, n_cards=len(names))},
        notes=["Fake data for the GUI test mode."], timings=dict(ingest=1.0, stats=10.0, total=11.0))


def replay_card_stats(set_code: str, fmt: str = "bo3", n_jobs: int | None = None, refresh: bool = False,
                      progress: Callable[[float, str], None] | None = None, cancel=None) -> dict[int, dict]:
    """Plausible fake per-card replay statistics ({card_id: {...}}, same fields as the real `replay_card_stats`)."""
    time.sleep(_delay())
    out = {}
    for i, d in _CARDS.items():
        if d.get("is_land"):
            continue
        rng = random.Random(zlib.crc32(f"{d['name']}{fmt}".encode()))
        mv = float(d["mana_value"])
        seen = 400 + rng.randint(0, 800)
        castr = max(0.3, 0.97 - 0.06 * mv + rng.uniform(-0.05, 0.05))
        wr = 0.56 + rng.uniform(-0.06, 0.08)
        out[i] = dict(
            name=d["name"], rarity=d.get("rarity", "common"), mana_value=mv, n_deck=seen * 2, wr_deck=wr - 0.01, n_seen=seen,
            wr_seen=wr, wr_seen_shrunk=wr, n_unseen=seen, wr_unseen=wr - 0.04, n_cast=int(seen * castr), cast_rate=castr,
            wr_cast=wr + 0.04, wr_cast_shrunk=wr + 0.04, wr_deck_nocast=wr - 0.03, n_deck_nocast=seen,
            wr_deck_nocast_shrunk=wr - 0.03, wr_seen_nocast=wr - 0.02, n_seen_nocast=int(seen * (1 - castr)), cast_gap=0.07,
            mean_cast_turn=max(1.0, mv + 0.8 + rng.uniform(-0.2, 0.4)), mean_seen_turn=3.0, n_open=seen // 4,
            open_cast_rate=castr, open_cast_turn=mv + 1.2, n_early_long=seen // 3, early_cast_rate=castr, base_wr=0.58)
    return out


# --------------------------------------------------------------------------- new 17lands data check / download, set detection

datasets_items: list = []          # DatasetItem list returned by check_new_datasets (tests and demos fill it)
datasets_error: str = ""           # non-empty: the check reports being offline
datasets_dismissed: list = []      # urls passed to dismiss_datasets
fake_data_dir: str = str(Path(tempfile.gettempdir()) / "sealed_lab_fake_17lands")
datasets_fail: set = set()         # file names whose download fails
FAKE_NEW_SET = ""                  # tests set a set code (e.g. "NEWX"): the check also returns a brand-new set (Premier Draft + Sealed + draft data)


def datasets_data_dir() -> str:
    return fake_data_dir


def make_dataset_item(set_code: str = "TST", kind: str = "game", event: str = "TradSealed", status: str = "new",
                      size: int = 5_000_000, **kw):
    """A DatasetItem for the fake check (url/name derived from the arguments)."""
    from sealed_lab.ingest.datasets import DatasetItem

    name = f"{kind}_data_public.{set_code}.{event}.csv.gz"
    d = dict(url=f"https://data.17landscapes.com/analysis_data/{kind}_data/{name}", name=name, kind=kind,
             set_code=set_code, event=event, status=status, size=size, last_modified="2026-10-20T04:12:10+00:00",
             etag=f"etag-{name}", optional=kind == "draft", set_in_app=set_code in _files, set_has_model=set_code in _models,
             reason="not in your data folder" if status == "new" else "size differs")
    d.update(kw)
    return DatasetItem(**d)


def check_new_datasets(data_dir: str | None = None, force: bool = False):
    from sealed_lab.ingest.datasets import DatasetCheck

    time.sleep(_delay())
    if datasets_error:
        return DatasetCheck(data_dir=str(data_dir or fake_data_dir), error=datasets_error)
    with _lock:
        its = [i for i in datasets_items if force or i.url not in datasets_dismissed]
        if FAKE_NEW_SET:
            have = {Path(f.path).name for f in _files.get(FAKE_NEW_SET, [])}
            for item in (make_dataset_item(FAKE_NEW_SET, "game", "PremierDraft", "new", 60_000_000),
                         make_dataset_item(FAKE_NEW_SET, "game", "Sealed", "new", 25_000_000),
                         make_dataset_item(FAKE_NEW_SET, "draft", "PremierDraft", "new", 90_000_000)):
                if item.name not in have:
                    its.append(item)
    return DatasetCheck(items=its, data_dir=str(data_dir or fake_data_dir), n_remote=300, n_head=len(its),
                        checked_at=time.strftime("%Y-%m-%dT%H:%M:%S"))


def download_datasets(items, data_dir: str | None = None, progress: Callable[[float, str], None] | None = None, cancel=None):
    """Writes tiny stand-in files (no network), registers them like the real one and drops them from the pending list."""
    from sealed_lab.ingest.datasets import DatasetItem, DownloadReport

    its = [DatasetItem(**i) if isinstance(i, dict) else i for i in items]
    rep = DownloadReport()
    root = Path(data_dir or fake_data_dir)
    todo = [i for i in its if i.needs_download]
    for k, it in enumerate(todo):
        if cancel is not None and cancel.is_set():
            rep.cancelled = True
            break
        for step in range(5):
            if cancel is not None and cancel.is_set():
                rep.cancelled = True
                break
            if progress:
                progress((k + step / 5) / max(len(todo), 1), f"Downloading {it.name} ({k + 1}/{len(todo)})")
            time.sleep(_delay())
        else:
            if it.name in datasets_fail:
                rep.failed.append((it.name, "OSError: simulated failure"))
                continue
            dest = root / it.set_code / it.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"stub")
            rep.downloaded.append(str(dest))
            rep.nbytes += 4
            continue
        break
    rep.to_register = list(rep.downloaded) + [i.local_path for i in its if i.status == "unregistered" and i.local_path]
    if rep.to_register:
        rep.registered = add_files(rep.to_register)
        rep.stale_sets = sorted({f.set_code for f in rep.registered if f.kind == "game" and f.set_code
                                 and _models.get(f.set_code, {}).get("stale")})
    done = {i.url for i in its if i.name in {Path(p).name for p in rep.downloaded}} | \
           {i.url for i in its if i.status == "unregistered"}
    with _lock:
        datasets_items[:] = [i for i in datasets_items if i.url not in done]
    if progress:
        progress(1.0, "Download finished")
    return rep


def dismiss_datasets(items) -> None:
    with _lock:
        datasets_dismissed.extend(i.url if hasattr(i, "url") else i["url"] for i in items)


def detect_set(text: str) -> dict:
    """Same logic as the real one, over the fake card universe for every set that has a model."""
    from sealed_lab.deck import setdetect

    time.sleep(_delay())
    idx = _name_index()
    with _lock:
        sets = sorted(_models)
    return setdetect.detect(text, {s: idx for s in sets}).to_dict()


# --------------------------------------------------------------------------- guessed names, tracked folder, set overview

_index_lock = threading.Lock()
_fake_index = None


def _name_index():
    """The fake card universe as a NameIndex, built once (polars frames are not built from several threads at the same time)."""
    global _fake_index
    with _index_lock:
        if _fake_index is None:
            import polars as pl

            from sealed_lab.deck.names import NameIndex

            ids = sorted(_CARDS)
            _fake_index = NameIndex(pl.DataFrame({"card_id": ids, "name": [_CARDS[i]["name"] for i in ids],
                                                  "is_basic": [_CARDS[i]["name"] in _BASICS.values() for i in ids]}))
        return _fake_index


def check_pool(set_code: str, text: str) -> dict:
    """Same logic as the real one (deck.names.analyse_pool) over the fake card universe."""
    from sealed_lab.deck.names import analyse_pool

    time.sleep(_delay())
    return analyse_pool(text, _name_index())


def set_folders() -> dict[str, str]:
    return dict(_folders)


def set_set_folder(set_code: str, path: str | None) -> None:
    with _lock:
        if path:
            _folders[set_code.upper()] = str(path)
        else:
            _folders.pop(set_code.upper(), None)
        _scan_seen.clear()


SCAN_EVENTS = ("Sealed", "TradSealed", "PremierDraft", "TradDraft")      # the real scan registers these events ...
SCAN_GAME_EVENTS = SCAN_EVENTS + ("PickTwoDraft", "PickTwoTradDraft", "QuickDraft")      # ... and the game files of these


def _scanned(m) -> bool:
    return m.group(3) in SCAN_EVENTS or (m.group(1).lower() == "game" and m.group(3) in SCAN_GAME_EVENTS)


def _dataset_files(folder: Path, all_events: bool = False) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and (m := _NAME_RE.search(p.name)) and (all_events or _scanned(m)))


def scan_data_folders(data_dir: str | None = None, track: list[str] | None = None, skip_sets: list[str] | None = None,
                      progress=None, cancel=None):
    """Registers the dataset files found in the data folder's sub-folders of the known sets (and `track`), like the real scan."""
    from sealed_lab.ingest.folders import ScanReport

    root = Path(data_dir or fake_data_dir)
    scan_calls.append(dict(data_dir=str(root), track=list(track or []), skip_sets=list(skip_sets or [])))
    time.sleep(_delay())
    rep = ScanReport(data_dir=str(root))
    skip = {x.upper() for x in (skip_sets or [])}
    with _lock:
        known = set(_files) | {t.upper() for t in (track or [])}
    changed: set[str] = set()
    cands: dict[str, Path] = {}
    for sc in sorted(known):
        if sc in skip:
            rep.deferred.append(sc)
            continue
        folder = Path(_folders[sc]) if sc in _folders else root / sc
        for p in _dataset_files(folder):
            cands.setdefault(str(p), p)
    if root.is_dir():
        for p in sorted(root.glob("*")):
            if p.is_file() and (m := _NAME_RE.search(p.name)) and _scanned(m):
                cands.setdefault(str(p), p)
    for key, p in cands.items():
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        st = p.stat()
        sig = (st.st_size, st.st_mtime_ns)
        if _scan_seen.get(key) == sig:
            rep.skipped += 1
            continue
        fi = _detect(p)
        code = (fi.set_code or "").upper()
        if fi.kind == "unknown" or code not in known or code in skip:
            continue
        _scan_seen[key] = sig
        rep.scanned += 1
        with _lock:
            lst = _files.setdefault(code, [])
            if any(x.path == fi.path and x.fingerprint == fi.fingerprint for x in lst):
                continue
            lst[:] = [x for x in lst if not (x.kind == fi.kind and x.event == fi.event)] + [fi]
            if code in _models:
                _note_new_file(code, fi)
        rep.added.append(fi)
        changed.add(code)
    with _lock:
        for sc, lst in _files.items():       # registered files that were in the scanned folders and are gone
            for f in lst:
                pth = Path(f.path)
                try:
                    inside = root in pth.parents
                except ValueError:
                    inside = False
                if inside and not pth.exists() and f.path not in _missing.get(sc, []):
                    _missing.setdefault(sc, []).append(f.path)
        rep.missing = {sc: list(v) for sc, v in _missing.items() if v}
    rep.changed_sets = sorted(changed)
    return rep


def untracked_sets(data_dir: str | None = None) -> list[dict]:
    root = Path(data_dir or fake_data_dir)
    out: dict[str, dict] = {}
    if root.is_dir():
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            for p in _dataset_files(sub):
                m = _NAME_RE.search(p.name)
                code = m.group(2).upper()
                if code not in _files:
                    e = out.setdefault(code, dict(set_code=code, folder=str(sub), n_local=0, n_remote=0, events=[]))
                    e["n_local"] += 1
    for r in untracked_remote:
        if r["set_code"] not in _files:
            e = out.setdefault(r["set_code"], dict(set_code=r["set_code"], folder="", n_local=0, n_remote=0, events=[]))
            e["n_remote"] += len(r.get("events", [])) or 1
            e["events"] = list(r.get("events", []))
    return [out[k] for k in sorted(out)]


def dataset_files_for_set(set_code: str, data_dir: str | None = None):
    sc = set_code.upper()
    if (_models.get(sc) or {}).get("note"):                    # a ready-made set: what a calculation on this computer needs
        have = {(f.kind, f.event) for f in _files.get(sc, [])}
        return [make_dataset_item(sc, "game", ev, "needed") for ev in ("Sealed", "TradSealed") if ("game", ev) not in have]
    for r in untracked_remote:
        if r["set_code"] == sc:
            return [make_dataset_item(sc, "game", ev, "new") for ev in r.get("events", ["TradSealed"])]
    return []


def set_overview(set_code: str) -> dict:
    """Plausible fake overview (same keys as the real `api.set_overview`)."""
    sc = set_code.upper()
    m = _models.get(sc)
    files = [dict(name=Path(f.path).name, path=f.path, kind=f.kind, event=f.event or "", fmt=f.fmt or "", size=f.size, note=f.note,
                  date="2026-10-20", missing=f.path in _missing.get(sc, [])) for f in sorted(_files.get(sc, []), key=lambda f: ({"game": 0, "replay": 1, "draft": 2}.get(f.kind, 9), f.event or ""))]
    out = dict(set_code=sc, n_cards=len(_CARDS), games=dict(m["n_games"]) if m else {}, events={"draft": 83_410, "bo1": 8_020, "bo3": 3_390}
               if m else {}, date_range={"draft": ["2026-09-01", "2026-10-18"], "bo1": ["2026-09-01", "2026-10-18"],
                                         "bo3": ["2026-09-03", "2026-10-17"]} if m else {}, replay_games=57_000 if m else None,
               files=files, model=None)
    for f in _no_sealed(sc):                                   # (a Sealed format whose games were all left out has no row)
        out["events"].pop(f, None)
        out["date_range"].pop(f, None)
    if not m:
        return out
    if m.get("provisional"):
        out.update(events={"draft": 21_000}, date_range={}, replay_games=None)
        out["model"] = dict(built_at=m["built_at"], seconds=95.0, formats=list(m["formats"]), n_boot=16, code_version="0.1.0", components=[],
                            validation={}, deployed=None, castability=None, lam={}, top_cards={}, degraded=[], has_report=True,
                            provisional=dict(m["provisional"]))
        return out
    names = [d["name"] for d in _CARDS.values() if not d["is_land"]]
    val = {}
    for fmt, g0, lo0, hi0 in (("bo3", 0.0048, 0.0010, 0.0086), ("bo1", 0.0027, 0.0017, 0.0038)):
        if fmt in m["formats"]:
            val[fmt] = dict(status="ok", reason=None, gain_vs_B0=g0, lo_vs_B0=lo0, hi_vs_B0=hi0, gain_vs_B1=g0 * 0.7, ci_vs_B1=[lo0 * 0.4, hi0 * 0.9],
                            logloss=0.597, auc=0.69, calibration_slope=1.08 if fmt == "bo3" else 0.99, level_pp=1.9, level_ci=[0.9, 2.9],
                            n_holdout_games=1782, holdout_start="2026-10-05 12:00:00")
    comps = [dict(key=k, label=lab, applied=ap, mode="auto", reason=why) for k, lab, ap, why in (
        ("extra_draft", "Extra draft events (PickTwo / QuickDraft / Contender)", False, "not better than the standard draft events alone on the hold-out"),
        ("recency", "Recency weighting", False, "no half-life beat equal weights"),
        ("attributes", "Card-attribute prior", False, "worse on the hold-out in bo1"),
        ("crossset", "Cross-set prior", False, "below the materiality floor"),
        ("synergy", "Card-pair synergies", False, "the hold-out cannot tell"),
        ("archcond", "Archetype-conditional values", False, "the hold-out cannot tell"),
        ("matchups", "Opponent matchups", matchups_mode == "ok", "improves held-out log loss with a 95% CI above zero"),
        ("manasim", "Mana simulator v2", False, "no held-out gain"),
        ("castability", "Castability", True, "shipped as a safety constraint"))]
    for c_ in comps:
        if c_["key"] == "matchups":
            c_.update(mode="pooled", applied_formats=["bo3"] if c_["applied"] else [], source={"bo3": "pooled"} if c_["applied"] else {})
    out["model"] = dict(
        built_at=m["built_at"], seconds=468.6, formats=list(m["formats"]), n_boot=16, code_version="0.1.0", components=comps, validation=val,
        deployed=dict(components=["matchups", "castability"], fallback=False, reason="the deployed combination is not materially worse than the plain chain",
                      formats={f: dict(status="ok", gain=0.0034, lo=0.0004, hi=0.0070) for f in m["formats"]}),
        castability=dict(applied=True, mode="auto", reason="shipped as a safety constraint against extrapolation", rule="ships unless a format is materially worse"),
        lam={"draft": dict(lam=None, lam_se=None, source=None, sigma=0.082), "bo1": dict(lam=0.796, lam_se=0.047, source="draft", sigma=0.008),
             "bo3": dict(lam=None, lam_se=None, source="bo1", sigma=0.008)},
        top_cards={f: [dict(name=n, pp=0.95 - 0.2 * k, beta=0.04 - 0.008 * k, exposure=2400 + 100 * k) for k, n in enumerate(names[:5])]
                   for f in m["formats"]}, degraded=[], has_report=True)
    return out


def folder_set_codes(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in _dataset_files(Path(path), all_events=True):
        m = _NAME_RE.search(p.name)
        out[m.group(2).upper()] = out.get(m.group(2).upper(), 0) + 1
    return out


# --------------------------------------------------------------------------- deck search (fake)

_DS_EVENTS = [
    # event, label, fmt, bo3, max_wins, runs
    ("PremierDraft", "Premier Draft (Bo1)", "draft", False, 7, 40),
    ("TradDraft", "Traditional Draft (Bo3)", "draft", True, 3, 14),
    ("Sealed", "Sealed (Bo1)", "bo1", False, 7, 18),
    ("TradSealed", "Traditional Sealed (Bo3)", "bo3", True, 3, 8),
]


def deck_search_cards(set_code: str) -> list[str]:
    _guard(set_code)
    time.sleep(_delay())
    return sorted(d["name"] for d in _CARDS.values() if d["name"] not in _BASICS.values())


def deck_search_events(set_code: str) -> list[dict]:
    _guard(set_code)
    time.sleep(_delay())
    return [dict(event=e, label=lab, fmt=f, bo3=b, max_wins=mw, n_runs=n, n_games=n * (5 if b else 9))
            for e, lab, f, b, mw, n in _DS_EVENTS if (not _is_pick_set(set_code) or e == "PremierDraft") and f not in _no_sealed(set_code)]


def _is_pick_set(set_code: str) -> bool:
    """A set whose model is provisional (17Lands pick files only): its Deck Search is the pick-deck one (Premier Draft decks only)."""
    return bool((_models.get(set_code.upper()) or {}).get("provisional"))


def _fake_needs_games(set_code: str) -> None:
    from sealed_lab import provisional

    if _is_pick_set(set_code):
        raise ValueError(provisional.UNAVAILABLE)


def _ds_line(cid: int, n: int) -> dict:
    d = _CARDS[cid]
    basic = d["is_land"] and d["name"] in _BASICS.values()
    return dict(card_id=cid, name=d["name"], n=n, is_land=d["is_land"], is_basic=basic, is_creature=d["is_creature"],
                mana_value=d["mana_value"], colors=d["colors"], types="Land" if d["is_land"] else "Creature" if d["is_creature"] else "Instant",
                rarity="common")


def _ds_runs(set_code: str, cid: int | None) -> list[dict]:
    spells = [i for i, d in _CARDS.items() if not d["is_land"] and i != cid]
    out = []
    for e, lab, fmt, bo3, max_wins, n_runs in _DS_EVENTS:
        if fmt in _no_sealed(set_code):
            continue
        for k in range(n_runs):
            rng = random.Random(f"{set_code}/{cid}/{e}/{k}")
            wins = rng.randint(0, max_wins)
            losses = rng.randint(0, 3 if max_wins == 7 else 2) if wins < max_wins else rng.randint(0, 2)
            games = max(wins + losses, 1) if not bo3 else max(wins + losses, 1) * 2
            gw = games if rng.random() < 0.7 else max(1, games // 2)
            base_cards = [(cid, 1)] if cid is not None else []
            main = base_cards + [(i, 1) for i in rng.sample(spells, 23 - len(base_cards))]
            main += [(_BASIC_ID[c], 4 + (j % 2)) for j, c in enumerate("UR")] + [(_DUAL_ID, 1)]
            lines = sorted((_ds_line(i, n) for i, n in main), key=lambda x: (x["is_land"], x["mana_value"], x["name"]))
            sb = [_ds_line(i, 1) for i in rng.sample(spells, 6)] if e in ("Sealed", "TradSealed") else None
            nb = 2 if gw < games else 1
            col = rng.choice(["UR", "UR+G", "BG", "WU"])
            skill = round(rng.uniform(0.48, 0.65), 3)
            out.append(dict(
                draft_id=f"{e}-{k:03d}", event=e, event_label=lab, fmt=fmt, bo3=bo3, wins=wins, losses=losses, games=games,
                match_wins=wins if bo3 else 0, match_losses=losses if bo3 else 0, incomplete_matches=0,
                record=f"{wins}\u2013{losses}", win_rate=wins / max(wins + losses, 1), max_wins=max_wins, trophy=wins >= max_wins,
                score=wins * 10 - losses, date=f"2026-{1 + rng.randint(0, 8):02d}-{1 + rng.randint(0, 27):02d} {rng.randint(8, 22):02d}:{rng.randint(0, 59):02d}",
                rank=rng.choice(["Gold", "Platinum", "Diamond", "Mythic", ""]), skill=skill, colors=col,
                n_builds=nb, build_index=0, deck_key=f"{e}-{k}", copies=1 if cid is not None else 0,
                games_with_card=gw if cid is not None else games, wins_with_card=min(wins, gw),
                build_games=gw, build_wins=min(wins, gw), n_cards=sum(n for _i, n in main),
                n_lands=sum(x["n"] for x in lines if x["is_land"]),
                main=lines, sideboard=sb,
                sideboard_note="" if sb is not None else "Draft sideboards are not stored in the corpus (only the main deck).",
                **_fake_model_score(f"{e}-{k}", fmt)))
    return out


def _fake_model_score(key: str, fmt: str) -> dict:
    """A stable made-up model score for a fake Sealed run (draft runs have none), independent of the run generator's random stream."""
    if fmt not in ("bo1", "bo3"):
        return dict(model_q=None, model_score=None)
    import random as _r

    g = _r.Random(key)
    q = round(g.uniform(0.45, 0.62), 4)
    return dict(model_q=q, model_score=round((q - 0.45) / 0.17 * 100, 1))


_RANK_ORDER = {"bronze": 1, "silver": 2, "gold": 3, "platinum": 4, "diamond": 5, "mythic": 6}


def _ds_resolve(card) -> int:
    if isinstance(card, int):
        if card in _CARDS:
            return card
        raise ValueError(f"Unknown card: {card}")
    cid = _BY_NAME.get(str(card).strip().casefold())
    if cid is None or (_CARDS[cid]["is_land"] and _CARDS[cid]["name"] in _BASICS.values()):
        raise ValueError(f"Unknown card: {card}")
    return cid


def _ds_filter_days(rows: list[dict], days: int | None) -> tuple[list[dict], str | None]:
    if not days or int(days) <= 0 or not rows:
        return rows, None
    dates = [datetime.strptime(r["date"][:10], "%Y-%m-%d") for r in rows if r.get("date")]
    if not dates:
        return rows, None
    cut = max(dates) - timedelta(days=int(days))
    cut_s = cut.strftime("%Y-%m-%d")
    return [r for r in rows if r.get("date", "")[:10] >= cut_s], cut_s


_FAKE_SCORED: set[str] = set()


def deck_model_scores(set_code: str, progress=None, cancel=None) -> int:
    _guard(set_code)
    if progress is not None:
        progress(0.5, "Scoring real decks with the model")
    _FAKE_SCORED.add(set_code.upper())
    return len(_ds_runs(set_code.upper(), None))


def has_deck_model_scores(set_code: str) -> bool:
    return set_code.upper() in _FAKE_SCORED


def search_decks(set_code: str, card=None, events=None, sort: str = "result", min_games: int = 3, min_card_share: float = 0.5,
                 limit: int = 200, offset: int = 0, *, include_cards=None, exclude_cards=None, in_pool_only=None,
                 colors=None, color_match: str = "exact", splash=None, min_skill=None, min_rank=None, ranks=None,
                 trophy_only: bool = False, min_lands=None, max_lands=None, days: int | None = None,
                 with_analytics: bool = True) -> dict:
    _guard(set_code)
    time.sleep(_delay())
    cid = _ds_resolve(card) if (card is not None and (not isinstance(card, str) or card.strip())) else None
    inc_ids = []
    for item in (include_cards or []):
        c_ref, mn = (item[0], int(item[1])) if isinstance(item, (tuple, list)) else (item, 1)
        ic = _ds_resolve(c_ref)
        inc_ids.append((ic, mn))
        if cid is None:
            cid = ic
    excl_ids = {_ds_resolve(c) for c in (exclude_cards or [])}
    pool_ids = {_ds_resolve(c) for c in (in_pool_only or [])}
    runs = _ds_runs(set_code.upper(), cid)
    pick_set = _is_pick_set(set_code)
    if pick_set:        # the pick-deck search: Premier Draft decks rebuilt from pick data, drafted pool as the sideboard, scored as Bo1
        spells_all = [i for i, d in _CARDS.items() if not d["is_land"]]
        runs = [dict(r, drafted_pool=True, event_label="Premier Draft (Bo1)", n_builds=1,
                     sideboard=[_ds_line(i, 1) for i in random.Random(r["draft_id"]).sample(spells_all, 6)],
                     **_fake_model_score(r["draft_id"], "bo1"))
                for r in runs if r["event"] == "PremierDraft"]
        events = None if events is None else [e for e in events if e == "PremierDraft"]

    def _ok_card(r: dict) -> bool:
        m = {c["card_id"]: c["n"] for c in r["main"]}
        if any(m.get(ic, 0) < mn for ic, mn in inc_ids):
            return False
        if any(m.get(ec, 0) > 0 for ec in excl_ids | pool_ids):
            return False
        if pool_ids:
            sb = {c["card_id"]: c["n"] for c in (r.get("sideboard") or [])}
            if not all(sb.get(pc, 0) > 0 for pc in pool_ids):
                return False
        return True

    runs = [r for r in runs if _ok_card(r)]
    allowed = [r for r in runs if r["games"] >= min_games and (cid is None or r["games_with_card"] / r["games"] >= min_card_share)]
    if events is not None:
        allowed = [r for r in allowed if r["event"] in events]
    if colors:
        cl = colors.strip().lower()
        def _mc(r): return str(r["colors"]).split("+")[0]
        if cl == "mono":
            allowed = [r for r in allowed if len(_mc(r)) == 1]
        elif cl == "2c":
            allowed = [r for r in allowed if len(_mc(r)) == 2]
        elif cl in ("3c+", "3+"):
            allowed = [r for r in allowed if len(_mc(r)) >= 3]
        else:
            want = "".join(c for c in "WUBRG" if c in colors.upper())
            if color_match == "include":
                allowed = [r for r in allowed if all(c in _mc(r) for c in want)]
            else:
                allowed = [r for r in allowed if "".join(c for c in "WUBRG" if c in _mc(r)) == want]
    if splash:
        sp = splash.strip().lower()
        if sp == "none":
            allowed = [r for r in allowed if "+" not in r["colors"]]
        elif sp == "any":
            allowed = [r for r in allowed if "+" in r["colors"]]
        elif len(sp) == 1 and sp.upper() in "WUBRG":
            allowed = [r for r in allowed if "+" in r["colors"] and sp.upper() in r["colors"].split("+", 1)[1]]
    if min_skill is not None and min_skill > 0:
        allowed = [r for r in allowed if (r.get("skill") or 0.0) >= float(min_skill)]
    if min_rank:
        tier = _RANK_ORDER.get(min_rank.strip().lower(), 0)
        allowed = [r for r in allowed if _RANK_ORDER.get(str(r.get("rank") or "").lower(), 0) >= tier]
    if ranks:
        want_r = {str(x).lower() for x in ranks}
        allowed = [r for r in allowed if str(r.get("rank") or "").lower() in want_r]
    if trophy_only:
        allowed = [r for r in allowed if r["trophy"]]
    if min_lands:
        allowed = [r for r in allowed if r["n_lands"] >= int(min_lands)]
    if max_lands:
        allowed = [r for r in allowed if r["n_lands"] <= int(max_lands)]
    allowed, cut_s = _ds_filter_days(allowed, days)
    if sort == "model":
        deck_model_scores(set_code)
    if set_code.upper() not in _FAKE_SCORED:
        allowed = [dict(r, model_q=None, model_score=None) for r in allowed]

    key = {"result": lambda r: (r["trophy"], r["win_rate"], r["wins"]), "win_rate": lambda r: (r["win_rate"], r["games"]),
           "newest": lambda r: r["date"], "oldest": lambda r: r["date"],
           "model": lambda r: (r.get("model_score") is not None, r.get("model_score") or 0.0)}[sort]
    allowed.sort(key=key, reverse=sort != "oldest")
    count = lambda rs: {e: sum(1 for r in rs if r["event"] == e) for e, *_ in _DS_EVENTS}
    page = allowed[offset:offset + limit] if limit else allowed[offset:]
    cast_summary, cast_note = None, None
    if cid is not None:
        if pick_set:
            cast_note = "This set has only pick data: its decks were never played in recorded games."
        else:
            page = [dict(r, cast=dict(games=r["games"], times=r["games"] + 1, games_cast=max(1, r["games"] - 1), first_turn=3.2))
                    for r in page]
            tg = sum(r["games"] for r in allowed)
            cast_summary = dict(runs=len(allowed), games=tg, times=tg + len(allowed), games_cast=max(0, tg - len(allowed)),
                                first_turn=3.4, per_game=(tg + len(allowed)) / tg if tg else 0.0)
            cast_note = "Cast counts come from 17Lands replay data and cover each player's first 12 turns."

    analytics = None
    if with_analytics:
        tot_g = sum(r["games"] for r in allowed)
        tot_w = sum(r["wins"] for r in allowed)
        avg_wr = tot_w / tot_g if tot_g else None
        by_c: dict[str, list[dict]] = {}
        for r in allowed:
            mc = r["colors"].split("+")[0]
            by_c.setdefault(mc, []).append(r)
        by_color = []
        for mc, rs in sorted(by_c.items(), key=lambda kv: -len(kv[1])):
            gg = sum(x["games"] for x in rs)
            ww = sum(x["wins"] for x in rs)
            wr = ww / gg if gg else None
            by_color.append(dict(colors=mc, runs=len(rs), share=len(rs) / max(len(allowed), 1), games=gg,
                                 raw_wr=wr, avg_skill=0.56))
        comp_counts: dict[int, int] = {}
        for r in allowed:
            for c in r["main"]:
                if not c["is_land"] and c["card_id"] != cid:
                    comp_counts[c["card_id"]] = comp_counts.get(c["card_id"], 0) + 1
        companions = [
            dict(card_id=c, name=_CARDS[c]["name"], pct_in_matches=n / max(len(allowed), 1), base_pct=0.25,
                 lift=(n / max(len(allowed), 1)) / 0.25, wr=avg_wr, n_runs=n)
            for c, n in sorted(comp_counts.items(), key=lambda kv: -kv[1])[:6]
        ] if allowed else []
        play_profile = dict(n_games=tot_g, oh_games=max(1, tot_g // 4), oh_wr=(avg_wr or 0.5) + 0.03, oh_delta=0.035,
                            drawn_games=max(1, tot_g // 3), drawn_wr=(avg_wr or 0.5) + 0.015, drawn_delta=0.02,
                            unseen_games=max(1, tot_g // 3), unseen_wr=(avg_wr or 0.5) - 0.005,
                            replay=dict(n_seen=max(10, tot_g // 2), n_cast=max(8, tot_g // 3), cast_rate=0.78,
                                        mean_cast_turn=3.4, open_cast_rate=0.84, open_cast_turn=2.9,
                                        n_cand1=max(25, tot_g // 3), cand1_keep_rate=0.92, base_keep_rate=0.90, keep_delta=0.02,
                                        n_cand2=4, cand2_keep_rate=None,
                                        turn_hist=[dict(turn="2", count=10, share=0.25), dict(turn="3", count=18, share=0.45),
                                                   dict(turn="4", count=12, share=0.30)])) if (cid is not None and allowed) else None
        analytics = dict(
            n_runs=len(allowed), n_games=tot_g, avg_wr=avg_wr,
            trophy_rate=sum(1 for r in allowed if r["trophy"]) / len(allowed) if allowed else None,
            by_color=by_color,
            main_vs_splash=(dict(main=dict(runs=max(1, len(allowed) - 2), games=max(1, tot_g - 6), wr=avg_wr),
                                 splash=dict(runs=min(2, len(allowed)), games=min(6, tot_g), wr=(avg_wr or 0.5) - 0.02))
                            if cid is not None and allowed else None),
            by_copies=[dict(copies="1", runs=len(allowed), games=tot_g, wr=avg_wr)] if (cid is not None and allowed) else [],
            companions=companions,
            inclusion_gap=dict(all_rate=0.72, all_n=25, top_rate=0.86, top_n=12) if (cid is not None and allowed) else None,
            play_profile=play_profile, pool_kind="drafted" if pick_set else "sealed",
        )

    return dict(set_code=set_code.upper(), card=_CARDS[cid]["name"] if cid is not None else None, card_id=cid,
                total=len(allowed), total_all=len(runs), shown=len(page), offset=offset,
                by_event=count(allowed), by_event_all=count(runs), sort=sort, min_games=min_games,
                min_card_share=min_card_share, days=days, date_cutoff=cut_s, analytics=analytics, results=page,
                cast_summary=cast_summary, cast_note=cast_note)


def search_similar_pools(set_code: str, pool_counts: dict, events=None, min_skill=None, trophy_only: bool = False,
                         limit: int = 50, min_games: int = 3, days: int | None = None) -> dict:
    _guard(set_code)
    _fake_needs_games(set_code)
    time.sleep(_delay())
    if not pool_counts:
        return dict(set_code=set_code.upper(), total=0, shown=0, n_pool_cards=0, days=days, date_cutoff=None, color_breakdown=[], results=[])
    runs = [dict(r) for r in _ds_runs(set_code.upper(), None) if r["event"] in ("Sealed", "TradSealed") and r["games"] >= min_games]
    if events:
        runs = [r for r in runs if r["event"] in events]
    if min_skill:
        runs = [r for r in runs if (r.get("skill") or 0.0) >= float(min_skill)]
    if trophy_only:
        runs = [r for r in runs if r["trophy"]]
    runs, cut_s = _ds_filter_days(runs, days)
    scored = set_code.upper() in _FAKE_SCORED
    for i, r in enumerate(runs):
        r["similarity"] = max(0.25, round(0.82 - 0.015 * i, 3))
        r["shared_count"] = max(5, 18 - i // 2)
        r["shared_cards"] = [c["name"] for c in r["main"][:5] if not c["is_land"]]
        if not scored:
            r["model_q"] = None
            r["model_score"] = None
    cb = [dict(colors="UR", runs=max(1, len(runs) // 2), share=0.5, games=40, avg_wr=0.58,
               model_median=66.0 if scored else None, model_best=91.0 if scored else None, model_n=len(runs) // 2 if scored else 0),
          dict(colors="WU", runs=max(1, len(runs) // 3), share=0.33, games=26, avg_wr=0.54,
               model_median=58.0 if scored else None, model_best=84.0 if scored else None, model_n=len(runs) // 3 if scored else 0)] if runs else []
    page = runs[:limit]
    return dict(set_code=set_code.upper(), total=len(runs), shown=len(page),
                n_pool_cards=sum(int(v) for v in pool_counts.values()), days=days, date_cutoff=cut_s,
                color_breakdown=cb, results=page)


def search_rebuilds(set_code: str, card=None, events=None, min_skill=None, rescue_only: bool = False,
                    color_pivot_only: bool = False, limit: int = 200, offset: int = 0, days: int | None = None,
                    min_changes: int = 5, sort_by: str = "default", sort_desc: bool = True) -> dict:
    _guard(set_code)
    _fake_needs_games(set_code)
    time.sleep(_delay())
    cid = _ds_resolve(card) if (card is not None and (not isinstance(card, str) or card.strip())) else None
    runs = [r for r in _ds_runs(set_code.upper(), cid) if r["n_builds"] > 1]
    if events:
        runs = [r for r in runs if r["event"] in events]
    if min_skill:
        runs = [r for r in runs if (r.get("skill") or 0.0) >= float(min_skill)]
    runs, cut_s = _ds_filter_days(runs, days)
    scored = set_code.upper() in _FAKE_SCORED
    min_ch = max(1, int(min_changes)) if min_changes is not None else 1
    out = []
    qual_all = 0
    piv_all = 0
    res_all = 0
    deltas: list[float] = []
    b0_scores: list[float] = []
    b1_scores: list[float] = []
    for i, r in enumerate(runs):
        pivot = (i % 2 == 0)
        rescue = (i % 3 == 0)
        main = r["main"]
        spells = [c for c in main if not c["is_land"]]
        n_ch = 6 if (i % 3 != 2) else 3
        if n_ch < min_ch:
            continue
        qual_all += 1
        if pivot:
            piv_all += 1
        if rescue:
            res_all += 1
        b0_sc = b1_sc = sc_d = None
        if scored and r["fmt"] in ("bo1", "bo3"):
            b1_sc = float(r.get("model_score") or 68.0)
            b0_sc = max(5.0, round(b1_sc - (18.0 if rescue else 9.0 if pivot else -4.0), 1))
            sc_d = round(b1_sc - b0_sc, 1)
            b0_scores.append(b0_sc)
            b1_scores.append(b1_sc)
            deltas.append(sc_d)
        if rescue_only and not rescue:
            continue
        if color_pivot_only and not pivot:
            continue
        added = spells[:min(n_ch, len(spells))]
        cut = spells[min(n_ch, len(spells)):min(2 * n_ch, len(spells))]
        builds = [
            dict(build_index=0, deck_key=f"{r['deck_key']}-0", games=2, wins=0 if rescue else 1, losses=2 if rescue else 1,
                 colors="BG" if pivot else r["colors"], main=main, added=[], cut=[], cards_changed=0,
                 model_q=None, model_score=b0_sc),
            dict(build_index=1, deck_key=f"{r['deck_key']}-1", games=max(2, r["games"] - 2), wins=max(1, r["wins"] - (0 if rescue else 1)),
                 losses=max(0, r["losses"] - (2 if rescue else 1)), colors=r["colors"], main=main, added=added, cut=cut, cards_changed=n_ch,
                 model_q=r.get("model_q") if scored else None, model_score=b1_sc),
        ]
        rr = dict(r, colors=(f"BG → {r['colors']}" if pivot else r["colors"]), b0_record="0–2" if rescue else "1–1",
                  after_record=f"{builds[1]['wins']}–{builds[1]['losses']}", color_pivot=pivot, is_rescue=rescue,
                  b0_model_score=b0_sc, b1_model_score=b1_sc, model_score_delta=sc_d,
                  wr_gain=0.45 if rescue else 0.15, cards_changed=n_ch, builds=builds)
        out.append(rr)
    def _reb_sort_key(row: dict):
        if sort_by == "record":
            return (False, (row["score"], -row["losses"], row["win_rate"]))
        if sort_by == "before_after":
            return (False, (1 if row["is_rescue"] else 0, row["wr_gain"]))
        if sort_by == "model_delta":
            d = row.get("model_score_delta")
            return (d is None, 0.0 if d is None else float(d))
        if sort_by == "format":
            return (False, str(row.get("event_label") or "").lower())
        if sort_by == "colors":
            return (False, str(row.get("colors") or "").lower())
        if sort_by == "changed":
            return (False, int(row.get("cards_changed") or 0))
        if sort_by == "date":
            return (False, str(row.get("date") or ""))
        if sort_by == "skill":
            sk = row.get("skill")
            return (sk is None, 0.0 if sk is None else float(sk))
        return (False, (1 if row["is_rescue"] else 0, row.get("model_score_delta") if row.get("model_score_delta") is not None else -1e9, row["cards_changed"]))

    present = [x for x in out if not _reb_sort_key(x)[0]]
    missing = [x for x in out if _reb_sort_key(x)[0]]
    present.sort(key=lambda x: _reb_sort_key(x)[1], reverse=(True if sort_by == "default" else bool(sort_desc)))
    out = present + missing
    page = out[offset:offset + limit] if limit else out[offset:]
    def _med(xs: list[float]) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        m = len(s) // 2
        return float(s[m]) if len(s) % 2 else float(0.5 * (s[m - 1] + s[m]))
    analytics = dict(
        n_multi=qual_all, min_changes=min_ch,
        pct_color_pivot=(piv_all / qual_all) if qual_all else 0.0,
        n_rescues=res_all,
        has_model_scores=scored,
        n_scored=len(deltas),
        median_before_score=_med(b0_scores),
        median_after_score=_med(b1_scores),
        median_score_delta=_med(deltas),
        pct_improved=(sum(1 for d in deltas if d > 0) / len(deltas)) if deltas else None,
    )
    return dict(set_code=set_code.upper(), card=_CARDS[cid]["name"] if cid is not None else None, card_id=cid,
                total=len(out), shown=len(page), offset=offset, days=days, date_cutoff=cut_s, min_changes=min_ch,
                analytics=analytics, results=page)


def search_sideboarding(set_code: str, card=None, events=None, my_colors=None, opp_colors=None,
                        on_play=None, min_skill=None, limit: int = 100, days: int | None = None,
                        pool_cards=None) -> dict:
    _guard(set_code)
    _fake_needs_games(set_code)
    time.sleep(_delay())
    cid = _ds_resolve(card) if (card is not None and (not isinstance(card, str) or card.strip())) else None
    pool_cids = {_ds_resolve(c) for c in pool_cards if _BY_NAME.get(str(c).strip().casefold()) is not None or isinstance(c, int)} if pool_cards is not None else None
    runs = [r for r in _ds_runs(set_code.upper(), cid) if r["bo3"]]
    if events:
        runs = [r for r in runs if r["event"] in events]
    if min_skill:
        runs = [r for r in runs if (r.get("skill") or 0.0) >= float(min_skill)]
    runs, cut_s = _ds_filter_days(runs, days)
    matches = []
    for i, r in enumerate(runs[:limit]):
        oc = ["WU", "BR", "BG", "RG", "UR"][i % 5]
        if opp_colors and oc != opp_colors.upper():
            continue
        if my_colors and r["colors"].split("+")[0] != my_colors.upper():
            continue
        g2p = (i % 2 == 0)
        if on_play is not None and g2p != bool(on_play):
            continue
        spells = [c for c in r["main"] if not c["is_land"]]
        in_c = spells[:2]
        out_c = spells[2:4]
        matches.append(dict(
            draft_id=r["draft_id"], event=r["event"], event_label=r["event_label"], fmt=r["fmt"], bo3=True,
            match_number=1, record="W (2–1)" if r["wins"] >= r["losses"] else "L (1–2)",
            match_won=r["wins"] >= r["losses"], g1_won=(i % 2 == 1), g2_on_play=g2p,
            colors=r["colors"], opp_colors=oc, date=r["date"], rank=r["rank"], skill=r["skill"],
            in_cards=in_c, out_cards=out_c, n_swapped=len(in_c), n_cards=r["n_cards"], n_lands=r["n_lands"],
            main=r["main"], sideboard=r["sideboard"], sideboard_note=r["sideboard_note"],
        ))
    spells_all = [i for i, d in _CARDS.items() if not d["is_land"]]
    if pool_cids is not None:
        spells_in = [c for c in spells_all if c in pool_cids]
    else:
        spells_in = spells_all
    top_in = [dict(card_id=c, name=_CARDS[c]["name"], count=12 - k, rate=0.35 - 0.03 * k,
                   strong_count=max(1, 7 - k), strong_rate=max(0.05, 0.42 - 0.04 * k),
                   post_games=20 - k, post_wr=0.58, post_wr_lo=0.38, post_wr_hi=0.76)
              for k, c in enumerate(spells_in[:6])] if matches else []
    top_out = [dict(card_id=c, name=_CARDS[c]["name"], count=10 - k, rate=0.30 - 0.02 * k,
                    strong_count=max(1, 6 - k), strong_rate=max(0.05, 0.36 - 0.04 * k),
                    post_games=18 - k, post_wr=0.52, post_wr_lo=0.31, post_wr_hi=0.72)
               for k, c in enumerate(spells_in[6:12] or spells_in[:4])] if matches else []
    cs = dict(n_in=8, n_out=4, in_rate=0.36, out_rate=0.18, top_in_count=5, top_out_count=2,
              top_in_rate=0.45, top_out_rate=0.15,
              in_post_games=14, in_post_wr=0.61, in_post_lo=0.36, in_post_hi=0.82,
              out_post_games=8, out_post_wr=0.50, out_post_lo=0.22, out_post_hi=0.78,
              in_on_play=3, in_on_draw=5) if (cid is not None and matches) else None
    by_opp = [dict(opp_colors="BR", n_in=4, n_out=1, net=3), dict(opp_colors="WU", n_in=2, n_out=2, net=0)] if (cid is not None and matches) else []
    return dict(
        set_code=set_code.upper(), card=_CARDS[cid]["name"] if cid is not None else None, card_id=cid,
        total_postboard=len(runs) * 2, boarded_matches=len(runs), boarded_rate=0.5 if runs else 0.0,
        n_strong_boarded=max(5, len(runs) // 2) if runs else 0, sorted_by="strong",
        pool_filtered=bool(pool_cids is not None),
        days=days, date_cutoff=cut_s,
        card_summary=cs, top_in=top_in if cid is None else [], top_out=top_out if cid is None else [],
        by_opp_colors=by_opp,
        common_cut_for=[dict(card_id=spells_all[3], name=_CARDS[spells_all[3]]["name"], count=4, share=0.5)] if (cid is not None and matches) else [],
        common_in_for=[dict(card_id=spells_all[4], name=_CARDS[spells_all[4]]["name"], count=3, share=0.75)] if (cid is not None and matches) else [],
        matches=matches,
    )


def deck_search_text(set_code: str, result: dict) -> str:
    lines = ["Deck"] + [f"{c['n']} {c['name']}" for c in result.get("main") or []]
    if result.get("sideboard"):
        lines += ["", "Sideboard"] + [f"{c['n']} {c['name']}" for c in result["sideboard"]]
    return "\n".join(lines) + "\n"


def deck_draft_availability(set_code: str, event: str) -> tuple[bool, str]:
    from sealed_lab import config as _cfg, deck_draft as _dd

    sc = str(set_code or "").strip().upper()
    ev = str(event or "").strip()
    if not sc:
        return False, "No set selected."
    if not ev:
        return False, "The event of this deck is not known."
    if _dd.is_sealed_event(ev):
        return False, _dd.SEALED_REASON
    with _lock:
        dfiles = [f for f in _files.get(sc, []) if f.kind == "draft"]
    canon = _cfg.canonical_event(ev) or ev
    if any((_cfg.canonical_event(f.event) or f.event) == canon for f in dfiles):
        return True, ""
    if canon == "ContenderDraft" and any(
        (_cfg.canonical_event(f.event) or f.event) == "PremierDraft" and _cfg.is_combined_file(f.path)
        for f in dfiles
    ):
        return True, ""
    return False, _dd.NO_PICK_FILE_REASON


def deck_draft(set_code: str, event: str, draft_id: str, *, cancel=None) -> dict:
    """Fake Deck Search 'Show draft' backend (deterministic TST packs & picks, supports 1-pick, Pick Two, cancel)."""
    from sealed_lab import deck_draft as _dd, live_pick
    from sealed_lab.types import Cancelled

    _guard(set_code)
    sc = str(set_code or "").strip().upper()
    ev = str(event or "").strip()
    did = str(draft_id or "").strip()
    ok, reason = deck_draft_availability(sc, ev)
    if not ok:
        return _dd._empty_result(sc, ev, did, reason)
    wait_s = max(_delay(), float(fake_deck_draft_delay or 0.0))
    steps = max(1, int(round(wait_s / 0.01)))
    for _ in range(steps):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        time.sleep(wait_s / steps)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if not did or did in fake_deck_draft_missing:
        return _dd._empty_result(sc, ev, did, _dd.NOT_FOUND_REASON)

    info = card_info(sc)
    rows = [
        dict(
            card_id=cid,
            name=d["name"],
            colors=d["colors"],
            mana_value=float(d["mana_value"]),
            rarity=d["rarity"],
            is_land=bool(d["is_land"]),
            is_basic=bool(d["is_basic"]),
            produces=d.get("produces") or "",
            beta=_beta(cid),
            se=0.011,
            exposure=4800.0,
        )
        for cid, d in info.items()
    ]
    spells = sorted(cid for cid, d in info.items() if not d["is_land"])
    is_pick_two = "picktwo" in ev.lower() or did.lower().startswith("picktwo")
    picks: list[dict] = []
    if is_pick_two:
        for p in (1, 2, 3):
            for k in range(1, 8):
                rng = random.Random(f"fakedeckdraft-{did}-{p}-{k}")
                n_pack = max(2, 16 - 2 * k)
                pack_ids = rng.sample(spells, min(n_pack, len(spells)))
                pack_names = [info[c]["name"] for c in pack_ids]
                by_val = sorted(pack_ids, key=lambda c: -_beta(c))
                p1 = info[by_val[0]]["name"]
                p2 = info[by_val[min(len(by_val) - 1, 2 if k % 3 == 0 else 1)]]["name"]
                picks.append(dict(pack=p, pick=k, pack_cards=pack_names, picked=p1, pick_2=p2, picked_all=[p1, p2], time=""))
    else:
        for p in (1, 2, 3):
            for k in range(1, 15):
                rng = random.Random(f"fakedeckdraft-{did}-{p}-{k}")
                pack_ids = rng.sample(spells, min(15 - k, len(spells)))
                pack_names = [info[c]["name"] for c in pack_ids]
                if k == 2 and p == 1:
                    pack_names.append("Mystery Preview Card")
                by_val = sorted(pack_ids, key=lambda c: -_beta(c))
                picked = info[by_val[min(len(by_val) - 1, 2 if k % 4 == 0 else 0)]]["name"]
                picks.append(dict(pack=p, pick=k, pack_cards=pack_names, picked=picked, time=""))

    fmt_req = _dd.review_format(ev)
    m_fmts = (_models.get(sc) or {}).get("formats") or []
    used_fmt = fmt_req if fmt_req in m_fmts else fmt_req[1:]
    from_label = ("Draft " if used_fmt.startswith("d") else "Sealed ") + f"Bo{used_fmt[-1]}" + ("" if used_fmt.startswith("d") else " (no draft model)")
    pending = sc in _deck_help_pending
    help_map = None if pending else _fake_deck_help(sc, used_fmt)
    rev = live_pick.pick_review_from_rows(
        sc, used_fmt, picks, rows, floor_pp=-1.5, help_pp=help_map, include_pack=True,
    )
    known_names = {d["name"] for d in info.values()}
    for r, e in zip(rev, picks):
        pc = list(e["pack_cards"])
        r["pack_cards"] = pc
        r["picks"] = [n for n in (r.get("picked_names") or []) if n] if r.get("pick_two") else ([r["picked_name"]] if r.get("picked_name") else [])
        r["pack_ranked"] = _dd._append_pack_basics(pc, list(r.get("pack_ranked") or []))
        r["n_known"] = sum(1 for c in pc if c in known_names)
        r["n_unknown"] = len(pc) - r["n_known"]
        r["values_from"] = from_label
        r["values_fmt"] = used_fmt

    rng_meta = random.Random(f"fakedeckdraft-meta-{did}")
    wins = rng_meta.choice([5, 6, 7])
    losses = rng_meta.choice([1, 2, 3]) if wins < 7 else rng_meta.choice([0, 1, 2])
    wr_b = rng_meta.choice([0.56, 0.58, 0.60, 0.62])
    return {
        "available": True,
        "reason": "",
        "rows": rev,
        "values_from": from_label,
        "values_fmt": used_fmt,
        "note": live_pick.PICK_REVIEW_NOTE,
        "disclaimer": _dd.DECK_DRAFT_DISCLAIMER,
        "set_code": sc,
        "event": ev,
        "draft_id": did,
        "deck_help_pending": pending,
        "rank": rng_meta.choice(["Gold", "Platinum", "Diamond", "Mythic"]),
        "wins": wins,
        "losses": losses,
        "record": f"{wins}\u2013{losses}",
        "win_rate_bucket": wr_b,
        "win_rate_range": _dd.format_win_rate_range(wr_b),
        "pick_two": is_pick_two,
    }


def deck_logit_draws(set_code: str, deck: dict[int, int], fmt: str = "bo3") -> list[float]:
    """Deterministic 17-element [draw0, draw1..draw16] logit vector for fake_api Pool Trainer draw-based grading."""
    _guard(set_code)
    base = _toy_logit(deck)
    out = [float(base)]
    for d in range(1, 17):
        # Small deterministic per-draw card perturbation so 16 bootstrap draws behave realistically
        delta = 0.0
        for cid, n in deck.items():
            if not _CARDS.get(cid, {}).get("is_land"):
                delta += n * 0.012 * (((cid * 31 + d * 17) % 11) - 5) / 5.0
        out.append(float(base + delta))
    return out


def sample_trainer_pool(set_code: str, fmt: str = "bo3", min_skill: float = 0.62,
                        seed: int | None = None, exclude_ids: list[str] | None = None, *,
                        mode: str = "standard", progress=None, cancel=None) -> dict:
    """Synthetic 84-card Sealed pool and top-pilot 40-card build for GUI tests and fake backend."""
    _guard(set_code)
    time.sleep(_delay())
    sc = set_code.upper()
    ex = set(exclude_ids or ())
    prefix = "tricky-" if mode == "tricky" else "trainer-"
    idx_num = next((k for k in range(1, 50) if f"{prefix}{k:03d}" not in ex), 1)
    rng = random.Random(seed if seed is not None else (2000 + idx_num if mode == "tricky" else 1000 + idx_num))
    non_basics = [cid for cid, d in _CARDS.items() if d["name"] not in _BASICS.values()]
    pool_counts: dict[int, int] = {}
    for cid in rng.choices(non_basics, k=84):
        pool_counts[cid] = pool_counts.get(cid, 0) + 1
    # In tricky mode, pilot plays BG while model prefers WU (7 of 8 held-out draws); in standard mode, pilot plays WU
    p_cols = {"B", "G"} if mode == "tricky" else {"W", "U"}
    p_code = "BG" if mode == "tricky" else "WU"
    on_cards = [cid for cid in pool_counts if set(_CARDS[cid]["colors"]) <= p_cols and not _CARDS[cid]["is_land"]]
    other_spells = [cid for cid in pool_counts if cid not in on_cards and not _CARDS[cid]["is_land"]]
    on_cards.sort(key=lambda c: -_beta(c))
    pilot_deck: dict[int, int] = {}
    rem = 23
    for cid in on_cards + other_spells:
        if rem <= 0:
            break
        take = min(pool_counts[cid], rem)
        pilot_deck[cid] = take
        rem -= take
    b1_nm, b2_nm = ("Swamp", "Forest") if mode == "tricky" else ("Plains", "Island")
    b1 = next(cid for cid, d in _CARDS.items() if d["name"] == b1_nm)
    b2 = next(cid for cid, d in _CARDS.items() if d["name"] == b2_nm)
    pilot_deck[b1] = 9
    pilot_deck[b2] = 8
    pool_lines = [f"{n} {_CARDS[c]['name']}" for c, n in sorted(pool_counts.items(), key=lambda kv: _CARDS[kv[0]]["name"])]
    rec = "3–0" if fmt == "bo3" else "7–1"
    pilot = dict(
        draft_id=f"{prefix}{idx_num:03d}",
        event="TradSealed" if fmt == "bo3" else "Sealed",
        event_label="Traditional Sealed (Bo3)" if fmt == "bo3" else "Sealed (Bo1)",
        deck=pilot_deck,
        colors=p_code,
        main_colors=p_code,
        splash="",
        record=rec,
        wins=6 if fmt == "bo3" else 7,
        losses=1,
        games=7 if fmt == "bo3" else 8,
        trophy=True,
        skill=0.65,
        rank="Mythic",
        date="2026-07-18 19:30",
    )
    tinfo = dict(model_colors="WU", pilot_colors="BG", model_beats_pilot=7, n_draws=8, held_out=True) if mode == "tricky" else None
    return dict(
        set_code=sc,
        fmt=fmt,
        mode=mode,
        tricky_info=tinfo,
        draft_id=pilot["draft_id"],
        n_pool_cards=sum(pool_counts.values()),
        pool=pool_counts,
        pool_text="\n".join(pool_lines) + "\n",
        pilot=pilot,
    )


def grade_trainer_build(set_code: str, fmt: str, pool: dict[int, int], user_deck: dict[int, int],
                        pilot: dict, max_families: int = 5, progress=None, cancel=None) -> dict:
    import sys
    from sealed_lab import trainer

    _guard(set_code)
    time.sleep(_delay())
    return trainer.grade_trainer_build(sys.modules[__name__], set_code.upper(), fmt=fmt, pool=pool, user_deck=user_deck,
                                       pilot=pilot, max_families=max_families, progress=progress, cancel=cancel)


def live_draft_state(log_path: str | None = None) -> dict:
    """Synthetic live Pack 1 Pick 4 for TST (or real parsing when an explicit `log_path` is passed)."""
    from sealed_lab import live_pick

    if log_path is not None:
        return live_pick.live_draft_state(log_path=log_path, offline=True)
    picked_ids = [0, 1, 10]                                    # 2 White + 1 Blue -> top colors WU
    pack_ids = [2, 3, 7, 11, 12, 20, 21, 30, 40, 50, 56, 58]   # on-color, low-data, off-color, colorless, splash (RU), land
    missing_ids: list[int] = []
    pick_no = 4
    if _live_wheel:
        pick_no = 9
        pack_ids = [2, 3, 11, 20, 50]
        missing_ids = [4, 5, 14, 31, 32, 33, 43]               # W W U R R R G
    return {
        "available": True,
        "reason": "",
        "source": "fake://Player.log",
        "detailed_logs": True,
        "event_name": "PremierDraft_TST_20260625",
        "kind": "human",
        "set_code": "TST",
        "draft_id": "fake-draft-001",
        "pack_number": 1,
        "pick_number": pick_no,
        "pack_grp_ids": [90000 + i for i in pack_ids],
        "pack_cards": [_CARDS[i]["name"] for i in pack_ids],
        "missing_seen_pick": 1 if missing_ids else 0,
        "missing_grp_ids": [90000 + i for i in missing_ids],
        "missing_cards": [_CARDS[i]["name"] for i in missing_ids],
        "missing_own_pick_known": True,
        "picked_grp_ids": [90000 + i for i in picked_ids],
        "picked_cards": [_CARDS[i]["name"] for i in picked_ids],
        "pick_history": [],
        "unknown_ids": [],
        "completed": False,
        "timestamp": "2026-06-25T19:14:00",
        "warnings": [],
    }


def card_winrates(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Synthetic win rates for Live pick's pictures and chart: in line with the toy card values, with a few rarely drawn cards."""
    from sealed_lab import card_winrates as CW

    sc = set_code.upper()
    _guard(sc)
    rng = random.Random(f"card_winrates_{sc}_{fmt}")
    keys = ["WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG", "WU+", "RG+"]
    colors = {k: dict(games=int(rng.uniform(6000, 26000)), wr=round(55.5 + rng.gauss(0, 1.6), 2)) for k in keys}
    cards: dict[str, dict] = {}
    for cid, d in sorted(card_info(sc).items()):
        if d["is_basic"]:
            continue
        lift = 1.2 + 60.0 * _beta(cid)
        rows = []
        for k in keys:
            n = int(rng.uniform(150, 2600) * (0.05 if cid % 7 == 0 else 1.0))
            w = round(colors[k]["wr"] + lift + rng.gauss(0, 1.2), 2)
            if all(c in k for c in d["colors"]) and n >= CW.MIN_ROW_GAMES:
                rows.append(dict(key=k, n=n, wr=w))
        rows.sort(key=lambda r: -r["n"])
        n = sum(r["n"] for r in rows)
        if n:
            cards[str(cid)] = dict(n=n, wr=round(sum(r["n"] * r["wr"] for r in rows) / n, 2), rows=rows)
    tot = sum(c["n"] for c in cards.values())
    return dict(version=CW.VERSION, available=True, set_code=sc, fmt=fmt, event=CW.EVENT[fmt], measure="drawn",
                games=sum(c["games"] for c in colors.values()), deck_wr=55.5,
                card_wr=round(sum(c["n"] * c["wr"] for c in cards.values()) / tot, 2), colors=colors, cards=cards)


def rank_draft_pack(
    set_code: str,
    pack: list[str | int],
    picked: list[str | int] | None = None,
    fmt: str = "bo1",
    sort: str = "value",
) -> dict:
    """Rank a draft pack against the synthetic fake_api card values using the real plain-value + color-fit logic."""
    from sealed_lab import live_pick

    sc = set_code.upper()
    _guard(sc)
    m = _models.get(sc)
    if m is None:
        raise ValueError(f"Set {sc} has no calculated model yet.")
    if fmt not in m.get("formats", []):
        raise ValueError(f"Format {fmt!r} is not available for {sc}.")
    info = card_info(sc)
    rows = []
    arena_ids: dict[int, str] = {}
    for cid, d in info.items():
        b = _beta(cid) + (0.012 if fmt == "bo3" and cid % 2 == 0 else 0.0)
        low = (cid % 7 == 0)
        rows.append(
            {
                "card_id": cid,
                "name": d["name"],
                "colors": d["colors"],
                "mana_value": float(d["mana_value"]),
                "rarity": d["rarity"],
                "is_land": bool(d["is_land"]),
                "is_basic": bool(d["is_basic"]),
                "produces": d.get("produces") or "",
                "beta": b,
                "se": 0.022 if low else 0.011,
                "exposure": 750.0 if low else 4800.0,
            }
        )
        arena_ids[90000 + cid] = d["name"]
    is_prov = bool(m.get("provisional"))
    pending = (not is_prov) and (sc in _deck_help_pending)
    help_map = None if (is_prov or pending) else _fake_deck_help(sc, fmt)
    res = live_pick.rank_pack_from_rows(
        sc,
        rows,
        list(pack),
        list(picked or []),
        fmt=fmt,
        sort=sort,
        provisional=is_prov,
        arena_ids=arena_ids,
        floor_pp=-1.5,
        help_pp=help_map,
        pair_rates=live_pick.pair_rates_from(pair_cards(sc, "draft")) if sort in (live_pick.SORT_COLORS, live_pick.SORT_MINE) and not is_prov else None,
    )
    res["deck_help_pending"] = bool(pending)
    return res
