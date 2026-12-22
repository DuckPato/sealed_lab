"""Format Discovery: one cached bundle per set and format for the Format Discovery pages (docs/format_discovery/PLAN.md).

    discovery(set_code, fmt, refresh=False) -> dict        meta map, archetype profiles, weekly history, play-rate movers
    card_relations(set_code, fmt, name)     -> dict        one card: by archetype, often played with, pair estimates

Formats: "draft" = Premier Draft (Best of 1), "bo1" = Sealed Best of 1, "bo3" = Sealed Best of 3. Never mixed.

Read-only on the corpus and the model; it reuses the Report's calculations (`report.pairs_section` for skill-adjusted archetype
effects, `report_arch.archetypes_section` for signature / best cards and sub-archetypes that replicate, `dossier` for "how it wins"
and winning vs losing builds, `pair_cards` for a card's effect per pair, `role_rules` for card roles). New here:
  - popularity (share of the format's decks, Wilson interval) and a meta-map category, given only when the effect's interval excludes
    the average deck;
  - weekly history (share and effect per archetype, each week's mean player skill) and a first-half vs second-half trend;
  - per-archetype deck structure against the format (creatures, lands, mana value, curve, role counts);
  - card play-rate movers between the two halves of the period;
  - pair estimates: each game's expected result from its deck's card values (the model's own, summed) and the player's skill /
    play-draw / mulligans; a pair's estimate is the mean residual of the games whose deck has both cards, shrunk toward 0
    (empirical Bayes over the card's partners), with a draft-clustered interval. An association, not proof of cause.
The bundle is written next to the Report's cache and keyed by the corpus and model stamps, so pages never recompute on a filter change.
"""
from __future__ import annotations

import logging
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from sealed_lab import config, role_rules
from sealed_lab import report as R

VERSION = 2
FORMATS = ("draft", "bo1", "bo3")
FMT_LABEL = {"draft": "Premier Draft", "bo1": "Sealed Best of 1", "bo3": "Sealed Best of 3"}
MODEL_FMT = {"draft": "dbo1", "bo1": "bo1", "bo3": "bo3"}
ARCH_FMT = {"draft": "bo1", "bo1": "bo1", "bo3": "bo3"}      # run structure for "strong results": Premier Draft runs end like Sealed Bo1
PAIR_CARDS_FMT = {"draft": "draft", "bo1": "bo1", "bo3": "bo3"}
Z = 1.96
MIN_GAMES = 500                 # fewer games of a format: no bundle
MIN_WEEK_GAMES = 600            # thinner weeks are merged into the week before
MIN_HALF_DECKS = 40             # trend needs this many decks of the archetype in each half
ROLES = ("removal", "card_advantage", "flyer", "offense_early", "defense_early", "late_payoff", "trick", "token_maker")
ROLE_LABEL = {"removal": "Removal", "card_advantage": "Card advantage", "flyer": "Flyers", "offense_early": "Early attackers",
              "defense_early": "Early blockers", "late_payoff": "Late-game payoffs", "trick": "Combat tricks", "token_maker": "Token makers"}
CURVE = ("1", "2", "3", "4", "5", "6+")
CORE_MIN_RATE, CORE_N = 0.2, 8        # Sealed pools are random: few cards reach half of an archetype's decks
SIG_N, BEST_N, AVOID_N = 6, 6, 6
AVOID_MIN_RATE = 0.25
MOVERS_N, MOVERS_MIN_DECKS, MOVERS_Z = 12, 100, 3.0
PAIR_MIN_GAMES = 150            # games whose deck has both cards before a pair estimate is shown
PLAYED_WITH_N, PLAYED_WITH_MIN = 10, 30
PAIRS_N = 12


# ---------------------------------------------------------------- small pure helpers (unit-tested)
def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def category(share: float, median_share: float, badge: str | None, effect_pp: float) -> str:
    """Meta-map category; "unclear" unless the effect's interval excludes the average deck (badge likely / strong)."""
    if badge not in ("strong", "likely"):
        return "unclear"
    return ("popular_" if share >= median_share else "niche_") + ("strong" if effect_pp > 0 else "weak")


def trend_verdict(change: float, lo: float, hi: float) -> str:
    if not np.isfinite(change):
        return "too_few"
    return "rising" if lo > 0 else "falling" if hi < 0 else "steady"


def shrink(means: np.ndarray, ses: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Empirical-Bayes shrinkage toward 0 with tau^2 = max(0, mean(m^2 - se^2)). Returns (shrunk means, their SEs, tau^2)."""
    means, ses = np.asarray(means, float), np.asarray(ses, float)
    if len(means) == 0:
        return means, ses, 0.0
    tau2 = max(0.0, float(np.mean(means ** 2 - ses ** 2)))
    if tau2 <= 0:
        return np.zeros_like(means), np.zeros_like(ses), 0.0
    f = tau2 / (tau2 + ses ** 2)
    return means * f, np.sqrt(f) * ses, tau2


def week_bins(starts: np.ndarray, games: np.ndarray, min_games: int = MIN_WEEK_GAMES) -> np.ndarray:
    """Week index (7-day bins from the first event start, in days as floats) per event, thin weeks merged into the one before (the
    first week into the next)."""
    wk = np.floor((starts - starts.min()) / 7.0).astype(int)
    ids = sorted(set(wk.tolist()))
    tot = {w: int(games[wk == w].sum()) for w in ids}
    remap, cur, acc = {}, None, 0
    pending: list[int] = []
    for w in ids:
        pending.append(w)
        acc += tot[w]
        if acc >= min_games:
            for p in pending:
                remap[p] = w
            cur, pending, acc = w, [], 0
    for p in pending:                                   # leftover thin weeks at the end: into the last full week
        remap[p] = cur if cur is not None else p
    out = np.array([remap[w] for w in wk.tolist()])
    order = {w: i for i, w in enumerate(sorted(set(out.tolist())))}
    return np.array([order[w] for w in out.tolist()])


# ---------------------------------------------------------------- data
def load_games(set_code: str, fmt: str) -> pl.DataFrame:
    if fmt == "draft":
        cd = config.corpus_dir(set_code)
        d40 = pl.read_parquet(cd / "decks.parquet", columns=["deck_key", "n_cards"]).filter(pl.col("n_cards") == 40).select("deck_key")
        g = (pl.read_parquet(cd / "games.parquet", columns=R.GAME_COLS)
             .filter((pl.col("fmt") == "draft") & (pl.col("event") == "PremierDraft")).join(d40, on="deck_key", how="semi"))
        return g.with_columns(pl.col("main_colors").fill_null(""), pl.col("splash_colors").fill_null(""))
    return R.load_games(set_code, fmt)


def _times(g: pl.DataFrame) -> pl.DataFrame:
    """Per event: start time in days (float) and its games."""
    t = g["game_time"]
    if t.dtype == pl.String:
        g = g.with_columns(pl.col("game_time").str.to_datetime(strict=False))
    return (g.group_by("draft_id").agg(pl.col("game_time").min().alias("t"), pl.len().alias("n"))
            .with_columns((pl.col("t").dt.epoch("s").cast(pl.Float64) / 86400.0).alias("days")).sort("t"))


def cache_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"discovery_{fmt}.json"


def resid_path(set_code: str, fmt: str) -> Path:
    return config.cache_dir(set_code.upper()) / f"discovery_resid_{fmt}.parquet"


NO_MODEL_HOW = ("Card values and pair estimates need the set's draft model: on the Sets tab, turn on Also build draft models and "
                "recalculate the set.")


def _model_formats(set_code: str) -> list[str]:
    try:
        return list(json.loads((config.model_dir(set_code) / "meta.json").read_text(encoding="utf-8")).get("formats") or [])
    except (OSError, ValueError):
        return []


def _stamp(set_code: str, model) -> str:
    return f"v{VERSION}|{R.corpus_stamp(set_code)}|{R.model_stamp(model)}"


# ---------------------------------------------------------------- the bundle
def compute(set_code: str, fmt: str, model=None, progress=None, residuals: bool = True) -> dict:
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    if model is None:
        from sealed_lab.model.artifact import SetModel

        model = SetModel.load(sc)
    mf = MODEL_FMT[fmt]
    base = dict(version=VERSION, set_code=sc, fmt=fmt, fmt_label=FMT_LABEL[fmt], stamp=_stamp(sc, model))
    has_values = mf in model.formats                   # else games only: card lists use the per-pair effects measured in these games
    try:
        g = load_games(sc, fmt)
    except OSError:                                     # a provisional set: a model from pick files, no game corpus
        return dict(base, available=False, reason=f"{sc} has no game data yet (17Lands publishes it a few weeks after release).")
    if g.height < MIN_GAMES:
        return dict(base, available=False, reason=f"Not enough {FMT_LABEL[fmt]} games ({g.height:,}; {MIN_GAMES:,} needed).")
    t0 = time.time()

    def step(f: float, m: str) -> None:
        if progress:
            progress(f, m)

    step(0.05, "Archetype win rates (adjusted for player skill)")
    sec = R.pairs_section(g)
    shown = [r for r in sec["rows"] if not r["hidden"] and r["kind"] in ("pair", "triad")]
    keys = [r["key"] for r in shown]
    n_decks_all = int(sec["n_decks"])
    grp_of_deck = (g.with_columns(pl.col("main_colors").map_elements(R.color_group, return_dtype=pl.String).alias("grp"))
                   .group_by("draft_id", "deck_key").agg(pl.col("grp").first(), pl.col("won").cast(pl.Int32).sum().alias("wins"),
                                                          pl.len().alias("games")))
    raw = {k: float(g.filter(pl.col("main_colors").map_elements(R.color_group, return_dtype=pl.String) == k)["won"].cast(pl.Float64).mean())
           for k in keys}
    med_share = float(np.median([r["share"] for r in shown])) if shown else 0.0

    # --- weeks and halves
    step(0.2, "The format week by week")
    ev = _times(g)
    days = ev["days"].to_numpy()
    wk = week_bins(days, ev["n"].to_numpy())
    half = (np.arange(ev.height) >= ev.height // 2).astype(int)
    evmap = pl.DataFrame(dict(draft_id=ev["draft_id"], week=wk, half=half))
    gw = g.join(evmap, on="draft_id")
    dw = grp_of_deck.join(evmap, on="draft_id")
    weeks, history = [], {k: [] for k in keys}
    for w in range(int(wk.max()) + 1):
        e = ev.filter(pl.Series(wk == w))
        gg = gw.filter(pl.col("week") == w)
        dd = dw.filter(pl.col("week") == w)
        weeks.append({"from": str(e["t"].min())[:10], "to": str(e["t"].max())[:10], "n_games": gg.height, "n_decks": dd.height,
                      "mean_skill": _f(gg["skill"].mean())})
        s = R.pairs_section(gg)
        by = {r["key"]: r for r in s.get("rows", []) if not r["hidden"] and r["se_pp"] > 0}
        cnt = dict(dd.group_by("grp").len().iter_rows())
        for k in keys:
            n = int(cnt.get(k, 0))
            lo, hi = wilson(n, dd.height)
            r = by.get(k)
            history[k].append(dict(week=w, share=n / max(dd.height, 1), share_lo=lo, share_hi=hi, n_decks=n,
                                   effect_pp=r["effect_pp"] if r else None, lo_pp=(r["effect_pp"] - Z * r["se_pp"]) if r else None,
                                   hi_pp=(r["effect_pp"] + Z * r["se_pp"]) if r else None))
    halves = []
    for h in (0, 1):
        s = R.pairs_section(gw.filter(pl.col("half") == h))
        dd = dw.filter(pl.col("half") == h)
        halves.append(({r["key"]: r for r in s.get("rows", []) if not r["hidden"] and r["se_pp"] > 0},
                       dict(dd.group_by("grp").len().iter_rows()), dd.height))

    archetypes = []
    for r in shown:
        k = r["key"]
        lo_s, hi_s = wilson(r["n_decks"], n_decks_all)
        (e1, c1, n1), (e2, c2, n2) = halves
        k1, k2 = int(c1.get(k, 0)), int(c2.get(k, 0))
        tr: dict[str, Any] = dict(verdict="too_few")
        if k1 >= MIN_HALF_DECKS and k2 >= MIN_HALF_DECKS:
            p1, p2 = k1 / n1, k2 / n2
            d = (p2 - p1) * 100
            se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) * 100
            tr = dict(verdict=trend_verdict(d, d - Z * se, d + Z * se), share_change_pp=d, share_lo_pp=d - Z * se, share_hi_pp=d + Z * se)
            if k in e1 and k in e2:
                de = e2[k]["effect_pp"] - e1[k]["effect_pp"]
                sde = math.hypot(e2[k]["se_pp"], e1[k]["se_pp"])
                tr.update(effect_change_pp=de, effect_lo_pp=de - Z * sde, effect_hi_pp=de + Z * sde)
        archetypes.append(dict(key=k, label=r["label"], colors=r["colors"], kind=r["kind"], n_decks=r["n_decks"], n_games=r["n_games"],
                               share=r["share"], share_lo=lo_s, share_hi=hi_s, effect_pp=r["effect_pp"],
                               lo_pp=r["effect_pp"] - Z * r["se_pp"], hi_pp=r["effect_pp"] + Z * r["se_pp"], badge=r["badge"],
                               range=r["range"], raw_wr=raw[k], category=category(r["share"], med_share, r["badge"], r["effect_pp"]),
                               trend=tr))

    # --- profiles
    step(0.45, "Archetype profiles")
    profiles = _profiles(sc, fmt, g, model, sec, keys, grp_of_deck, step, has_values)
    step(0.85, "Cards whose play rate changed")
    movers = _movers(sc, g, evmap)
    if residuals and has_values:                        # (not when building a release bundle: card_relations makes them on first use)
        step(0.92, "Pair estimates")
        _write_residuals(sc, fmt, g, model)
    notes = [f"{FMT_LABEL[fmt]} games only; other formats are never mixed in.",
             "Effects are estimates adjusted for player skill, against the average deck of the format; win rates marked observed are not adjusted.",
             "Matchups between archetypes are not shown: 17Lands records only the colors an opponent showed during the game, and that "
             "depends on how the game went (short games show fewer colors)."]
    if not has_values:
        notes.append(f"{sc} has no {FMT_LABEL[fmt]} model, so card numbers are each card's effect in that color pair, measured in these "
                     "games (three-color archetypes have none). " + NO_MODEL_HOW)
    return _py(dict(base, available=True, card_values="model" if has_values else "pair", n_games=g.height, n_decks=n_decks_all, date_from=weeks[0]["from"], date_to=weeks[-1]["to"],
                    archetypes=archetypes, weeks=weeks, history=history, profiles=profiles, movers=movers, notes=notes,
                    seconds=time.time() - t0))


def _f(x) -> float | None:
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def _py(x):
    return R._py(x)


def _profiles(sc: str, fmt: str, g: pl.DataFrame, model, sec: dict, keys: list[str], grp_of_deck: pl.DataFrame, step,
              has_values: bool = True) -> dict:
    from sealed_lab import dossier as DS
    from sealed_lab import pair_cards as PC
    from sealed_lab import report_arch as RA

    mf = MODEL_FMT[fmt]
    cards = model.cards.sort("card_id")
    vals = DS._card_value_table(sc, mf, g, model) if has_values else {}
    arch, _shape = RA.archetypes_section(sc, ARCH_FMT[fmt], g, model, sec, card_rows=list(vals.values()))
    arch_by = {a["key"]: a for a in arch.get("pairs", [])}
    how = DS.compute_how_it_wins(g, keys)
    try:
        pc = PC.pair_cards(sc, PAIR_CARDS_FMT[fmt])
    except Exception:  # noqa: BLE001 - the "best in this pair" values are optional
        logging.getLogger(__name__).warning("_profiles: failed, carrying on without it", exc_info=True)
        pc = {}
    pc_eff = {(c["name"], r["pair"]): r for c in pc.get("cards", []) for r in c.get("rows", []) if not r.get("splash")}

    # deck x card
    dk = grp_of_deck.filter(pl.col("grp").is_in(keys) | pl.lit(True))
    dc = pl.read_parquet(config.corpus_dir(sc) / "deck_cards.parquet", columns=["deck_key", "card_id", "n"]).join(
        dk.select("deck_key").unique(), on="deck_key", how="semi")
    info = cards.select("card_id", "name", "is_land", "is_basic", "is_creature", "mana_value")
    roles_of = {int(r["card_id"]): role_rules.card_roles(sc, str(r["name"])) for r in info.iter_rows(named=True)}
    rid = {c: i for i, c in enumerate(ROLES)}
    role_rows = [(cid, rid[x]) for cid, rs in roles_of.items() for x in rs if x in rid]
    j = dc.join(info, on="card_id", how="left")
    mv = j["mana_value"].fill_null(0).cast(pl.Float64)
    j = j.with_columns(pl.when(pl.col("is_land").fill_null(False)).then(pl.lit("land"))
                       .when(mv <= 1).then(pl.lit("1")).when(mv >= 6).then(pl.lit("6+")).otherwise(mv.cast(pl.Int64).cast(pl.String)).alias("bucket"))
    per = j.group_by("deck_key").agg(
        pl.col("n").filter(pl.col("is_land").fill_null(False)).sum().alias("lands"),
        pl.col("n").filter(pl.col("is_creature").fill_null(False) & ~pl.col("is_land").fill_null(False)).sum().alias("creatures"),
        pl.col("n").filter(~pl.col("is_land").fill_null(False)).sum().alias("spells"),
        (pl.col("n") * pl.col("mana_value").fill_null(0)).filter(~pl.col("is_land").fill_null(False)).sum().alias("mv_sum"),
        *[pl.col("n").filter(pl.col("bucket") == b).sum().alias(f"c{b}") for b in CURVE])
    if role_rows:
        rr = pl.DataFrame(dict(card_id=[a for a, _ in role_rows], role=[ROLES[b] for _, b in role_rows]), schema=dict(card_id=dc["card_id"].dtype, role=pl.String))
        roles_deck = dc.join(rr, on="card_id").group_by("deck_key", "role").agg(pl.col("n").sum()).pivot(on="role", index="deck_key", values="n")
        per = per.join(roles_deck, on="deck_key", how="left")
    per = per.with_columns((pl.col("mv_sum") / pl.col("spells").clip(1)).alias("avg_mv"), (pl.col("spells") - pl.col("creatures")).alias("noncreature"))
    dd = dk.join(per, on="deck_key", how="inner")
    fields = [("Creatures", "creatures"), ("Other spells", "noncreature"), ("Lands", "lands"), ("Average mana value of spells", "avg_mv")] + \
        [(ROLE_LABEL[x], x) for x in ROLES if x in dd.columns and role_rules.covered(sc)]

    # deck x card presence for play rates
    dids = dd.select("draft_id", "deck_key").with_row_index("row")
    B = dc.join(dids, on="deck_key").select("row", "card_id").unique()
    n_cards = int(cards.height)
    import scipy.sparse as sp

    M = sp.csr_matrix((np.ones(B.height), (B["row"].to_numpy(), B["card_id"].to_numpy())), shape=(dd.height, n_cards))
    names = [str(x).split(" // ")[0] for x in cards["name"].to_list()]
    spell = ~cards["is_land"].fill_null(False).to_numpy()
    grp_arr = dd["grp"].to_numpy()

    out: dict = {}
    for i, k in enumerate(keys):
        step(0.45 + 0.4 * i / max(len(keys), 1), f"Archetype profiles: {k}")
        m = grp_arr == k
        nm = int(m.sum())
        if nm == 0:
            continue
        sub = dd.filter(pl.Series(m))
        rows = []
        for label, col in fields:
            v = sub[col].fill_null(0).cast(pl.Float64).to_numpy()
            a = dd[col].fill_null(0).cast(pl.Float64).to_numpy()
            rows.append(dict(name=label, mean=float(v.mean()), p25=float(np.percentile(v, 25)), p75=float(np.percentile(v, 75)),
                             format_mean=float(a.mean())))
        curve = [dict(mv=b, mean=float(sub[f"c{b}"].fill_null(0).mean()), format_mean=float(dd[f"c{b}"].fill_null(0).mean())) for b in CURVE]
        cnt_in = np.asarray(M[m].sum(axis=0)).ravel()
        cnt_out = np.asarray(M[~m].sum(axis=0)).ravel()
        rate_in, rate_out = cnt_in / nm, cnt_out / max(int((~m).sum()), 1)

        def here(cid: int) -> dict | None:
            return pc_eff.get((names[cid], k)) if len(k) == 2 else None

        def card(cid: int, extra: dict | None = None) -> dict:
            e = here(cid)
            v = vals.get(cid) if has_values else (dict(value_pp=e["eff"], se_pp=e["se"]) if e else None)
            out_c = dict(name=names[cid], play_rate=float(rate_in[cid]), n_decks=int(cnt_in[cid]),
                         lift=float((rate_in[cid] + 0.02) / (rate_out[cid] + 0.02)), roles=roles_of.get(cid, []),
                         value_basis="model" if has_values else "pair",
                         value_pp=v["value_pp"] if v else None, lo_pp=(v["value_pp"] - Z * v["se_pp"]) if v else None,
                         hi_pp=(v["value_pp"] + Z * v["se_pp"]) if v else None,
                         here_pp=e["eff"] if e else None, here_lo_pp=(e["eff"] - Z * e["se"]) if e else None,
                         here_hi_pp=(e["eff"] + Z * e["se"]) if e else None)
            return dict(out_c, **(extra or {}))

        cand = [c for c in range(n_cards) if spell[c] and cnt_in[c] > 0]
        if not has_values:                              # the card's effect in this pair (Draft games) stands in for its value
            vals_k = {c: dict(value_pp=e["eff"], se_pp=e["se"]) for c in cand if (e := here(c))}
        else:
            vals_k = vals
        core = sorted((c for c in cand if rate_in[c] >= CORE_MIN_RATE and c in vals_k and vals_k[c]["value_pp"] > 0), key=lambda c: -rate_in[c])[:CORE_N]
        a = arch_by.get(k, {})
        sig = [card(int(s["card_id"])) for s in (a.get("signature") or [])][:SIG_N]
        if not sig:
            sc_ = rate_in * np.log2((rate_in + 0.02) / (rate_out + 0.02))
            sig = [card(c) for c in sorted((c for c in cand if cnt_in[c] >= 30 and rate_in[c] >= 0.2), key=lambda c: -sc_[c])[:SIG_N]]
        if has_values:
            best = [card(int(b["card_id"])) for b in (a.get("best_cards") or [])][:BEST_N]
        else:
            best = [card(c) for c in sorted((c for c in vals_k if vals_k[c]["value_pp"] - Z * vals_k[c]["se_pp"] > 0 and cnt_in[c] >= 30),
                                            key=lambda c: -vals_k[c]["value_pp"])[:BEST_N]]
        avoid = sorted((c for c in cand if rate_in[c] >= AVOID_MIN_RATE and c in vals_k and vals_k[c]["value_pp"] + Z * vals_k[c]["se_pp"] < 0),
                       key=lambda c: vals_k[c]["value_pp"])[:AVOID_N]
        hw = how.get(k) or {}
        out[k] = dict(
            n_decks=nm,
            structure=dict(n_decks=nm, rows=rows, curve=curve, roles_covered=role_rules.covered(sc)),
            cards=dict(core=[card(c) for c in core], signature=sig, best=best, avoid=[card(c) for c in avoid]),
            winners=_winners(sub, g, fmt, M[m], names, spell),
            how_it_wins=_how(hw),
            variants=_variants(a),
        )
    return out


def _how(hw: dict) -> dict | None:
    if not hw:
        return None
    o = {}
    for part in ("short", "long"):
        p = hw.get(part) or {}
        if p.get("effect_pp") is None:
            o[part] = None
        else:
            o[part] = dict(effect_pp=p["effect_pp"], lo_pp=p.get("ci_lo", p["effect_pp"] - Z * p.get("se_pp", 0.0)),
                           hi_pp=p.get("ci_hi", p["effect_pp"] + Z * p.get("se_pp", 0.0)), n_games=p.get("n_games"))
    o["raw"] = {k: v for k, v in hw.items() if not isinstance(v, dict)}
    return o if (o.get("short") or o.get("long")) else None


def _variants(a: dict) -> dict:
    subs = a.get("subs") or []
    text = " ".join(t for t in (a.get("text") or []) if "sub-archetype" in t or "groups" in t) or \
        ("No separate sub-archetypes: the decks vary smoothly." if a else "Not enough decks to look for sub-archetypes.")
    return dict(found=bool(subs), text=text,
                clusters=[dict(name=s.get("name") or s.get("label") or s.get("code", ""), share=s.get("share"), effect_pp=s.get("effect_pp"),
                               lo_pp=(s["effect_pp"] - Z * s["se_pp"]) if s.get("effect_pp") is not None and s.get("se_pp") else None,
                               hi_pp=(s["effect_pp"] + Z * s["se_pp"]) if s.get("effect_pp") is not None and s.get("se_pp") else None,
                               cards=[c.get("name") for c in (s.get("signature") or s.get("best_cards") or [])][:5]) for s in subs])


def _winners(sub: pl.DataFrame, g: pl.DataFrame, fmt: str, Mk, names: list[str], spell: np.ndarray) -> dict | None:
    from sealed_lab import dossier as DS

    if fmt == "bo3":
        mw = (g.group_by("draft_id", "deck_key", "match_number").agg((pl.col("won").cast(pl.Int32).sum() * 2 > pl.len()).alias("mw"))
              .group_by("draft_id", "deck_key").agg(pl.col("mw").sum().alias("match_wins")))
        w = sub.select("draft_id", "deck_key").join(mw, on=["draft_id", "deck_key"], how="left")["match_wins"].fill_null(0).to_numpy()
        strong, weak, sd, wd = w >= 2, w <= 0, "2+ match wins", "0 match wins"
    else:
        w = sub["wins"].to_numpy()
        strong, weak, sd, wd = w >= 5, w <= 2, "5+ wins", "0-2 wins"
    res = DS.cluster_bootstrap_diff(sub["draft_id"].to_numpy(), strong, weak,
                                    dict(lands=sub["lands"].fill_null(0).to_numpy().astype(float),
                                         creatures=sub["creatures"].fill_null(0).to_numpy().astype(float),
                                         two_drops=sub["c2"].fill_null(0).to_numpy().astype(float),
                                         avg_mv=sub["avg_mv"].fill_null(0).to_numpy().astype(float),
                                         splash=np.zeros(sub.height)),
                                    card_bin=Mk, card_names=names, card_mask=spell, strong_def=sd, weak_def=wd)
    if not res.get("available"):
        return None
    f = lambda rs: [dict(name=r["name"], diff=r["diff_pp"], lo=r["ci_lo"], hi=r["ci_hi"], clear=r["clear"]) for r in rs]  # noqa: E731
    return dict(n_strong=res["n_strong"], n_weak=res["n_weak"], strong_def=sd, weak_def=wd, more=f(res["cards_more"]), fewer=f(res["cards_less"]),
                shape=[s for s in res.get("shape", []) if s.get("key") != "splash"])


def _movers(sc: str, g: pl.DataFrame, evmap: pl.DataFrame) -> list[dict]:
    decks = g.select("draft_id", "deck_key").unique().join(evmap.select("draft_id", "half"), on="draft_id")
    n = dict(decks.group_by("half").len().iter_rows())
    if len(n) < 2:
        return []
    dc = pl.read_parquet(config.corpus_dir(sc) / "deck_cards.parquet", columns=["deck_key", "card_id"])
    cards = pl.read_parquet(config.corpus_dir(sc) / "cards.parquet", columns=["card_id", "name", "is_basic"])
    c = (decks.join(dc, on="deck_key").select("draft_id", "deck_key", "half", "card_id").unique()
         .group_by("card_id", "half").len().pivot(on="half", index="card_id", values="len").fill_null(0))
    c = c.rename({str(h): f"h{h}" for h in (0, 1) if str(h) in c.columns}).join(cards, on="card_id").filter(~pl.col("is_basic"))
    out = []
    for r in c.iter_rows(named=True):
        k0, k1 = int(r.get("h0", 0)), int(r.get("h1", 0))
        if k0 + k1 < MOVERS_MIN_DECKS:
            continue
        p0, p1 = k0 / n[0], k1 / n[1]
        se = math.sqrt(p0 * (1 - p0) / n[0] + p1 * (1 - p1) / n[1])
        if se <= 0:
            continue
        d = p1 - p0
        if abs(d / se) >= MOVERS_Z:
            out.append(dict(name=str(r["name"]).split(" // ")[0], early_rate=p0, late_rate=p1, change_pp=d * 100, lo_pp=(d - Z * se) * 100,
                            hi_pp=(d + Z * se) * 100, z=d / se))
    out.sort(key=lambda r: -abs(r["change_pp"]))
    return out[:MOVERS_N]


# ---------------------------------------------------------------- pair estimates
def _write_residuals(sc: str, fmt: str, g: pl.DataFrame, model) -> None:
    """Each game's result minus its expected result from the deck's summed card values, its archetype and the pilot covariates (one
    logistic fit)."""
    import scipy.sparse as sp

    beta = np.nan_to_num(model.card_beta(MODEL_FMT[fmt]).astype(float))
    cards = model.cards.sort("card_id")
    basic = cards["is_basic"].fill_null(False).to_numpy()
    beta[basic] = 0.0
    dc = pl.read_parquet(config.corpus_dir(sc) / "deck_cards.parquet", columns=["deck_key", "card_id", "n"]).join(
        g.select("deck_key").unique(), on="deck_key", how="semi")
    cid = dc["card_id"].to_numpy()
    ok = cid < len(beta)
    v = (pl.DataFrame(dict(deck_key=dc["deck_key"].filter(pl.Series(ok)), val=dc["n"].to_numpy()[ok] * beta[cid[ok]]))
         .group_by("deck_key").agg(pl.col("val").sum()))
    gg = g.join(v, on="deck_key", how="left").with_columns(pl.col("val").fill_null(0.0))
    # the deck's archetype too (main color group + splash), so two cards of a strong archetype don't look like a pair
    grp = gg["main_colors"].map_elements(R.color_group, return_dtype=pl.String).fill_null("other").to_numpy()
    levels = sorted(set(grp.tolist()))[1:]
    ix = {k: i for i, k in enumerate(levels)}
    rows = np.array([i for i, k in enumerate(grp.tolist()) if k in ix], dtype=np.int64)
    D = sp.csr_matrix((np.ones(len(rows)), (rows, np.array([ix[grp[i]] for i in rows], dtype=np.int64))), shape=(gg.height, len(levels)))
    spl = sp.csr_matrix((gg["splash_colors"].str.len_chars() > 0).cast(pl.Float64).to_numpy()[:, None])
    extra = sp.hstack([sp.csr_matrix(gg["val"].to_numpy()[:, None]), D, spl], format="csr")
    _coef, _enc, _prob, _c, eta = R._fit(gg, extra, np.full(extra.shape[1], 10.0), lambda k, ncol: np.zeros((1, ncol)))
    p = 1.0 / (1.0 + np.exp(-eta))
    out = gg.select("draft_id", "deck_key").with_columns(pl.Series("resid", gg["won"].cast(pl.Float64).to_numpy() - p))
    path = resid_path(sc, fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)


def card_relations(set_code: str, fmt: str, name: str) -> dict:
    """One card's relations in one format (see the module docstring). Needs the format's bundle (its residuals) to exist."""
    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    cd = config.corpus_dir(sc)
    cards = pl.read_parquet(cd / "cards.parquet", columns=["card_id", "name", "front_name", "is_basic", "is_land"])
    hit = cards.filter((pl.col("name") == name) | (pl.col("front_name") == name))
    if hit.height == 0:
        raise ValueError(f"{name!r} is not a card of {sc}")
    a = int(hit["card_id"][0])
    full = str(hit["name"][0])
    has_values = MODEL_FMT[fmt] in _model_formats(sc)
    if has_values:
        rp = resid_path(sc, fmt)
        if not rp.exists():
            ensure_residuals(sc, fmt)
        res = pl.read_parquet(rp)
    else:                                               # games only: no expected results, so no pair estimates
        res = load_games(sc, fmt).select("deck_key", "draft_id", pl.col("won").cast(pl.Float64))
    dc = pl.read_parquet(cd / "deck_cards.parquet", columns=["deck_key", "card_id"]).join(res.select("deck_key").unique(), on="deck_key", how="semi")
    decks_all = dc["deck_key"].n_unique()
    with_a = dc.filter(pl.col("card_id") == a).select("deck_key").unique()
    n_a = with_a.height
    out: dict = dict(set_code=sc, fmt=fmt, fmt_label=FMT_LABEL[fmt], name=full.split(" // ")[0], roles=role_rules.card_roles(sc, full),
                     n_decks=n_a, n_games=int(res.join(with_a, on="deck_key", how="semi").height))
    # by archetype: the "Cards by color pair" numbers
    try:
        from sealed_lab import pair_cards as PC

        pc = PC.pair_cards(sc, PAIR_CARDS_FMT[fmt])
        row = next((c for c in pc.get("cards", []) if c["name"] in (full, out["name"])), None)
        out["by_archetype"] = sorted(([dict(key=r["pair"], effect_pp=r["eff"], lo_pp=r["eff"] - Z * r["se"], hi_pp=r["eff"] + Z * r["se"],
                                            n_games=r["n"]) for r in (row or {}).get("rows", []) if not r.get("splash")]),
                                     key=lambda r: -r["effect_pp"])
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("card_relations: failed, carrying on without it", exc_info=True)
        out["by_archetype"] = []
    # often played with: lift = P(B | A) / P(B)
    names = {int(r["card_id"]): str(r["name"]).split(" // ")[0] for r in cards.iter_rows(named=True)}
    skip = set(cards.filter(pl.col("is_basic").fill_null(False))["card_id"].to_list()) | {a}
    both = dc.join(with_a, on="deck_key", how="semi").select("deck_key", "card_id").unique().group_by("card_id").len().rename({"len": "both"})
    tot = dc.select("deck_key", "card_id").unique().group_by("card_id").len().rename({"len": "tot"})
    pw = both.join(tot, on="card_id").filter(~pl.col("card_id").is_in(list(skip)) & (pl.col("both") >= PLAYED_WITH_MIN))
    pw = pw.with_columns(((pl.col("both") / max(n_a, 1)) / (pl.col("tot") / max(decks_all, 1))).alias("lift")).sort("lift", descending=True)
    out["played_with"] = [dict(name=names[int(r["card_id"])], both_decks=int(r["both"]), lift=float(r["lift"])) for r in pw.head(PLAYED_WITH_N).iter_rows(named=True)]
    if not has_values:
        out.update(pairs=[], pairs_note=f"No pair estimates: {sc} has no {FMT_LABEL[fmt]} model. " + NO_MODEL_HOW)
        return _py(out)
    # pair estimates: mean residual of games with both cards, draft-clustered SE, shrunk over this card's partners
    ga = res.join(with_a, on="deck_key", how="semi")
    gb = ga.join(dc.select("deck_key", "card_id").unique(), on="deck_key").filter(~pl.col("card_id").is_in(list(skip)))
    per = gb.group_by("card_id", "draft_id").agg(pl.col("resid").sum().alias("s"), pl.len().alias("n"))
    agg = per.group_by("card_id").agg(pl.col("s").sum(), pl.col("n").sum(), pl.len().alias("k"),
                                      ((pl.col("s") - 0.0) ** 2).sum().alias("s2"), (pl.col("s") * pl.col("n")).sum().alias("sn"),
                                      (pl.col("n") ** 2).sum().alias("n2")).filter(pl.col("n") >= PAIR_MIN_GAMES)
    pairs: list[dict] = []
    if agg.height:
        n = agg["n"].to_numpy().astype(float)
        s = agg["s"].to_numpy()
        m = s / n
        # cluster-robust variance of a ratio mean: sum_c (s_c - m n_c)^2 / N^2
        var = (agg["s2"].to_numpy() - 2 * m * agg["sn"].to_numpy() + m * m * agg["n2"].to_numpy()) / (n * n)
        k = agg["k"].to_numpy().astype(float)
        se = np.sqrt(np.maximum(var, 1e-12) * k / np.maximum(k - 1, 1))
        # interaction contrast: take out each card's own mean residual (the model's card values do not fit every card exactly)
        own = dict(res.join(dc.select("deck_key", "card_id").unique(), on="deck_key").group_by("card_id").agg(pl.col("resid").mean()).iter_rows())
        r_all = float(res["resid"].mean())
        m = m - own.get(a, 0.0) - np.array([own.get(int(c), 0.0) for c in agg["card_id"].to_list()]) + r_all
        sm, sse, tau2 = shrink(m, se)
        z_raw = m / se
        n_tested = len(m)
        n_far = int((np.abs(z_raw) >= 3).sum())
        expect = 0.0027 * n_tested
        for i, cid_ in enumerate(agg["card_id"].to_list()):
            pairs.append(dict(name=names[int(cid_)], delta_pp=float(sm[i] * 100), lo_pp=float((sm[i] - Z * se[i]) * 100),
                              hi_pp=float((sm[i] + Z * se[i]) * 100), raw_pp=float(m[i] * 100), n_games=int(n[i])))
        pairs.sort(key=lambda r: (-abs(r["delta_pp"]), -abs(r["raw_pp"])))
        clear = [p for p in pairs if p["lo_pp"] > 0 or p["hi_pp"] < 0]
        if tau2 <= 0 or not clear:
            note = (f"No pair with {out['name']} stands out: across {n_tested} partners with {PAIR_MIN_GAMES}+ shared games, the differences are "
                    f"no larger than chance would give ({n_far} beyond 3 standard errors, about {expect:.1f} expected by chance).")
        else:
            note = (f"{len(clear)} of {n_tested} partners differ from what the two cards' own values predict, after shrinking toward zero "
                    f"({n_far} beyond 3 standard errors, about {expect:.1f} expected by chance). Associations in real games, not proof of cause.")
        out["pairs_note"] = note
        out["pairs"] = pairs[:PAIRS_N]
    else:
        out["pairs"], out["pairs_note"] = [], f"Too few games with {out['name']} and any one partner ({PAIR_MIN_GAMES} needed) to estimate pairs."
    return _py(out)


# ---------------------------------------------------------------- cache
def read_cached(set_code: str, fmt: str, stamp: str) -> dict | None:
    p = cache_path(set_code, fmt)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("stamp") == stamp else None


def ensure_residuals(set_code: str, fmt: str) -> None:
    """The per-game residuals card_relations reads (a bundled set ships the summary only)."""
    from sealed_lab.model.artifact import SetModel

    sc = set_code.upper()
    model = SetModel.load(sc)
    if MODEL_FMT[fmt] not in model.formats:
        raise ValueError(f"{sc} has no {FMT_LABEL[fmt]} model")
    _write_residuals(sc, fmt, load_games(sc, fmt), model)


def discovery(set_code: str, fmt: str, refresh: bool = False, progress=None, write_dir: Path | None = None) -> dict:
    """The bundle, from the cache when the corpus and model are unchanged. `write_dir`: write the JSON there instead of the set's cache
    folder (the release bundle tool; nothing is written to the app's home then)."""
    from sealed_lab.model.artifact import SetModel

    sc = set_code.upper()
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    try:
        model = SetModel.load(sc)
    except Exception as e:  # noqa: BLE001 - no model yet: say so, the pages show it
        return dict(version=VERSION, set_code=sc, fmt=fmt, fmt_label=FMT_LABEL[fmt], available=False,
                    reason=f"{sc} has no calculated model yet ({type(e).__name__}).")
    p = (Path(write_dir) / f"discovery_{fmt}.json") if write_dir is not None else cache_path(sc, fmt)
    if not refresh and write_dir is None:
        hit = read_cached(sc, fmt, _stamp(sc, model))
        if hit is not None:
            return dict(hit, cached=True)
    d = compute(sc, fmt, model=model, progress=progress, residuals=write_dir is None)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(p)
    return dict(d, cached=False)
