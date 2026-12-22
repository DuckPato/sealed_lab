"""Compact (<= 150 KB) evidence pack for the written set report.

Combines:
  * the full `facts` and `noclear` dicts from `sealed_lab.report_facts` (zero weakening of `report_check.py`),
  * clear (Likely / Strong), CI-excluding-zero quantitative tables for Bo1 & Bo3
    (glance, pairs, splash, replicated style spectra, cards, deck shape, format evolution, builder + builder_check,
    and optional `model/draft_sleepers.json`), and
  * a `card_context` dict for ONLY the referenced cards, pulled strictly from the local Scryfall cache
    (`cache/scryfall.json`) with fallback to `cards.parquet` (zero network calls, read-only safe).

    evidence_pack_from_reports(set_code, reports, ...) -> dict   (pure, deterministic, <= 150 KB JSON)
    build_evidence_pack(set_code, read_only=True)      -> dict   (never writes to app home when read_only=True)
    format_text(pack)                                  -> str    (compact Markdown / plain text for the writer)
    dumps_json(pack)                                   -> str    (canonical JSON serialisation checked against MAX_BYTES)
"""
from __future__ import annotations

import logging
import json
import math
import re
from pathlib import Path

from sealed_lab import config, report as R, report_facts as RF
from sealed_lab.ingest import scryfall as SF

EVIDENCE_PACK_VERSION = 1
MAX_BYTES = 150_000                 # <= 150 KB under both decimal (150,000 B) and binary (153,600 B)
MAX_ORACLE_CHARS = 500
LIKELY_UP = RF.LIKELY_UP
COLORS = R.COLORS
CARD_LIST_CAPS = {"traps": 5, "underrated": 12, "overrated": 12, "top_commons": 8, "top_uncommons": 8}
MAX_SLEEPERS = 8


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def _r(x: float | None, d: int = 2) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), d)


def _ci(eff: float, se: float) -> tuple[float, float]:
    return round(float(eff - 1.96 * se), 2), round(float(eff + 1.96 * se), 2)


def _ci_excludes_zero(eff: float | None, se: float | None) -> bool:
    if eff is None or se is None:
        return False
    e, s = float(eff), float(se)
    if not (math.isfinite(e) and math.isfinite(s) and s > 0):
        return False
    return (e - 1.96 * s) * (e + 1.96 * s) > 0.0


def _order_colors(raw) -> list[str]:
    if isinstance(raw, str):
        return [c for c in COLORS if c in raw.upper()]
    if isinstance(raw, (list, tuple, set)):
        joined = "".join(str(c).upper() for c in raw)
        return [c for c in COLORS if c in joined]
    return []


def _trim_text(text: str, limit: int) -> str:
    s = re.sub(r"[ \t]+", " ", (text or "").replace("\r\n", "\n")).strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    if limit <= 0:
        return ""
    if len(s) <= limit:
        return s
    cut = s[: max(1, limit - 1)].rstrip()
    return cut + "\u2026"


def _fmt_pt(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return str(int(v)) if v.is_integer() else str(round(v, 1))
    s = str(v).strip()
    return s if s else None


def _fmt_mv(v) -> int | float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return int(fv) if fv.is_integer() else round(fv, 2)


def dumps_json(pack: dict) -> str:
    return json.dumps(pack, indent=1, ensure_ascii=False)


def json_size_bytes(pack: dict) -> int:
    return len(dumps_json(pack).encode("utf-8"))


# ---------------------------------------------------------------------------------------------
# quantitative tables (clear Likely/Strong CI-excluding-zero findings; replicated for spectra)
# ---------------------------------------------------------------------------------------------

def _card_fact_ids(facts_map: dict[str, dict], fmt: str) -> dict[str, str]:
    """Map card name -> CARD.<fmt>.* fact id for cards promoted to `facts`."""
    out: dict[str, str] = {}
    for fid, f in facts_map.items():
        if f.get("fmt") == fmt and str(f.get("kind", "")).startswith("card_") and f.get("name"):
            out[f["name"]] = fid
    return out


def _card_row(r: dict, fid: str | None) -> dict:
    lo, hi = _ci(r["value_pp"], r["se_pp"])
    grp = r.get("group") or ""
    if grp not in COLORS:
        grp = {"gold": "multicolor", "colorless": "colorless", "land": "land"}.get(grp, grp)
    row = dict(
        name=r["name"],
        group=grp,
        rarity=r.get("rarity") or "",
        play_rate_pct=_r(float(r.get("play_rate") or 0.0) * 100.0, 1),
        value_pp=_r(r["value_pp"], 2),
        ci_lo=lo,
        ci_hi=hi,
        badge=r["badge"],
        limited_data=bool(r.get("thin")),
    )
    if fid:
        row["fact_id"] = fid
    return row


def _format_tables(fmt: str, rep: dict, facts_map: dict[str, dict]) -> dict:
    if rep.get("too_few"):
        return {}
    out: dict = {}

    # 1. Glance (descriptive counts + on_play only if CI excludes zero and Likely/Strong)
    gl = rep.get("glance") or {}
    if gl.get("n_decks"):
        g_entry: dict = dict(
            n_decks=int(gl["n_decks"]),
            n_games=int(gl["n_games"]),
            median_turns=_r(gl.get("median_turns"), 1),
            mulligan_pct=_r(float(gl.get("mulligan_rate") or 0.0) * 100.0, 1),
            fact_id=f"GLANCE.{fmt}",
        )
        op = gl.get("on_play") or {}
        if op.get("badge") in LIKELY_UP and _ci_excludes_zero(op.get("diff_pp"), op.get("se_pp")):
            lo, hi = _ci(op["diff_pp"], op["se_pp"])
            g_entry["on_play"] = dict(
                diff_pp=_r(op["diff_pp"], 2),
                ci_lo=lo,
                ci_hi=hi,
                wr_play_pct=_r(float(op["wr_play"]) * 100.0, 1),
                wr_draw_pct=_r(float(op["wr_draw"]) * 100.0, 1),
                badge=op["badge"],
                fact_id=f"PLAY.{fmt}",
            )
        out["glance"] = g_entry

    # 2. Color pairs (ONLY visible, Strong/Likely, CI excluding zero)
    pr = rep.get("pairs") or {}
    pairs_rows = []
    for r in sorted((r for r in pr.get("rows", []) if not r.get("hidden")), key=lambda r: (-r["effect_pp"], r["key"])):
        if r.get("badge") in LIKELY_UP and _ci_excludes_zero(r.get("effect_pp"), r.get("se_pp")):
            lo, hi = _ci(r["effect_pp"], r["se_pp"])
            pairs_rows.append(dict(
                key=r["key"],
                label=r["label"],
                share_pct=_r(float(r["share"]) * 100.0, 1),
                splash_share_pct=_r(float(r.get("splash_share") or 0.0) * 100.0, 1),
                effect_pp=_r(r["effect_pp"], 2),
                ci_lo=lo,
                ci_hi=hi,
                badge=r["badge"],
                fact_id=f"PAIR.{fmt}.{r['key']}",
            ))
    if pairs_rows:
        out["pairs"] = pairs_rows

    # 3. Splash & per-pair details (ONLY Strong/Likely, CI excluding zero)
    splash_sec: dict = {}
    sp_ = pr.get("splash") or {}
    if sp_.get("badge") in LIKELY_UP and _ci_excludes_zero(sp_.get("effect_pp"), sp_.get("se_pp")):
        lo, hi = _ci(sp_["effect_pp"], sp_["se_pp"])
        splash_sec["overall"] = dict(
            share_pct=_r(float(sp_["share"]) * 100.0, 1),
            effect_pp=_r(sp_["effect_pp"], 2),
            ci_lo=lo,
            ci_hi=hi,
            badge=sp_["badge"],
            fact_id=f"SPLASH.{fmt}",
        )
    pair_splashes, pair_play = [], []
    for d in (rep.get("pair_details") or {}).get("rows", []):
        key, lab = d["key"], d["label"]
        op = d.get("on_play") or {}
        if op.get("badge") in LIKELY_UP and _ci_excludes_zero(op.get("diff_pp"), op.get("se_pp")):
            lo, hi = _ci(op["diff_pp"], op["se_pp"])
            fid = f"PAIRDET.{fmt}.{key}.PLAY"
            entry = dict(
                key=key,
                label=lab,
                diff_pp=_r(op["diff_pp"], 2),
                ci_lo=lo,
                ci_hi=hi,
                wr_play_pct=_r(float(op["wr_play"]) * 100.0, 1),
                wr_draw_pct=_r(float(op["wr_draw"]) * 100.0, 1),
                badge=op["badge"],
            )
            if fid in facts_map:
                entry["fact_id"] = fid
            pair_play.append(entry)
        for s_ in d.get("splash") or []:
            if s_.get("badge") in LIKELY_UP and _ci_excludes_zero(s_.get("effect_pp"), s_.get("se_pp")):
                lo, hi = _ci(s_["effect_pp"], s_["se_pp"])
                fid = f"PAIRDET.{fmt}.{key}.SPLASH.{s_['color']}"
                entry = dict(
                    key=key,
                    label=lab,
                    color=s_["color"],
                    color_label=s_["label"],
                    n_decks=int(s_["n_decks"]),
                    effect_pp=_r(s_["effect_pp"], 2),
                    ci_lo=lo,
                    ci_hi=hi,
                    badge=s_["badge"],
                )
                if fid in facts_map:
                    entry["fact_id"] = fid
                pair_splashes.append(entry)
    pair_splashes.sort(key=lambda x: (-abs(x["effect_pp"]), x["key"], x["color"]))
    pair_play.sort(key=lambda x: (-abs(x["diff_pp"]), x["key"]))
    if pair_splashes:
        splash_sec["by_pair"] = pair_splashes
    if pair_play:
        splash_sec["pair_on_play"] = pair_play
    if splash_sec:
        out["splash"] = splash_sec

    # 4. Style spectra (ONLY replicated half-split findings with Strong/Likely & CI excluding zero)
    spectra = []
    for a in (rep.get("archetypes") or {}).get("pairs", []):
        sp = a.get("spectrum") or {}
        if not sp.get("shown"):
            continue
        win = sp.get("win") or {}
        if not (win.get("finding") and win.get("replicated", True) and win.get("badge") in LIKELY_UP
                and _ci_excludes_zero(win.get("effect_pp"), win.get("se_pp"))):
            continue
        ea, eb = sp["a"], sp["b"]
        better, worse = (eb, ea) if win["effect_pp"] > 0 else (ea, eb)
        sg = 1.0 if win["effect_pp"] > 0 else -1.0
        lo, hi = sorted((round(float(sg * (win["effect_pp"] - 1.96 * win["se_pp"])), 2),
                         round(float(sg * (win["effect_pp"] + 1.96 * win["se_pp"])), 2)))
        spectra.append(dict(
            key=a["key"],
            code=a.get("code") or a["key"],
            winner=better["label"],
            other=worse["label"],
            effect_pp=_r(abs(win["effect_pp"]), 2),
            ci_lo=lo,
            ci_hi=hi,
            badge=win["badge"],
            winner_avg_mv=_r(better.get("avg_mv"), 2),
            other_avg_mv=_r(worse.get("avg_mv"), 2),
            winner_cards=[c["name"] for c in (better.get("signature") or [])[:3] if c.get("name")],
            other_cards=[c["name"] for c in (worse.get("signature") or [])[:3] if c.get("name")],
            fact_id=f"SPEC.{fmt}.{a['key']}",
        ))
    if spectra:
        out["spectra"] = spectra

    # 5. Cards (ONLY Strong/Likely & CI excluding zero: traps, underrated, overrated, top commons/uncommons)
    cs = rep.get("cards") or {}
    c_fids = _card_fact_ids(facts_map, fmt)
    cards_sec: dict[str, list[dict]] = {}

    traps = [
        _card_row(r, c_fids.get(r["name"]))
        for r in (cs.get("traps") or [])
        if r.get("badge") in LIKELY_UP and r.get("value_pp", 0) < 0 and _ci_excludes_zero(r.get("value_pp"), r.get("se_pp"))
    ][: CARD_LIST_CAPS["traps"]]
    if traps:
        cards_sec["traps"] = traps

    for key, sign in (("underrated", -1), ("overrated", 1)):
        valid = [
            r for r in (cs.get(key) or [])
            if r.get("badge") in LIKELY_UP
            and ((key == "underrated" and r.get("value_pp", 0) > 0) or (key == "overrated" and r.get("value_pp", 0) < 0))
            and _ci_excludes_zero(r.get("value_pp"), r.get("se_pp"))
        ]
        valid.sort(key=lambda r: (0 if r["name"] in c_fids else 1, sign * r["value_pp"], r["name"]))
        rows = [_card_row(r, c_fids.get(r["name"])) for r in valid[: CARD_LIST_CAPS[key]]]
        if rows:
            cards_sec[key] = rows

    for rar, dest_key in (("common", "top_commons"), ("uncommon", "top_uncommons")):
        pool = [
            r for grp in (cs.get("top") or {}).get(rar, {}).values()
            for r in grp
            if r.get("badge") in LIKELY_UP and r.get("value_pp", 0) > 0 and _ci_excludes_zero(r.get("value_pp"), r.get("se_pp"))
        ]
        # deduplicate by name
        by_name = {r["name"]: r for r in pool}
        ordered = sorted(by_name.values(), key=lambda r: (0 if r["name"] in c_fids else 1, -r["value_pp"], r["name"]))
        rows = [_card_row(r, c_fids.get(r["name"])) for r in ordered[: CARD_LIST_CAPS[dest_key]]]
        if rows:
            cards_sec[dest_key] = rows

    if cards_sec:
        out["cards"] = cards_sec

    # 6. Deck shape (descriptive middle half + clear Strong/Likely shape details)
    sh = rep.get("shape") or {}
    row_all = next((r for r in sh.get("rows", []) if r.get("key") == "all"), None)
    shape_sec: dict = {}
    if row_all:
        metrics_out = {}
        for m in sh.get("metrics", []):
            d = (row_all.get("metrics") or {}).get(m["key"]) or {}
            dg = 1 if m["key"] == "avg_mv" else 0
            ent: dict = {}
            for sub in ("all", "strong"):
                dd = d.get(sub)
                if dd:
                    ent[sub] = dict(lo=round(float(dd["lo"]), dg), hi=round(float(dd["hi"]), dg), med=round(float(dd["med"]), max(dg, 1)))
            if ent:
                metrics_out[m["key"]] = ent
        shape_sec["all"] = dict(
            n_decks=int(row_all["n_decks"]),
            n_strong=int(row_all["n_strong"]),
            strong_def=sh.get("strong_def") or "",
            metrics=metrics_out,
            fact_id=f"SHAPE.{fmt}.all",
        )
    sd = sh.get("details") or {}
    det_out: dict[str, list[dict]] = {}
    for dim in ("lands", "creatures"):
        clear = []
        for r in sd.get(dim, []):
            if not r.get("hidden") and r.get("badge") in LIKELY_UP and _ci_excludes_zero(r.get("effect_pp"), r.get("se_pp")):
                lo, hi = _ci(r["effect_pp"], r["se_pp"])
                clear.append(dict(
                    key=r["key"],
                    label=r["label"],
                    share_pct=_r(float(r["share"]) * 100.0, 1),
                    effect_pp=_r(r["effect_pp"], 2),
                    ci_lo=lo,
                    ci_hi=hi,
                    badge=r["badge"],
                    fact_id=f"SHAPEDET.{fmt}.{dim}.{r['key']}",
                ))
        if clear:
            det_out[dim] = clear
    if det_out:
        shape_sec["details"] = det_out
    if shape_sec:
        out["shape"] = shape_sec

    # 7. Format evolution (ONLY replicated movers with Strong/Likely & CI excluding zero)
    ev = rep.get("evolution") or {}
    if not ev.get("too_few") and ev.get("pairs"):
        ev_pairs = []
        for p in sorted((p for p in ev["pairs"] if p.get("verdict") != "stable"), key=lambda p: (-abs(p["change"]), p["key"])):
            if p.get("change_badge") in LIKELY_UP and _ci_excludes_zero(p.get("change"), p.get("change_se")):
                lo, hi = _ci(p["change"], p["change_se"])
                fid = f"EVOL.{fmt}.PAIR.{p['key']}"
                entry = dict(
                    key=p["key"],
                    label=p["label"],
                    verdict=p["verdict"],
                    early_pp=_r(p["effect"][0], 2),
                    late_pp=_r(p["effect"][2], 2),
                    change_pp=_r(p["change"], 2),
                    ci_lo=lo,
                    ci_hi=hi,
                    badge=p["change_badge"],
                )
                if fid in facts_map:
                    entry["fact_id"] = fid
                ev_pairs.append(entry)
        ev_cards: dict[str, list[dict]] = {}
        ev_c_fids = {f["name"]: fid for fid, f in facts_map.items() if f.get("fmt") == fmt and f.get("kind") == "evol_card" and f.get("name")}
        for direction in ("up", "down"):
            rows = []
            for r in (ev.get("cards") or {}).get(direction) or []:
                if r.get("badge") in LIKELY_UP and _ci_excludes_zero(r.get("change_pp"), r.get("se_pp")):
                    lo, hi = _ci(r["change_pp"], r["se_pp"])
                    entry = dict(
                        name=r["name"],
                        pr_early_pct=_r(float(r["pr_early"]) * 100.0, 1),
                        pr_late_pct=_r(float(r["pr_late"]) * 100.0, 1),
                        change_pp=_r(r["change_pp"], 1),
                        ci_lo=lo,
                        ci_hi=hi,
                        badge=r["badge"],
                        learned=r.get("learned"),
                    )
                    if r["name"] in ev_c_fids:
                        entry["fact_id"] = ev_c_fids[r["name"]]
                    rows.append(entry)
            if rows:
                ev_cards[direction] = rows
        if ev_pairs or ev_cards:
            th = ev.get("thirds") or []
            ev_sec: dict = {}
            if th:
                ev_sec["thirds"] = [dict(name=t.get("name", ""), start=t.get("from", ""), end=t.get("to", "")) for t in th]
            if ev_pairs:
                ev_sec["pairs"] = ev_pairs
            if ev_cards:
                ev_sec["cards"] = ev_cards
            out["evolution"] = ev_sec

    return out


def _builder_tables(builder: dict | None, facts_map: dict[str, dict]) -> dict | None:
    if not builder:
        return None
    out: dict = {}
    for fmt in RF.FORMATS:
        res = (builder.get("formats") or {}).get(fmt)
        if not res:
            continue
        fmt_entry: dict = {}
        metrics = {}
        for k in RF.BUILDER_METRICS:
            m = res.get(k)
            if not m:
                continue
            if k == "creatures" and m["players_mean"] < RF.MIN_PLAUSIBLE_CREATURES:
                continue
            d, se = m["diff_players"], m["diff_players_se"]
            if se > 0 and abs(d) >= 2 * se:
                p = 2 if k == "mean_mv" else 1
                metrics[k] = dict(
                    builder_mean=round(float(m["builder_mean"]), p),
                    players_mean=round(float(m["players_mean"]), p),
                    diff=round(float(d), p + 1),
                    n_pools=int(res["n_pools"]),
                    fact_id=f"BUILDER.{fmt}.{k}",
                )
        if metrics:
            fmt_entry["metrics"] = metrics
        chk = ((builder.get("check") or {}).get("formats") or {}).get(fmt)
        c = (chk or {}).get("combined") or {}
        if chk and not chk.get("skipped") and c.get("pp") is not None:
            badge = str(c.get("badge", "")).lower()
            if badge in LIKELY_UP and _ci_excludes_zero(c.get("pp"), c.get("se_total")):
                lo, hi = _ci(float(c["pp"]), float(c["se_total"]))
                fmt_entry["check"] = dict(
                    pp=_r(float(c["pp"]), 2),
                    ci_lo=lo,
                    ci_hi=hi,
                    n_games=int(chk.get("n_games", 0)),
                    badge=badge,
                    fact_id=f"BUILDERCHECK.{fmt}",
                )
        if fmt_entry:
            out[fmt] = fmt_entry
    return out or None


def load_draft_sleepers(set_code: str, path: str | Path | None = None) -> dict | None:
    """Read optional `model/draft_sleepers.json` (or explicit `path`) strictly read-only. None if absent/unreadable."""
    sc = set_code.upper()
    p = Path(path) if path else config.model_dir(sc) / "draft_sleepers.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    if "sleepers" in d or "overdrafted" in d:
        if d.get("set") and str(d["set"]).upper() != sc:
            return None
        return d
    sub = d.get(sc) or d.get(sc.lower())
    return sub if isinstance(sub, dict) else None


def _draft_sleepers_table(raw: dict | None) -> dict | None:
    """Keep ONLY replicated (both halves agree in sign) & CI-excluding-zero (|z| >= 2) draft sleepers / overdrafted cards."""
    if not raw or not isinstance(raw, dict):
        return None

    def _keep(rows: list, positive: bool) -> list[dict]:
        out = []
        for r in rows or []:
            if not isinstance(r, dict) or not r.get("name"):
                continue
            resid = r.get("resid")
            z = r.get("z")
            if resid is None:
                continue
            resid = float(resid)
            if (positive and resid <= 0) or (not positive and resid >= 0):
                continue
            if z is not None and abs(float(z)) < 2.0:
                continue
            # Require half-split replication when halves are provided
            r0, r1 = r.get("r0"), r.get("r1")
            if r0 is not None and r1 is not None:
                if (positive and not (float(r0) > 0 and float(r1) > 0)) or (not positive and not (float(r0) < 0 and float(r1) < 0)):
                    continue
            # Also verify CI excludes zero if residual SE or z is available
            se_eff = abs(resid / float(z)) if (z is not None and float(z) != 0) else None
            if se_eff is not None and not _ci_excludes_zero(resid, se_eff):
                continue
            out.append(dict(
                name=str(r["name"]),
                rarity=str(r.get("rarity") or ""),
                colors=_order_colors(r.get("colors") or ""),
                ata=_r(r.get("ata"), 2),
                value_pp=_r(r.get("value_pp"), 2),
                expected_pp=_r(r.get("expected"), 2),
                resid_pp=_r(resid, 2),
                z=_r(z, 2),
                half_resids=[_r(r0, 2), _r(r1, 2)] if (r0 is not None and r1 is not None) else None,
                sealed_bo1_pp=_r(r.get("sealed_bo1_pp"), 2),
            ))
        out.sort(key=lambda x: (-abs(x["z"] or 0.0), -abs(x["resid_pp"] or 0.0), x["name"]))
        return out[:MAX_SLEEPERS]

    sleepers = _keep(raw.get("sleepers"), positive=True)
    overdrafted = _keep(raw.get("overdrafted"), positive=False)
    if not sleepers and not overdrafted:
        return None
    return dict(observed_draft_only=True, sleepers=sleepers, overdrafted=overdrafted)


# ---------------------------------------------------------------------------------------------
# referenced cards + local-only Scryfall / cards.parquet card_context
# ---------------------------------------------------------------------------------------------

def _referenced_card_names(facts_map: dict[str, dict], tables: dict) -> list[str]:
    names: set[str] = set()
    for f in facts_map.values():
        if f.get("name"):
            names.add(str(f["name"]))
    for fmt in RF.FORMATS:
        ft = tables.get(fmt) or {}
        for sp in ft.get("spectra") or []:
            for k in ("winner_cards", "other_cards"):
                for nm in sp.get(k) or []:
                    if nm:
                        names.add(str(nm))
        for lst in (ft.get("cards") or {}).values():
            for row in lst:
                if row.get("name"):
                    names.add(str(row["name"]))
        for lst in ((ft.get("evolution") or {}).get("cards") or {}).values():
            for row in lst:
                if row.get("name"):
                    names.add(str(row["name"]))
    ds = tables.get("draft_sleepers") or {}
    for key in ("sleepers", "overdrafted"):
        for row in ds.get(key) or []:
            if row.get("name"):
                names.add(str(row["name"]))
    return sorted(names)


def _card_from_scryfall(name: str, o: dict, fallback: dict | None, max_oracle: int) -> dict:
    faces = o.get("card_faces") or []
    mana_cost = o.get("mana_cost")
    if not mana_cost and faces:
        mana_cost = " // ".join(f.get("mana_cost") or "" for f in faces if f.get("mana_cost"))
    type_line = o.get("type_line")
    if not type_line and faces:
        type_line = " // ".join(f.get("type_line") or "" for f in faces if f.get("type_line"))
    colors = _order_colors(o.get("colors"))
    if not colors and faces:
        colors = _order_colors([c for f in faces for c in (f.get("colors") or [])])
    oracle = o.get("oracle_text")
    if not oracle and faces:
        parts = []
        for f in faces:
            ftxt = (f.get("oracle_text") or "").strip()
            if ftxt:
                parts.append(f"{f['name']}: {ftxt}" if len(faces) > 1 and f.get("name") else ftxt)
        oracle = "\n//\n".join(parts)
    power = _fmt_pt(o.get("power"))
    toughness = _fmt_pt(o.get("toughness"))
    if power is None and toughness is None and faces:
        power = _fmt_pt(faces[0].get("power"))
        toughness = _fmt_pt(faces[0].get("toughness"))
    mv = _fmt_mv(o.get("cmc"))
    rarity = str(o.get("rarity") or "").lower()
    keywords = sorted({str(k).strip() for k in (o.get("keywords") or []) if str(k).strip()})

    if fallback:
        if not mana_cost:
            mana_cost = fallback.get("mana_cost") or ""
        if mv is None:
            mv = fallback.get("mana_value")
        if not type_line:
            type_line = fallback.get("type_line") or ""
        if not colors:
            colors = fallback.get("colors") or []
        if not rarity:
            rarity = fallback.get("rarity") or ""
        if not oracle:
            oracle = fallback.get("oracle_text") or ""
        if power is None:
            power = fallback.get("power")
        if toughness is None:
            toughness = fallback.get("toughness")
        if not keywords:
            keywords = fallback.get("keywords") or []

    return dict(
        name=name,
        mana_cost=mana_cost or "",
        mana_value=mv,
        type_line=type_line or "",
        colors=colors,
        rarity=rarity,
        oracle_text=_trim_text(oracle or "", max_oracle),
        power=power,
        toughness=toughness,
        keywords=keywords,
    )


def _mana_cost_from_row(r: dict) -> str:
    if r.get("mana_cost"):
        return str(r["mana_cost"])
    if r.get("is_land"):
        return ""
    parts = []
    gen = int(r.get("generic") or 0)
    pips = [c for c in COLORS for _ in range(int(r.get(f"pip_{c}") or 0))]
    if gen or not pips:
        parts.append(f"{{{gen}}}")
    parts.extend(f"{{{c}}}" for c in pips)
    return "".join(parts)


def _card_from_row(name: str, r: dict, max_oracle: int) -> dict:
    kw_raw = r.get("keywords")
    if isinstance(kw_raw, str):
        keywords = sorted({k.strip().title() for k in kw_raw.split(",") if k.strip()})
    elif isinstance(kw_raw, (list, tuple)):
        keywords = sorted({str(k).strip() for k in kw_raw if str(k).strip()})
    else:
        keywords = []
    return dict(
        name=name,
        mana_cost=_mana_cost_from_row(r),
        mana_value=_fmt_mv(r.get("mana_value")),
        type_line=str(r.get("type_line") or r.get("types") or ""),
        colors=_order_colors(r.get("colors") or ""),
        rarity=str(r.get("rarity") or "").lower(),
        oracle_text=_trim_text(str(r.get("oracle_text") or ""), max_oracle),
        power=_fmt_pt(r.get("power")),
        toughness=_fmt_pt(r.get("toughness")),
        keywords=keywords,
    )


def _build_card_context(
    names: list[str],
    scryfall_cards: list[dict] | None,
    card_rows: list[dict] | None,
    max_oracle: int = MAX_ORACLE_CHARS,
) -> dict[str, dict]:
    sf_idx = SF.build_index(scryfall_cards or [])
    row_idx: dict[str, dict] = {}
    for r in card_rows or []:
        nm = r.get("name")
        if nm:
            row_idx.setdefault(nm, r)
            row_idx.setdefault("~" + SF.fold(nm), r)
            row_idx.setdefault("~" + SF.fold(SF.front(nm)), r)
        fn = r.get("front_name")
        if fn:
            row_idx.setdefault(fn, r)
            row_idx.setdefault("~" + SF.fold(fn), r)

    ctx: dict[str, dict] = {}
    for nm in names:
        sf_hit = SF.lookup(sf_idx, nm)
        row_hit = SF.lookup(row_idx, nm) if row_idx else None
        fb = _card_from_row(nm, row_hit, max_oracle) if row_hit else None
        if sf_hit is not None:
            ctx[nm] = _card_from_scryfall(nm, sf_hit, fb, max_oracle)
        elif fb is not None:
            ctx[nm] = fb
    return ctx


def _load_local_card_rows(set_code: str) -> list[dict]:
    """Read `model/cards.parquet` (or `corpus/cards.parquet`) strictly read-only. Empty list if absent."""
    import polars as pl

    sc = set_code.upper()
    mp = config.model_dir(sc) / "cards.parquet"
    p = mp if (mp.exists() and (config.model_dir(sc) / "meta.json").exists()) else config.corpus_dir(sc) / "cards.parquet"
    if not p.exists():
        return []
    want = [
        "name", "front_name", "rarity", "colors", "mana_value", "types", "is_land",
        "generic", "pip_W", "pip_U", "pip_B", "pip_R", "pip_G",
        "oracle_text", "power", "toughness", "keywords",
    ]
    try:
        cols = pl.read_parquet_schema(p).keys()
        sel = [c for c in want if c in cols]
        return pl.read_parquet(p, columns=sel).to_dicts()
    except Exception:  # noqa: BLE001 - best-effort read-only fallback
        logging.getLogger(__name__).warning("_load_local_card_rows: failed, carrying on without it", exc_info=True)
        return []


# ---------------------------------------------------------------------------------------------
# size cap enforcement (<= 150 KB JSON, never weakening `facts` or `noclear`)
# ---------------------------------------------------------------------------------------------

def _prune_unreferenced_context(pack: dict) -> None:
    keep = set(_referenced_card_names(pack["facts"], pack["tables"]))
    pack["card_context"] = {k: v for k, v in pack["card_context"].items() if k in keep}


def _enforce_size_limit(pack: dict, max_bytes: int = MAX_BYTES) -> dict:
    """Deterministically prune lower-priority bulk so serialized JSON stays <= `max_bytes`.
    NEVER drops entries from `facts` or `noclear` (preserves full `report_check.py` coverage)."""
    if json_size_bytes(pack) <= max_bytes:
        return pack

    pruned = False

    def _trim_oracles(cap: int) -> None:
        nonlocal pruned
        for c in pack["card_context"].values():
            old = c.get("oracle_text") or ""
            new = _trim_text(old, cap)
            if new != old:
                c["oracle_text"] = new
                pruned = True

    # Stage 1: trim verbose oracle text to 240 chars
    _trim_oracles(240)
    if json_size_bytes(pack) <= max_bytes:
        if pruned:
            pack["pruned"] = True
        return pack

    # Stage 2: drop non-fact-backed extra card rows & trim draft_sleepers
    for fmt in pack["formats"]:
        cards = (pack["tables"].get(fmt) or {}).get("cards") or {}
        for k in ("top_uncommons", "top_commons", "overrated", "underrated", "traps"):
            if k in cards:
                before = len(cards[k])
                cards[k] = [r for r in cards[k] if r.get("fact_id")]
                if len(cards[k]) != before:
                    pruned = True
                if not cards[k]:
                    del cards[k]
    ds = pack["tables"].get("draft_sleepers")
    if ds:
        for k in ("sleepers", "overdrafted"):
            if len(ds.get(k) or []) > 4:
                ds[k] = ds[k][:4]
                pruned = True
    _prune_unreferenced_context(pack)
    if json_size_bytes(pack) <= max_bytes:
        if pruned:
            pack["pruned"] = True
        return pack

    # Stage 3: drop draft_sleepers and non-essential table sub-sections, trim oracle text further
    if "draft_sleepers" in pack["tables"]:
        del pack["tables"]["draft_sleepers"]
        pruned = True
    for fmt in pack["formats"]:
        ft = pack["tables"].get(fmt) or {}
        for sp in ft.get("spectra") or []:
            if sp.get("other_cards"):
                sp["other_cards"] = []
                pruned = True
        if "evolution" in ft:
            ev = ft["evolution"]
            if "cards" in ev:
                for d in ("up", "down"):
                    if d in ev["cards"]:
                        ev["cards"][d] = [r for r in ev["cards"][d] if r.get("fact_id")]
                pruned = True
    _prune_unreferenced_context(pack)
    _trim_oracles(120)
    if json_size_bytes(pack) <= max_bytes:
        if pruned:
            pack["pruned"] = True
        return pack

    # Stage 4: aggressive compaction of secondary tables & oracle text while preserving `facts`, `noclear`, core `card_context`
    for fmt in pack["formats"]:
        ft = pack["tables"].get(fmt) or {}
        for sp in ft.get("spectra") or []:
            sp["winner_cards"] = []
        for drop_key in ("evolution", "shape", "splash"):
            if drop_key in ft:
                del ft[drop_key]
                pruned = True
    _prune_unreferenced_context(pack)
    _trim_oracles(60)
    if json_size_bytes(pack) > max_bytes:
        _trim_oracles(0)
    if json_size_bytes(pack) > max_bytes:
        pack["tables"] = {}
        _prune_unreferenced_context(pack)
        pruned = True
    if pruned:
        pack["pruned"] = True
    return pack


# ---------------------------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------------------------

def evidence_pack_from_reports(
    set_code: str,
    reports: dict[str, dict],
    *,
    builder: dict | None = None,
    scryfall_cards: list[dict] | None = None,
    card_rows: list[dict] | None = None,
    draft_sleepers: dict | None = None,
    max_bytes: int = MAX_BYTES,
) -> dict:
    """Build a deterministic, JSON-serialisable evidence pack from report dicts and local card metadata."""
    sc = set_code.upper()
    base = RF.facts_from_reports(sc, reports, builder)
    facts_map = base["facts"]

    tables: dict = {}
    for fmt in base["formats"]:
        ft = _format_tables(fmt, reports[fmt], facts_map)
        if ft:
            tables[fmt] = ft
    bt = _builder_tables(builder, facts_map)
    if bt:
        tables["builder"] = bt
    dst = _draft_sleepers_table(draft_sleepers)
    if dst:
        tables["draft_sleepers"] = dst

    ref_names = _referenced_card_names(facts_map, tables)
    card_context = _build_card_context(ref_names, scryfall_cards, card_rows)

    pack = dict(
        version=EVIDENCE_PACK_VERSION,
        facts_version=base["version"],
        report_version=base["report_version"],
        set=sc,
        formats=base["formats"],
        stamps=base["stamps"],
        builder_available=base["builder_available"],
        facts=facts_map,
        noclear=base["noclear"],
        tables=tables,
        card_context=card_context,
    )
    return _enforce_size_limit(pack, max_bytes=max_bytes)


def _read_reports_readonly(set_code: str, refresh: bool = False, progress=None) -> dict[str, dict]:
    """Load Bo1 / Bo3 reports without ever writing to `%LOCALAPPDATA%\\sealed_lab`."""
    sc = set_code.upper()
    meta_path = config.model_dir(sc) / "meta.json"
    meta = None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    formats = list(meta.get("formats", [])) if isinstance(meta, dict) else []
    if not formats:
        # fallback: check cached report files directly
        formats = [f for f in RF.FORMATS if R.cache_path(sc, f).exists()]
    stamp = R.model_stamp(meta) if isinstance(meta, dict) else None

    reports: dict[str, dict] = {}
    model = None
    for fmt in RF.FORMATS:
        if fmt not in formats:
            continue
        rep = None
        if not refresh and stamp:
            rep = R.read_cached(sc, fmt, stamp)
        if rep is None and not refresh and not meta:
            try:
                cand = json.loads(R.cache_path(sc, fmt).read_text(encoding="utf-8"))
                if isinstance(cand, dict) and cand.get("set_code") == sc and cand.get("fmt") == fmt:
                    rep = cand
            except (OSError, ValueError):
                rep = None
        if rep is None:
            if model is None:
                from sealed_lab.model.artifact import SetModel

                model = SetModel.load(sc)
            rep = R.compute_report(sc, fmt, model=model, progress=progress)
        reports[fmt] = rep
    return reports


def build_evidence_pack(
    set_code: str,
    *,
    refresh: bool = False,
    read_only: bool = True,
    progress=None,
    max_bytes: int = MAX_BYTES,
) -> dict:
    """Build the evidence pack for `set_code`. Strictly read-only when `read_only=True` (zero disk writes, zero network)."""
    sc = set_code.upper()
    if read_only:
        reports = _read_reports_readonly(sc, refresh=refresh, progress=progress)
    else:
        from sealed_lab import api

        st = api.set_status(sc)
        reports = {f: api.set_report(sc, f, refresh=refresh, progress=progress) for f in RF.FORMATS if f in st.formats}

    sf_cache = SF.load_cache(sc)
    scryfall_cards = sf_cache.get("cards") if isinstance(sf_cache, dict) else []
    card_rows = _load_local_card_rows(sc)
    builder = RF.load_builder_composition(sc)
    sleepers = load_draft_sleepers(sc)
    return evidence_pack_from_reports(
        sc,
        reports,
        builder=builder,
        scryfall_cards=scryfall_cards,
        card_rows=card_rows,
        draft_sleepers=sleepers,
        max_bytes=max_bytes,
    )


# ---------------------------------------------------------------------------------------------
# compact text / Markdown renderer for the report writer
# ---------------------------------------------------------------------------------------------

def _fmt_card_context_line(c: dict) -> str:
    bits = []
    if c.get("mana_cost"):
        bits.append(c["mana_cost"])
    if c.get("mana_value") is not None:
        bits.append(f"MV {c['mana_value']}")
    if c.get("rarity"):
        bits.append(c["rarity"].capitalize())
    if c.get("type_line"):
        bits.append(c["type_line"])
    if c.get("power") is not None and c.get("toughness") is not None:
        bits.append(f"{c['power']}/{c['toughness']}")
    if c.get("keywords"):
        bits.append("Keywords: " + ", ".join(c["keywords"]))
    meta = f" ({', '.join(bits)})" if bits else ""
    oracle = (c.get("oracle_text") or "").replace("\n", " / ").strip()
    return f"- **{c['name']}**{meta}" + (f": {oracle}" if oracle else "")


def format_text(pack: dict) -> str:
    """Compact Markdown / plain-text digest for the report writer."""
    L = [
        f"EVIDENCE PACK {pack['set']} (pack v{pack.get('version', EVIDENCE_PACK_VERSION)}, "
        f"facts v{pack.get('facts_version', RF.FACTS_VERSION)}, statistics v{pack.get('report_version', R.REPORT_VERSION)}).",
        "Line = [id] fact. Only these ids may back <!--F:id--> claims. Win rates: points of game win rate, adjusted for pilot skill; "
        "'range' = ~95% interval; B at the end = deck builder uses it, otherwise observed only.",
        "Card context below comes strictly from the local Scryfall cache for referenced cards only: any mechanical explanation of WHY "
        "a card or style works MUST be labelled 'Interpretation: ...', must contain NO untagged numbers or win-rate comparisons, and "
        "must never replace tagged facts.",
    ]

    by = list((pack.get("facts") or {}).values())
    tables = pack.get("tables") or {}

    for fmt in pack.get("formats") or []:
        L += ["", f"## {RF.FMT_WORD.get(fmt, fmt)}"]
        for f in by:
            if f.get("fmt") == fmt and f.get("kind") != "builder":
                L.append(f"[{f['id']}] {f['text']}{' B' if f.get('builder_uses') == 'yes' else ''}")
        # Add winning-end signature cards for replicated spectra (context only)
        ft = tables.get(fmt) or {}
        spec_sigs = [sp for sp in (ft.get("spectra") or []) if sp.get("winner_cards")]
        if spec_sigs:
            L.append("Spectrum winning-end signature cards (context only):")
            for sp in spec_sigs:
                L.append(f"  - {sp['code']} ({sp['winner']}): " + ", ".join(sp["winner_cards"]))
        # List any additional clear (Likely/Strong) cards beyond `facts` caps as context-only
        extra_cards = []
        for cat, label in (("traps", "trap"), ("underrated", "underrated"), ("overrated", "overrated"),
                           ("top_commons", "top common"), ("top_uncommons", "top uncommon")):
            for row in (ft.get("cards") or {}).get(cat) or []:
                if not row.get("fact_id"):
                    extra_cards.append(
                        f"  - {row['name']} ({row['group']}, {label}, {row['play_rate_pct']:.0f}% played, "
                        f"{R.signed(row['value_pp'])} pp, {row['badge']})"
                    )
        if extra_cards:
            L.append("Additional clear (Likely/Strong) cards (context only; no fact id):")
            L.extend(extra_cards)

    bl = [f for f in by if f.get("kind") == "builder"]
    L.append("")
    if bl:
        L.append("## Deck builder against real players on the same pools")
        for f in bl:
            L.append(f"[{f['id']}] {f['text']}{' B' if f.get('builder_uses') == 'yes' else ''}")
    else:
        L.append("## Deck builder: no stored comparison with players for this set: make no claim about what the builder does")

    ds = tables.get("draft_sleepers")
    if ds:
        L += ["", "## Draft sleepers (PremierDraft, clear (Likely/Strong) reference only; no Sealed fact id)"]
        for key, title in (("sleepers", "Sleepers (win more than draft pick position)"),
                           ("overdrafted", "Overdrafted (win less than draft pick position)")):
            rows = ds.get(key) or []
            if rows:
                L.append(f"### {title}")
                for r in rows:
                    s_note = f", Sealed Bo1 {R.signed(r['sealed_bo1_pp'])} pp" if r.get("sealed_bo1_pp") is not None else ""
                    z_note = f", z {r['z']:+.1f}" if r.get("z") is not None else ""
                    L.append(f"- {r['name']} ({r['rarity']}, ATA {r['ata']}, resid {R.signed(r['resid_pp'])} pp{z_note}{s_note})")

    L += ["", "## NOCLEAR (no clear difference; the only allowed statement: there is no clear difference)"]
    for fmt in pack.get("formats") or []:
        ids = [n["id"] for n in (pack.get("noclear") or {}).values() if n.get("fmt") == fmt]
        if ids:
            L.append("  " + " ".join(ids))

    ctx = pack.get("card_context") or {}
    L += ["", f"## Card context (local Scryfall cache, {len(ctx)} referenced card(s); for labelled Interpretation only)"]
    if ctx:
        for nm in sorted(ctx):
            L.append(_fmt_card_context_line(ctx[nm]))
    else:
        L.append("(No local card context available.)")

    return "\n".join(L) + "\n"
