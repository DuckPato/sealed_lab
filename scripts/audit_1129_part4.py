"""Task T, Part 4: unusual cards audit across TRK, FRA, HOB, MSH, SOS.

Finds double-faced (transform/modal), split, adventure/prepare, flip, hybrid/Phyrexian mana, colorless cards with colored
activations, land creatures and other multi-type lands, snow, Wastes, and X-cost cards. Compares app card tables, Live pick
color fit (W/B and U/R pools), and castability inputs against raw Scryfall fields in the set's cache.

    python scripts/audit_1129_part4.py OUT_JSON
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import audit_1129_common as cmn  # noqa: E402
from sealed_lab import config, live_pick  # noqa: E402
from sealed_lab.ingest import cards as cards_mod  # noqa: E402
from sealed_lab.ingest import scryfall as sf_mod  # noqa: E402
from sealed_lab.model import castability  # noqa: E402
from sealed_lab.model.mana_sources import BIT, COLORS, describe_card  # noqa: E402

SYMBOL_RE = re.compile(r"\{([^}]+)\}")
WUBRG_SET = set("WUBRG")
NON_LAND_TYPES = ("Creature", "Artifact", "Enchantment", "Planeswalker", "Battle", "Instant", "Sorcery", "Kindred", "Tribal")


def _pool_summary(colors: list[str]) -> dict[str, Any]:
    """Synthetic committed pool summary for Live pick color-fit testing (e.g. W/B or U/R)."""
    return {
        "n_picked": 10,
        "n_colored": 10,
        "counts": {c: (5 if c in colors else 0) for c in COLORS},
        "pips": {c: (6 if c in colors else 0) for c in COLORS},
        "shares": {c: (0.5 if c in colors else 0.0) for c in COLORS},
        "top_colors": list(colors),
        "pool_open": False,
        "label": f"Top colors: {' / '.join(colors)}",
    }


def _all_mana_costs(o: dict) -> list[str]:
    out = []
    if o.get("mana_cost"):
        out.append(str(o["mana_cost"]))
    for f in o.get("card_faces") or []:
        if f.get("mana_cost"):
            out.append(str(f["mana_cost"]))
    return out


def _all_oracle_text(o: dict) -> str:
    parts = [str(o.get("oracle_text") or "")]
    for f in o.get("card_faces") or []:
        if f.get("oracle_text"):
            parts.append(str(f["oracle_text"]))
    return "\n//\n".join(p for p in parts if p)


def _all_type_lines(o: dict) -> list[str]:
    faces = o.get("card_faces") or []
    if faces:
        return [str(f.get("type_line") or "") for f in faces]
    return [str(o.get("type_line") or "")]


def _has_hybrid(costs: list[str]) -> bool:
    for c in costs:
        for tok in SYMBOL_RE.findall(c):
            parts = tok.upper().split("/")
            if len(parts) == 2 and all(p in WUBRG_SET or p.isdigit() for p in parts) and any(p in WUBRG_SET for p in parts):
                return True
    return False


def _has_phyrexian(costs: list[str]) -> bool:
    for c in costs:
        for tok in SYMBOL_RE.findall(c):
            if "P" in tok.upper().split("/"):
                return True
    return False


def _has_x_cost(costs: list[str]) -> bool:
    for c in costs:
        for tok in SYMBOL_RE.findall(c):
            if tok.upper() in ("X", "Y", "Z"):
                return True
    return False


def _has_symbol(texts: list[str], sym: str) -> bool:
    for t in texts:
        for tok in SYMBOL_RE.findall(t):
            if sym in tok.upper().split("/"):
                return True
    return False


def _expected_playable_in_colors(mana_cost: str | None, pool_cols: set[str]) -> bool:
    """True when every colored symbol in `mana_cost` can be paid using only colors in `pool_cols` (ignoring generic/X/P/twobrid)."""
    groups = castability.cost_groups_from_mana_cost(mana_cost)
    pmask = sum(BIT[c] for c in pool_cols if c in BIT)
    return all((g & pmask) != 0 for g in groups)


def _face_colors(f: dict) -> str:
    if f.get("colors") is not None:
        return cards_mod.order_colors(f.get("colors") or [])
    return cards_mod.parse_mana_cost(f.get("mana_cost"))["colors"]


def _sf_produced(o: dict) -> str:
    pm = list(o.get("produced_mana") or [])
    for f in o.get("card_faces") or []:
        pm += list(f.get("produced_mana") or [])
    return cards_mod.order_colors(set(pm))


def _categories(row: dict, o: dict | None) -> list[str]:
    cats: list[str] = []
    if o is None:
        return ["missing_scryfall"]
    ly = str(o.get("layout") or "")
    faces = o.get("card_faces") or []
    costs = _all_mana_costs(o)
    oracle = _all_oracle_text(o)
    tlines = _all_type_lines(o)
    tline_all = " // ".join(tlines)

    if ly in ("transform", "reversible_card"):
        cats.append("double_faced_transform")
    if ly == "modal_dfc":
        cats.append("double_faced_modal")
    if ly in ("split", "fuse", "aftermath"):
        cats.append("split")
    if ly in ("adventure", "prepare", "omen"):
        cats.append(f"adventure_like:{ly}")
    if ly == "flip":
        cats.append("flip")
    if _has_hybrid(costs):
        cats.append("hybrid_mana")
    if _has_phyrexian(costs):
        cats.append("phyrexian_mana")

    # Colorless card with colored activation / identity
    sf_cols_front = cards_mod.order_colors(o.get("colors") if o.get("colors") is not None else (_face_colors(faces[0]) if faces else []))
    sf_ci = cards_mod.order_colors(o.get("color_identity") or [])
    any_land = any("Land" in tl.split("—")[0].split("-")[0] for tl in tlines)
    oracle_colored = any(tok.upper() in WUBRG_SET or any(p in WUBRG_SET for p in tok.upper().split("/"))
                         for tok in SYMBOL_RE.findall(oracle))
    if not any_land and sf_cols_front == "" and (sf_ci != "" or oracle_colored):
        cats.append("colorless_colored_activation")

    # Land creatures & other lands with a second type (including MDFC spell+land)
    if any_land:
        second = [t for t in NON_LAND_TYPES if any(t in tl.split("—")[0].split("-")[0] for tl in tlines)]
        if second:
            if "Creature" in second:
                cats.append("land_creature")
            else:
                cats.append("land_other_second_type")

    if "Snow" in tline_all or _has_symbol(costs + [oracle], "S"):
        cats.append("snow")
    if row["name"] == "Wastes" or _has_symbol(costs + [oracle], "C"):
        cats.append("wastes_or_colorless_mana")
    if _has_x_cost(costs):
        cats.append("x_cost")
    return cats


def _audit_card(row: dict, lp_row: dict, cc: castability.CastCards, cid: int, o: dict | None,
                wb_pool: dict, ur_pool: dict) -> tuple[list[str], dict]:
    cats = _categories(row, o)
    issues: list[dict[str, str]] = []

    fit_wb = live_pick.classify_color_fit(lp_row, wb_pool)
    fit_ur = live_pick.classify_color_fit(lp_row, ur_pool)

    # Castability inputs from CastCards
    sidx = int(cc.src_idx[cid])
    sdesc = repr(cc.descs[sidx]) if sidx >= 0 else None
    cmask_str = "".join(c for c in COLORS if int(cc.cmask[cid]) & BIT[c])
    cast_in = dict(
        is_land=bool(cc.is_land[cid]),
        is_basic=bool(cc.is_basic[cid]),
        mv_eff=int(cc.mv_eff[cid]),
        cmask=cmask_str,
        cost_groups=str(row.get("cost_groups") or ""),
        source_desc=sdesc,
    )

    if o is None:
        issues.append(dict(code="missing_scryfall", severity="med", detail="Card missing from scryfall.json cache"))
        return cats, dict(
            card_id=cid, name=row["name"], categories=cats, issues=issues,
            app=dict(colors=row["colors"], color_identity=row["color_identity"], mana_value=row["mana_value"],
                     is_land=row["is_land"], is_basic=row["is_basic"], is_creature=row["is_creature"], produces=row["produces"]),
            live_pick_fit=dict(WB=fit_wb[0], UR=fit_ur[0]),
            castability=cast_in,
        )

    ly = str(o.get("layout") or "")
    faces = o.get("card_faces") or []
    tlines = _all_type_lines(o)
    f0 = faces[0] if faces else o
    f1 = faces[1] if len(faces) > 1 else None
    f0_tl = str(f0.get("type_line") or "")
    f1_tl = str(f1.get("type_line") or "") if f1 else ""
    f0_cost = str(f0.get("mana_cost") or o.get("mana_cost") or "")
    f1_cost = str(f1.get("mana_cost") or "") if f1 else ""

    sf_ci = cards_mod.order_colors(o.get("color_identity") or [])
    sf_prod = _sf_produced(o)
    sf_cmc = o.get("cmc")
    sf_f0_cols = _face_colors(f0)
    sf_f1_cols = _face_colors(f1) if f1 else ""
    sf_top_cols = cards_mod.order_colors(o.get("colors") or []) if o.get("colors") is not None else cards_mod.order_colors(sf_f0_cols + sf_f1_cols)
    sf_f0_land = "Land" in f0_tl.split("—")[0].split("-")[0]
    sf_f1_land = "Land" in f1_tl.split("—")[0].split("-")[0]
    sf_f0_basic = "Basic" in f0_tl.split("—")[0].split("-")[0] and sf_f0_land
    sf_f0_creat = "Creature" in f0_tl.split("—")[0].split("-")[0]
    sf_f1_creat = "Creature" in f1_tl.split("—")[0].split("-")[0]

    app_cols = str(row.get("colors") or "")
    app_ci = str(row.get("color_identity") or "")
    app_mv = float(row.get("mana_value") or 0.0)
    app_pips = {c: int(row.get(f"pip_{c}") or 0) for c in COLORS}
    app_land = bool(row.get("is_land"))
    app_basic = bool(row.get("is_basic"))
    app_creat = bool(row.get("is_creature"))
    app_prod = str(row.get("produces") or "")
    app_hyb = bool(row.get("hybrid"))

    # 1. Basic Scryfall parity checks
    if app_ci != sf_ci:
        issues.append(dict(code="color_identity_mismatch", severity="low",
                           detail=f"app color_identity={app_ci!r} != scryfall {sf_ci!r}"))
    if sf_cmc is not None and abs(app_mv - float(sf_cmc)) > 1e-6:
        issues.append(dict(code="mana_value_mismatch", severity="med",
                           detail=f"app mana_value={app_mv} != scryfall cmc={sf_cmc}"))
    if app_land != sf_f0_land:
        issues.append(dict(code="is_land_mismatch", severity="high",
                           detail=f"app is_land={app_land} != front face land={sf_f0_land} (type={f0_tl!r})"))
    if app_basic != sf_f0_basic:
        issues.append(dict(code="is_basic_mismatch", severity="high",
                           detail=f"app is_basic={app_basic} != front face basic={sf_f0_basic}"))
    if app_creat != sf_f0_creat:
        issues.append(dict(code="is_creature_mismatch", severity="med",
                           detail=f"app is_creature={app_creat} != front face creature={sf_f0_creat}"))
    if app_prod != sf_prod:
        issues.append(dict(code="produces_mismatch", severity="med",
                           detail=f"app produces={app_prod!r} != scryfall produced_mana={sf_prod!r}"))

    # 2. Adventure / Prepare off-color face merged into main card colors/pips/hybrid
    if ly in ("adventure", "prepare", "omen") and f1 is not None:
        f0_pc = cards_mod.parse_mana_cost(f0_cost)
        f0_pips = {c: f0_pc["pips"][i] for i, c in enumerate(COLORS)}
        if app_cols != sf_f0_cols:
            issues.append(dict(
                code="adventure_prepare_merged_colors", severity="high",
                detail=(f"layout={ly!r} front cost={f0_cost!r} ({sf_f0_cols!r}) + second face={f1_cost!r} ({sf_f1_cols!r}): "
                        f"app sets colors={app_cols!r}, hybrid={app_hyb}, pips={app_pips} (front pips={f0_pips}). "
                        f"Main creature is treated as multicolor/hybrid; Live pick / play_rates require both faces' colors."),
            ))
        elif app_pips != f0_pips:
            issues.append(dict(
                code="adventure_prepare_merged_pips", severity="med",
                detail=f"layout={ly!r} front cost={f0_cost!r} pips={f0_pips}, second face={f1_cost!r}, app pips={app_pips}",
            ))
        # Check Live pick color fit vs front face castability
        for pname, pset, fit_res in (("W/B", {"W", "B"}, fit_wb), ("U/R", {"U", "R"}, fit_ur)):
            if sf_f0_cols and _expected_playable_in_colors(f0_cost, pset) and fit_res[0] != "On-color":
                issues.append(dict(
                    code="adventure_prepare_live_pick_misfit", severity="high",
                    detail=f"In {pname} pool: front face {f0_cost!r} is fully castable, but Live pick marks it {fit_res[0]!r} ({fit_res[2]})",
                ))

    # 3. Modal DFC checks (e.g., spell // land or two different colored spells or creature // noncreature)
    if ly == "modal_dfc" and f1 is not None:
        if sf_f0_land != sf_f1_land:
            issues.append(dict(
                code="mdfc_spell_land", severity="high",
                detail=(f"MDFC front={f0_tl!r} ({f0_cost!r}), back={f1_tl!r} ({f1_cost!r}): "
                        f"app sets is_land={app_land}, produces={app_prod!r}, castability source_desc={sdesc}. "
                        f"Builder/manasim treats it purely as {'land' if app_land else 'nonland spell'}."),
            ))
        if sf_f0_creat != sf_f1_creat:
            issues.append(dict(
                code="mdfc_creature_asymmetry", severity="low",
                detail=f"MDFC front={f0_tl!r} (creature={sf_f0_creat}) vs back={f1_tl!r} (creature={sf_f1_creat}); app is_creature={app_creat}",
            ))
        if sf_f1_cols and sf_f1_cols != sf_f0_cols:
            # Check castability cost_groups: castability._SPLIT_LAYOUTS includes modal_dfc and takes cheaper half!
            f0_cg = castability._groups_str(castability.cost_groups_from_mana_cost(f0_cost)) or "-"
            f1_cg = castability._groups_str(castability.cost_groups_from_mana_cost(f1_cost)) or "-"
            issues.append(dict(
                code="mdfc_two_color_faces", severity="med",
                detail=(f"MDFC front={f0_cost!r} ({sf_f0_cols!r}) / back={f1_cost!r} ({sf_f1_cols!r}): "
                        f"app colors={app_cols!r}, castability cost_groups={cast_in['cost_groups']!r} (front={f0_cg!r}, back={f1_cg!r}); "
                        f"Live pick WB={fit_wb[0]!r}, UR={fit_ur[0]!r}"),
            ))

    # 4. Hybrid mana checks (true hybrid spell castable in W/B or U/R marked Partial/Splash or Off-color by Live pick!)
    if "hybrid_mana" in cats and not app_land:
        # Check front face (or split faces) for W/B and U/R castability
        face_costs_check = [f.get("mana_cost") for f in faces if f.get("mana_cost")] if (faces and ly in ("split", "fuse", "aftermath", "modal_dfc")) else [f0_cost]
        for pname, pset, fit_res in (("W/B", {"W", "B"}, fit_wb), ("U/R", {"U", "R"}, fit_ur)):
            if any(_expected_playable_in_colors(fc, pset) for fc in face_costs_check) and fit_res[0] not in ("On-color", "Colorless / Land"):
                issues.append(dict(
                    code="hybrid_live_pick_misfit", severity="high",
                    detail=(f"Hybrid card cost={f0_cost!r} (app colors={app_cols!r}) is 100% castable in {pname} without splashing, "
                            f"but Live pick classifies it as {fit_res[0]!r} ({fit_res[2]})."),
                ))

    # 5. Phyrexian mana checks
    if "phyrexian_mana" in cats:
        for pname, pset, fit_res in (("W/B", {"W", "B"}, fit_wb), ("U/R", {"U", "R"}, fit_ur)):
            if _expected_playable_in_colors(f0_cost, pset) and fit_res[0] not in ("On-color", "Colorless / Land"):
                issues.append(dict(
                    code="phyrexian_live_pick_misfit", severity="med",
                    detail=f"Phyrexian card cost={f0_cost!r} castable with life in {pname}, Live pick marks {fit_res[0]!r}",
                ))

    # 6. Colorless card with colored activation / identity
    if "colorless_colored_activation" in cats:
        # Live pick marks it Colorless / Land (fits any deck) even if activation requires off-color mana
        for pname, pset, fit_res in (("W/B", {"W", "B"}, fit_wb), ("U/R", {"U", "R"}, fit_ur)):
            if sf_ci and not (set(sf_ci) <= pset) and fit_res[0] == "Colorless / Land":
                issues.append(dict(
                    code="colorless_colored_activation_fit", severity="low",
                    detail=(f"Colorless card with color_identity={sf_ci!r} (colored activation/ability) is marked "
                            f"{fit_res[0]!r} in {pname} pool; builder/castability ignores activation color."),
                ))
                break  # record once per card rather than twice

    # 7. Lands with second type (land creatures, artifact lands, etc.)
    if "land_creature" in cats or "land_other_second_type" in cats:
        if app_land and app_creat:
            issues.append(dict(
                code="land_creature_dual_role", severity="med",
                detail=f"Land creature ({f0_tl!r}): app is_land={app_land}, is_creature={app_creat}; counted as both land and creature.",
            ))
        # Check if a non-basic land with produces="" actually produces colored mana in oracle text
        if app_land and app_prod == "" and ("add" in _all_oracle_text(o).lower()) and ("color" in _all_oracle_text(o).lower() or any(f"{{{c}}}" in _all_oracle_text(o) for c in COLORS)):
            issues.append(dict(
                code="land_produces_missing", severity="med",
                detail=f"Land ({f0_tl!r}) mentions adding colored mana in text, but app produces='' (castability={sdesc}, Live pick WB={fit_wb[0]}, UR={fit_ur[0]}).",
            ))

    # 8. Non-basic land producing mana check (even for normal lands, check Live pick & castability)
    if app_land and not app_basic:
        lp_cols, lp_any = live_pick.land_produced_colors(lp_row)
        sd = describe_card(row["name"], row.get("types") or "", row.get("oracle_text") or "", app_prod, True, False, app_mv)
        # Flag if Live pick thinks it's colorless utility land when mana_sources sees it as a colored/fetch/any source!
        sd_has_color = sd is not None and (sd.mask != 0 or bool(sd.fetch) or sd.basic_col != 0 or sd.cond_second != 0 or sd.rmask != 0)
        if not lp_cols and not lp_any and sd_has_color:
            issues.append(dict(
                code="land_live_pick_misses_mana_source", severity="high",
                detail=(f"Land {row['name']!r}: castability/mana_sources recognizes it as colored/fetch source ({sd!r}), "
                        f"but Live pick sees no produced colors and marks it 'Colorless / Land' in both W/B and U/R."),
            ))
        # Or reverse: Live pick thinks it produces colors (e.g. from color_identity or non-mana text) that mana_sources does NOT
        if (lp_cols or lp_any) and sd is not None and not sd_has_color:
            issues.append(dict(
                code="land_live_pick_vs_manasources_mismatch", severity="med",
                detail=(f"Land {row['name']!r}: Live pick infers produced colors={lp_cols} (any={lp_any}), "
                        f"but mana_sources sees colorless source ({sd!r})."),
            ))

    # 9. X-cost cards: check mv_eff vs Scryfall cmc (note X=0 is documented, check if mv_eff==0 makes castability T=1)
    if "x_cost" in cats and not app_land and cast_in["mv_eff"] <= 1 and cast_in["cmask"]:
        issues.append(dict(
            code="x_cost_low_mv_eff", severity="info",
            detail=f"X-cost spell {f0_cost!r} has mv_eff={cast_in['mv_eff']} (X=0), so castability evaluates colored pips at turn {max(1, cast_in['mv_eff'])}.",
        ))

    rec = dict(
        card_id=cid,
        name=row["name"],
        layout=ly,
        rarity=row.get("rarity") or "",
        categories=cats,
        scryfall=dict(
            mana_cost=o.get("mana_cost") or (f"{f0_cost} // {f1_cost}" if f1 else f0_cost),
            colors=sf_top_cols,
            front_colors=sf_f0_cols,
            back_colors=sf_f1_cols,
            color_identity=sf_ci,
            cmc=sf_cmc,
            type_line=" // ".join(tlines),
            produced_mana=sf_prod,
        ),
        app=dict(
            colors=app_cols,
            color_identity=app_ci,
            mana_value=app_mv,
            pips=app_pips,
            hybrid=app_hyb,
            generic=int(row.get("generic") or 0),
            is_land=app_land,
            is_basic=app_basic,
            is_creature=app_creat,
            produces=app_prod,
            types=row.get("types") or "",
        ),
        live_pick_fit=dict(
            WB=dict(label=fit_wb[0], score=fit_wb[1], detail=fit_wb[2]),
            UR=dict(label=fit_ur[0], score=fit_ur[1], detail=fit_ur[2]),
        ),
        castability=cast_in,
        issues=issues,
    )
    return cats, rec


def run_part4(sets: list[str] = cmn.SETS) -> dict:
    t0 = time.time()
    wb_pool = _pool_summary(["W", "B"])
    ur_pool = _pool_summary(["U", "R"])
    per_set: dict[str, dict] = {}
    issue_counts: dict[str, int] = {}

    for sc in sets:
        cards = pl.read_parquet(config.model_dir(sc) / "cards.parquet").sort("card_id")
        cards = castability.with_cost_groups(cards, sc)
        cc = castability.cast_cards(cards)
        _, lp_rows, _, _ = live_pick._load_model_rows(sc, "bo1")
        lp_by_id = {int(r["card_id"]): r for r in lp_rows}

        sf_path = config.cache_dir(sc) / "scryfall.json"
        sf_cards = json.loads(sf_path.read_text(encoding="utf-8")).get("cards") if sf_path.exists() else []
        sf_idx = sf_mod.build_index(sf_cards) if sf_cards else {}

        cat_counts: dict[str, int] = {}
        unusual: list[dict] = []
        mismatches_all: list[dict] = []

        for row in cards.iter_rows(named=True):
            cid = int(row["card_id"])
            o = sf_mod.lookup(sf_idx, row["name"]) if sf_idx else None
            cats, rec = _audit_card(row, lp_by_id[cid], cc, cid, o, wb_pool, ur_pool)
            for c in cats:
                cat_counts[c] = cat_counts.get(c, 0) + 1
            if cats:
                unusual.append(rec)
            if rec["issues"]:
                mismatches_all.append(rec)
                for iss in rec["issues"]:
                    k = iss["code"]
                    issue_counts[k] = issue_counts.get(k, 0) + 1

        per_set[sc] = dict(
            n_cards=int(cards.height),
            n_unusual=len(unusual),
            n_cards_with_issues=len(mismatches_all),
            category_counts=dict(sorted(cat_counts.items())),
            issue_counts=dict(sorted(
                {k: sum(1 for r in mismatches_all for i in r["issues"] if i["code"] == k)
                 for k in {i["code"] for r in mismatches_all for i in r["issues"]}}.items()
            )),
            cards_with_issues=mismatches_all,
            unusual_cards=unusual,
        )
        print(f"[Part 4 {sc}] cards={cards.height} unusual={len(unusual)} with_issues={len(mismatches_all)} "
              f"issues={per_set[sc]['issue_counts']}", flush=True)

    return dict(
        part="part4_unusual_cards",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seconds=round(time.time() - t0, 2),
        sets=sets,
        total_issue_counts=dict(sorted(issue_counts.items())),
        per_set=per_set,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", nargs="+", default=cmn.SETS)
    a = ap.parse_args(argv)
    cmn.check_home_not_real()
    cmn.check_out_not_home(a.out)
    res = run_part4([s.upper() for s in a.sets])
    cmn.write_json(a.out, res)
    print(f"Wrote {a.out} in {res['seconds']:.2f}s | total issues: {res['total_issue_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
