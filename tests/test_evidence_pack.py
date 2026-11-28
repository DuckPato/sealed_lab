"""Tests for sealed_lab.evidence_pack, api.evidence_pack, cli evidence-pack, and report_check compatibility."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from sealed_lab import api, cli, config, evidence_pack as EP, report_check as CK, report_facts as RF
from sealed_lab.ingest import scryfall as SF


@pytest.fixture(scope="module")
def reports():
    from sealed_lab.gui import fake_api

    return {f: fake_api.set_report("TST", f) for f in RF.FORMATS}


@pytest.fixture(scope="module")
def scryfall_cards():
    """Local Scryfall-shaped cards: a mix of referenced cards, a multi-face card, and unreferenced cards."""
    return [
        {
            "name": "Dawn Knight",
            "mana_cost": "{2}{W}{W}",
            "cmc": 4.0,
            "type_line": "Creature — Human Knight",
            "colors": ["W"],
            "rarity": "rare",
            "oracle_text": "Vigilance\nWhen Dawn Knight enters, tap target creature an opponent controls.",
            "power": "3",
            "toughness": "4",
            "keywords": ["Vigilance"],
        },
        {
            "name": "Tide Ghoul",
            "mana_cost": "{1}{U}",
            "cmc": 2.0,
            "type_line": "Creature — Zombie",
            "colors": ["U"],
            "rarity": "common",
            "oracle_text": "Flying\nWhen Tide Ghoul dies, surveil 1.",
            "power": "2",
            "toughness": "1",
            "keywords": ["Flying", "Surveil"],
        },
        {
            "name": "Fire // Ice",
            "mana_cost": "{1}{R} // {1}{U}",
            "cmc": 4.0,
            "type_line": "Instant // Instant",
            "colors": ["R", "U"],
            "rarity": "uncommon",
            "keywords": [],
            "card_faces": [
                {"name": "Fire", "mana_cost": "{1}{R}", "type_line": "Instant", "oracle_text": "Fire deals 2 damage divided as you choose."},
                {"name": "Ice", "mana_cost": "{1}{U}", "type_line": "Instant", "oracle_text": "Tap target permanent.\nDraw a card."},
            ],
        },
        {
            "name": "Completely Unreferenced Dragon",
            "mana_cost": "{4}{R}{R}",
            "cmc": 6.0,
            "type_line": "Creature — Dragon",
            "colors": ["R"],
            "rarity": "mythic",
            "oracle_text": "Flying, haste",
            "power": "5",
            "toughness": "5",
            "keywords": ["Flying", "Haste"],
        },
    ]


# --------------------------------------------------------------------------- core pack structure & filtering

def test_pack_size_facts_preservation_and_only_clear_replicated_tables(reports, scryfall_cards):
    base_facts = RF.facts_from_reports("TST", reports)
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)

    # Deterministic & JSON round-trippable
    blob = EP.dumps_json(pack)
    assert len(blob.encode("utf-8")) <= EP.MAX_BYTES
    assert json.loads(blob) == pack
    assert pack == EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)

    # Full facts and noclear IDs preserved identically for report_check.py
    assert pack["facts"] == base_facts["facts"]
    assert pack["noclear"] == base_facts["noclear"]
    assert pack["set"] == "TST"
    assert pack["formats"] == base_facts["formats"]

    # Only CI-excluding-zero (Strong/Likely) entries enter quantitative tables
    for fmt in pack["formats"]:
        ft = pack["tables"][fmt]
        for row in ft.get("pairs", []):
            assert row["badge"] in ("likely", "strong")
            assert row["ci_lo"] * row["ci_hi"] > 0
            assert row["fact_id"] in pack["facts"]
        # Weak pairs must NOT appear in tables[fmt]["pairs"]
        weak_pairs = {r["key"] for r in reports[fmt]["pairs"]["rows"] if not r["hidden"] and r["badge"] == "weak"}
        shown_pairs = {r["key"] for r in ft.get("pairs", [])}
        assert not (weak_pairs & shown_pairs)
        # Spectra: only replicated findings with CI excluding zero
        for sp in ft.get("spectra", []):
            assert sp["badge"] in ("likely", "strong")
            assert sp["ci_lo"] > 0 and sp["ci_hi"] > 0
            assert sp["fact_id"] in pack["facts"]
        # Cards: every card row is Strong/Likely with CI excluding zero
        for cat, rows in (ft.get("cards") or {}).items():
            for row in rows:
                assert row["badge"] in ("likely", "strong")
                assert row["ci_lo"] * row["ci_hi"] > 0
                if cat in ("traps", "overrated"):
                    assert row["value_pp"] < 0
                else:
                    assert row["value_pp"] > 0


def test_non_replicated_spectrum_and_weak_findings_are_excluded(reports):
    # Clone bo1 report and corrupt one spectrum to replicated=False and one pair to CI straddling zero
    rep = json.loads(json.dumps(reports["bo1"]))
    for a in rep["archetypes"]["pairs"]:
        if a["key"] == "WR":
            a["spectrum"]["win"]["replicated"] = False
            a["spectrum"]["win"]["finding"] = True
            a["spectrum"]["win"]["badge"] = "likely"
    # Add a fake pair with badge='likely' whose SE makes 95% CI cross zero (eff=1.0, se=0.6 -> [-0.18, +2.18])
    rep["pairs"]["rows"].append(dict(
        key="GU", label="Green-Blue", colors="UG", share=0.1, n_decks=100, n_games=400, splash_share=0.1,
        effect_pp=1.0, se_pp=0.6, z=1.67, badge="likely", range="", hidden=False,
    ))
    pack = EP.evidence_pack_from_reports("TST", {"bo1": rep})
    assert all(sp["key"] != "WR" for sp in pack["tables"]["bo1"].get("spectra", []))
    assert all(p["key"] != "GU" for p in pack["tables"]["bo1"].get("pairs", []))


# --------------------------------------------------------------------------- card_context & local-only

def test_card_context_contains_only_referenced_cards_and_required_fields(reports, scryfall_cards):
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)
    ctx = pack["card_context"]

    # Referenced card is present with all factual fields
    assert "Dawn Knight" in ctx
    dk = ctx["Dawn Knight"]
    for key in ("name", "mana_cost", "mana_value", "type_line", "colors", "rarity", "oracle_text", "power", "toughness", "keywords"):
        assert key in dk
    assert dk["mana_cost"] == "{2}{W}{W}"
    assert dk["mana_value"] == 4
    assert dk["type_line"] == "Creature — Human Knight"
    assert dk["colors"] == ["W"]
    assert dk["rarity"] == "rare"
    assert dk["power"] == "3" and dk["toughness"] == "4"
    assert dk["keywords"] == ["Vigilance"]
    assert "tap target creature" in dk["oracle_text"]

    # Unreferenced card MUST NOT appear in card_context
    assert "Completely Unreferenced Dragon" not in ctx


def test_card_context_handles_multiface_and_parquet_fallback(reports, scryfall_cards):
    # Inject Fire // Ice and a parquet-only card into a draft_sleepers payload so both are referenced
    sleepers = {
        "set": "TST",
        "sleepers": [
            {"name": "Fire // Ice", "rarity": "uncommon", "colors": "RU", "ata": 5.2, "value_pp": 1.8, "expected": 0.2,
             "resid": 1.6, "z": 3.1, "r0": 1.4, "r1": 1.8, "sealed_bo1_pp": 1.1},
            {"name": "Parquet Only Owl", "rarity": "common", "colors": "WU", "ata": 7.0, "value_pp": 1.5, "expected": -0.1,
             "resid": 1.6, "z": 2.5, "r0": 1.2, "r1": 1.9, "sealed_bo1_pp": 0.9},
            # Non-replicated sleeper (halves disagree in sign) -> MUST be filtered out!
            {"name": "Unreplicated Mirage", "rarity": "rare", "colors": "U", "ata": 4.0, "value_pp": 2.0, "expected": 0.5,
             "resid": 1.5, "z": 2.4, "r0": 2.1, "r1": -0.3, "sealed_bo1_pp": 0.1},
        ],
        "overdrafted": [
            {"name": "Overdrafted Trap", "rarity": "rare", "colors": "B", "ata": 2.0, "value_pp": -1.2, "expected": 0.9,
             "resid": -2.1, "z": -3.2, "r0": -1.8, "r1": -2.4, "sealed_bo1_pp": -1.5},
        ],
    }
    card_rows = [
        {"name": "Parquet Only Owl", "rarity": "common", "colors": "WU", "mana_value": 2.0, "types": "Creature - Bird",
         "is_land": False, "generic": 0, "pip_W": 1, "pip_U": 1, "pip_B": 0, "pip_R": 0, "pip_G": 0,
         "oracle_text": "Flying", "power": 1.0, "toughness": 2.0, "keywords": "flying"},
    ]
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards, card_rows=card_rows, draft_sleepers=sleepers)
    ds = pack["tables"]["draft_sleepers"]
    assert ds["observed_draft_only"] is True
    assert [r["name"] for r in ds["sleepers"]] == ["Fire // Ice", "Parquet Only Owl"]
    assert [r["name"] for r in ds["overdrafted"]] == ["Overdrafted Trap"]

    # Multi-face card parsed cleanly from Scryfall card_faces
    fi = pack["card_context"]["Fire // Ice"]
    assert fi["mana_cost"] == "{1}{R} // {1}{U}"
    assert "Fire:" in fi["oracle_text"] and "Ice:" in fi["oracle_text"]
    assert fi["colors"] == ["U", "R"]

    # Parquet fallback populated cleanly
    owl = pack["card_context"]["Parquet Only Owl"]
    assert owl["mana_cost"] == "{W}{U}" and owl["power"] == "1" and owl["toughness"] == "2" and owl["keywords"] == ["Flying"]

    # Filtered-out unreplicated card not in card_context
    assert "Unreplicated Mirage" not in pack["card_context"]


def test_size_limit_pruning_enforces_cap_without_dropping_facts(reports):
    # Give every card in the report a huge oracle text so the raw pack exceeds 150 KB
    base_facts = RF.facts_from_reports("TST", reports)
    all_names = {f["name"] for f in base_facts["facts"].values() if f.get("name")}
    for fmt in RF.FORMATS:
        for cat in ("traps", "underrated", "overrated"):
            for r in reports[fmt]["cards"].get(cat, []):
                all_names.add(r["name"])
    huge_sf = [
        {"name": nm, "mana_cost": "{3}{U}", "cmc": 4.0, "type_line": "Creature", "colors": ["U"], "rarity": "rare",
         "oracle_text": ("Long reminder text about mechanics. " * 200), "power": "3", "toughness": "3", "keywords": ["Flying"]}
        for nm in sorted(all_names)
    ]
    # Enforce a tight 45 KB cap (well below the >150 KB unpruned oracle-text pack) to verify multi-stage pruning preserves facts
    tight_cap = 45_000
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=huge_sf, max_bytes=tight_cap)
    assert EP.json_size_bytes(pack) <= tight_cap
    assert pack["facts"] == base_facts["facts"]
    assert pack["noclear"] == base_facts["noclear"]
    assert pack.get("pruned") is True


# --------------------------------------------------------------------------- format_text & report_check compatibility

def test_format_text_contains_all_fact_ids_noclear_and_card_context(reports, scryfall_cards):
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)
    txt = EP.format_text(pack)
    assert txt.startswith("EVIDENCE PACK TST")
    for fid in pack["facts"]:
        assert f"[{fid}]" in txt
    for fid in pack["noclear"]:
        assert fid in txt
    assert "Card context" in txt and "**Dawn Knight**" in txt
    assert "Interpretation:" in txt
    assert "Completely Unreferenced Dragon" not in txt


def test_report_check_allows_labelled_mechanical_interpretation_and_still_catches_claims(reports, scryfall_cards):
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)
    pb = pack["facts"]["PAIR.bo1.BR"]
    trap = pack["facts"]["CARD.bo1.dawn_knight"]
    weak = next(i for i in pack["noclear"] if i.startswith("PAIR.bo1."))
    wk = weak.split(".")[-1]

    good_report = "\n".join([
        "## Headlines",
        f"- Black-Red decks do {'better' if pb['value'] > 0 else 'worse'} than an average deck, by about {abs(pb['value']):.1f} points.<!--F:PAIR.bo1.BR-->",
        f"- Dawn Knight is a trap rare: it loses about {abs(trap['value']):.1f} points per copy.<!--F:CARD.bo1.dawn_knight-->",
        "Interpretation: Its heavy white mana requirement and tap trigger depend on an already developed board.",
        "- *Interpretation:* Vigilance lets it attack without dropping guard, yet its slow body struggles against tempo.",
        f"The data show no clear difference for the {wk} color group.<!--F:{weak}-->",
    ])
    # Checking directly against the evidence pack JSON works with zero weakening
    assert CK.check(good_report, pack) == []

    # Same-line Interpretation right after a tagged factual sentence also passes
    same_line = (
        f"Dawn Knight is a trap rare: it loses about {abs(trap['value']):.1f} points per copy.<!--F:CARD.bo1.dawn_knight--> "
        "Interpretation: Its double-white commitment makes it clunky in multicolor Sealed decks."
    )
    assert CK.check(same_line, pack) == []

    # An Interpretation sentence with an untagged number MUST STILL BE CAUGHT!
    bad_num = good_report + "\nInterpretation: Dawn Knight is a 3/4 creature for 4 mana."
    probs_num = CK.check(bad_num, pack)
    assert len(probs_num) == 1 and "untagged claim (number)" in probs_num[0]

    # An Interpretation sentence with an untagged win-rate / comparison word MUST STILL BE CAUGHT!
    bad_cmp = good_report + "\nInterpretation: Dawn Knight is worse than common removal in Sealed."
    probs_cmp = CK.check(bad_cmp, pack)
    assert len(probs_cmp) == 1 and "untagged claim (direction word 'worse')" in probs_cmp[0]

    # Wrong quantitative number against pack still caught
    bad_val = f"Dawn Knight loses about {abs(trap['value']) + 2.5:.1f} points per copy.<!--F:CARD.bo1.dawn_knight-->"
    probs_val = CK.check(bad_val, pack)
    assert len(probs_val) == 1 and "does not match" in probs_val[0]


# --------------------------------------------------------------------------- read-only API, CLI, and privacy (no absolute paths)

def test_api_read_only_no_network_and_no_absolute_paths(tmp_path, monkeypatch, reports, scryfall_cards):
    home = tmp_path / "app_home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    sc = "TST"
    cache = config.cache_dir(sc)
    model = config.model_dir(sc)
    cache.mkdir(parents=True)
    model.mkdir(parents=True)

    # Seed meta, cached reports, local scryfall cache (with an absolute path in `sources` that must NOT leak!), and draft_sleepers
    from sealed_lab import report as R

    built_at = reports["bo1"]["built_at"]
    meta = {"set_code": sc, "built_at": built_at, "formats": ["bo1", "bo3"]}
    (model / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    stamp = R.model_stamp(meta)
    for fmt in ("bo1", "bo3"):
        seeded = dict(reports[fmt], set_code=sc, fmt=fmt, stamp=stamp)
        (cache / f"report_{fmt}.json").write_text(json.dumps(seeded), encoding="utf-8")
    (cache / SF.CACHE_NAME).write_text(json.dumps({
        "version": 1, "set": sc, "cards": scryfall_cards,
        "sources": {"fp1": {"path": str(tmp_path / "secret_user_folder" / "bulk.json"), "cards": len(scryfall_cards)}},
        "searched": True, "not_found": [], "fields": SF.FIELDS_VERSION,
    }), encoding="utf-8")
    (model / "draft_sleepers.json").write_text(json.dumps({
        "set": sc,
        "sleepers": [{"name": "Tide Ghoul", "rarity": "common", "colors": "U", "ata": 8.5, "value_pp": 1.3,
                      "expected": -0.2, "resid": 1.5, "z": 2.9, "r0": 1.2, "r1": 1.8, "sealed_bo1_pp": 0.8}],
        "overdrafted": [],
    }), encoding="utf-8")

    # Block any Scryfall network calls or cache writes
    monkeypatch.setattr(SF, "fetch_set_search", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call forbidden")))
    monkeypatch.setattr(SF, "fetch_named", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call forbidden")))
    monkeypatch.setattr(SF, "save_cache", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache write forbidden")))

    before = {p: p.stat().st_mtime_ns for p in home.rglob("*") if p.is_file()}
    pack = api.evidence_pack(sc)
    after = {p: p.stat().st_mtime_ns for p in home.rglob("*") if p.is_file()}
    assert before == after                                              # strictly read-only on SEALED_LAB_HOME

    blob = EP.dumps_json(pack)
    txt = EP.format_text(pack)
    assert len(blob.encode("utf-8")) <= EP.MAX_BYTES
    assert "Dawn Knight" in pack["card_context"] and "Tide Ghoul" in pack["card_context"]
    assert "Completely Unreferenced Dragon" not in pack["card_context"]

    # Zero absolute paths or leaked source paths in JSON or text
    for s in (blob, txt):
        assert str(tmp_path) not in s
        assert "secret_user_folder" not in s
        assert not re.search(r"[A-Za-z]:[\\/]", s)
        assert not re.search(r"(?<![A-Za-z0-9])/Users/|(?<![A-Za-z0-9])/home/", s)


def test_cli_evidence_pack(tmp_path, monkeypatch, capsys, reports, scryfall_cards):
    pack = EP.evidence_pack_from_reports("TST", reports, scryfall_cards=scryfall_cards)
    monkeypatch.setattr(api, "evidence_pack", lambda sc, refresh=False, progress=None: pack)

    out = tmp_path / "pack_TST.json"
    assert cli.main(["evidence-pack", "TST", "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".txt").exists()
    assert len(out.read_bytes()) <= EP.MAX_BYTES
    assert json.loads(out.read_text(encoding="utf-8")) == pack
    assert out.with_suffix(".txt").read_text(encoding="utf-8").startswith("EVIDENCE PACK TST")

    capsys.readouterr()
    assert cli.main(["evidence-pack", "TST"]) == 0
    stdout = capsys.readouterr().out
    assert "EVIDENCE PACK TST" in stdout and "Card context" in stdout
