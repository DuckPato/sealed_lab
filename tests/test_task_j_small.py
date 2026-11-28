"""Tests for Task J Group 4 — Small items (all 6 bullets)."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import (  # noqa: E402
    cli,
    live_pick,
    report as R,
    report_check,
    report_facts as RF,
    splash_economics as SE,
)
from sealed_lab.gui.draft_rank_panel import _card_caption  # noqa: E402


# Bullet 1: draft_rank_panel escapes card names in rich-text labels
def test_small1_draft_rank_panel_escapes_html_card_names():
    cap = _card_caption(
        dict(
            name='Fire & Ice <Test>',
            or_mh=1.45,
            ci_lo=1.10,
            ci_hi=1.90,
            seen_dp=200,
            taken_dp=120,
            seen_low=200,
            taken_low=80,
        )
    )
    assert "<b>Fire &amp; Ice &lt;Test&gt;</b>" in cap
    assert "<Test>" not in cap


# Bullet 2: live_pick does not log full Player.log path on read error
def test_small2_live_pick_does_not_log_full_path(tmp_path, monkeypatch, caplog):
    fake_log = tmp_path / "SecretUserName" / "Player.log"
    fake_log.parent.mkdir(parents=True)
    fake_log.write_text("dummy", encoding="utf-8")

    def boom(*_a, **_k):
        raise PermissionError("locked")

    monkeypatch.setattr(live_pick, "_read_log_incremental", boom)
    with caplog.at_level(logging.INFO, logger="sealed_lab.live_pick"):
        res = live_pick.read_live_draft(fake_log)
    assert res is None
    joined = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Arena log" in joined
    assert "SecretUserName" not in joined
    assert str(fake_log) not in joined


# Bullet 3: cli evidence-pack --out x.txt and report-facts --out x.txt do not overwrite JSON with text
def test_small3_cli_out_txt_keeps_json_and_text_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sealed_lab.report_facts.build_facts",
        lambda sc, refresh=False, progress=None: {"set": sc, "facts": {}, "noclear": {}},
    )
    monkeypatch.setattr(
        "sealed_lab.report_facts.render_text",
        lambda facts: f"FACTS TEXT FOR {facts['set']}\n",
    )
    monkeypatch.setattr(
        "sealed_lab.api.evidence_pack",
        lambda sc, refresh=False, progress=None: {"set": sc, "formats": ["bo1"], "facts": {}, "noclear": {}, "tables": {}, "card_context": {}},
    )
    monkeypatch.setattr(
        "sealed_lab.evidence_pack.format_text",
        lambda pack: f"PACK TEXT FOR {pack['set']}\n",
    )

    rf_txt = tmp_path / "facts_out.txt"
    assert cli.main(["report-facts", "TST", "--out", str(rf_txt)]) == 0
    assert rf_txt.read_text(encoding="utf-8").startswith("FACTS TEXT FOR TST")
    rf_json = tmp_path / "facts_out.json"
    assert json.loads(rf_json.read_text(encoding="utf-8"))["set"] == "TST"

    ep_txt = tmp_path / "pack_out.txt"
    assert cli.main(["evidence-pack", "TST", "--out", str(ep_txt)]) == 0
    assert ep_txt.read_text(encoding="utf-8").startswith("PACK TEXT FOR TST")
    ep_json = tmp_path / "pack_out.json"
    assert json.loads(ep_json.read_text(encoding="utf-8"))["set"] == "TST"


# Bullet 4: report.is_fixer_source and splash_economics._build_card_lookup share one fixer rule
def test_small4_report_and_splash_economics_share_fixer_rule():
    cards = pl.DataFrame(
        dict(
            card_id=[0, 1, 2, 3, 4, 5],
            name=["Plains", "WR Dual", "Evolving Wilds", "Any Rock", "Mono-G Elf", "Single-Land Cycler"],
            is_land=[True, True, True, False, False, False],
            is_basic=[True, False, False, False, False, False],
            colors=["", "", "", "", "G", "W"],
            types=["Basic Land — Plains", "Land", "Land", "Artifact", "Creature", "Creature"],
            oracle_text=[
                "{T}: Add {W}.",
                "{T}: Add {W} or {R}.",
                "{T}, Sacrifice this: Search your library for a basic land card, put it onto the battlefield tapped.",
                "{T}: Add one mana of any color.",
                "{T}: Add {G}.",
                "Plainscycling {2}",
            ],
            produces=["W", "WR", "", "WUBRG", "G", ""],
            mana_value=[0.0, 0.0, 0.0, 3.0, 1.0, 5.0],
        )
    )
    report_fixers = R.fixer_card_ids(cards)
    lookup = SE._build_card_lookup(cards)
    se_fixers = {cid for cid, info in lookup.items() if info["land_can_fix"] or info["spell_can_fix"]}
    assert se_fixers == report_fixers
    assert 1 in se_fixers and 2 in se_fixers and 3 in se_fixers
    assert 0 not in se_fixers and 4 not in se_fixers and 5 not in se_fixers


# Bullet 5: splash wording in report.py and report_facts.py uses "decks that splash score N points above/below"
def test_small5_splash_wording_replaces_pays_off_and_costs():
    sec = dict(
        rows=[dict(key="WU", label="White-Blue", effect_pp=2.0, se_pp=0.5, badge="strong", hidden=False)],
        splash=dict(share=0.32, effect_pp=-1.4, se_pp=0.4, badge="strong"),
    )
    lines = R.pairs_text(sec)
    joined = " ".join(lines).lower()
    assert "decks that splash score 1.4 points below" in joined
    assert "costs" not in joined and "pays off" not in joined

    fake_rep = dict(
        set_code="TST",
        fmt="bo1",
        glance={},
        pairs=dict(
            rows=[],
            splash=dict(share=0.35, effect_pp=1.8, se_pp=0.5, badge="strong"),
        ),
        pair_details=dict(
            rows=[
                dict(
                    key="WU",
                    label="White-Blue",
                    n_decks=300,
                    on_play=None,
                    splash=[dict(color="R", label="Red", n_decks=90, effect_pp=-1.5, se_pp=0.4, badge="strong")],
                )
            ]
        ),
        cards={},
        shape={},
        evolution={},
    )
    facts_list: list[dict] = []
    noclear_list: list[dict] = []
    RF._facts_of_format("bo1", fake_rep, facts_list, noclear_list)
    RF._detail_facts("bo1", fake_rep, facts_list, noclear_list)
    by_id = {f["id"]: f["text"] for f in facts_list}
    assert "splashing decks score 1.8 points higher than non-splashing decks" in by_id["SPLASH.bo1"]
    assert "pays off" not in by_id["SPLASH.bo1"]
    assert "decks splashing red score 1.5 points lower than non-splashing decks" in by_id["PAIRDET.bo1.WU.SPLASH.R"]
    assert "costs" not in by_id["PAIRDET.bo1.WU.SPLASH.R"]


# Bullet 6: RULES.md context-only rule + report_check rejects causal words in Interpretation sentences
def test_small6_rules_md_and_report_check_causal_interpretation():
    rules_md = ROOT / "docs" / "report_writer" / "RULES.md"
    if rules_md.exists():                                    # (a development-repo doc: not in the public export)
        rules = rules_md.read_text(encoding="utf-8")
        assert "context-only" in rules.lower()
        assert "names only" in rules.lower()

    facts = {"facts": {}, "noclear": {}}
    bad_because = "Interpretation: Its double-colored casting requirement slows development because its mana demand is steep."
    probs1 = report_check.check(bad_because, facts)
    assert any("causal wording 'because'" in p for p in probs1)

    bad_so = "Interpretation: Its evasion pairs with cheap removal, so it wins early races."
    probs2 = report_check.check(bad_so, facts)
    assert any("causal wording 'so it wins'" in p for p in probs2)

    ok_interp = "Interpretation: Its double-colored requirement and conditional trigger make it clunky to deploy on curve."
    assert report_check.check(ok_interp, facts) == []
