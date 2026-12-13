"""Tests for Task L: `live_pick.draft_picks` and `live_pick.pick_review` (synthetic log text only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import config, live_pick  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Synthetic Arena log generators (never uses real Player.log)
# ---------------------------------------------------------------------------------------------

def _premier_draft_lines(
    *,
    draft_id: str = "premier-draft-001",
    event_name: str = "PremierDraft_TST_20261128",
    n_packs: int = 3,
    picks_per_pack: int = 14,
    cut_after_notify: tuple[int, int] | None = None,
    id_base: int = 80000,
) -> list[str]:
    lines: list[str] = [
        f'[UnityCrossThreadLogger]2026-11-28 10:00:00 AM EventJoin {{"InternalEventName":"{event_name}","DraftId":"{draft_id}"}}'
    ]
    sec = 1
    for pack in range(1, n_packs + 1):
        for pick in range(1, picks_per_pack + 1):
            remaining = picks_per_pack - pick + 1
            pack_ids = [id_base + pack * 100 + pick * 10 + j for j in range(remaining)]
            chosen = pack_ids[0]
            ts_n = f"2026-11-28 10:{sec // 60:02d}:{sec % 60:02d} AM"
            sec += 1
            lines.append(
                f'[UnityCrossThreadLogger]{ts_n} Draft.Notify '
                + json.dumps(
                    {
                        "DraftId": draft_id,
                        "EventName": event_name,
                        "SelfPack": pack,
                        "SelfPick": pick,
                        "PackCards": ",".join(str(x) for x in pack_ids),
                    }
                )
            )
            if cut_after_notify == (pack, pick):
                return lines
            ts_p = f"2026-11-28 10:{sec // 60:02d}:{sec % 60:02d} AM"
            sec += 1
            lines.append(
                f'[UnityCrossThreadLogger]{ts_p} EventPlayerDraftMakePick '
                + json.dumps(
                    {
                        "request": json.dumps(
                            {
                                "DraftId": draft_id,
                                "Pack": pack,
                                "Pick": pick,
                                "GrpIds": [chosen],
                            }
                        )
                    }
                )
            )
    return lines


def _quick_draft_lines(
    *,
    draft_id: str = "quick-draft-001",
    event_name: str = "QuickDraft_TST_20261128",
) -> list[str]:
    lines: list[str] = []
    picked: list[int] = []
    # 0-based PackNumber/PickNumber as Arena emits for Bot/Quick Draft
    for pack0 in range(3):
        for pick0 in range(4):
            pack_ids = [70000 + pack0 * 100 + pick0 * 10 + j for j in range(4 - pick0)]
            ts = f"2026-11-28 11:{pack0 * 10 + pick0:02d}:00 AM"
            lines.append(
                f'[UnityCrossThreadLogger]{ts} BotDraft_DraftStatus '
                + json.dumps(
                    {
                        "DraftId": draft_id,
                        "EventName": event_name,
                        "DraftStatus": "PickNext",
                        "PackNumber": pack0,
                        "PickNumber": pick0,
                        "DraftPack": [str(x) for x in pack_ids],
                        "PickedCards": [str(x) for x in picked],
                    }
                )
            )
            chosen = pack_ids[-1]
            picked.append(chosen)
    lines.append(
        '[UnityCrossThreadLogger]2026-11-28 11:59:00 AM BotDraft_DraftStatus '
        + json.dumps(
            {
                "DraftId": draft_id,
                "EventName": event_name,
                "DraftStatus": "Complete",
                "PackNumber": 2,
                "PickNumber": 3,
                "DraftPack": [],
                "PickedCards": [str(x) for x in picked],
            }
        )
    )
    return lines


# ---------------------------------------------------------------------------------------------
# 1–5: Required draft_picks scenarios on synthetic log text
# ---------------------------------------------------------------------------------------------

def test_draft_picks_full_3x14_premier_draft():
    text = "\n".join(_premier_draft_lines(n_packs=3, picks_per_pack=14))
    drafts = live_pick.draft_picks(text)
    assert len(drafts) == 1
    d = drafts[0]
    assert d["event"] == "PremierDraft_TST_20261128"
    assert d["set"] == "TST"
    assert d["draft_id"] == "premier-draft-001"
    picks = d["picks"]
    assert len(picks) == 42
    assert picks[0]["pack"] == 1 and picks[0]["pick"] == 1
    assert len(picks[0]["pack_cards"]) == 14
    assert picks[0]["picked"] == picks[0]["pack_cards"][0]
    assert picks[0]["time"] != ""
    assert picks[-1]["pack"] == 3 and picks[-1]["pick"] == 14
    assert len(picks[-1]["pack_cards"]) == 1
    assert picks[-1]["picked"] == picks[-1]["pack_cards"][0]
    # Strictly in (pack, pick) order
    assert [(p["pack"], p["pick"]) for p in picks] == [(pk, pi) for pk in range(1, 4) for pi in range(1, 15)]


def test_draft_picks_quick_bot_draft():
    text = "\n".join(_quick_draft_lines())
    drafts = live_pick.draft_picks(text)
    assert len(drafts) == 1
    d = drafts[0]
    assert d["event"] == "QuickDraft_TST_20261128"
    assert d["set"] == "TST"
    assert d["draft_id"] == "quick-draft-001"
    picks = d["picks"]
    assert len(picks) == 12
    # 0-based pack/pick normalised to 1-based
    assert picks[0]["pack"] == 1 and picks[0]["pick"] == 1
    assert picks[-1]["pack"] == 3 and picks[-1]["pick"] == 4
    # Every inferred pick matches the last card of its pack (which our synthetic fixture chose)
    for p in picks:
        assert len(p["pack_cards"]) >= 1
        assert p["picked"] == p["pack_cards"][-1]


def test_draft_picks_cut_off_mid_pack():
    text = "\n".join(_premier_draft_lines(n_packs=3, picks_per_pack=14, cut_after_notify=(1, 5)))
    drafts = live_pick.draft_picks(text)
    assert len(drafts) == 1
    picks = drafts[0]["picks"]
    assert len(picks) == 5
    # Picks 1..4 have both pack_cards and picked; pick 5 was cut off mid-pack -> picked is None
    for p in picks[:4]:
        assert p["picked"] is not None
        assert len(p["pack_cards"]) > 0
    assert picks[4]["pack"] == 1 and picks[4]["pick"] == 5
    assert len(picks[4]["pack_cards"]) == 10
    assert picks[4]["picked"] is None


def test_draft_picks_two_drafts_in_one_log():
    lines = (
        _premier_draft_lines(draft_id="d-one", event_name="PremierDraft_TST_20261128", n_packs=1, picks_per_pack=3, id_base=81000)
        + _quick_draft_lines(draft_id="d-two", event_name="QuickDraft_SOS_20261128")
    )
    drafts = live_pick.draft_picks("\n".join(lines))
    assert len(drafts) == 2
    assert drafts[0]["draft_id"] == "d-one" and drafts[0]["set"] == "TST" and len(drafts[0]["picks"]) == 3
    assert drafts[1]["draft_id"] == "d-two" and drafts[1]["set"] == "SOS" and len(drafts[1]["picks"]) == 12


def test_draft_picks_missing_pack_contents():
    # Only EventPlayerDraftMakePick messages logged (no Draft.Notify pack contents)
    lines = [
        '[UnityCrossThreadLogger]2026-11-28 12:00:00 PM EventJoin {"InternalEventName":"PremierDraft_TST_20261128","DraftId":"nopack-1"}',
        '[UnityCrossThreadLogger]2026-11-28 12:00:10 PM EventPlayerDraftMakePick {"DraftId":"nopack-1","Pack":1,"Pick":1,"GrpIds":[90001]}',
        '[UnityCrossThreadLogger]2026-11-28 12:00:25 PM EventPlayerDraftMakePick {"DraftId":"nopack-1","Pack":1,"Pick":2,"GrpIds":[90002]}',
    ]
    drafts = live_pick.draft_picks("\n".join(lines))
    assert len(drafts) == 1
    d = drafts[0]
    assert d["draft_id"] == "nopack-1"
    assert d["set"] == "TST"
    assert len(d["picks"]) == 2
    for p, expected_gid in zip(d["picks"], (90001, 90002)):
        assert p["pack_cards"] == []
        assert p["picked"] == expected_gid


# ---------------------------------------------------------------------------------------------
# pick_review: values, best in pack, rank, color fit progression, missing pack, honesty note
# ---------------------------------------------------------------------------------------------

def test_pick_review_bo1_and_bo3_with_color_fit_progression(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    sc = "REV"
    mdir = config.model_dir(sc)
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "meta.json").write_text(
        json.dumps(dict(set_code=sc, built_at="2026-11-28T10:00:00+00:00", formats=["bo1", "bo3"])),
        encoding="utf-8",
    )
    pl.DataFrame(
        dict(
            card_id=[0, 1, 2, 3, 4],
            name=["White Bomb", "White Two-Drop", "Blue Flyer", "Red Dragon", "Black Filler"],
            colors=["W", "W", "U", "R", "B"],
            mana_value=[4.0, 2.0, 3.0, 5.0, 4.0],
            rarity=["rare", "common", "uncommon", "mythic", "common"],
            is_land=[False, False, False, False, False],
            is_basic=[False, False, False, False, False],
            produces=["", "", "", "", ""],
            beta_bo1=[0.12, 0.06, 0.05, 0.16, -0.04],
            se_bo1=[0.01, 0.01, 0.01, 0.01, 0.01],
            exposure_bo1=[5000.0, 8000.0, 6000.0, 4000.0, 5000.0],
            beta_bo3=[0.10, 0.07, 0.08, 0.14, -0.02],
            se_bo3=[0.01, 0.01, 0.01, 0.01, 0.01],
            exposure_bo3=[4000.0, 6000.0, 5000.0, 3500.0, 4000.0],
        )
    ).write_parquet(mdir / "cards.parquet")

    # Map Arena grpIds -> card names via local arena_ids.json
    img_dir = config.app_home() / "images" / sc
    img_dir.mkdir(parents=True, exist_ok=True)
    (img_dir / "arena_ids.json").write_text(
        json.dumps(
            {
                "ids": {
                    "91000": "White Bomb",
                    "91001": "White Two-Drop",
                    "91002": "Blue Flyer",
                    "91003": "Red Dragon",
                    "91004": "Black Filler",
                }
            }
        ),
        encoding="utf-8",
    )

    picks = [
        # Pick 1: takes White Bomb over Red Dragon (rank 2 by value; pool open -> On-color)
        {"pack": 1, "pick": 1, "pack_cards": [91000, 91003, 91004], "picked": 91000, "time": "2026-11-28T10:00:01"},
        # Pick 2: takes White Two-Drop (best in pack -> rank 1)
        {"pack": 1, "pick": 2, "pack_cards": [91001, 91004], "picked": 91001, "time": "2026-11-28T10:00:10"},
        # Pick 3: takes Blue Flyer (3rd colored pick -> after this pick, top colors become W & U!)
        {"pack": 1, "pick": 3, "pack_cards": [91002, 91004], "picked": 91002, "time": "2026-11-28T10:00:20"},
        # Pick 4: now top colors are W/U! Taking Red Dragon is best by value (rank 1) but Off-color!
        {"pack": 1, "pick": 4, "pack_cards": [91003, 91001, 91004], "picked": 91003, "time": "2026-11-28T10:00:30"},
        # Pick 5: missing pack contents -> picked value & color_fit still populated, best/rank are None
        {"pack": 1, "pick": 5, "pack_cards": [], "picked": 91001, "time": "2026-11-28T10:00:40"},
        # Pick 6: cut off mid-pack (picked is None)
        {"pack": 1, "pick": 6, "pack_cards": [91000, 91004], "picked": None, "time": "2026-11-28T10:00:50"},
    ]

    rev_bo1 = live_pick.pick_review(sc, "bo1", picks)
    rev_bo3 = live_pick.pick_review(sc, "bo3", picks)
    assert len(rev_bo1) == 6 and len(rev_bo3) == 6

    # Pick 1: White Bomb (0.12*24.75 = 2.97) vs Red Dragon (0.16*24.75 = 3.96) -> rank 2
    assert rev_bo1[0]["picked_name"] == "White Bomb"
    assert rev_bo1[0]["best_card"] == "Red Dragon"
    assert rev_bo1[0]["rank_in_pack"] == 2
    assert rev_bo1[0]["picked_value_pp"] == pytest.approx(2.97, abs=0.02)
    assert rev_bo1[0]["best_value_pp"] == pytest.approx(3.96, abs=0.02)
    assert rev_bo1[0]["color_fit"] == "On-color"
    assert "tested in simulated drafts only" in rev_bo1[0]["note"].lower()

    # Pick 4: after 2 W + 1 U picks, top_colors_before is W/U -> Red Dragon is Off-color, rank 1
    assert set(rev_bo1[3]["top_colors_before"]) == {"W", "U"}
    assert rev_bo1[3]["picked_name"] == "Red Dragon"
    assert rev_bo1[3]["rank_in_pack"] == 1
    assert rev_bo1[3]["color_fit"] == "Off-color"

    # Pick 5: missing pack_cards -> picked value & On-color fit present; best/rank None
    assert rev_bo1[4]["pack_size"] == 0
    assert rev_bo1[4]["picked_name"] == "White Two-Drop"
    assert rev_bo1[4]["color_fit"] == "On-color"
    assert rev_bo1[4]["best_value_pp"] is None and rev_bo1[4]["rank_in_pack"] is None

    # Pick 6: picked is None -> best card reported, picked fields None
    assert rev_bo1[5]["picked"] is None and rev_bo1[5]["picked_name"] is None
    assert rev_bo1[5]["best_card"] == "White Bomb"

    # Bo3 uses beta_bo3 (White Bomb 0.10*24.75 = 2.48 != Bo1 2.97)
    assert rev_bo3[0]["picked_value_pp"] == pytest.approx(2.48, abs=0.02)
    assert rev_bo3[0]["picked_value_pp"] != rev_bo1[0]["picked_value_pp"]
