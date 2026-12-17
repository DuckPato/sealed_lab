"""Tests for Task CC: open-color lane adjustment to comeback chance in Live pick."""
from __future__ import annotations

import math
import threading
import time

import pytest
from PySide6.QtWidgets import QApplication

from sealed_lab import live_pick as LP
from sealed_lab.gui import clipcheck, fake_api, widgets as W
from sealed_lab.gui.live_pick_panel import LivePickHelperDialog, LivePickPanel


@pytest.fixture
def qapp(monkeypatch, tmp_path):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    app = QApplication.instance() or QApplication([])
    W.apply_theme(app, "light")
    fake_api.FAST = True
    fake_api.reset()
    yield app
    W.apply_theme(app, "light")
    fake_api.reset()


def _wait(cond, *, timeout: float = 5.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if cond():
            return
        time.sleep(0.01)
    QApplication.processEvents()
    assert cond(), f"Timed out waiting for {what}"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    pc = min(0.995, max(0.005, p))
    return math.log(pc / (1.0 - pc))


def _make_pack_pair(pack: int, k0: int, early_cards: list[str], picked: str, returned_cards: list[str]) -> list[dict]:
    """Build a 1-based `(pack, k0+1)` and `(pack, k0+9)` pair of history records."""
    return [
        {"pack": pack, "pick": k0 + 1, "pack_cards": list(early_cards), "picked": picked, "picked_all": [picked]},
        {"pack": pack, "pick": k0 + 9, "pack_cards": list(returned_cards), "picked": returned_cards[0] if returned_cards else None},
    ]


# ---------------------------------------------------------------------------------------------
# CC1 & CC2: Hand-calculated formula tests (open, taken, neither, exclusions, Pack 1/2/3, half history)
# ---------------------------------------------------------------------------------------------

def test_open_lanes_hand_calculated_pack2_and_pack3_exclusions_and_edge_cases():
    colors = {
        "WU_Gold": "WU",
        "BR_Gold": "BR",
        "RG_Gold": "RG",
        "W_Mono": "W",
        "U_Mono": "U",
        "B_Mono": "B",
        "R_Mono": "R",
        "G_Mono": "G",
        "W_OwnPick": "W",
        "WU_Dup": "WU",
        "WU_NoCB": "WU",
        "WU_Land": {"colors": "WU", "is_land": True},
        "WUR_Tri": "WUR",
        "C_Art": "",
        "Filler": "",
    }
    comeback = {
        "WU_Gold": [0.30, 0.25, 0.20, 0.15, 0.10, 0.05],
        "BR_Gold": [0.70, 0.65, 0.60, 0.55, 0.50, 0.45],
        "RG_Gold": [0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
        "W_Mono": [0.20, 0.20, 0.20, 0.20, 0.20, 0.20],
        "U_Mono": [0.20, 0.20, 0.20, 0.20, 0.20, 0.20],
        "B_Mono": [0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        "R_Mono": [0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        "G_Mono": [0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
        "W_OwnPick": [0.90, 0.90, 0.90, 0.90, 0.90, 0.90],
        "WU_Dup": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        "WU_NoCB": [None, None, None, None, None, None],
        "WU_Land": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        "WUR_Tri": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        "C_Art": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    }

    # Pack 1: 4 return pairs (k=0..3) so we also verify the exact 4-of-6 threshold!
    # At each k in 0..3:
    #   - WU_Gold (1 copy, not picked) RETURNS -> rest = 1 - cb[k]
    #   - W_Mono (1 copy, not picked) RETURNS -> rest = 1 - 0.20 = +0.80
    #   - U_Mono (1 copy, not picked) RETURNS -> rest = 1 - 0.20 = +0.80
    #   - BR_Gold (1 copy, not picked) DOES NOT RETURN -> rest = 0 - cb[k]
    #   - B_Mono (1 copy, not picked) DOES NOT RETURN -> rest = -0.80
    #   - R_Mono (1 copy, not picked) DOES NOT RETURN -> rest = -0.80
    #   - RG_Gold (1 copy, not picked) returns on k=0,2 and doesn't on k=1,3 -> sum rest = 0.0
    #   - W_OwnPick IS PICKED -> MUST BE LEFT OUT!
    #   - WU_Dup appears TWICE at k=0 -> MUST BE LEFT OUT!
    #   - WU_NoCB has comeback=None -> MUST BE LEFT OUT!
    #   - WU_Land (is_land=True), WUR_Tri (3 colors), C_Art (colorless) -> ALL MUST BE LEFT OUT!
    p1_history: list[dict] = []
    for k0 in range(4):
        early = [
            "W_OwnPick", "WU_Gold", "W_Mono", "U_Mono",
            "BR_Gold", "B_Mono", "R_Mono", "RG_Gold",
            "WU_NoCB", "WU_Land", "WUR_Tri", "C_Art",
        ]
        if k0 == 0:
            early = early + ["WU_Dup", "WU_Dup"]
        ret = ["WU_Gold", "W_Mono", "U_Mono", "WU_NoCB", "WU_Land", "WUR_Tri", "C_Art"]
        if k0 in (0, 2):
            ret.append("RG_Gold")
        if k0 == 0:
            ret.append("WU_Dup")
        p1_history.extend(_make_pack_pair(1, k0, early, "W_OwnPick", ret))

    # Hand-calculated Pack 1 sums:
    gold_wu_p1 = (1 - 0.30) + (1 - 0.25) + (1 - 0.20) + (1 - 0.15)  # 3.10
    mono_w_p1 = 4 * 0.80  # 3.20
    mono_u_p1 = 4 * 0.80  # 3.20
    gold_br_p1 = -0.70 - 0.65 - 0.60 - 0.55  # -2.50
    mono_b_p1 = 4 * (-0.80)  # -3.20
    mono_r_p1 = 4 * (-0.80)  # -3.20
    gold_rg_p1 = (1 - 0.50) + (0 - 0.50) + (1 - 0.50) + (0 - 0.50)  # 0.0
    mono_g_p1 = 0.0

    # Pack 1 itself: ALWAYS empty (nothing known in pack 1)
    assert LP.open_lanes(p1_history, comeback, colors, pack_number=1) == {}

    # Pack 2: weights (0.45, 0.14)
    lanes_p2 = LP.open_lanes(p1_history, comeback, colors, pack_number=2)
    assert lanes_p2 == LP.open_lanes(p1_history, comeback, colors)  # inferred target_pack == 2
    expected_wu_p2 = 0.45 * gold_wu_p1 + 0.14 * (mono_w_p1 + mono_u_p1)
    expected_br_p2 = 0.45 * gold_br_p1 + 0.14 * (mono_b_p1 + mono_r_p1)
    expected_rg_p2 = 0.45 * gold_rg_p1 + 0.14 * (mono_r_p1 + mono_g_p1)
    expected_ug_p2 = 0.45 * 0.0 + 0.14 * (mono_u_p1 + mono_g_p1)
    assert lanes_p2["WU"] == pytest.approx(expected_wu_p2, abs=1e-12)
    assert lanes_p2["BR"] == pytest.approx(expected_br_p2, abs=1e-12)
    assert lanes_p2["RG"] == pytest.approx(expected_rg_p2, abs=1e-12)
    assert lanes_p2["UG"] == pytest.approx(expected_ug_p2, abs=1e-12)
    assert lanes_p2["WB"] == pytest.approx(0.14 * (mono_w_p1 + mono_b_p1), abs=1e-12)  # 0.0 (neither open nor taken)

    # Verify comeback_with_lane exact formula on open, taken, neither, clamping, and excluded card types
    shown_wu, old_wu, lane_wu, pair_wu = LP.comeback_with_lane(
        [0.37, 0.30, 0.20, 0.10, 0.05, 0.02], 14, 1, pack_number=2, colors="UW", is_land=False, lanes=lanes_p2
    )
    assert pair_wu == "WU"
    assert old_wu == 0.37
    assert lane_wu == pytest.approx(expected_wu_p2, abs=1e-12)
    assert shown_wu == pytest.approx(_sigmoid(_logit(0.37) + expected_wu_p2), abs=1e-12)
    line_wu, tag_wu, tip_wu = LP.format_comeback_with_lane(shown_wu, old_wu, lane_wu, pair_wu)
    assert line_wu.startswith("Comes back: ")
    assert tag_wu == "WU open"
    assert "Usually 37%." in tip_wu and "White and blue cards came back more often than usual" in tip_wu and "probably" in tip_wu
    assert "nobody" not in tip_wu.lower()

    shown_br, old_br, lane_br, pair_br = LP.comeback_with_lane(
        [0.70, 0.60, 0.50, 0.40, 0.30, 0.20], 14, 1, pack_number=2, colors="BR", is_land=False, lanes=lanes_p2
    )
    assert shown_br == pytest.approx(_sigmoid(_logit(0.70) + expected_br_p2), abs=1e-12)
    _, tag_br, tip_br = LP.format_comeback_with_lane(shown_br, old_br, lane_br, pair_br)
    assert tag_br == "BR taken"
    assert "Usually 70%." in tip_br and "Black and red cards came back less often than usual" in tip_br and "probably" in tip_br
    assert "nobody" not in tip_br.lower()

    # Neither (-0.4 < lane < 0.4): WB has lane == 0.0 -> no tag
    shown_wb, old_wb, lane_wb, pair_wb = LP.comeback_with_lane(
        [0.40, 0.30, 0.20, 0.10, 0.05, 0.02], 14, 1, pack_number=2, colors="WB", is_land=False, lanes=lanes_p2
    )
    assert lane_wb == pytest.approx(0.0, abs=1e-12)
    assert shown_wb == pytest.approx(0.40, abs=1e-12)
    _, tag_wb, _ = LP.format_comeback_with_lane(shown_wb, old_wb, lane_wb, pair_wb)
    assert tag_wb == ""

    # Clamping old in [0.005, 0.995] for logit
    shown_lo, _, _, _ = LP.comeback_with_lane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 14, 1, pack_number=2, colors="WU", lanes={"WU": 1.0})
    assert shown_lo == pytest.approx(_sigmoid(_logit(0.005) + 1.0), abs=1e-12)
    shown_hi, _, _, _ = LP.comeback_with_lane([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 14, 1, pack_number=2, colors="WU", lanes={"WU": -1.0})
    assert shown_hi == pytest.approx(_sigmoid(_logit(0.995) - 1.0), abs=1e-12)

    # Pack 1, lands, mono-color, colorless, 3-color, picks 7+, Pick Two, Quick Draft, non-14 -> unchanged / None
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=1, colors="WU", lanes=lanes_p2) == (0.37, 0.37, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="WU", is_land=True, lanes=lanes_p2) == (0.37, 0.37, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="W", is_land=False, lanes=lanes_p2) == (0.37, 0.37, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="", is_land=False, lanes=lanes_p2) == (0.37, 0.37, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="WUR", is_land=False, lanes=lanes_p2) == (0.37, 0.37, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 8, 7, pack_number=2, colors="WU", lanes=lanes_p2) == (None, None, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="WU", lanes=lanes_p2, event_name="PickTwoDraft_TST") == (None, None, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 14, 1, pack_number=2, colors="WU", lanes=lanes_p2, event_name="QuickDraft_TST", kind="bot") == (None, None, None, "")
    assert LP.comeback_with_lane([0.37] * 6, 15, 1, pack_number=2, colors="WU", lanes=lanes_p2) == (None, None, None, "")

    # Pack 3: add 4 return pairs in Pack 2 (where WU_Gold DOES NOT return and W_Mono returns)
    p2_history = list(p1_history)
    for k0 in range(4):
        p2_history.extend(_make_pack_pair(2, k0, ["W_OwnPick", "WU_Gold", "W_Mono"], "W_OwnPick", ["W_Mono"]))
    gold_wu_p2 = -0.30 - 0.25 - 0.20 - 0.15  # -0.90
    mono_w_p2 = 4 * 0.80  # +3.20
    lanes_p3 = LP.open_lanes(p2_history, comeback, colors, pack_number=3)
    expected_wu_p3 = 0.40 * (gold_wu_p1 + gold_wu_p2) + 0.10 * ((mono_w_p1 + mono_w_p2) + mono_u_p1)
    assert lanes_p3["WU"] == pytest.approx(expected_wu_p3, abs=1e-12)


def test_open_lanes_half_history_threshold_and_zero_based_records():
    colors = {"WU_Gold": "WU", "W_Mono": "W", "Pick": "G"}
    comeback = {"WU_Gold": [0.30] * 6, "W_Mono": [0.20] * 6, "Pick": [0.50] * 6}

    # Only 3 of 6 return pairs in pack 1 (< 4) -> signal NOT used in pack 2
    hist_3 = []
    for k0 in range(3):
        hist_3.extend(_make_pack_pair(1, k0, ["Pick", "WU_Gold", "W_Mono"], "Pick", ["WU_Gold", "W_Mono"]))
    assert LP.open_lanes(hist_3, comeback, colors, pack_number=2) == {}

    # Pack 1 has 6/6 return pairs, Pack 2 has only 3/6 (< 4 in pack just before!) -> signal NOT used in pack 3
    hist_p1_full_p2_half = []
    for k0 in range(6):
        hist_p1_full_p2_half.extend(_make_pack_pair(1, k0, ["Pick", "WU_Gold", "W_Mono"], "Pick", ["WU_Gold", "W_Mono"]))
    for k0 in range(3):
        hist_p1_full_p2_half.extend(_make_pack_pair(2, k0, ["Pick", "WU_Gold", "W_Mono"], "Pick", ["WU_Gold", "W_Mono"]))
    assert LP.open_lanes(hist_p1_full_p2_half, comeback, colors, pack_number=3) == {}

    # Pack 1 missing (app started in Pack 2), Pack 2 has 4/6 -> Pack 3 IS active using Pack 2
    hist_p2_only = []
    for k0 in range(4):
        hist_p2_only.extend(_make_pack_pair(2, k0, ["Pick", "WU_Gold", "W_Mono"], "Pick", ["WU_Gold", "W_Mono"]))
    lanes_p3 = LP.open_lanes(hist_p2_only, comeback, colors, pack_number=3)
    assert lanes_p3["WU"] == pytest.approx(0.40 * (4 * 0.70) + 0.10 * (4 * 0.80), abs=1e-12)

    # 0-based history records (as in 17Lands CSVs) produce exact same result
    hist_0based = [
        {"pack": r["pack"] - 1, "pick": r["pick"] - 1, "pack_cards": r["pack_cards"], "picked": r["picked"]}
        for r in hist_p2_only
    ]
    assert LP.open_lanes(hist_0based, comeback, colors, pack_number=3) == lanes_p3


def test_live_draft_state_pick_history_isolates_drafts_and_avoids_extra_network(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    LP.reset_tail_cache()

    # Save local arena_ids mapping for cards
    from sealed_lab.deck import arenalog
    arenalog.save_ids("TST", {91001: "Card A", 91002: "Card B", 91003: "Card C", 91004: "Card D", 91005: "Card E"}, searched=True)

    # Two drafts in the SAME Player.log: Draft 1 (pack 1) followed by Draft 2 (pack 1 pick 1)
    log_p = tmp_path / "Player.log"
    lines = [
        '[UnityCrossThreadLogger]2026-12-16 10:00:00 AM Draft.Notify {"DraftId":"draft-1","EventName":"PremierDraft_TST_20261216","SelfPack":1,"SelfPick":1,"PackCards":"91001,91002,91003"}',
        '[UnityCrossThreadLogger]2026-12-16 10:00:10 AM EventPlayerDraftMakePick {"DraftId":"draft-1","Pack":1,"Pick":1,"GrpIds":[91001]}',
        '[UnityCrossThreadLogger]2026-12-16 10:01:00 AM Draft.Notify {"DraftId":"draft-1","EventName":"PremierDraft_TST_20261216","SelfPack":1,"SelfPick":9,"PackCards":"91002"}',
        '[UnityCrossThreadLogger]2026-12-16 10:01:10 AM EventPlayerDraftMakePick {"DraftId":"draft-1","Pack":1,"Pick":9,"GrpIds":[91002]}',
        '[UnityCrossThreadLogger]2026-12-16 10:05:00 AM Draft.Notify {"DraftId":"draft-2","EventName":"PremierDraft_TST_20261216","SelfPack":1,"SelfPick":1,"PackCards":"91004,91005"}',
    ]
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    st = LP.live_draft_state(log_p, offline=True)
    assert st["available"] is True
    assert st["draft_id"] == "draft-2"
    # pick_history must contain ONLY draft-2, NEVER draft-1!
    assert len(st["pick_history"]) == 1
    assert st["pick_history"][0]["pack"] == 1
    assert st["pick_history"][0]["pick"] == 1
    assert st["pick_history"][0]["pack_cards"] == ["Card D", "Card E"]


# ---------------------------------------------------------------------------------------------
# CC3 & CC4: GUI tests (LivePickPanel open/taken/neither, order unchanged, reset, late drop, 1024x700 1.0x/1.25x)
# ---------------------------------------------------------------------------------------------

class _LaneLiveApi:
    """Fake API hosting TST cards including explicit 2-color WU (open), BR (taken), RG (neutral), mono, 3-color, and land."""

    def __init__(self, *, pack_state: dict, stats_gate: threading.Event | None = None):
        self.pack_state = pack_state
        self.stats_gate = stats_gate
        self._extra_rows = [
            {"card_id": 901, "name": "Azure Sentinel", "colors": "WU", "mana_value": 3.0, "rarity": "uncommon",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.10, "se": 0.015, "exposure": 6000.0},
            {"card_id": 902, "name": "Cinder Marauder", "colors": "BR", "mana_value": 3.0, "rarity": "uncommon",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.08, "se": 0.015, "exposure": 6000.0},
            {"card_id": 903, "name": "Dusk Arbiter", "colors": "WB", "mana_value": 3.0, "rarity": "uncommon",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.06, "se": 0.015, "exposure": 6000.0},
            {"card_id": 904, "name": "Triad Chimera", "colors": "WUR", "mana_value": 4.0, "rarity": "rare",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.05, "se": 0.015, "exposure": 6000.0},
            {"card_id": 905, "name": "Sunlit Meadow", "colors": "WU", "mana_value": 0.0, "rarity": "common",
             "is_land": True, "is_basic": False, "produces": "WU", "beta": 0.04, "se": 0.012, "exposure": 6000.0},
            {"card_id": 906, "name": "Dawn Guard", "colors": "W", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.03, "se": 0.012, "exposure": 6000.0},
            {"card_id": 907, "name": "Tide Scholar", "colors": "U", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.02, "se": 0.012, "exposure": 6000.0},
            {"card_id": 908, "name": "Night Stalker", "colors": "B", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.01, "se": 0.012, "exposure": 6000.0},
            {"card_id": 909, "name": "Ember Hound", "colors": "R", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": 0.00, "se": 0.012, "exposure": 6000.0},
            {"card_id": 910, "name": "Moss Bear", "colors": "G", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": -0.01, "se": 0.012, "exposure": 6000.0},
            {"card_id": 911, "name": "Iron Relic", "colors": "", "mana_value": 2.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": -0.02, "se": 0.012, "exposure": 6000.0},
            {"card_id": 912, "name": "Sky Scout", "colors": "U", "mana_value": 1.0, "rarity": "common",
             "is_land": False, "is_basic": False, "produces": "", "beta": -0.03, "se": 0.012, "exposure": 6000.0},
        ]

    def list_sets(self):
        return fake_api.list_sets()

    def set_names(self, fetch: bool = False):
        return fake_api.set_names(fetch=fetch)

    def card_image_path(self, set_code: str, name: str):
        return fake_api.card_image_path(set_code, name)

    def card_winrates(self, set_code: str, fmt: str = "bo1", refresh: bool = False):
        return {"available": False, "reason": "", "cards": {}}

    def live_draft_state(self, log_path=None):
        return dict(self.pack_state)

    def rank_draft_pack(self, set_code: str, pack, picked=None, fmt: str = "bo1", sort: str = "value"):
        res = LP.rank_pack_from_rows(set_code, self._extra_rows, list(pack), list(picked or []), fmt=fmt, sort=sort, floor_pp=-1.5)
        res["deck_help_pending"] = False
        return res

    def draft_stats(self, set_code: str, fmt: str = "bo1", refresh: bool = False):
        if self.stats_gate is not None:
            self.stats_gate.wait(timeout=4.0)
        cb_by_id = {
            901: [0.37, 0.37, 0.37, 0.30, 0.20, 0.10],  # WU open
            902: [0.65, 0.65, 0.65, 0.55, 0.45, 0.30],  # BR taken
            903: [0.50, 0.50, 0.50, 0.45, 0.35, 0.20],  # RG neutral
            904: [0.40, 0.40, 0.40, 0.30, 0.20, 0.10],  # 3-color unchanged
            905: [0.45, 0.45, 0.45, 0.35, 0.25, 0.15],  # land unchanged
            906: [0.25, 0.25, 0.25, 0.20, 0.15, 0.08],  # W mono
            907: [0.25, 0.25, 0.25, 0.20, 0.15, 0.08],  # U mono
            908: [0.75, 0.75, 0.75, 0.70, 0.60, 0.45],  # B mono
            909: [0.75, 0.75, 0.75, 0.70, 0.60, 0.45],  # R mono
            910: [0.50, 0.50, 0.50, 0.45, 0.35, 0.20],  # G mono
            911: [0.55, 0.55, 0.55, 0.45, 0.35, 0.20],  # colorless
            912: [0.60, 0.60, 0.60, 0.50, 0.40, 0.25],  # U mono
        }
        cards = [
            dict(
                card_id=r["card_id"],
                name=r["name"],
                colors=r["colors"],
                is_land=r["is_land"],
                comeback=cb_by_id[r["card_id"]],
                wheel_prob=cb_by_id[r["card_id"]][0],
            )
            for r in self._extra_rows
        ]
        return dict(version=3, available=True, set_code=set_code, fmt=fmt, cards=cards)


def _build_lane_state(*, pack_number: int = 2, pick_number: int = 3, draft_id: str = "lane-draft-1", with_history: bool = True) -> dict:
    pack_names = [
        "Azure Sentinel", "Cinder Marauder", "Dusk Arbiter", "Triad Chimera",
        "Sunlit Meadow", "Dawn Guard", "Tide Scholar", "Night Stalker",
        "Ember Hound", "Moss Bear", "Iron Relic", "Sky Scout",
    ]
    # Pack 1 history with 5/6 return pairs where WU cards return and BR cards disappear
    hist: list[dict] = []
    if with_history:
        for k0 in range(5):
            early = ["Moss Bear", "Azure Sentinel", "Dawn Guard", "Tide Scholar", "Cinder Marauder", "Night Stalker", "Ember Hound"]
            ret = ["Azure Sentinel", "Dawn Guard", "Tide Scholar"]
            hist.extend(_make_pack_pair(1, k0, early, "Moss Bear", ret))
    return {
        "available": True,
        "reason": "",
        "source": "fake://Player.log",
        "detailed_logs": True,
        "event_name": "PremierDraft_TST_20261216",
        "kind": "human",
        "set_code": "TST",
        "draft_id": draft_id,
        "pack_number": pack_number,
        "pick_number": pick_number,
        "pack_grp_ids": [],
        "pack_cards": pack_names[: 15 - pick_number],
        "missing_seen_pick": 0,
        "missing_grp_ids": [],
        "missing_cards": [],
        "missing_own_pick_known": True,
        "picked_grp_ids": [],
        "picked_cards": ["Dawn Guard", "Tide Scholar", "Dawn Guard"],
        "pick_history": hist,
        "unknown_ids": [],
        "completed": False,
        "timestamp": "2026-12-16T18:00:00",
        "warnings": [],
    }


def test_live_pick_panel_open_taken_unchanged_order_reset_and_late_drop(qapp):
    gate = threading.Event()
    api = _LaneLiveApi(pack_state=_build_lane_state(pack_number=2, pick_number=3, draft_id="d1"), stats_gate=gate)
    panel = LivePickPanel(api)
    panel.refresh_sets(api.list_sets())
    panel.show()
    panel.read_arena_log(quiet=False)

    # Pictures appear IMMEDIATELY while stats_task is still blocked
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 12, what="rank done")
    assert panel.stats_task.running
    order_before = [t.card["name"] for t in panel.grid.tiles]

    # Unblock stats: open WU and taken BR update WITHOUT changing card order
    gate.set()
    _wait(lambda: not panel.stats_task.running and any("WU open" in t.text() for t in panel.grid.tiles), what="lane lines shown")
    assert [t.card["name"] for t in panel.grid.tiles] == order_before

    tiles = {t.card["name"]: t for t in panel.grid.tiles}
    # Azure Sentinel (WU, old=37%, lane > +0.4 -> adjusted higher + "WU open")
    assert "WU open" in tiles["Azure Sentinel"].text()
    assert "Comes back: 37%" not in tiles["Azure Sentinel"].text()
    assert "Usually 37%." in tiles["Azure Sentinel"].toolTip()
    assert "came back more often than usual" in tiles["Azure Sentinel"].toolTip()
    assert "probably" in tiles["Azure Sentinel"].toolTip()
    assert "nobody" not in tiles["Azure Sentinel"].toolTip().lower()

    # Cinder Marauder (BR, old=65%, lane < -0.4 -> adjusted lower + "BR taken")
    assert "BR taken" in tiles["Cinder Marauder"].text()
    assert "Comes back: 65%" not in tiles["Cinder Marauder"].text()
    assert "Usually 65%." in tiles["Cinder Marauder"].toolTip()
    assert "came back less often than usual" in tiles["Cinder Marauder"].toolTip()
    assert "probably" in tiles["Cinder Marauder"].toolTip()

    # Dusk Arbiter (WB: W returned +3.90, B disappeared -3.55 -> lane = 0.14 * 0.35 = +0.049 -> 51%, neutral, NO open/taken tag!)
    assert "Comes back: 51%" in tiles["Dusk Arbiter"].text()
    assert "open" not in tiles["Dusk Arbiter"].text() and "taken" not in tiles["Dusk Arbiter"].text()
    assert "Usually 50%" in tiles["Dusk Arbiter"].toolTip()

    # Non-2-color / land cards stay at baseline Task BB % with no open/taken tag
    assert "Comes back: 40%" in tiles["Triad Chimera"].text() and "open" not in tiles["Triad Chimera"].text()
    assert "Comes back: 45%" in tiles["Sunlit Meadow"].text() and "open" not in tiles["Sunlit Meadow"].text()
    assert "Comes back: 25%" in tiles["Dawn Guard"].text() and "open" not in tiles["Dawn Guard"].text()
    assert "Comes back: 55%" in tiles["Iron Relic"].text() and "open" not in tiles["Iron Relic"].text()

    # New draft (Pack 1, new draft_id, empty history) resets lane immediately!
    api.pack_state = _build_lane_state(pack_number=1, pick_number=3, draft_id="d2", with_history=False)
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and "Comes back: 37%" in panel.grid.tiles[0].text(), what="new draft reset")
    assert all("open" not in t.text() and "taken" not in t.text() for t in panel.grid.tiles)

    # Late result dropped when switching drafts while stats_task is still in flight
    gate2 = threading.Event()
    api2 = _LaneLiveApi(pack_state=_build_lane_state(pack_number=2, pick_number=3, draft_id="d3"), stats_gate=gate2)
    panel2 = LivePickPanel(api2)
    panel2.refresh_sets(api2.list_sets())
    panel2.show()
    panel2.read_arena_log(quiet=False)
    _wait(lambda: not panel2.log_task.running and not panel2.rank_task.running and panel2.stats_task.running, what="stats in flight")
    api2.pack_state = _build_lane_state(pack_number=2, pick_number=7, draft_id="d3")  # Pick 7 (8 cards, no comeback)
    panel2.read_arena_log(quiet=False)
    _wait(lambda: not panel2.log_task.running and not panel2.rank_task.running and len(panel2.grid.tiles) == 8, what="pick 7")
    gate2.set()
    _wait(lambda: not panel2.stats_task.running, what="late stats finished")
    for _ in range(3):
        QApplication.processEvents()
    assert all("Comes back:" not in t.text() for t in panel2.grid.tiles)

    panel.wait(3000)
    panel2.wait(3000)
    panel.close()
    panel2.close()


def test_open_colors_dialog_no_truncation_1024x700_1x_125x_and_theme_parity(qapp):
    """At 1024x700 in Day and Night at 1.0x and 1.25x: 0 clipping, 0 elided comeback/lane lines, and Day->Night parity."""
    api = _LaneLiveApi(pack_state=_build_lane_state(pack_number=2, pick_number=3, draft_id="d-vis"))
    orig_font = qapp.font()
    try:
        for scale in (1.0, 1.25):
            f = orig_font
            if scale != 1.0:
                f = W.sized_font(orig_font, 0)
                pt = orig_font.pointSizeF() if orig_font.pointSizeF() > 0 else 9.0
                f.setPointSizeF(pt * scale)
            qapp.setFont(f)
            W.apply_theme(qapp, "light")

            dlg = LivePickHelperDialog(api, statuses=api.list_sets())
            dlg.resize(1024, 700)
            dlg.show()
            dlg.panel.read_arena_log(quiet=False)
            _wait(
                lambda: not dlg.panel.log_task.running
                and not dlg.panel.rank_task.running
                and not dlg.panel.stats_task.running
                and any("WU open" in t.text() for t in dlg.panel.grid.tiles),
                what=f"loaded ({scale}x)",
            )
            for _ in range(4):
                QApplication.processEvents()
                time.sleep(0.01)

            # Every comeback / lane line on every tile must fit inside tile.card_w without truncation!
            fm = dlg.panel.grid.fontMetrics()
            for t in dlg.panel.grid.tiles:
                for line_txt, _tone in t.lines:
                    if "Comes back:" in line_txt or " open" in line_txt or " taken" in line_txt:
                        assert fm.horizontalAdvance(line_txt) <= t.card_w, (
                            f"Line {line_txt!r} ({fm.horizontalAdvance(line_txt)}px) exceeds card_w={t.card_w}px at {scale}x"
                        )

            assert clipcheck.audit(dlg) == [], f"Clipping at {scale}x Day: {clipcheck.audit(dlg)}"

            W.apply_theme(qapp, "dark")
            for _ in range(5):
                QApplication.processEvents()
                time.sleep(0.01)
            assert clipcheck.audit(dlg) == [], f"Clipping at {scale}x Night: {clipcheck.audit(dlg)}"

            if scale == 1.0:
                img_sw = dlg.grab().toImage()
                dlg2 = LivePickHelperDialog(api, statuses=api.list_sets())
                dlg2.resize(1024, 700)
                dlg2.show()
                dlg2.panel.read_arena_log(quiet=False)
                _wait(
                    lambda: not dlg2.panel.log_task.running
                    and not dlg2.panel.rank_task.running
                    and not dlg2.panel.stats_task.running
                    and any("WU open" in t.text() for t in dlg2.panel.grid.tiles),
                    what="opened in dark",
                )
                for _ in range(5):
                    QApplication.processEvents()
                    time.sleep(0.01)
                assert img_sw == dlg2.grab().toImage()
                dlg2.close()

            dlg.close()
            QApplication.processEvents()
    finally:
        qapp.setFont(orig_font)
        W.apply_theme(qapp, "light")
