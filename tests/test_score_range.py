"""Tests for Task EE: show how sure each Score is in Live pick (typical_se_pp, close_call_groups,
close_call_text, tile ± display without ⚠, warn-tone unsure styling, rounded exposure note, right-panel
Score range, Deck Builder ⚠ unchanged, Day/Night parity, and 0 clipping at 1024x700 @ 1.0x/1.25x and
smallest card size)."""
from __future__ import annotations

import math
import statistics
import time
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from sealed_lab import live_pick as LP
from sealed_lab.gui import clipcheck, fake_api, widgets as W
from sealed_lab.gui.card_grid import CARD_W_MIN
from sealed_lab.gui.deckbuilder import DeckBuilder
from sealed_lab.gui.live_pick_panel import CLOSE_CALL_CARD_NOTE, LivePickHelperDialog, LivePickPanel


# ---------------------------------------------------------------------------------------------
# EE1 / EE3 unit tests on invented TST data
# ---------------------------------------------------------------------------------------------

def _mk_row(
    cid: int,
    name: str,
    beta: float | None,
    se: float | None,
    *,
    colors: str = "W",
    exposure: float = 5000.0,
    is_land: bool = False,
    is_basic: bool = False,
) -> dict[str, Any]:
    return {
        "card_id": cid,
        "name": name,
        "colors": colors,
        "mana_value": 0.0 if is_land else 3.0,
        "rarity": "rare" if (se is not None and se > 0.02) else "common",
        "is_land": is_land,
        "is_basic": is_basic,
        "produces": colors if is_land else "",
        "beta": beta,
        "se": se,
        "exposure": exposure,
    }


def _mk_card(name: str, score: float | None, se: float | None, *, rank: int = 1, value: float | None = None) -> dict[str, Any]:
    v = score if value is None else value
    return {
        "rank": rank,
        "name": name,
        "value_pp": None if v is None else round(v, 2),
        "rank_value_pp": None if score is None else round(score, 2),
        "score_exact_pp": score,
        "se_pp": None if se is None else round(se, 2),
        "se_exact_pp": se,
        "known": v is not None,
    }


def test_rank_pack_from_rows_typical_se_and_old_keys_order_unchanged():
    """typical_se_pp is the unrounded median se_exact_pp of nonbasic valued cards; None when no SE;
    order and every legacy key/value of rank_pack_from_rows stay unchanged."""
    rows = [
        _mk_row(0, "Plains", 0.0, 0.99, colors="W", is_land=True, is_basic=True),  # basic -> excluded from median!
        _mk_row(1, "TST Alpha", 0.14, 0.010, colors="W", exposure=9000.0),
        _mk_row(2, "TST Beta", 0.10, 0.014, colors="U", exposure=6000.0),
        _mk_row(3, "TST Gamma", 0.06, 0.020, colors="W", exposure=1200.0),
        _mk_row(4, "TST Delta", 0.02, 0.030, colors="R", exposure=700.0),
        _mk_row(5, "TST NoBeta", None, 0.500, colors="G", exposure=100.0),  # null beta -> excluded!
        _mk_row(6, "TST NoSE", 0.04, None, colors="B", exposure=3000.0),    # null se -> excluded!
    ]
    expected_typical = statistics.median([0.010 * LP.PP_SCALE, 0.014 * LP.PP_SCALE, 0.020 * LP.PP_SCALE, 0.030 * LP.PP_SCALE])
    for mode in ("color_penalty", "color_fit", "value"):
        res = LP.rank_pack_from_rows(
            "TST",
            rows,
            [1, 2, 3, 4, 6, "Missing Card"],
            [1, 1, 2, 2, 1, 2],
            sort=mode,
            land_shift_pp=-1.1,
            floor_pp=-1.5,
            help_pp={1: 0.20, 2: -0.05, 3: 0.10},
        )
        assert res["typical_se_pp"] == pytest.approx(expected_typical)
        # All existing top-level keys remain intact
        for k in (
            "set_code", "fmt", "sort", "provisional", "disclaimer", "pool_summary",
            "cards", "unmatched", "skipped_basics", "only_basics_left", "message",
        ):
            assert k in res
        # Order unchanged
        if mode == "color_penalty":
            assert [c["name"] for c in res["cards"]] == ["TST Alpha", "TST Beta", "TST Gamma", "TST NoSE", "TST Delta", "Missing Card"]
        elif mode == "color_fit":
            assert [c["name"] for c in res["cards"]] == ["TST Alpha", "TST Beta", "TST Gamma", "TST NoSE", "TST Delta", "Missing Card"]
        else:
            assert [c["name"] for c in res["cards"]] == ["TST Alpha", "TST Beta", "TST Gamma", "TST NoSE", "TST Delta", "Missing Card"]

    # No card with SE -> typical_se_pp is None
    rows_no_se = [_mk_row(1, "TST A", 0.10, None), _mk_row(2, "TST B", 0.05, None)]
    res_no_se = LP.rank_pack_from_rows("TST", rows_no_se, [1, 2], [], sort="color_penalty")
    assert res_no_se["typical_se_pp"] is None


def _live(names_values_ses, **kw):
    rows = [_mk_row(i, n, v / LP.PP_SCALE, None if h is None else h / 1.96 / LP.PP_SCALE, colors="") for i, (n, v, h) in enumerate(names_values_ses, 1)]
    return LP.rank_pack_from_rows("TST", rows, [r["card_id"] for r in rows], [], **{"sort": "color_penalty", **kw})


def test_close_call_puts_the_safest_score_first():
    """In a close call the cards trade places by the low end of their range; the others stay, and so does every other order (docs/close_call_order)."""
    # score and half-width of the pack behind the rule (TRK, 2026-12-23): Red Alert! was 2nd, above Tenacious Drone
    pack = [("Tea", -0.49, 0.83), ("Alert", -0.51, 1.17), ("Drone", -0.55, 0.36), ("Surveyor", -0.64, 0.38), ("Specialist", -0.645, 0.39),
            ("Lore", -0.72, 0.83), ("Tell Me", -2.23, 1.03), ("Automatons", -4.05, 0.33)]
    res = _live(pack)
    assert [c["name"] for c in res["cards"]] == ["Drone", "Surveyor", "Specialist", "Tea", "Lore", "Alert", "Tell Me", "Automatons"]
    assert [c["rank"] for c in res["cards"]] == list(range(1, 9))
    assert [bool(c.get("order_note")) for c in res["cards"]] == [True] * 6 + [False] * 2
    assert {c["name"]: c["rank_value_pp"] for c in res["cards"]}["Alert"] == -0.51                      # the scores do not change
    by_score = [n for n, _v, _h in pack]
    assert [c["name"] for c in _live(pack, safest_first=False)["cards"]] == by_score
    for order in ("value", "color_fit"):
        assert [c["name"] for c in _live(pack, sort=order)["cards"]] == by_score

    # a first card clearly ahead stays first, however wide the ranges behind it; without a range for the first card nothing moves
    assert [c["name"] for c in _live([("Top", 2.0, 0.3), ("Wide", 0.8, 1.27), ("Known", 0.5, 0.3)])["cards"]] == ["Top", "Wide", "Known"]
    assert [c["name"] for c in _live([("NoRange", 0.5, None), ("Wide", 0.49, 1.2), ("Known", 0.4, 0.2)])["cards"]] == ["NoRange", "Wide", "Known"]
    # a card that is close only because of its very wide range does not pass better known ones outside the close call (the guide's pack: TRK)
    guide = [("Spock", 0.99, 0.66), ("Munitions", 0.80, 0.42), ("Effigy", 0.44, 0.34), ("Jim", 0.34, 0.33), ("Mind-Meld", 0.31, 1.51), ("Xeno", 0.10, 0.37)]
    res = _live(guide)
    assert [c["name"] for c in res["cards"]] == ["Munitions", "Spock", "Effigy", "Jim", "Mind-Meld", "Xeno"]
    assert "Mind-Meld" in [c["name"] for c in LP.close_calls(_live(guide, safest_first=False))]
    # equal low ends keep the order by score
    assert [c["name"] for c in _live([("A", 0.5, 0.4), ("B", 0.4, 0.3), ("C", -0.9, 0.1)])["cards"]] == ["A", "B", "C"]
    res = _live([("Wide", 1.0, 3.0), ("Known", 0.2, 0.3), ("Far", -3.0, 0.1)])
    assert [c["name"] for c in res["cards"]] == ["Known", "Wide", "Far"]
    # the marks are the ordered cards, seen from the card now in front. Behind it: a little-known card with a better score (named, and the
    # reason for the order given), and a well-known one that was close to that card only (marked as neither)
    res = _live([("Wide", 1.0, 2.6), ("Known", 0.2, 0.3), ("Behind", -0.3, 0.3), ("Far", -3.0, 0.3), ("Far2", -3.2, 0.3)])
    assert [c["name"] for c in res["cards"]] == ["Known", "Behind", "Wide", "Far", "Far2"]
    assert [c["name"] for c in LP.close_calls(res)] == ["Known", "Behind", "Wide"]
    groups = LP.close_call_groups(res)
    assert (groups["firm"], [c["name"] for c in groups["unsure"]], groups["first_unsure"]) == ([], ["Wide"], False)
    assert LP.close_call_text(groups, res["cards"]) == "Too few games to judge: Wide (score −1.6 to +3.6). The safest score comes first."
    # a card close to the first one but not to the best score is not part of the close call (real pack, SOS): the first card is the safest marked one
    sos = [("Grace", 0.23, 0.82), ("Sculpt", -0.14, 0.52), ("Speechless", -0.141, 0.29), ("Study", -0.15, 0.28), ("Docent", -0.20, 0.21), ("Pest", -0.51, 0.26)]
    res = _live(sos)
    marked = LP.close_call_groups(res)["firm"] + LP.close_call_groups(res)["unsure"]
    assert res["cards"][0]["name"] == max(marked, key=lambda c: c["rank_value_pp"] - LP.RANGE_Z * c["se_exact_pp"])["name"]

    # the banner speaks about the card now in front: the little-known one is named as such, not as "the first card"
    res = _live([("Wide", 1.0, 3.0), ("Known", 0.2, 0.3), ("Far", -3.0, 0.1)])
    groups = LP.close_call_groups(res)
    assert [c["name"] for c in groups["unsure"]] == ["Wide"] and groups["first_unsure"] is False


def test_pick_review_and_show_draft_follow_the_close_call_order(qapp):
    from sealed_lab.gui.deck_draft_dialog import _format_pack_tiles

    rows = [_mk_row(1, "TST Alert", -0.51 / LP.PP_SCALE, 1.17 / 1.96 / LP.PP_SCALE, colors=""), _mk_row(2, "TST Drone", -0.55 / LP.PP_SCALE, 0.36 / 1.96 / LP.PP_SCALE, colors=""),
            _mk_row(3, "TST Far", -3.0 / LP.PP_SCALE, 0.1 / LP.PP_SCALE, colors="")]
    r = LP.pick_review_from_rows("TST", "bo1", [dict(pack=1, pick=1, pack_cards=[1, 2, 3], picked=1)], rows, include_pack=True)[0]
    assert (r["best_card"], r["rank_in_pack"]) == ("TST Drone", 2)
    tips = {t["card"]["name"]: t["tooltip"] for t in _format_pack_tiles(r)}
    note = LP.CLOSE_CALL_PLACE_NOTE
    assert note in tips["TST Drone"] and note in tips["TST Alert"] and note not in tips["TST Far"]


def test_close_call_groups_and_text_by_hand_all_cases():
    """Verify firm only, one unsure card, first card unsure (alone & with firm), unsure + firm together,
    4+ unsure names, no typical_se_pp, no SE, other orders, real minus signs, and legacy helpers."""
    typ = 0.35

    # 1) Firm only -> exact legacy sentence unchanged
    c_firm = [_mk_card("TST One", 0.60, 0.25, rank=1), _mk_card("TST Two", 0.45, 0.25, rank=2), _mk_card("TST Three", -0.50, 0.25, rank=3)]
    g_firm = LP.close_call_groups({"sort": "color_penalty", "cards": c_firm, "typical_se_pp": typ})
    assert [c["name"] for c in g_firm["firm"]] == ["TST One", "TST Two"]
    assert g_firm["unsure"] == [] and g_firm["first_unsure"] is False
    assert LP.close_call_text(g_firm, c_firm) == "Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs."

    # 2) One unsure card (first card NOT unsure)
    # diff = 0.62 - 0.12 = 0.50; z = 0.50 / hypot(0.15, 0.70) = 0.70 < 1; z_typ = 0.50 / hypot(0.15, 0.35) = 1.31 >= 1
    c_one_uns = [_mk_card("TST Solid", 0.62, 0.15, rank=1), _mk_card("TST Mythic", 0.12, 0.70, rank=2)]
    g_one_uns = LP.close_call_groups({"sort": "color_penalty", "cards": c_one_uns, "typical_se_pp": typ})
    assert g_one_uns["firm"] == []
    assert [c["name"] for c in g_one_uns["unsure"]] == ["TST Mythic"]
    assert g_one_uns["first_unsure"] is False
    # 0.12 ± 1.96 * 0.70 = 0.12 ± 1.372 -> −1.3 to +1.5 (real minus sign!)
    txt_one = LP.close_call_text(g_one_uns, c_one_uns)
    assert txt_one == "Too few games to judge: TST Mythic (score \u22121.3 to +1.5)."
    assert "-" not in txt_one

    # 3) First card unsure (alone, no firm)
    # first SE = 0.75 > 0.35; diff to #2 = 0.55; z = 0.55 / hypot(0.75, 0.15) = 0.72 < 1;
    # z_typ = 0.55 / hypot(0.35, 0.15) = 1.44 >= 1; capping ONLY first SE gives 0.55 / hypot(0.35, 0.15) = 1.44 >= 1 -> first_unsure=True!
    c_first = [
        _mk_card("TST Wildcard", 0.80, 0.75, rank=1),
        _mk_card("TST Steady A", 0.25, 0.15, rank=2),
        _mk_card("TST Steady B", 0.20, 0.15, rank=3),
    ]
    g_first = LP.close_call_groups({"sort": "color_penalty", "cards": c_first, "typical_se_pp": typ})
    assert g_first["firm"] == []
    assert [c["name"] for c in g_first["unsure"]] == ["TST Steady A", "TST Steady B"]
    assert g_first["first_unsure"] is True
    # 0.80 ± 1.96 * 0.75 = 0.80 ± 1.47 -> −0.7 to +2.3
    assert LP.close_call_text(g_first, c_first) == (
        "The first card, TST Wildcard, has too few games to judge (score \u22120.7 to +2.3): the next cards may be as good."
    )

    # 4) First card unsure WITH a firm close-call card
    c_first_firm = [
        _mk_card("TST Wildcard", 0.80, 0.75, rank=1),
        _mk_card("TST RightBehind", 0.72, 0.15, rank=2),  # z_typ = 0.08 / hypot(0.35, 0.15) = 0.21 < 1 -> firm!
        _mk_card("TST Steady", 0.25, 0.15, rank=3),       # z_typ = 1.44 >= 1 -> unsure; triggers first_unsure!
    ]
    g_ff = LP.close_call_groups({"sort": "color_penalty", "cards": c_first_firm, "typical_se_pp": typ})
    assert [c["name"] for c in g_ff["firm"]] == ["TST Wildcard", "TST RightBehind"]
    assert [c["name"] for c in g_ff["unsure"]] == ["TST Steady"]
    assert g_ff["first_unsure"] is True
    assert LP.close_call_text(g_ff, c_first_firm) == (
        "The first card, TST Wildcard, has too few games to judge (score \u22120.7 to +2.3): the next cards may be as good. "
        "Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs."
    )

    # 5) Unsure and firm together (Dukat-shaped TST pack, first card NOT unsure)
    c_mix = [
        _mk_card("TST Cascade", 0.54, 0.15, rank=1),
        _mk_card("TST Captain", 0.34, 0.15, rank=2),   # diff=0.20, hypot(0.15,0.15)=0.212 -> z=0.94 < 1, z_typ=0.94 < 1 -> firm
        _mk_card("TST Prefect", 0.12, 0.694, rank=3),  # diff=0.42, z=0.59 < 1, z_typ=0.42/hypot(0.15,0.35)=1.10 >= 1 -> unsure
        _mk_card("TST Listener", 0.09, 0.16, rank=4),  # diff=0.45, z=2.05 >= 1 -> neither
    ]
    g_mix = LP.close_call_groups({"sort": "color_penalty", "cards": c_mix, "typical_se_pp": typ})
    assert [c["name"] for c in g_mix["firm"]] == ["TST Cascade", "TST Captain"]
    assert [c["name"] for c in g_mix["unsure"]] == ["TST Prefect"]
    assert g_mix["first_unsure"] is False
    assert LP.close_call_text(g_mix, c_mix) == (
        "Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs. "
        "Too few games to judge: TST Prefect (score \u22121.2 to +1.5)."
    )

    # 6) 4+ unsure names (5 unsure cards -> 3 named + "and 2 more")
    c_five = [_mk_card("TST Top", 0.60, 0.15, rank=1)] + [
        _mk_card(f"TST Unsure {i}", 0.10 - 0.01 * i, 0.75, rank=i + 1) for i in range(1, 6)
    ]
    g_five = LP.close_call_groups({"sort": "color_penalty", "cards": c_five, "typical_se_pp": typ})
    assert g_five["firm"] == [] and len(g_five["unsure"]) == 5 and g_five["first_unsure"] is False
    txt_five = LP.close_call_text(g_five, c_five)
    assert "TST Unsure 1" in txt_five and "TST Unsure 2" in txt_five and "TST Unsure 3" in txt_five
    assert "TST Unsure 4" not in txt_five and "TST Unsure 5" not in txt_five
    assert txt_five.endswith("; and 2 more.")
    assert "TST Unsure 1 (score " in txt_five and "); TST Unsure 2 (score " in txt_five

    # 7) Without typical_se_pp (plain list or legacy dict) -> everything is firm, matching close_calls
    g_plain = LP.close_call_groups(c_mix)
    assert [c["name"] for c in g_plain["firm"]] == [c["name"] for c in LP.close_calls(c_mix)]
    assert g_plain["unsure"] == [] and g_plain["first_unsure"] is False
    g_no_typ = LP.close_call_groups({"sort": "color_penalty", "cards": c_mix})
    assert [c["name"] for c in g_no_typ["firm"]] == ["TST Cascade", "TST Captain", "TST Prefect"]
    assert g_no_typ["unsure"] == [] and g_no_typ["first_unsure"] is False

    # 8) Missing SE -> skipped cleanly; first card without SE -> empty
    c_no_se = [_mk_card("TST First", 0.50, None, rank=1), _mk_card("TST Second", 0.49, 0.20, rank=2)]
    assert LP.close_call_groups({"sort": "color_penalty", "cards": c_no_se, "typical_se_pp": typ}) == {
        "firm": [], "unsure": [], "first_unsure": False
    }
    assert LP.card_half_width_pp(c_no_se[0]) is None
    assert LP.score_range_text(c_no_se[0]) == ""

    # 9) Other orders -> empty; nothing close -> empty
    for other in ("value", "color_fit"):
        assert LP.close_call_groups({"sort": other, "cards": c_mix, "typical_se_pp": typ}) == {
            "firm": [], "unsure": [], "first_unsure": False
        }
    c_clear = [_mk_card("TST Clear", 2.00, 0.15, rank=1), _mk_card("TST Behind", 0.10, 0.15, rank=2)]
    g_clear = LP.close_call_groups({"sort": "color_penalty", "cards": c_clear, "typical_se_pp": typ})
    assert g_clear == {"firm": [], "unsure": [], "first_unsure": False}
    assert LP.close_call_text(g_clear, c_clear) == ""

    # 10) Legacy close_calls and close_call_message still work unchanged
    assert [c["name"] for c in LP.close_calls({"sort": "color_penalty", "cards": c_mix})] == [
        "TST Cascade", "TST Captain", "TST Prefect"
    ]
    assert LP.close_call_message(LP.close_calls({"sort": "color_penalty", "cards": c_mix}), c_mix) == (
        "Close call: the first 3 cards are too close to separate, so the safest score comes first. Choose what your deck needs."
    )


# ---------------------------------------------------------------------------------------------
# EE2 / EE3 GUI tests: tiles, warn tone, hover/details, Deck Builder ⚠, 1024x700 @ 1.0x & 1.25x
# ---------------------------------------------------------------------------------------------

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
    assert cond(), f"timeout waiting for {what}"


class _ScoreRangeApi:
    """Controlled TST-only API returning packs with exact scores, SEs, exposures, and typical_se_pp."""

    def __init__(self, *, mode: str = "dukat"):
        self.mode = mode  # "dukat" | "first_unsure"
        self.pack_state = fake_api.live_draft_state()

    def list_sets(self):
        return fake_api.list_sets()

    def set_names(self, fetch: bool = False):
        return fake_api.set_names(fetch=fetch)

    def card_image_path(self, set_code: str, name: str):
        return fake_api.card_image_path(set_code, name)

    def card_winrates(self, set_code: str, fmt: str = "bo1", refresh: bool = False):
        return fake_api.card_winrates(set_code, fmt=fmt, refresh=refresh)

    def live_draft_state(self, log_path=None):
        return dict(self.pack_state)

    def draft_stats(self, set_code: str, fmt: str = "bo1", refresh: bool = False):
        return dict(available=False, set_code=set_code, fmt=fmt, cards=[])

    def rank_draft_pack(self, set_code: str, pack, picked=None, fmt: str = "bo1", sort: str = "value"):
        res = fake_api.rank_draft_pack(set_code, pack, picked, fmt=fmt, sort=sort)
        cards = res.get("cards") or []
        res["typical_se_pp"] = 0.37397
        if self.mode == "dukat" and len(cards) >= 5:
            # 0: firm #1, 1: firm #2, 2: unsure (low_data, exp=691, wide SE), 3: clear, 4: no SE
            specs = [
                (0.62, 0.54, 0.1510, 16438.0, False),
                (0.32, 0.33, 0.1467, 8624.0, False),
                (0.14, 0.12, 0.6940, 691.0, True),
                (0.07, 0.09, 0.1619, 12134.0, False),
                (-0.40, -0.40, None, 3200.0, False),
            ]
            for i, (val, sc, se, exp, low) in enumerate(specs):
                c = cards[i]
                c["value_pp"] = round(val, 2)
                c["se_exact_pp"] = se
                c["se_pp"] = None if se is None else round(se, 2)
                c["ci_lo"] = None if se is None else round(val - 1.96 * se, 2)
                c["ci_hi"] = None if se is None else round(val + 1.96 * se, 2)
                c["ci_text"] = LP._format_ci(c["ci_lo"], c["ci_hi"])
                c["exposure"] = exp
                c["low_data"] = low
                if res["sort"] == "color_penalty":
                    c["score_exact_pp"] = sc
                    c["rank_value_pp"] = round(sc, 2)
                else:
                    c["score_exact_pp"] = None
            for c in cards[5:]:
                c["value_pp"] = -1.20
                c["se_exact_pp"] = 0.15
                c["se_pp"] = 0.15
                c["exposure"] = 5000.0
                c["low_data"] = False
                if res["sort"] == "color_penalty":
                    c["score_exact_pp"] = -1.20
                    c["rank_value_pp"] = -1.20
        elif self.mode == "first_unsure" and len(cards) >= 3:
            specs = [
                (0.80, 0.80, 0.75, 412.0, True),
                (0.25, 0.25, 0.15, 9500.0, False),
                (0.20, 0.20, 0.15, 9100.0, False),
            ]
            for i, (val, sc, se, exp, low) in enumerate(specs):
                c = cards[i]
                c["value_pp"] = round(val, 2)
                c["se_exact_pp"] = se
                c["se_pp"] = round(se, 2)
                c["exposure"] = exp
                c["low_data"] = low
                if res["sort"] == "color_penalty":
                    c["score_exact_pp"] = sc
                    c["rank_value_pp"] = round(sc, 2)
            for c in cards[3:]:
                c["value_pp"] = -1.50
                c["se_exact_pp"] = 0.15
                c["se_pp"] = 0.15
                c["exposure"] = 5000.0
                c["low_data"] = False
                if res["sort"] == "color_penalty":
                    c["score_exact_pp"] = -1.50
                    c["rank_value_pp"] = -1.50
        return res


def test_gui_live_pick_score_range_tiles_warn_tone_hover_details_orders_and_deckbuilder_warning(qapp):
    """Verify Score ± on tiles, ⚠ gone from Live pick score lines (kept in Deck Builder), firm mark vs unsure
    warn tone & hover note, rounded exposure note, right-panel Score range, and other orders."""
    api = _ScoreRangeApi(mode="dukat")
    panel = LivePickPanel(api)
    panel.refresh_sets(api.list_sets())
    panel.show()
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) >= 5, what="dukat pack")

    tiles = panel.grid.tiles
    dukat_name = tiles[2].card["name"]
    # Banner shows firm close call + unsure card with 1-decimal score range and real minus sign
    assert panel.close_call_label.isVisible()
    assert panel.close_call_label.text() == (
        "Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs. "
        f"Too few games to judge: {dukat_name} (score \u22121.2 to +1.5)."
    )

    # Tile score lines: ± = 1.96 * SE (2 decimals), NO ⚠ on any Score/Value line!
    for t in tiles:
        for line_txt, _tone in t.lines:
            if line_txt.startswith(("Score ", "Value ")):
                assert "\u26a0" not in line_txt
    assert "Score +0.54 \u00b10.30" in tiles[0].text()
    assert "Score +0.33 \u00b10.29" in tiles[1].text()
    assert "Score +0.12 \u00b11.36" in tiles[2].text()
    assert "Score +0.09 \u00b10.32" in tiles[3].text()
    # Tile 4 has no SE -> no ±
    assert "Score -0.40" in tiles[4].text() and "\u00b1" not in tiles[4].text()

    # Firm tiles: thin warn mark, normal score tone, close-call hover note
    assert tiles[0].border_tone == "warn" and tiles[1].border_tone == "warn"
    assert CLOSE_CALL_CARD_NOTE in tiles[0].toolTip() and CLOSE_CALL_CARD_NOTE in tiles[1].toolTip()
    assert all(tone != "warn" for txt, tone in tiles[0].lines if "Score" in txt or "\u00b1" in txt)

    # Unsure tile (#2): NO border mark, score line in warn tone, exact hover & right-panel notes
    assert tiles[2].border_tone == ""
    assert any(tone == "warn" and "Score +0.12 \u00b11.36" in txt for txt, tone in tiles[2].lines)
    assert (
        "Too few games to judge: its score could be anywhere from \u22121.2 to +1.5, "
        "so it may be better or worse than its place."
    ) in tiles[2].toolTip()
    assert "Few games: about 690 Sealed card-games in Bo1, so its value is pulled toward average." in tiles[2].toolTip()
    assert "Low data (< 2,000" not in tiles[2].toolTip()

    # Hover unsure tile -> right panel keeps Value line, adds Score range (1 decimal, real minus), unsure note, few-games note
    panel._on_card_hovered(tiles[2].card)
    det = panel.details.text()
    assert "Value +0.14 points (95% range" in det
    assert "Score range \u22121.2 to +1.5" in det
    assert (
        "Too few games to judge: its score could be anywhere from \u22121.2 to +1.5, "
        "so it may be better or worse than its place."
    ) in det
    assert "Few games: about 690 Sealed card-games in Bo1, so its value is pulled toward average." in det
    assert "Low data (< 2,000" not in det

    # First card unsure scenario -> tile 0 gets warn score line & unsure note, NO border; tile 1 stays normal
    api.mode = "first_unsure"
    panel.read_arena_log(quiet=False)
    _wait(
        lambda: not panel.log_task.running and not panel.rank_task.running
        and panel.close_call_label.text().startswith("The first card,"),
        what="first_unsure pack",
    )
    t_first = panel.grid.tiles[0]
    t_second = panel.grid.tiles[1]
    assert t_first.border_tone == ""
    assert any(tone == "warn" for txt, tone in t_first.lines if "Score" in txt or "\u00b1" in txt)
    assert "Too few games to judge: its score could be anywhere from \u22120.7 to +2.3" in t_first.toolTip()
    assert "Few games: about 410 Sealed card-games in Bo1, so its value is pulled toward average." in t_first.toolTip()
    assert t_second.border_tone == ""
    assert all(tone != "warn" for txt, tone in t_second.lines if "Score" in txt or "\u00b1" in txt)
    assert "Too few games to judge:" not in t_second.toolTip()

    # Plain value order -> Value +0.14 ±1.36, no ± when no SE, no close call, no Score range in right panel
    api.mode = "dukat"
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("value"))
    _wait(lambda: not panel.rank_task.running and (panel.last_result or {}).get("sort") == "value", what="plain value")
    assert not panel.close_call_label.isVisible()
    v_tiles = panel.grid.tiles
    assert "Value +0.14 \u00b11.36" in v_tiles[2].text()
    assert "\u26a0" not in v_tiles[2].text()
    assert "Value -0.40" in v_tiles[4].text() and "\u00b1" not in v_tiles[4].text()
    panel._on_card_hovered(v_tiles[2].card)
    assert "Score range" not in panel.details.text()
    assert "Few games: about 690 Sealed card-games in Bo1" in panel.details.text()

    # Win-rate order -> unchanged (no ± on Value line, no close call, no Score range)
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("winrate"))
    _wait(lambda: not panel.rank_task.running and panel._ordered_by_rate(), what="winrate order")
    assert not panel.close_call_label.isVisible()
    for t in panel.grid.tiles:
        for txt, _tone in t.lines:
            if txt.startswith("Value "):
                assert "\u00b1" not in txt and "\u26a0" not in txt
    panel._on_card_hovered(panel.grid.tiles[0].card)
    assert "Score range" not in panel.details.text()

    # Deck Builder STILL keeps ⚠ unchanged for low-data cards!
    ed = DeckBuilder(fake_api)
    info = fake_api.card_info("TST")
    vals = fake_api.card_values("TST", "bo1")
    low_cid = next(cid for cid, v in vals.items() if v.get("low_data") and not info[cid]["is_basic"])
    ed.set_code = "TST"
    ed.info = info
    ed.betas = vals
    ed.deck = {low_cid: 1}
    ed._on_hover(low_cid, "deck")
    assert "\u26a0 little data" in ed.preview_caption.text()
    ed.close()

    panel.wait(3000)
    panel.close()


def test_gui_score_range_fits_1024x700_1x_125x_smallest_card_size_and_theme_parity(qapp):
    """At 1024x700 at 1.0x and 1.25x, default and smallest card size (70px), Day and Night:
    0 clipping, 0 elided Score/Value/± lines, and exact Day->Night parity."""
    api = _ScoreRangeApi(mode="dukat")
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
                and dlg.panel.close_call_label.isVisible()
                and len(dlg.panel.grid.tiles) >= 5,
                what=f"loaded ({scale}x)",
            )
            for card_w in (130, CARD_W_MIN):
                dlg.panel.grid.set_card_width(card_w)
                for _ in range(5):
                    QApplication.processEvents()
                    time.sleep(0.01)

                fm = dlg.panel.grid.fontMetrics()
                for t in dlg.panel.grid.tiles:
                    assert t.card_w == card_w
                    # Every Score/Value/± line must fit inside card_w without elision!
                    for line_txt, _tone in t.lines:
                        if any(tok in line_txt for tok in ("Score", "Value", "\u00b1")) or (
                            len(line_txt) >= 2 and line_txt[0] in "+-" and line_txt[1].isdigit()
                        ):
                            assert fm.horizontalAdvance(line_txt) <= t.card_w, (
                                f"Line {line_txt!r} ({fm.horizontalAdvance(line_txt)}px) > card_w={t.card_w}px at {scale}x"
                            )

                assert clipcheck.audit(dlg) == [], f"Clipping at {scale}x card_w={card_w} Day: {clipcheck.audit(dlg)}"

                W.apply_theme(qapp, "dark")
                for _ in range(5):
                    QApplication.processEvents()
                    time.sleep(0.01)
                assert clipcheck.audit(dlg) == [], f"Clipping at {scale}x card_w={card_w} Night: {clipcheck.audit(dlg)}"

                if scale == 1.0 and card_w == 130:
                    img_sw = dlg.grab().toImage()
                    dlg2 = LivePickHelperDialog(api, statuses=api.list_sets())
                    dlg2.resize(1024, 700)
                    dlg2.show()
                    dlg2.panel.read_arena_log(quiet=False)
                    _wait(
                        lambda: not dlg2.panel.log_task.running
                        and not dlg2.panel.rank_task.running
                        and dlg2.panel.close_call_label.isVisible()
                        and len(dlg2.panel.grid.tiles) >= 5,
                        what="opened in dark",
                    )
                    for _ in range(5):
                        QApplication.processEvents()
                        time.sleep(0.01)
                    assert img_sw == dlg2.grab().toImage()
                    dlg2.close()

                W.apply_theme(qapp, "light")
                for _ in range(3):
                    QApplication.processEvents()

            dlg.close()
            QApplication.processEvents()
    finally:
        qapp.setFont(orig_font)
        W.apply_theme(qapp, "light")
