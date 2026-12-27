"""Tests for Task BB: per-pick comeback numbers and close-call indicators in Live pick."""
from __future__ import annotations

import gzip
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from sealed_lab import config, draft_stats as DS, live_pick as LP
from sealed_lab.gui import clipcheck, fake_api, widgets as W
from sealed_lab.gui.draft_tab import COL_WHEEL, DraftTab
from sealed_lab.gui.live_pick_panel import CLOSE_CALL_CARD_NOTE, LivePickHelperDialog, LivePickPanel

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication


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


def _write_pick_csv_gz(path: Path, card_names: list[str], rows: list[tuple[int, str, dict[str, int]]]) -> Path:
    """Write a minimal 17Lands PremierDraft pick `.csv.gz` file from `(pick_number, pick, {card: qty})` rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["draft_id", "draft_time", "pack_number", "pick_number", "pick"] + [f"pack_card_{c}" for c in card_names]
    lines = [",".join(header)]
    for i, (pn, pick, pack) in enumerate(rows):
        vals = [f"d{i // 14}", "2026-10-01 12:00:00", "0", str(pn), pick] + [str(pack.get(c, 0)) for c in card_names]
        lines.append(",".join(vals))
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _register_pick_files(set_code: str, paths: list[Path]) -> None:
    reg_dir = config.set_dir(set_code)
    reg_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in paths:
        st = p.stat()
        entries.append(
            {
                "kind": "draft",
                "event": "PremierDraft",
                "path": str(p),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "fingerprint": f"{p.name}:{st.st_size}:{st.st_mtime_ns}",
            }
        )
    (reg_dir / "registry.json").write_text(json.dumps({"files": entries}), encoding="utf-8")


def _write_cards_table(set_code: str, cards: list[dict]) -> None:
    mdir = config.model_dir(set_code)
    mdir.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(cards)
    df.write_parquet(mdir / "cards.parquet")
    (mdir / "meta.json").write_text(
        json.dumps({"set_code": set_code, "built_at": "2026-10-02T00:00:00Z", "formats": ["bo1"], "provisional": False}),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------------------------
# BB1: draft_stats comeback calculation, caching, multi-file, and split cards
# ---------------------------------------------------------------------------------------------

def test_draft_stats_comeback_counts_threshold_cap_two_files_and_split_cards(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    DS.forget()
    assert DS.DRAFT_STATS_VERSION == 3

    sc = "TST"
    card_specs = [
        # Alpha: seen >= 200 at picks 0..5 with exact known ratios; pick 2 has seen_10 > seen_2 (capped at 1.0)
        # Beta: seen 199 at pick 0 (<200 -> None), 200 at pick 1 (exact), 0 at picks 2..5 (None)
        # Fire // Ice: split card split across two files (120 + 100 = 220 >= 200 at pick 0, with pack_card_Fire alias)
        dict(card_id=1, name="Alpha", front_name="Alpha", colors="W", rarity="common", mana_value=2.0,
             is_land=False, is_creature=True, is_basic=False, types="Creature", beta_bo1=0.04, se_bo1=0.01, exposure_bo1=5000.0),
        dict(card_id=2, name="Beta", front_name="Beta", colors="U", rarity="uncommon", mana_value=3.0,
             is_land=False, is_creature=True, is_basic=False, types="Creature", beta_bo1=0.02, se_bo1=0.01, exposure_bo1=5000.0),
        dict(card_id=3, name="Fire // Ice", front_name="Fire", colors="UR", rarity="uncommon", mana_value=2.0,
             is_land=False, is_creature=False, is_basic=False, types="Instant", beta_bo1=0.05, se_bo1=0.01, exposure_bo1=5000.0),
    ]
    _write_cards_table(sc, card_specs)

    # Exact target counts for Alpha across picks k=0..5 and k+8=8..13:
    # k=0: 250 seen, 100 at 8  -> 0.4000
    # k=1: 240 seen, 120 at 9  -> 0.5000
    # k=2: 220 seen, 250 at 10 -> capped at 1.0
    # k=3: 210 seen, 21 at 11  -> 0.1000
    # k=4: 200 seen, 1 at 12   -> 0.0050
    # k=5: 200 seen, 199 at 13 -> 0.9950
    alpha_seen = {0: 250, 1: 240, 2: 220, 3: 210, 4: 200, 5: 200, 8: 100, 9: 120, 10: 250, 11: 21, 12: 1, 13: 199}
    beta_seen = {0: 199, 1: 200, 8: 100, 9: 50}
    # Split Fire // Ice across two files so each file alone is < 200 at pick 0, but sum is 220 (>= 200)
    fire_f1 = {0: 120, 8: 60, 3: 110, 11: 55}
    fire_f2 = {0: 100, 8: 50, 3: 110, 11: 33}

    rows1: list[tuple[int, str, dict[str, int]]] = []
    for pn, cnt in alpha_seen.items():
        for _ in range(cnt):
            rows1.append((pn, "Alpha", {"Alpha": 1}))
    for pn, cnt in beta_seen.items():
        for _ in range(cnt):
            rows1.append((pn, "Beta", {"Beta": 1}))
    for pn, cnt in fire_f1.items():
        for _ in range(cnt):
            rows1.append((pn, "Fire // Ice", {"Fire // Ice": 1}))

    rows2: list[tuple[int, str, dict[str, int]]] = []
    for pn, cnt in fire_f2.items():
        for _ in range(cnt):
            # File 2 uses front-face header `pack_card_Fire` to verify split-card alias resolution
            rows2.append((pn, "Fire", {"Fire": 1}))

    p1 = _write_pick_csv_gz(tmp_path / "raw" / "draft_data_public.TST.PremierDraft.part1.csv.gz", ["Alpha", "Beta", "Fire // Ice"], rows1)
    p2 = _write_pick_csv_gz(tmp_path / "raw" / "draft_data_public.TST.PremierDraft.part2.csv.gz", ["Fire"], rows2)
    _register_pick_files(sc, [p1, p2])

    res = DS.draft_stats(sc, "bo1", refresh=True)
    assert res["available"] is True
    assert res["version"] == 3
    by_name = {c["name"]: c for c in res["cards"]}

    assert by_name["Alpha"]["comeback"] == [0.4, 0.5, 1.0, 0.1, 0.005, 0.995]
    assert by_name["Alpha"]["wheel_prob"] == 0.4
    assert by_name["Beta"]["comeback"] == [None, 0.25, None, None, None, None]
    # Fire // Ice: pick 0 -> (60+50)/(120+100) = 110/220 = 0.5; pick 3 -> (55+33)/(110+110) = 88/220 = 0.4
    assert by_name["Fire // Ice"]["comeback"] == [0.5, None, None, 0.4, None, None]


def test_draft_stats_old_v2_cache_rebuilds_with_pick_files_and_works_without_pick_files(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    DS.forget()
    sc = "TST"
    cards = [
        dict(card_id=1, name="Alpha", front_name="Alpha", colors="W", rarity="common", mana_value=2.0,
             is_land=False, is_creature=True, is_basic=False, types="Creature", beta_bo1=0.04, se_bo1=0.01, exposure_bo1=5000.0),
    ]
    _write_cards_table(sc, cards)

    # Write a legacy v2 cache with NO `comeback` field and NO pick files on disk
    old_cache = {
        "version": 2,
        "signature": "legacy-v2-sig",
        "available": True,
        "set_code": sc,
        "available_formats": ["bo1"],
        "provisional": False,
        "sleepers_source": "isotonic",
        "reason": "",
        "n_picks": 1000,
        "n_drafts": 25,
        "date_from": "2026-10-01",
        "date_to": "2026-10-02",
        "cards": [
            {
                "card_id": 1,
                "name": "Alpha",
                "colors": "W",
                "rarity": "common",
                "mana_value": 2.0,
                "is_land": False,
                "is_creature": True,
                "types": "Creature",
                "takes": 100,
                "seen": 300,
                "ata": 4.2,
                "tws": 0.3333,
                "takes_p1_5": 80,
                "seen_p1_5": 240,
                "tws_p1_5": 0.3333,
                "takes_p6_9": 20,
                "seen_p6_9": 60,
                "tws_p6_9": 0.3333,
                "takes_p10_14": 0,
                "seen_p10_14": 0,
                "tws_p10_14": None,
                "n_opened": 220,
                "n_wheeled": 88,
                "wheel_prob": 0.4,
                "formats": {"bo1": {"value_pp": 1.0, "se_pp": 0.25, "exposure": 5000.0, "expected_pp": 0.8, "resid_pp": 0.2, "z": 0.8, "pick_flag": ""}},
            }
        ],
    }
    cpath = DS.cache_path(sc)
    cpath.write_text(json.dumps(old_cache), encoding="utf-8")

    # 1) Without pick files: old v2 cache keeps working, no error, no comeback numbers
    got_old = DS.draft_stats(sc, "bo1")
    assert got_old["available"] is True
    assert got_old["version"] == 2
    assert len(got_old["cards"]) == 1
    assert got_old["cards"][0].get("comeback") is None
    assert LP.comeback_prob(got_old["cards"][0].get("comeback"), 14, 1, event_name="PremierDraft_TST") is None

    # 2) Add local pick files: old v2 cache is automatically rebuilt to v3 with `comeback`
    rows = [(0, "Alpha", {"Alpha": 1})] * 210 + [(8, "Alpha", {"Alpha": 1})] * 63
    p1 = _write_pick_csv_gz(tmp_path / "raw" / "draft_data_public.TST.PremierDraft.csv.gz", ["Alpha"], rows)
    _register_pick_files(sc, [p1])
    DS.forget(sc)

    got_new = DS.draft_stats(sc, "bo1")
    assert got_new["available"] is True
    assert got_new["version"] == 3
    assert got_new["cards"][0]["comeback"] == [0.3, None, None, None, None, None]
    on_disk = json.loads(cpath.read_text(encoding="utf-8"))
    assert on_disk["version"] == 3
    assert on_disk["cards"][0]["comeback"] == [0.3, None, None, None, None, None]


# ---------------------------------------------------------------------------------------------
# BB1: rank_pack_from_rows byte-for-byte parity, close_calls, comeback helpers
# ---------------------------------------------------------------------------------------------

def test_rank_pack_from_rows_preserves_order_and_legacy_fields_byte_for_byte():
    rows = [
        {"card_id": 1, "name": "White Bomb", "colors": "W", "mana_value": 4.0, "rarity": "rare",
         "is_land": False, "is_basic": False, "beta": 0.14, "se": 0.02, "exposure": 5000.0},
        {"card_id": 2, "name": "Blue Filler", "colors": "U", "mana_value": 3.0, "rarity": "common",
         "is_land": False, "is_basic": False, "beta": 0.01, "se": 0.01, "exposure": 8000.0},
        {"card_id": 3, "name": "Red Strong", "colors": "R", "mana_value": 2.0, "rarity": "uncommon",
         "is_land": False, "is_basic": False, "beta": 0.11, "se": 0.015, "exposure": 6000.0},
        {"card_id": 4, "name": "Dual Land", "colors": "", "mana_value": 0.0, "rarity": "common",
         "is_land": True, "is_basic": False, "produces": "WU", "beta": 0.05, "se": 0.01, "exposure": 7000.0},
    ]
    picked = [1, 1, 2, 2, 1, 2]
    pack = [1, 2, 3, 4, "Missing Card"]

    for mode in ("color_penalty", "color_fit", "value"):
        res = LP.rank_pack_from_rows(
            "TST", rows, pack, picked, sort=mode, land_shift_pp=-1.2, floor_pp=-1.5, help_pp={1: 0.35, 2: -0.1, 3: 0.2}
        )
        # Verify new additive keys exist and match unrounded math
        for c in res["cards"]:
            assert "se_exact_pp" in c
            assert "score_exact_pp" in c
            if c["known"]:
                assert round(c["se_exact_pp"], 2) == c["se_pp"]
                if mode == "color_penalty":
                    assert round(c["score_exact_pp"], 2) == c["rank_value_pp"]
                else:
                    assert c["score_exact_pp"] is None
            else:
                assert c["se_exact_pp"] is None
                assert c["score_exact_pp"] is None

        # Strip ONLY the two new additive keys and verify legacy output matches exact expected structure
        stripped = [
            {k: v for k, v in c.items() if k not in ("se_exact_pp", "score_exact_pp")}
            for c in res["cards"]
        ]
        assert [c["rank"] for c in stripped] == [1, 2, 3, 4, 5]
        if mode == "color_penalty":
            assert [c["name"] for c in stripped] == ["White Bomb", "Red Strong", "Blue Filler", "Dual Land", "Missing Card"]
            assert stripped[0]["value_pp"] == round(0.14 * LP.PP_SCALE, 2)
            assert stripped[0]["rank_value_pp"] == round(0.14 * LP.PP_SCALE + 0.35, 2)
        elif mode == "color_fit":
            assert [c["name"] for c in stripped] == ["White Bomb", "Blue Filler", "Dual Land", "Red Strong", "Missing Card"]
        else:
            assert [c["name"] for c in stripped] == ["White Bomb", "Red Strong", "Blue Filler", "Dual Land", "Missing Card"]


def test_close_calls_none_two_many_missing_se_unrounded_and_other_orders():
    def _mk_row(cid: int, name: str, beta: float | None, se: float | None) -> dict:
        return {
            "card_id": cid, "name": name, "colors": "W", "mana_value": 2.0, "rarity": "common",
            "is_land": False, "is_basic": False, "beta": beta, "se": se, "exposure": 5000.0,
        }

    # 1) Clearly ahead -> empty
    r_clear = LP.rank_pack_from_rows("TST", [_mk_row(1, "A", 0.12, 0.01), _mk_row(2, "B", 0.04, 0.01)], [1, 2], [], sort="color_penalty")
    assert LP.close_calls(r_clear) == []
    assert LP.close_call_message(LP.close_calls(r_clear)) == ""

    # 2) Two cards close (z < 1)
    r_two = LP.rank_pack_from_rows("TST", [_mk_row(1, "A", 0.10, 0.02), _mk_row(2, "B", 0.085, 0.02), _mk_row(3, "C", 0.01, 0.01)], [1, 2, 3], [], sort="color_penalty")
    cc2 = LP.close_calls(r_two)
    assert [c["name"] for c in cc2] == ["A", "B"]
    assert LP.close_call_message(cc2, r_two["cards"]) == "Close call: the first 2 cards are too close to separate, so the safest score comes first. Choose what your deck needs."

    # 3) Many (> 5) cards close -> says "the first cards"
    many_rows = [_mk_row(i, f"Card{i}", 0.10 - 0.002 * i, 0.03) for i in range(1, 8)]
    r_many = LP.rank_pack_from_rows("TST", many_rows, list(range(1, 8)), [], sort="color_penalty")
    cc_many = LP.close_calls(r_many)
    assert len(cc_many) == 7
    assert LP.close_call_message(cc_many, r_many["cards"]) == "Close call: the first cards are too close to separate, so the safest score comes first. Choose what your deck needs."

    # 4) Missing SE or missing value left out (first card missing SE -> []; middle card missing SE -> skipped)
    r_mid_nose = LP.rank_pack_from_rows(
        "TST",
        [_mk_row(1, "Top", 0.10, 0.02), _mk_row(2, "NoSE", 0.095, None), _mk_row(3, "Close3", 0.09, 0.02), _mk_row(4, "NoVal", None, 0.02)],
        [1, 2, 3, 4], [], sort="color_penalty",
    )
    cc_mid = LP.close_calls(r_mid_nose)
    assert [c["name"] for c in cc_mid] == ["Top", "Close3"]
    assert LP.close_call_message(cc_mid, r_mid_nose["cards"]) == "Close call: 2 marked cards are too close to separate, so the safest score comes first. Choose what your deck needs."

    r_top_nose = LP.rank_pack_from_rows("TST", [_mk_row(1, "Top", 0.10, None), _mk_row(2, "Close", 0.099, 0.02)], [1, 2], [], sort="color_penalty")
    assert LP.close_calls(r_top_nose) == []

    # 5) Unrounded precision boundary: exact score diff = 0.0999, exact SEs = (0.0707, 0.0707) -> hypot = 0.0999849 -> z = 0.99915 < 1,
    #    whereas rounded (0.10 / hypot(0.07, 0.07) = 1.0102 >= 1) would have disagreed!
    c1 = {"rank": 1, "name": "X", "value_pp": 1.00, "rank_value_pp": 1.00, "score_exact_pp": 1.0049, "se_pp": 0.07, "se_exact_pp": 0.0707}
    c2 = {"rank": 2, "name": "Y", "value_pp": 0.90, "rank_value_pp": 0.90, "score_exact_pp": 0.9050, "se_pp": 0.07, "se_exact_pp": 0.0707}
    assert abs(c1["score_exact_pp"] - c2["score_exact_pp"]) / math.hypot(c1["se_exact_pp"], c2["se_exact_pp"]) < 1.0
    assert abs(c1["rank_value_pp"] - c2["rank_value_pp"]) / math.hypot(c1["se_pp"], c2["se_pp"]) >= 1.0
    assert [c["name"] for c in LP.close_calls({"sort": "color_penalty", "cards": [c1, c2]})] == ["X", "Y"]

    # Exact z == 1.0 is NOT < 1
    c_eq1 = {"rank": 1, "name": "E1", "value_pp": 2.0, "score_exact_pp": 2.0, "se_exact_pp": 0.6}
    c_eq2 = {"rank": 2, "name": "E2", "value_pp": 1.0, "score_exact_pp": 1.0, "se_exact_pp": 0.8}
    assert LP.close_calls({"sort": "color_penalty", "cards": [c_eq1, c_eq2]}) == []

    # 6) Other orders return []
    for other in ("color_fit", "value", "winrate"):
        r_other = LP.rank_pack_from_rows("TST", [_mk_row(1, "A", 0.10, 0.02), _mk_row(2, "B", 0.095, 0.02)], [1, 2], [], sort="value" if other == "winrate" else other)
        r_other["sort"] = other
        assert LP.close_calls(r_other) == []


def test_comeback_helpers_and_formatting():
    cb = [0.65, 0.42, 0.25, 0.12, 0.004, 0.996]
    # Eligible picks 1..6 of a 14-card pack
    for pk in range(1, 7):
        ps = 15 - pk
        assert LP.comeback_eligible(ps, pk, event_name="PremierDraft_TST_20260625", kind="human") is True
        assert LP.comeback_prob(cb, ps, pk, event_name="PremierDraft_TST_20260625", kind="human") == cb[pk - 1]
    assert LP.comeback_prob(cb, 12, 3, event_name="TradDraft_TST_20260625", kind="human") == 0.25

    # Ineligible cases: picks 7+, non-14-card start, Pick Two, Quick/bot Draft, unknown pick
    assert LP.comeback_prob(cb, 8, 7, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 6, 9, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 15, 1, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 12, 4, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 13, 1, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 14, 1, event_name="PickTwoDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 14, 1, event_name="PickTwoTradDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 14, 1, event_name="QuickDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 14, 1, event_name="PremierDraft_TST_20260625", kind="bot") is None
    assert LP.comeback_prob(cb, 14, 0, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(cb, 14, None, event_name="PremierDraft_TST_20260625", kind="human") is None
    assert LP.comeback_prob(None, 14, 1, event_name="PremierDraft_TST_20260625", kind="human") is None

    # Exact formatting including <1% and >99%
    assert LP.format_comeback(0.65) == (
        "Comes back: 65%",
        "In 17Lands drafts, 65% of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )
    assert LP.format_comeback(0.004) == (
        "Comes back: under 1%",
        "In 17Lands drafts, under 1% of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )
    assert LP.format_comeback(0.0) == (
        "Comes back: under 1%",
        "In 17Lands drafts, under 1% of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )
    assert LP.format_comeback(0.996) == (
        "Comes back: over 99%",
        "In 17Lands drafts, over 99% of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )
    assert LP.format_comeback(1.0) == (
        "Comes back: over 99%",
        "In 17Lands drafts, over 99% of the packs with this card at this pick still had it when they came back, 8 picks later.",
    )
    assert LP.format_comeback(0.01)[0] == "Comes back: 1%"
    assert LP.format_comeback(0.99)[0] == "Comes back: 99%"
    assert LP.format_comeback(None) == ("", "")


# ---------------------------------------------------------------------------------------------
# BB2: GUI tests (Pick list Wheel % hint, LivePickPanel close calls + async comeback + layout)
# ---------------------------------------------------------------------------------------------

def test_draft_tab_wheel_hint_states_seen_at_packs_first_pick(qapp):
    tab = DraftTab(fake_api)
    tab.panel.set_selection("TST", "bo1", load_now=True)
    _wait(lambda: not tab.panel.task.running and tab.panel.model.rowCount() > 0, what="draft tab load")

    hdr_tip = str(tab.panel.model.headerData(COL_WHEEL, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole) or "")
    assert "seen at a pack's first pick" in hdr_tip.lower()
    cell_tip = str(tab.panel.model.data(tab.panel.model.index(0, COL_WHEEL), Qt.ItemDataRole.ToolTipRole) or "")
    assert "seen at a pack's first pick" in cell_tip.lower()
    tab.wait(3000)
    tab.close()


class _ControlledLiveApi:
    """Thin fake API wrapper around `fake_api` with controllable pack state, ranking, and gated `draft_stats`."""

    def __init__(self, *, pack_state: dict, stats_gate: threading.Event | None = None, stats_override=None, close_pack: bool = True):
        self.pack_state = pack_state
        self.stats_gate = stats_gate
        self.stats_override = stats_override
        self.close_pack = close_pack
        self.stats_calls = 0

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

    def rank_draft_pack(self, set_code: str, pack, picked=None, fmt: str = "bo1", sort: str = "value"):
        res = fake_api.rank_draft_pack(set_code, pack, picked, fmt=fmt, sort=sort)
        if self.close_pack and res["sort"] == "color_penalty" and len(res.get("cards") or []) >= 4:
            # Make the top 3 cards unambiguously close (z < 1) and card 4 clearly behind (z > 3) without changing rank order
            cards = res["cards"]
            base = float(cards[0].get("score_exact_pp") or cards[0].get("rank_value_pp") or 2.0)
            for idx, (delta, se) in enumerate([(0.0, 0.55), (-0.18, 0.55), (-0.36, 0.55), (-2.80, 0.30)]):
                sc_val = base + delta
                cards[idx]["score_exact_pp"] = sc_val
                cards[idx]["rank_value_pp"] = round(sc_val, 2)
                cards[idx]["se_exact_pp"] = se
                cards[idx]["se_pp"] = round(se, 2)
        elif not self.close_pack and res["sort"] == "color_penalty" and len(res.get("cards") or []) >= 2:
            cards = res["cards"]
            base = float(cards[0].get("score_exact_pp") or cards[0].get("rank_value_pp") or 3.0)
            cards[0]["score_exact_pp"] = base + 3.0
            cards[0]["rank_value_pp"] = round(base + 3.0, 2)
            cards[0]["se_exact_pp"] = 0.25
            cards[0]["se_pp"] = 0.25
            for c in cards[1:]:
                if c.get("score_exact_pp") is not None:
                    c["score_exact_pp"] = min(float(c["score_exact_pp"]), base - 1.0)
                    c["rank_value_pp"] = round(c["score_exact_pp"], 2)
                    c["se_exact_pp"] = 0.25
                    c["se_pp"] = 0.25
        return res

    def draft_stats(self, set_code: str, fmt: str = "bo1", refresh: bool = False):
        self.stats_calls += 1
        if self.stats_gate is not None:
            self.stats_gate.wait(timeout=4.0)
        if callable(self.stats_override):
            return self.stats_override(set_code, fmt)
        if self.stats_override is not None:
            return self.stats_override
        return fake_api.draft_stats(set_code, fmt=fmt, refresh=refresh)


def _make_pack_state(*, pick_number: int = 3, pack_size: int = 12, event_name: str = "PremierDraft_TST_20260625", kind: str = "human") -> dict:
    # `pack_size + pick_number - 1 == 14` by default (12 + 3 - 1 == 14)
    base = fake_api.live_draft_state()
    ids = list(base["pack_grp_ids"])
    cards = list(base["pack_cards"])
    while len(ids) < pack_size:
        extra_i = 60 + len(ids)
        ids.append(90000 + extra_i)
        cards.append(fake_api._CARDS[extra_i % len(fake_api._CARDS)]["name"])
    ids = ids[:pack_size]
    cards = cards[:pack_size]
    base["pick_number"] = pick_number
    base["pack_grp_ids"] = ids
    base["pack_cards"] = cards
    base["event_name"] = event_name
    base["kind"] = kind
    return base


def test_live_pick_panel_close_call_only_in_score_order_and_async_comeback(qapp):
    gate = threading.Event()
    api = _ControlledLiveApi(pack_state=_make_pack_state(pick_number=3, pack_size=12), stats_gate=gate, close_pack=True)

    panel = LivePickPanel(api)
    panel.refresh_sets(api.list_sets())
    panel.show()
    panel.read_arena_log(quiet=False)

    # Pictures and close call appear IMMEDIATELY while draft_stats is still blocked on `gate`!
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 12, what="rank done while stats blocked")
    assert panel.stats_task.running, "draft_stats should still be running in the background without holding up the pack"
    order_before = [t.card["name"] for t in panel.grid.tiles]
    assert all("Comes back:" not in t.text() for t in panel.grid.tiles)

    # Close-call banner + mark + hover text + details text
    assert panel.close_call_label.isVisible() is True
    assert panel.close_call_label.text() == "Close call: the first 3 cards are too close to separate, so the safest score comes first. Choose what your deck needs."
    assert [t.border_tone for t in panel.grid.tiles[:4]] == ["warn", "warn", "warn", ""]
    assert CLOSE_CALL_CARD_NOTE in panel.grid.tiles[0].toolTip()
    assert CLOSE_CALL_CARD_NOTE in panel.grid.tiles[2].toolTip()
    assert CLOSE_CALL_CARD_NOTE not in panel.grid.tiles[3].toolTip()
    assert "Close call:" in panel.details.text()

    # Unblock background draft_stats: comeback lines appear, order stays 100% IDENTICAL!
    gate.set()
    _wait(lambda: not panel.stats_task.running and any("Comes back:" in t.text() for t in panel.grid.tiles), what="comeback lines arrived")
    assert [t.card["name"] for t in panel.grid.tiles] == order_before
    assert any("Comes back:" in t.text() for t in panel.grid.tiles)
    first_tip = panel.grid.tiles[0].toolTip()
    assert "In 17Lands drafts," in first_tip and "still had it when they came back, 8 picks later." in first_tip
    assert "still had it when they came back, 8 picks later." in panel.details.text()
    pick3_tile_h = panel.grid.tiles[0].sizeHint().height()

    # Switching to Plain value or Win rate hides close call banner and card marks (comeback stays since pack is still pick 3)
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("value"))
    _wait(lambda: not panel.rank_task.running and not panel.close_call_label.isVisible(), what="plain value hides close call")
    assert all(t.border_tone == "" for t in panel.grid.tiles)
    assert all(CLOSE_CALL_CARD_NOTE not in t.toolTip() for t in panel.grid.tiles)

    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("winrate"))
    _wait(lambda: not panel.rank_task.running and panel._ordered_by_rate(), what="winrate hides close call")
    assert not panel.close_call_label.isVisible()
    assert all(t.border_tone == "" for t in panel.grid.tiles)

    # Pick 7+ (8 cards left): NO comeback line, ZERO extra tile height!
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("color_penalty"))
    api.pack_state = _make_pack_state(pick_number=7, pack_size=8)
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 8, what="pick 7 loaded")
    assert all("Comes back:" not in t.text() for t in panel.grid.tiles)
    assert panel.grid.tiles[0].sizeHint().height() < pick3_tile_h

    # Clearly ahead pack -> close_call_label hidden
    api.close_pack = False
    api.pack_state = _make_pack_state(pick_number=4, pack_size=11)
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 11, what="clear pack loaded")
    assert not panel.close_call_label.isVisible()
    assert all(t.border_tone == "" for t in panel.grid.tiles)

    panel.wait(3000)
    panel.close()


def test_live_pick_panel_drops_late_comeback_and_hides_for_quick_picktwo_manual_and_no_pick_data(qapp):
    gate = threading.Event()
    api = _ControlledLiveApi(pack_state=_make_pack_state(pick_number=2, pack_size=13), stats_gate=gate, close_pack=False)
    panel = LivePickPanel(api)
    panel.refresh_sets(api.list_sets())

    # 1) Start pick 2 (stats blocked on gate), then move to pick 8 BEFORE stats finish -> late result dropped!
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 13, what="pick 2 ranked")
    assert panel.stats_task.running

    api.pack_state = _make_pack_state(pick_number=8, pack_size=7)
    panel.read_arena_log(quiet=False)
    _wait(lambda: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == 7, what="pick 8 ranked")

    gate.set()
    _wait(lambda: not panel.stats_task.running, what="late stats finished")
    for _ in range(3):
        QApplication.processEvents()
    assert len(panel.grid.tiles) == 7
    assert all("Comes back:" not in t.text() for t in panel.grid.tiles)

    # 2) Quick Draft, Pick Two, 15-card start, manual paste -> never show comeback and never fetch stats
    before_calls = api.stats_calls
    for st in (
        _make_pack_state(pick_number=1, pack_size=14, event_name="QuickDraft_TST_20260625", kind="bot"),
        _make_pack_state(pick_number=1, pack_size=14, event_name="PickTwoDraft_TST_20260625", kind="human"),
        _make_pack_state(pick_number=1, pack_size=15, event_name="PremierDraft_TST_20260625", kind="human"),
    ):
        api.pack_state = st
        panel.read_arena_log(quiet=False)
        _wait(lambda s=st: not panel.log_task.running and not panel.rank_task.running and len(panel.grid.tiles) == len(s["pack_cards"]), what=st["event_name"])
        assert all("Comes back:" not in t.text() for t in panel.grid.tiles)
    assert api.stats_calls == before_calls

    panel.manual_pack_edit.setPlainText("\n".join(api.pack_state["pack_cards"][:5]))
    panel.rank_manual_pack()
    _wait(lambda: not panel.rank_task.running and len(panel.grid.tiles) == 5, what="manual pack")
    assert all("Comes back:" not in t.text() for t in panel.grid.tiles)
    assert api.stats_calls == before_calls

    # 3) No pick data (available=False) -> no comeback, no error
    api_nodata = _ControlledLiveApi(
        pack_state=_make_pack_state(pick_number=1, pack_size=14),
        stats_override={"available": False, "reason": "No PremierDraft pick data.", "cards": []},
        close_pack=False,
    )
    panel2 = LivePickPanel(api_nodata)
    panel2.refresh_sets(api_nodata.list_sets())
    panel2.read_arena_log(quiet=False)
    _wait(lambda: not panel2.log_task.running and not panel2.rank_task.running and not panel2.stats_task.running and len(panel2.grid.tiles) == 14, what="nodata pack")
    assert all("Comes back:" not in t.text() for t in panel2.grid.tiles)

    panel.wait(3000)
    panel2.wait(3000)
    panel.close()
    panel2.close()


def test_live_pick_dialog_theme_parity_and_1024x700_clipping_1x_and_125x(qapp):
    """Fits 1024x700 with 0 clipping findings in Day and Night at 1.0x and 1.25x font scale, with theme-switch parity."""
    api = _ControlledLiveApi(pack_state=_make_pack_state(pick_number=3, pack_size=12), close_pack=True)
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
                and dlg.panel.close_call_label.isVisible()
                and any("Comes back:" in t.text() for t in dlg.panel.grid.tiles),
                what=f"live pick dialog loaded ({scale}x)",
            )
            for _ in range(4):
                QApplication.processEvents()
                time.sleep(0.01)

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
                    and dlg2.panel.close_call_label.isVisible()
                    and any("Comes back:" in t.text() for t in dlg2.panel.grid.tiles),
                    what="live pick dialog opened in dark",
                )
                for _ in range(5):
                    QApplication.processEvents()
                    time.sleep(0.01)
                img_op = dlg2.grab().toImage()
                assert img_sw.size() == img_op.size()
                assert img_sw == img_op, "LivePickHelperDialog switched to Night differs from opened in Night"
                dlg2.close()

            dlg.close()
            QApplication.processEvents()
    finally:
        qapp.setFont(orig_font)
        W.apply_theme(qapp, "light")
