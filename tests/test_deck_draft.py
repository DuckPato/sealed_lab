"""Tests for Task AA: 'Show draft' in Deck Search (backend, Pick Two, Combined, cache, GUI, cancel, late drop, Day/Night)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import threading
import time
from pathlib import Path

import polars as pl
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from sealed_lab import api, config, deck_draft, live_pick
from sealed_lab.ingest import detect, registry
from sealed_lab.types import Cancelled


# --------------------------------------------------------------------------- helpers: synthetic TST home & pick files

_CARDS = [
    (1, "Dawn Knight", "W", 2.0, "common", False, False, "", 0.12),
    (2, "Ember Bolt", "R", 1.0, "common", False, False, "", 0.16),
    (3, "Tide Ghoul", "U", 3.0, "uncommon", False, False, "", 0.08),
    (4, "Iron Golem", "", 4.0, "uncommon", False, False, "", 0.04),
    (5, "Wear // Tear", "WR", 2.0, "uncommon", False, False, "", 0.14),
    (6, "Forest Stalker", "G", 3.0, "common", False, False, "", 0.06),
    (7, "Shadow Imp", "B", 2.0, "common", False, False, "", -0.02),
    (8, "Scoured Crossroads", "", 0.0, "common", True, False, "WUR", 0.05),
    (9, "Plains", "W", 0.0, "basic", True, True, "W", 0.0),
]


def _setup_tst_model(home: Path, formats: tuple[str, ...] = ("bo1", "bo3", "dbo1", "dbo3")) -> None:
    mdir = home / "sets" / "TST" / "model"
    mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, name, cols, mv, rar, is_land, is_basic, prod, beta in _CARDS:
        d = {
            "card_id": cid,
            "name": name,
            "colors": cols,
            "mana_value": mv,
            "rarity": rar,
            "is_land": is_land,
            "is_basic": is_basic,
            "produces": prod,
        }
        for f in formats:
            d[f"beta_{f}"] = beta if f != "dbo3" else beta + 0.01
            d[f"se_{f}"] = 0.01
            d[f"exposure_{f}"] = 5000.0
        rows.append(d)
    pl.DataFrame(rows).write_parquet(mdir / "cards.parquet")
    (mdir / "meta.json").write_text(
        json.dumps({"set_code": "TST", "formats": list(formats), "built_at": "2026-12-01T12:00:00", "provisional": False}),
        encoding="utf-8",
    )


def _write_pick_file(path: Path, rows: list[dict], card_cols: list[str], *, extra_cols: tuple[str, ...] = ()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = (
        ["draft_id", "pack_number", "pick_number", "pick"]
        + list(extra_cols)
        + ["rank", "event_match_wins", "event_match_losses", "user_game_win_rate_bucket"]
        + [f"pack_card_{c}" for c in card_cols]
    )
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {c: "" for c in cols}
            out.update({k: v for k, v in r.items() if k in out})
            for c in card_cols:
                out[f"pack_card_{c}"] = r.get("pack", {}).get(c, 0)
            w.writerow(out)
    return path


@pytest.fixture
def tst_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    deck_draft.forget()
    _setup_tst_model(home)
    yield home
    deck_draft.forget()


# --------------------------------------------------------------------------- AA1 backend tests

def test_one_pick_review_is_byte_for_byte_identical():
    """Additive Pick Two change leaves one-pick `pick_review_from_rows` output byte-for-byte identical."""
    card_rows = [
        dict(
            card_id=cid, name=nm, colors=cols, mana_value=mv, rarity=rar,
            is_land=isl, is_basic=isb, produces=prod, beta=beta, se=0.01, exposure=5000.0,
        )
        for cid, nm, cols, mv, rar, isl, isb, prod, beta in _CARDS
    ]
    picks_plain = [
        {"pack": 1, "pick": 1, "pack_cards": ["Dawn Knight", "Ember Bolt", "Tide Ghoul"], "picked": "Dawn Knight", "time": "t1"},
        {"pack": 1, "pick": 2, "pack_cards": ["Tide Ghoul", "Iron Golem", "Shadow Imp"], "picked": "Tide Ghoul", "time": "t2"},
    ]
    picks_with_single_all = [
        dict(e, picked_all=[e["picked"]]) for e in picks_plain
    ]
    r1 = live_pick.pick_review_from_rows("TST", "dbo1", picks_plain, card_rows)
    r2 = live_pick.pick_review_from_rows("TST", "dbo1", picks_with_single_all, card_rows)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    expected_keys = {
        "pack", "pick", "time", "picked", "picked_name", "picked_value_pp", "best_card", "best_value_pp",
        "value_diff_pp", "rank_in_pack", "pack_size", "color_fit", "color_fit_detail", "top_colors_before",
        "low_data", "provisional", "note",
    }
    for row in r1:
        assert set(row.keys()) == expected_keys
        assert "pick_two" not in row and "pack_ranked" not in row


def test_one_pick_draft_from_registered_file_and_lru_cache(tst_home, tmp_path):
    """Reads 0-based pick rows, metadata, duplicates, split card, unknown card, caches last 20, writes nothing to disk."""
    card_cols = ["Dawn Knight", "Ember Bolt", "Tide Ghoul", "Wear // Tear", "Mystery Preview", "Plains"]
    rows = []
    # Create 21 drafts to exercise the 20-draft in-memory LRU cache
    for i in range(21):
        did = f"draft_{i:02d}"
        rows.append({
            "draft_id": did, "pack_number": 0, "pick_number": 0, "pick": "Dawn Knight",
            "rank": "diamond", "event_match_wins": 7, "event_match_losses": 2, "user_game_win_rate_bucket": 0.58,
            "pack": {"Dawn Knight": 2, "Ember Bolt": 1, "Wear // Tear": 1, "Mystery Preview": 1, "Plains": 1},
        })
        rows.append({
            "draft_id": did, "pack_number": 0, "pick_number": 1, "pick": "Wear // Tear",
            "rank": "diamond", "event_match_wins": 7, "event_match_losses": 2, "user_game_win_rate_bucket": 0.58,
            "pack": {"Wear // Tear": 1, "Tide Ghoul": 1, "Plains": 1},
        })
    pf = _write_pick_file(tmp_path / "data" / "draft_data_public.TST.PremierDraft.csv.gz", rows, card_cols)
    registry.register(detect.detect_file(pf))

    before_files = sorted(str(p.relative_to(tst_home)) for p in tst_home.rglob("*") if p.is_file())

    ok, reason = api.deck_draft_availability("TST", "PremierDraft")
    assert ok and reason == ""

    res = api.deck_draft("TST", "PremierDraft", "draft_00")
    assert res["available"] is True and res["reason"] == ""
    assert res["set_code"] == "TST" and res["values_from"] == "Draft Bo1" and res["values_fmt"] == "dbo1"
    assert res["rank"] == "Diamond" and res["record"] == "7\u20132" and res["win_rate_range"] == "58\u201360%"
    assert res["pick_two"] is False and res["note"] and res["disclaimer"]
    assert len(res["rows"]) == 2
    r0, r1 = res["rows"]
    assert (r0["pack"], r0["pick"]) == (1, 1)
    assert r0["picked_name"] == "Dawn Knight" and r0["best_card"] == "Ember Bolt"
    assert r0["picks"] == ["Dawn Knight"]
    assert r0["pack_cards"].count("Dawn Knight") == 2 and "Mystery Preview" in r0["pack_cards"] and "Plains" in r0["pack_cards"]
    assert r0["n_unknown"] >= 1
    assert any(c["name"] == "Plains" and c["is_basic"] for c in r0["pack_ranked"])
    assert any(c["name"] == "Mystery Preview" and c["value_pp"] is None for c in r0["pack_ranked"])
    assert (r1["pack"], r1["pick"]) == (1, 2) and r1["picked_name"] == "Wear // Tear"

    # Load 20 more drafts -> cache stays capped at 20 and evicts draft_00
    for i in range(1, 21):
        out = api.deck_draft("TST", "PremierDraft", f"draft_{i:02d}")
        assert out["available"] is True
    assert len(deck_draft._CACHE) == deck_draft.MAX_CACHE == 20
    assert not any(k[2] == "draft_00" for k in deck_draft._CACHE)

    # Zero disk writes in APP_HOME
    after_files = sorted(str(p.relative_to(tst_home)) for p in tst_home.rglob("*") if p.is_file())
    assert after_files == before_files


def test_pick_two_draft_compares_against_top_two_and_both_count_for_next_row(tst_home, tmp_path):
    """Pick Two: both picks of a pack belong to one row, compared against top 2, and both feed picked_so_far."""
    card_cols = ["Dawn Knight", "Ember Bolt", "Tide Ghoul", "Iron Golem", "Forest Stalker", "Shadow Imp"]
    rows = [
        {
            "draft_id": "p2_run", "pack_number": 0, "pick_number": 0,
            "pick": "Dawn Knight", "pick_2": "Ember Bolt",
            "rank": "Platinum", "event_match_wins": 4, "event_match_losses": 1, "user_game_win_rate_bucket": 0.60,
            "pack": {"Dawn Knight": 1, "Ember Bolt": 1, "Tide Ghoul": 1, "Iron Golem": 1, "Forest Stalker": 1},
        },
        {
            "draft_id": "p2_run", "pack_number": 0, "pick_number": 1,
            "pick": "Forest Stalker", "pick_2": "Shadow Imp",
            "rank": "Platinum", "event_match_wins": 4, "event_match_losses": 1, "user_game_win_rate_bucket": 0.60,
            "pack": {"Tide Ghoul": 1, "Iron Golem": 1, "Forest Stalker": 1, "Shadow Imp": 1},
        },
    ]
    pf = _write_pick_file(
        tmp_path / "data" / "draft_data_public.TST.PickTwoDraft.csv.gz",
        rows, card_cols, extra_cols=("pick_2",),
    )
    registry.register(detect.detect_file(pf))

    res = api.deck_draft("TST", "PickTwoDraft", "p2_run")
    assert res["available"] is True and res["pick_two"] is True
    assert len(res["rows"]) == 2
    r0, r1 = res["rows"]
    assert r0["pick_two"] is True
    assert r0["picked_names"] == ["Dawn Knight", "Ember Bolt"]
    assert r0["picks"] == ["Dawn Knight", "Ember Bolt"]
    assert set(r0["best_cards"]) == {"Ember Bolt", "Dawn Knight"}
    assert r0["value_diff_pp"] == 0.0
    assert sorted(r0["ranks_in_pack"]) == [1, 2]
    # Both W (Dawn Knight) and R (Ember Bolt) counted as picked for row 2!
    assert set(r1["top_colors_before"]) == {"W", "R"}
    assert r1["value_diff_pp"] is not None and r1["value_diff_pp"] < 0


def test_combined_file_handles_contender_draft_and_trad_uses_dbo3(tst_home, tmp_path):
    """PremierDraftCombined registered under PremierDraft serves ContenderDraft; plain PremierDraft does not; TradDraft uses dbo3."""
    card_cols = ["Dawn Knight", "Ember Bolt", "Tide Ghoul"]
    plain_pf = _write_pick_file(
        tmp_path / "plain" / "draft_data_public.TST.PremierDraft.csv.gz",
        [{"draft_id": "pd_1", "pack_number": 0, "pick_number": 0, "pick": "Dawn Knight",
          "pack": {"Dawn Knight": 1, "Ember Bolt": 1}}],
        card_cols,
    )
    registry.register(detect.detect_file(plain_pf))
    ok_c, reason_c = api.deck_draft_availability("TST", "ContenderDraft")
    assert not ok_c and "Sets tab" in reason_c

    # Replace with PremierDraftCombined
    time.sleep(0.02)
    comb_pf = _write_pick_file(
        tmp_path / "comb" / "draft_data_public.TST.PremierDraftCombined.csv.gz",
        [
            {"draft_id": "cont_1", "pack_number": 0, "pick_number": 0, "pick": "Ember Bolt",
             "event_type": "ContenderDraft", "rank": "Mythic", "event_match_wins": 7, "event_match_losses": 0,
             "user_game_win_rate_bucket": 0.64, "pack": {"Dawn Knight": 1, "Ember Bolt": 1, "Tide Ghoul": 1}},
        ],
        card_cols, extra_cols=("event_type",),
    )
    registry.register(detect.detect_file(comb_pf))
    ok_c2, _ = api.deck_draft_availability("TST", "ContenderDraft")
    assert ok_c2 is True
    res_c = api.deck_draft("TST", "ContenderDraft", "cont_1")
    assert res_c["available"] is True and res_c["values_fmt"] == "dbo1" and res_c["rows"][0]["picked_name"] == "Ember Bolt"

    # TradDraft pick file uses dbo3
    trad_pf = _write_pick_file(
        tmp_path / "comb" / "draft_data_public.TST.TradDraft.csv.gz",
        [{"draft_id": "td_1", "pack_number": 0, "pick_number": 0, "pick": "Dawn Knight",
          "pack": {"Dawn Knight": 1, "Ember Bolt": 1}}],
        card_cols,
    )
    registry.register(detect.detect_file(trad_pf))
    res_t = api.deck_draft("TST", "TradDraft", "td_1")
    assert res_t["available"] is True and res_t["values_fmt"] == "dbo3" and res_t["values_from"] == "Draft Bo3"

    # Bo3-only set (e.g. themed Bo1 Sealed left out, no draft models) falls back to Sealed Bo3 honestly
    _setup_tst_model(tst_home, formats=("bo3",))
    deck_draft.forget("TST")
    res_bo3_only = api.deck_draft("TST", "PremierDraft", "cont_1")
    assert res_bo3_only["available"] is True and res_bo3_only["values_fmt"] == "bo3"
    assert "no Bo1 model" in res_bo3_only["values_from"]


def test_unavailable_reasons_sealed_missing_unknown_and_cancel(tst_home, tmp_path):
    """Sealed run, missing pick file, unknown draft_id, and cancel flag all behave cleanly."""
    for sev in ("Sealed", "TradSealed", "ArenaDirect_Sealed"):
        ok, reason = api.deck_draft_availability("TST", sev)
        assert not ok and "Sealed" in reason
        res = api.deck_draft("TST", sev, "any_id")
        assert res["available"] is False and "Sealed" in res["reason"]

    ok_m, reason_m = api.deck_draft_availability("TST", "PremierDraft")
    assert not ok_m and "Sets tab" in reason_m
    res_m = api.deck_draft("TST", "PremierDraft", "any_id")
    assert res_m["available"] is False and "Sets tab" in res_m["reason"]

    pf = _write_pick_file(
        tmp_path / "data" / "draft_data_public.TST.PremierDraft.csv.gz",
        [{"draft_id": "known_id", "pack_number": 0, "pick_number": 0, "pick": "Dawn Knight",
          "pack": {"Dawn Knight": 1, "Ember Bolt": 1}}],
        ["Dawn Knight", "Ember Bolt"],
    )
    registry.register(detect.detect_file(pf))

    res_u = api.deck_draft("TST", "PremierDraft", "does_not_exist")
    assert res_u["available"] is False and "not found" in res_u["reason"].lower()

    ev_cancel = threading.Event()
    ev_cancel.set()
    with pytest.raises(Cancelled):
        api.deck_draft("TST", "PremierDraft", "known_id", cancel=ev_cancel)


# --------------------------------------------------------------------------- AA2 GUI tests

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import clipcheck, fake_api, widgets as W  # noqa: E402
from sealed_lab.gui.deck_draft_dialog import DeckDraftDialog  # noqa: E402
from sealed_lab.gui.deck_search_tab import DeckSearchTab  # noqa: E402


@pytest.fixture
def qapp(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    app = QApplication.instance() or QApplication([])
    W.apply_theme(app, "light")
    fake_api.reset()
    W.new_settings().clear()
    yield app
    W.apply_theme(app, "light")
    fake_api.reset()


def _wait(pred, timeout: float = 10.0, what: str = "condition") -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def test_deck_search_show_draft_button_states_and_viewer_flow(qapp):
    """Show draft button enables only for drafted runs with pick file; viewer shows picks, pack pictures, Up/Down, and Pick Two."""
    tab = DeckSearchTab(fake_api)
    tab.resize(1200, 760)
    tab.show()
    try:
        tab.refresh_sets(fake_api.list_sets())
        _wait(lambda: tab._meta_ok() and not tab.task.running, what="meta")
        tab.request_search("new")
        _wait(lambda: bool(tab.results) and not tab.task.running, what="search results")

        # Find a PremierDraft run, a Sealed run, and a TradDraft run (no pick file on TST)
        pd_idx = next((i for i, r in enumerate(tab.results) if r["event"] == "PremierDraft"), None)
        sd_idx = next((i for i, r in enumerate(tab.results) if r["event"] in ("Sealed", "TradSealed")), None)
        td_idx = next((i for i, r in enumerate(tab.results) if r["event"] == "TradDraft"), None)
        assert pd_idx is not None and sd_idx is not None

        # Sealed -> disabled with Sealed reason tooltip
        tab.tree.setCurrentItem(tab.tree.topLevelItem(sd_idx))
        QApplication.processEvents()
        assert not tab.show_draft_btn.isEnabled()
        assert "Sealed" in tab.show_draft_btn.toolTip()

        # TradDraft (no pick file registered in fake_api) -> disabled with Sets tab hint
        if td_idx is not None:
            tab.tree.setCurrentItem(tab.tree.topLevelItem(td_idx))
            QApplication.processEvents()
            assert not tab.show_draft_btn.isEnabled()
            assert "Sets tab" in tab.show_draft_btn.toolTip()

        # PremierDraft -> enabled; clicking opens DeckDraftDialog
        tab.tree.setCurrentItem(tab.tree.topLevelItem(pd_idx))
        QApplication.processEvents()
        assert tab.show_draft_btn.isEnabled()
        tab.show_draft_btn.click()

        dlg = tab.draft_dialog
        assert dlg is not None and dlg.isVisible()
        _wait(lambda: not dlg.task.running and dlg.picks_table.rowCount() > 0, what="draft loaded")
        assert dlg.picks_table.rowCount() == 42
        assert dlg.record_badge.isVisibleTo(dlg) and dlg.rank_label.isVisibleTo(dlg) and dlg.wr_label.isVisibleTo(dlg)
        assert "other players" in dlg.disclaimer_label.text().lower()
        assert "not proof" in dlg.disclaimer_label.text().lower()
        assert not dlg.busy_strip.bar.isVisibleTo(dlg)

        # Pack pictures show both taken card and Live pick's choice named in words
        tiles = dlg.pack_grid.tiles
        assert len(tiles) >= 14
        tile_texts = [t.text() for t in tiles]
        assert any("Taken" in txt for txt in tile_texts)
        assert any("Live" in txt for txt in tile_texts)
        assert "Taken by player:" in dlg.pack_summary.text()

        # Up/Down moves through picks and updates pack grid
        first_head = dlg.pack_head.text()
        dlg.pack_grid.setFocus()
        ev_down = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(ev_down)
        QApplication.processEvents()
        assert dlg.selected_row_index() == 1 and dlg.pack_head.text() != first_head
        assert "P1p2" in dlg.pack_head.text()
        # Pick 2 includes unknown "Mystery Preview Card"
        assert any("Mystery Preview Card" == t.card.get("name") for t in dlg.pack_grid.tiles)

        ev_up = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(ev_up)
        QApplication.processEvents()
        assert dlg.selected_row_index() == 0
    finally:
        tab.wait(3000)
        tab.close()
        QApplication.processEvents()


def test_dialog_late_result_dropped_cancel_and_close_cancels(qapp, monkeypatch):
    """Late result for an earlier deck is dropped; Cancel stops loading; closing cancels."""
    dlg = DeckDraftDialog(fake_api)
    dlg.show()
    try:
        # 1. Late result dropped: invoke _on_result directly with stale req_id after starting a newer load
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-001")
        _wait(lambda: not dlg.task.running and dlg.picks_table.rowCount() == 42, what="first load")
        cur_id = dlg._req_id
        stale_rev = fake_api.deck_draft("TST", "PremierDraft", "PremierDraft-002")
        dlg._on_result({"req_id": cur_id - 1, "review": stale_rev})
        assert dlg._review["draft_id"] == "PremierDraft-001"

        # 2. Rapid switch while first request is still running: second request wins
        fake_api.fake_deck_draft_delay = 0.15
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-001")
        QApplication.processEvents()
        assert dlg.busy_strip.bar.isVisibleTo(dlg) and dlg.busy_strip.cancel_btn.isVisibleTo(dlg)
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-002")
        _wait(lambda: not dlg.task.running and dlg._pending_req is None and dlg._review is not None, timeout=10.0, what="second wins")
        assert dlg._review["draft_id"] == "PremierDraft-002"

        # 3. Cancel button stops an in-flight load
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-003")
        QApplication.processEvents()
        assert dlg.task.running
        dlg.busy_strip.cancel_btn.click()
        _wait(lambda: not dlg.task.running, what="cancelled")
        assert not dlg.busy_strip.bar.isVisibleTo(dlg)
        assert dlg.empty_label.isVisibleTo(dlg) and "Cancelled" in dlg.empty_label.text()

        # 4. Closing while loading cancels cleanly
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-004")
        QApplication.processEvents()
        assert dlg.task.running
        dlg.close()
        _wait(lambda: not dlg.task.running, what="close cancels worker")
        assert not dlg.task.running
    finally:
        fake_api.fake_deck_draft_delay = 0.0
        dlg.wait(3000)
        dlg.close()
        QApplication.processEvents()


@pytest.mark.parametrize("how", ["close", "escape"])
def test_dialog_closing_stops_the_load_and_never_waits_for_it(qapp, how):
    """One file read can't be interrupted: closing (also with Esc) cancels it, returns at once, and the old result never shows up."""
    go, seen = threading.Event(), []

    class SlowApi:
        def __getattr__(self, name):
            return getattr(fake_api, name)

        def deck_draft(self, sc, ev, did, *, cancel=None):
            if did == "PremierDraft-001":
                go.wait(10)
                seen.append(cancel.is_set())
            return fake_api.deck_draft(sc, ev, did)

    dlg = DeckDraftDialog(SlowApi())
    dlg.show()
    try:
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-001")
        QApplication.processEvents()
        t0 = time.monotonic()
        if how == "close":
            dlg.close()
        else:
            dlg.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        assert time.monotonic() - t0 < 1.0
        assert not dlg.isVisible() and dlg.task.running
        assert dlg.task._worker.cancel_event.is_set()
        dlg.show()                                        # reopened for another deck while the old read still runs
        dlg.load_draft("TST", "PremierDraft", "PremierDraft-002")
        go.set()
        _wait(lambda: not dlg.task.running and dlg._review is not None, what="the new deck")
        assert seen == [True] and dlg._review["draft_id"] == "PremierDraft-002"
    finally:
        go.set()
        dlg.wait(3000)
        dlg.close()
        QApplication.processEvents()


def test_dialog_pick_two_gui_marks_both_taken_and_top_two_live_choices(qapp):
    """Pick Two in DeckDraftDialog names both taken cards and top 2 Live pick choices in table and CardGrid."""
    fake_api._files["TST"].append(
        fake_api._fi("/data/draft_data_public.TST.PickTwoDraft.csv.gz", "draft", "TST", "PickTwoDraft", "draft", 40.0)
    )
    dlg = DeckDraftDialog(fake_api)
    dlg.resize(1024, 700)
    dlg.show()
    try:
        dlg.load_draft("TST", "PickTwoDraft", "PickTwoDraft-001")
        _wait(lambda: not dlg.task.running and dlg.picks_table.rowCount() > 0, what="pick two load")
        assert dlg.picks_table.rowCount() == 21
        assert " + " in dlg.picks_table.item(0, 1).text()
        assert " / " in dlg.picks_table.item(0, 2).text()
        assert " + " in dlg.picks_table.item(0, 3).text()
        assert "Live pick top 2:" in dlg.pack_summary.text()
        taken_tiles = [t for t in dlg.pack_grid.tiles if "Taken" in t.text()]
        live_tiles = [t for t in dlg.pack_grid.tiles if "Live" in t.text()]
        assert len(taken_tiles) == 2 and len(live_tiles) == 2
        assert clipcheck.audit(dlg) == []
    finally:
        dlg.wait(3000)
        dlg.close()
        QApplication.processEvents()


def test_dialog_theme_switch_and_1024x700_clipping(qapp):
    """Switching Day -> Night matches opened-in-Night, and 1024x700 has 0 clipping findings in both themes."""
    dlg_sw = DeckDraftDialog(fake_api)
    dlg_sw.resize(1024, 700)
    dlg_sw.show()
    dlg_sw.load_draft("TST", "PremierDraft", "PremierDraft-001")
    _wait(lambda: not dlg_sw.task.running and dlg_sw.picks_table.rowCount() == 42, what="load light")

    # 1024x700 clipping audit in Day
    assert clipcheck.audit(dlg_sw) == []

    # Switch to Night
    W.apply_theme(qapp, "dark")
    for _ in range(5):
        QApplication.processEvents()
        time.sleep(0.01)
    assert clipcheck.audit(dlg_sw) == []
    img_sw = dlg_sw.grab().toImage()

    # Open a fresh dialog directly in Night
    dlg_op = DeckDraftDialog(fake_api)
    dlg_op.resize(1024, 700)
    dlg_op.show()
    dlg_op.load_draft("TST", "PremierDraft", "PremierDraft-001")
    _wait(lambda: not dlg_op.task.running and dlg_op.picks_table.rowCount() == 42, what="load dark")
    for _ in range(5):
        QApplication.processEvents()
        time.sleep(0.01)
    img_op = dlg_op.grab().toImage()

    assert img_sw.size() == img_op.size()
    # Compare pixel equality between switched-to-night and opened-in-night
    assert img_sw == img_op, "Show draft dialog switched to Night differs from opened in Night"

    dlg_sw.close()
    dlg_op.close()
    QApplication.processEvents()
