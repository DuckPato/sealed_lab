"""Tests for Task R: Live pick basic-land exclusion, land color-fit classification (including pick_review), and crash.prev.log."""
from __future__ import annotations

import inspect
import os
import tempfile
import time

import polars as pl
import pytest

from sealed_lab import __main__ as entry
from sealed_lab import config, live_pick


def _wb_card_rows() -> list[dict]:
    """Synthetic card table with W/B spells, various duals/tri-lands/any-color/utility lands, and basics."""
    return [
        # Spells to establish a W/B pool (>= 3 colored picks)
        {"card_id": 1, "name": "White Knight", "colors": "W", "mana_value": 2.0, "rarity": "uncommon", "is_land": False, "is_basic": False, "produces": "", "pip_W": 2, "beta": 0.05, "se": 0.01, "exposure": 4000.0},
        {"card_id": 2, "name": "Black Blade", "colors": "B", "mana_value": 2.0, "rarity": "common", "is_land": False, "is_basic": False, "produces": "", "pip_B": 1, "beta": 0.04, "se": 0.01, "exposure": 4000.0},
        {"card_id": 3, "name": "Orzhov Cleric", "colors": "WB", "mana_value": 3.0, "rarity": "uncommon", "is_land": False, "is_basic": False, "produces": "", "pip_W": 1, "pip_B": 1, "beta": 0.06, "se": 0.01, "exposure": 4000.0},
        # Lands
        {"card_id": 10, "name": "Andoria", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": False, "produces": "UR", "beta": 0.09, "se": 0.01, "exposure": 4000.0},
        {"card_id": 11, "name": "Hallowed Fountain", "colors": "", "mana_value": 0.0, "rarity": "rare", "is_land": True, "is_basic": False, "produces": "WU", "beta": 0.07, "se": 0.01, "exposure": 4000.0},
        {"card_id": 12, "name": "Godless Shrine", "colors": "", "mana_value": 0.0, "rarity": "rare", "is_land": True, "is_basic": False, "produces": "WB", "beta": 0.08, "se": 0.01, "exposure": 4000.0},
        {"card_id": 13, "name": "Arcane Sanctum", "colors": "", "mana_value": 0.0, "rarity": "uncommon", "is_land": True, "is_basic": False, "produces": "WUB", "beta": 0.06, "se": 0.01, "exposure": 4000.0},
        {"card_id": 14, "name": "Frontier Bivouac", "colors": "", "mana_value": 0.0, "rarity": "uncommon", "is_land": True, "is_basic": False, "produces": "URG", "beta": 0.06, "se": 0.01, "exposure": 4000.0},
        {"card_id": 15, "name": "Artificial Anomaly", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": False, "produces": "WUBRG", "beta": 0.05, "se": 0.01, "exposure": 4000.0},
        {"card_id": 16, "name": "Hall of Echoes", "colors": "", "mana_value": 0.0, "rarity": "rare", "is_land": True, "is_basic": False, "produces": "", "beta": 0.05, "se": 0.01, "exposure": 4000.0},
        # Fallback metadata lands (produces missing -> oracle_text / color_identity)
        {"card_id": 17, "name": "Oracle UR Dual", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": False, "produces": "", "oracle_text": "{T}: Add {U} or {R}.", "beta": 0.03, "se": 0.01, "exposure": 4000.0},
        {"card_id": 18, "name": "Oracle Any Land", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": False, "produces": "", "oracle_text": "{T}: Add one mana of any color.", "beta": 0.03, "se": 0.01, "exposure": 4000.0},
        {"card_id": 19, "name": "Identity WR Dual", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": False, "produces": "", "color_identity": "WR", "beta": 0.03, "se": 0.01, "exposure": 4000.0},
        # Basics
        {"card_id": 20, "name": "Plains", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": True, "produces": "W", "beta": 0.20, "se": 0.01, "exposure": 9000.0},
        {"card_id": 21, "name": "Snow-Covered Island", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": True, "produces": "U", "beta": 0.20, "se": 0.01, "exposure": 9000.0},
        {"card_id": 22, "name": "Wastes", "colors": "", "mana_value": 0.0, "rarity": "common", "is_land": True, "is_basic": True, "produces": "", "beta": 0.20, "se": 0.01, "exposure": 9000.0},
    ]


# --------------------------------------------------------------------------- Item 1: Basic lands excluded

def test_rank_pack_excludes_all_basic_lands_and_reports_only_basics_left():
    rows = _wb_card_rows()
    picked = ["White Knight", "Black Blade", "Orzhov Cleric"]

    # Mixed pack: Plains, Snow-Covered Island, Snow-Covered Forest (even if absent from rows), Wastes -> all omitted
    res = live_pick.rank_pack_from_rows(
        "TRK",
        rows,
        ["Plains", "Snow-Covered Island", "Snow-Covered Forest", "Wastes", "Snow-Covered Wastes", "White Knight"],
        picked,
    )
    names = [c["name"] for c in res["cards"]]
    assert names == ["White Knight"]
    assert res["unmatched"] == []
    assert res["skipped_basics"] == 5
    assert res["only_basics_left"] is False
    assert res["message"] == ""

    # Only basic lands left -> empty ranking + exact message
    only = live_pick.rank_pack_from_rows(
        "TRK",
        rows,
        ["Plains", "Snow-Covered Island", "Wastes", "1 Forest (TRK) 270"],
        picked,
    )
    assert only["cards"] == []
    assert only["unmatched"] == []
    assert only["skipped_basics"] == 4
    assert only["only_basics_left"] is True
    assert only["message"] == "Only basic lands left"


def test_live_pick_panel_hides_basics_and_shows_only_basics_message():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    workers._closing = False
    cfg = tempfile.mkdtemp(prefix="sealed_lab_task_r_gui_")
    os.environ["SEALED_LAB_SETTINGS"] = os.path.join(cfg, "settings.ini")
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.001"
    fake_api.reset()

    qapp = QApplication.instance() or QApplication([])
    panel = LivePickPanel(fake_api)
    panel.refresh_sets(fake_api.list_sets())
    panel.show()
    try:
        panel.manual_section.set_expanded(True)
        panel.manual_pack_edit.setPlainText("Plains\nIsland\nSnow-Covered Swamp\nWastes\n")
        panel.manual_picked_edit.setPlainText("Dawn Knight\nDawn Drake\n")
        panel.rank_manual_btn.click()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 10.0:
            qapp.processEvents()
            if panel.last_result is not None and not panel.rank_task.running:
                break
            time.sleep(0.005)
        from PySide6.QtWidgets import QLabel

        assert panel.last_result is not None
        assert panel.table.rowCount() == 0
        warn_texts = " ".join(lbl.text() for lbl in panel.warn_box.findChildren(QLabel))
        assert "Only basic lands left" in warn_texts
    finally:
        panel.wait(2000)
        panel.close()
        qapp.processEvents()
        workers._closing = False


# --------------------------------------------------------------------------- Item 2: Land color fit

def test_land_color_fit_in_wb_pool():
    rows = _wb_card_rows()
    picked = ["White Knight", "Black Blade", "Orzhov Cleric"]  # top colors W/B

    pack = [
        "Andoria",             # U/R dual -> Off-color
        "Hallowed Fountain",   # W/U dual -> Partial / Splash
        "Godless Shrine",      # W/B dual -> On-color
        "Arcane Sanctum",      # W/U/B tri-land -> Partial / Splash
        "Frontier Bivouac",    # U/R/G tri-land -> Off-color
        "Artificial Anomaly",  # WUBRG any-color -> On-color
        "Hall of Echoes",      # Colorless utility land -> Colorless / Land
        "Oracle UR Dual",      # Fallback via oracle_text -> Off-color
        "Oracle Any Land",     # Fallback via oracle_text -> On-color
        "Identity WR Dual",    # Fallback via color_identity -> Partial / Splash
        "Plains",              # Basic -> excluded from ranking
    ]
    res = live_pick.rank_pack_from_rows("TRK", rows, pack, picked, sort="color_fit")
    assert res["pool_summary"]["top_colors"] == ["W", "B"]
    by_name = {c["name"]: c for c in res["cards"]}
    assert "Plains" not in by_name

    assert by_name["Andoria"]["color_fit"] == "Off-color"
    assert by_name["Hallowed Fountain"]["color_fit"] == "Partial / Splash"
    assert by_name["Godless Shrine"]["color_fit"] == "On-color"
    assert by_name["Arcane Sanctum"]["color_fit"] == "Partial / Splash"
    assert by_name["Frontier Bivouac"]["color_fit"] == "Off-color"
    assert by_name["Artificial Anomaly"]["color_fit"] == "On-color"
    assert by_name["Hall of Echoes"]["color_fit"] == "Colorless / Land"
    assert by_name["Oracle UR Dual"]["color_fit"] == "Off-color"
    assert by_name["Oracle Any Land"]["color_fit"] == "On-color"
    assert by_name["Identity WR Dual"]["color_fit"] == "Partial / Splash"

    # Under color_fit sort, high-value off-color U/R dual Andoria must sink below on-color & partial/splash cards
    names_ordered = [c["name"] for c in res["cards"]]
    assert names_ordered.index("Godless Shrine") < names_ordered.index("Hallowed Fountain") < names_ordered.index("Andoria")
    assert names_ordered.index("Arcane Sanctum") < names_ordered.index("Frontier Bivouac")


def test_pick_review_applies_land_color_fit_and_keeps_signature(home):
    # Signature of pick_review must stay unchanged
    sig = inspect.signature(live_pick.pick_review)
    assert list(sig.parameters.keys()) == ["set_code", "fmt", "picks", "names"]

    rows = _wb_card_rows()
    mdir = config.model_dir("TRK")
    mdir.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(
        {
            "card_id": [r["card_id"] for r in rows],
            "name": [r["name"] for r in rows],
            "colors": [r["colors"] for r in rows],
            "color_identity": [r.get("color_identity", "") for r in rows],
            "oracle_text": [r.get("oracle_text", "") for r in rows],
            "mana_value": [r["mana_value"] for r in rows],
            "rarity": [r["rarity"] for r in rows],
            "is_land": [r["is_land"] for r in rows],
            "is_basic": [r["is_basic"] for r in rows],
            "produces": [r["produces"] for r in rows],
            "pip_W": [r.get("pip_W", 0) for r in rows],
            "pip_U": [r.get("pip_U", 0) for r in rows],
            "pip_B": [r.get("pip_B", 0) for r in rows],
            "pip_R": [r.get("pip_R", 0) for r in rows],
            "pip_G": [r.get("pip_G", 0) for r in rows],
            "beta_bo1": [r["beta"] for r in rows],
            "se_bo1": [r["se"] for r in rows],
            "exposure_bo1": [r["exposure"] for r in rows],
        }
    )
    df.write_parquet(mdir / "cards.parquet")
    (mdir / "meta.json").write_text('{"set_code": "TRK", "formats": ["bo1"]}', encoding="utf-8")

    # 3 W/B picks first, then test picks of U/R dual, W/U dual, W/U/B tri-land, and a basic
    picks = [
        {"pack": 1, "pick": 1, "pack_cards": ["White Knight", "Plains"], "picked": "White Knight"},
        {"pack": 1, "pick": 2, "pack_cards": ["Black Blade", "Plains"], "picked": "Black Blade"},
        {"pack": 1, "pick": 3, "pack_cards": ["Orzhov Cleric", "Plains"], "picked": "Orzhov Cleric"},
        {"pack": 1, "pick": 4, "pack_cards": ["Andoria", "Godless Shrine", "Plains"], "picked": "Andoria"},
        {"pack": 1, "pick": 5, "pack_cards": ["Hallowed Fountain", "White Knight"], "picked": "Hallowed Fountain"},
        {"pack": 1, "pick": 6, "pack_cards": ["Arcane Sanctum", "Frontier Bivouac"], "picked": "Arcane Sanctum"},
        {"pack": 1, "pick": 7, "pack_cards": ["Plains"], "picked": "Plains"},
    ]
    rev = live_pick.pick_review("TRK", "bo1", picks)
    assert rev[0]["best_card"] == "White Knight"          # Plains is never suggested as best_card even with high beta
    assert rev[3]["picked_name"] == "Andoria" and rev[3]["color_fit"] == "Off-color"
    assert rev[4]["picked_name"] == "Hallowed Fountain" and rev[4]["color_fit"] == "Partial / Splash"
    assert rev[5]["picked_name"] == "Arcane Sanctum" and rev[5]["color_fit"] == "Partial / Splash"
    assert rev[6]["picked_name"] == "Plains" and rev[6]["best_card"] is None


# --------------------------------------------------------------------------- Item 3(a): crash.prev.log

def test_native_crash_log_preserves_previous_nonempty_as_crash_prev_log(home, monkeypatch):
    import faulthandler

    monkeypatch.setattr(faulthandler, "enable", lambda *a, **k: None)

    logs = home / "logs"
    logs.mkdir(parents=True)
    crash = logs / "crash.log"
    prev = logs / "crash.prev.log"

    old_fh = entry._crash_fh
    try:
        # 1. Previous non-empty crash.log is renamed to crash.prev.log before opening fresh crash.log
        dump = "Windows fatal exception: access violation\n  File \"test.py\", line 1\n"
        crash.write_text(dump, encoding="utf-8")
        entry._native_crash_log()
        assert prev.exists() and prev.read_text(encoding="utf-8") == dump
        assert crash.exists() and crash.stat().st_size == 0

        # Close opened handle before next start simulation
        if entry._crash_fh is not None:
            entry._crash_fh.close()
            entry._crash_fh = None

        # 2. A subsequent start when crash.log is empty (0 bytes) must NOT overwrite crash.prev.log
        entry._native_crash_log()
        assert prev.exists() and prev.read_text(encoding="utf-8") == dump
        assert crash.exists() and crash.stat().st_size == 0
    finally:
        if entry._crash_fh is not None:
            entry._crash_fh.close()
        entry._crash_fh = old_fh
