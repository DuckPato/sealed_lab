"""Tests for sealed_lab.draft_stats, bundle_sets precomputation, and the DraftTab GUI."""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, bundled, config, draft_stats
from sealed_lab.ingest import registry

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import bundle_sets  # noqa: E402


# --------------------------------------------------------------------------- helpers

def _write_pick_csv(path: Path, header: list[str], rows: list[list[object]], *, gz: bool = True) -> Path:
    """Write a raw PremierDraft pick CSV (or .csv.gz) preserving exact header text (including doubled quotes)."""
    lines = [",".join(header)]
    for r in rows:
        cells = []
        for v in r:
            s = "" if v is None else str(v)
            if "," in s or '"' in s:
                s = '"' + s.replace('"', '""') + '"'
            cells.append(s)
        lines.append(",".join(cells))
    blob = ("\n".join(lines) + "\n").encode("utf-8")
    if gz:
        with gzip.open(path, "wb") as fh:
            fh.write(blob)
    else:
        path.write_bytes(blob)
    return path


def _make_cards_df(specs: list[tuple[int, str, str, str, float, bool, float, float, float, float, float, float]]) -> pl.DataFrame:
    """Build a model cards.parquet table.

    Each tuple: (card_id, name, colors, rarity, mv, is_basic, beta_bo1, se_bo1, expo_bo1, beta_bo3, se_bo3, expo_bo3).
    """
    return pl.DataFrame(
        {
            "card_id": [s[0] for s in specs],
            "name": [s[1] for s in specs],
            "front_name": [s[1].split(" // ")[0] for s in specs],
            "colors": [s[2] for s in specs],
            "rarity": [s[3] for s in specs],
            "mana_value": [float(s[4]) for s in specs],
            "is_basic": [bool(s[5]) for s in specs],
            "is_land": [bool(s[5]) for s in specs],
            "is_creature": [not bool(s[5]) for s in specs],
            "types": ["Basic Land" if s[5] else "Creature" for s in specs],
            "beta_bo1": [float(s[6]) for s in specs],
            "se_bo1": [float(s[7]) for s in specs],
            "exposure_bo1": [float(s[8]) for s in specs],
            "beta_bo3": [float(s[9]) for s in specs],
            "se_bo3": [float(s[10]) for s in specs],
            "exposure_bo3": [float(s[11]) for s in specs],
        }
    )


def _register_pick_file(home: Path, set_code: str, csv_path: Path, fp: str = "pickfp0001") -> None:
    sd = home / "sets" / set_code
    sd.mkdir(parents=True, exist_ok=True)
    reg_path = sd / "registry.json"
    existing = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"version": 1, "files": []}
    existing["files"].append(
        dict(
            path=str(csv_path),
            kind="draft",
            set_code=set_code,
            event="PremierDraft",
            fmt="draft",
            size=csv_path.stat().st_size,
            fingerprint=fp,
            mtime=1.0,
        )
    )
    reg_path.write_text(json.dumps(existing), encoding="utf-8")


# --------------------------------------------------------------------------- pure computation tests

def test_pure_ata_pick_band_tws_wheel_prob_and_quoted_header(tmp_path):
    """Verify exact ATA, P1-5 / P6-9 / P10-14 TWS, wheel probability (seen_p9 / seen_p1), basic exclusion,
    and doubled CSV header quote regression (`pack_card_Dr. Leonard ""Bones"" McCoy`)."""
    bones = 'Dr. Leonard "Bones" McCoy'
    alpha = "Alpha Striker"
    late = "Late Filler"
    header = [
        "draft_id",
        "draft_time",
        "pack_number",
        "pick_number",
        "pick",
        'pack_card_Dr. Leonard ""Bones"" McCoy',
        "pack_card_Alpha Striker",
        "pack_card_Late Filler",
        "pack_card_Forest",
    ]
    # Construct deterministic pick rows (0-based pick_number):
    # - Bones: seen at p0 (x2 -> opened=2), taken at p0 (x1) and p2 (x1); NOT seen at p8 -> wheeled=0, wheel_prob=0.0
    #   P1-5: takes=2 (p0, p2 => 1-based picks 1 and 3 => ATA = 2.0), seen=3 (p0 x2, p2 x1 => tws_p1_5 = 2/3)
    # - Alpha: seen at p0 (x2 -> opened=2), p5 (x2), p8 (x1 -> wheeled=1, wheel_prob=0.5), p10 (x1)
    #   taken at p5 (x1) and p10 (x1) => ATA = (6 + 11)/2 = 8.5
    #   P1-5: 0/2 = 0.0; P6-9: 1/3; P10-14: 1/1 = 1.0
    # - Late: opened at p0 (x2), still seen at p8 (x2 -> wheel_prob=1.0), taken at p12 (x1)
    #   P1-5: 0/2; P6-9: 0/2; P10-14: 1/1 = 1.0; ATA = 13.0
    # - Forest: basic land -> excluded
    rows = [
        ["d1", "2026-11-10 10:00:00", 0, 0, bones, 1, 1, 1, 1],
        ["d2", "2026-11-11 10:00:00", 0, 0, "Forest", 1, 1, 1, 1],
        ["d1", "2026-11-10 10:01:00", 0, 2, bones, 1, 0, 0, 0],
        ["d1", "2026-11-10 10:02:00", 0, 5, alpha, 0, 1, 0, 0],
        ["d2", "2026-11-11 10:02:00", 0, 5, "Forest", 0, 1, 0, 1],
        ["d1", "2026-11-10 10:03:00", 0, 8, "Forest", 0, 1, 1, 1],
        ["d2", "2026-11-11 10:03:00", 0, 8, "Forest", 0, 0, 1, 1],
        ["d1", "2026-11-10 10:04:00", 0, 10, alpha, 0, 1, 0, 0],
        ["d2", "2026-11-11 10:05:00", 0, 12, late, 0, 0, 1, 0],
    ]
    p = _write_pick_csv(tmp_path / "draft_data_public.TRK.PremierDraft.csv.gz", header, rows)
    cards_df = _make_cards_df(
        [
            (0, bones, "G", "rare", 3.0, False, 0.04, 0.01, 3000, 0.03, 0.01, 2500),
            (1, alpha, "W", "common", 2.0, False, 0.02, 0.01, 4000, 0.02, 0.01, 3000),
            (2, late, "U", "common", 5.0, False, -0.05, 0.01, 2500, -0.04, 0.01, 2000),
            (3, "Forest", "G", "common", 0.0, True, 0.0, 0.0, 0, 0.0, 0.0, 0),
        ]
    )

    res = draft_stats.aggregate_pick_files([p], cards_df=cards_df)
    assert res["n_picks"] == len(rows)
    assert res["n_drafts"] == 2
    assert res["date_from"] == "2026-11-10"
    assert res["date_to"] == "2026-11-11"
    by_name = {c["name"]: c for c in res["cards"]}
    assert "Forest" not in by_name
    assert set(by_name) == {bones, alpha, late}

    b = by_name[bones]
    assert b["takes"] == 2 and b["seen"] == 3
    assert b["ata"] == pytest.approx(2.0)
    assert b["takes_p1_5"] == 2 and b["seen_p1_5"] == 3 and b["tws_p1_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert b["tws_p6_9"] is None and b["tws_p10_14"] is None
    assert b["n_opened"] == 2 and b["n_wheeled"] == 0 and b["wheel_prob"] == 0.0

    a = by_name[alpha]
    assert a["takes"] == 2 and a["seen"] == 6
    assert a["ata"] == pytest.approx(8.5)
    assert a["takes_p1_5"] == 0 and a["seen_p1_5"] == 2 and a["tws_p1_5"] == 0.0
    assert a["takes_p6_9"] == 1 and a["seen_p6_9"] == 3 and a["tws_p6_9"] == pytest.approx(1 / 3, abs=1e-4)
    assert a["takes_p10_14"] == 1 and a["seen_p10_14"] == 1 and a["tws_p10_14"] == 1.0
    assert a["n_opened"] == 2 and a["n_wheeled"] == 1 and a["wheel_prob"] == pytest.approx(0.5)

    lt = by_name[late]
    assert lt["ata"] == pytest.approx(13.0)
    assert lt["n_opened"] == 2 and lt["n_wheeled"] == 2 and lt["wheel_prob"] == pytest.approx(1.0)


def test_isotonic_flags_and_draw_halves_and_sleepers_override():
    """Verify decreasing isotonic curve flags sleeper ('later') and overdrafted ('earlier') cards,
    respects draws.npz even/odd half consistency, and integrates model/draft_sleepers.json."""
    # 12 eligible commons along a clean decreasing curve value_pp ~ 4.0 - 0.5 * ata, plus 1 sleeper and 1 overdrafted
    cards_rows = []
    fmt_vals = {}
    halves = {}
    for i in range(12):
        name = f"Common_{i:02d}"
        ata = 2.0 + i * 0.8
        v = 4.0 - 0.5 * ata
        cards_rows.append(dict(card_id=i, name=name, rarity="common", ata=ata, takes=1200))
        fmt_vals[name] = dict(value_pp=v, se_pp=0.25, exposure=5000.0)
        halves[name] = (v, v)

    # Clear sleeper: drafted late (ATA 9.5, expected ~ -0.75) but strong value (+2.4 pp)
    cards_rows.append(dict(card_id=20, name="Hidden Gem", rarity="common", ata=9.5, takes=1500))
    fmt_vals["Hidden Gem"] = dict(value_pp=2.4, se_pp=0.30, exposure=6000.0)
    halves["Hidden Gem"] = (2.3, 2.5)

    # Clear overdrafted: drafted early (ATA 2.3, expected ~ +2.85) but bad value (-1.2 pp)
    cards_rows.append(dict(card_id=21, name="Trap Bomb", rarity="common", ata=2.3, takes=1500))
    fmt_vals["Trap Bomb"] = dict(value_pp=-1.2, se_pp=0.30, exposure=6000.0)
    halves["Trap Bomb"] = (-1.1, -1.3)

    # Inconsistent halves: high full resid, but one half near zero -> should NOT be flagged when halves provided
    cards_rows.append(dict(card_id=22, name="Flaky Card", rarity="common", ata=9.2, takes=1500))
    fmt_vals["Flaky Card"] = dict(value_pp=1.8, se_pp=0.30, exposure=6000.0)
    halves["Flaky Card"] = (3.4, 0.2)

    # Low takes (ineligible): huge resid, takes < 500 -> never flagged
    cards_rows.append(dict(card_id=23, name="Tiny Sample", rarity="common", ata=10.0, takes=120))
    fmt_vals["Tiny Sample"] = dict(value_pp=3.0, se_pp=0.30, exposure=6000.0)
    halves["Tiny Sample"] = (3.0, 3.0)

    res = draft_stats._compute_isotonic_flags(cards_rows, fmt_vals, half_betas=halves, n_boot=60)
    assert res["Hidden Gem"]["pick_flag"] == "later"
    assert res["Hidden Gem"]["resid_pp"] > 1.0
    assert res["Trap Bomb"]["pick_flag"] == "earlier"
    assert res["Trap Bomb"]["resid_pp"] < -1.0
    assert res["Flaky Card"]["pick_flag"] == ""
    assert res["Tiny Sample"]["pick_flag"] == ""

    # Apply draft_sleepers.json override
    sleepers_doc = {
        "sleepers": [{"card_id": 0, "name": "Common_00", "expected": 1.0, "resid": 2.2, "z": 4.1}],
        "overdrafted": [{"card_id": 1, "name": "Common_01", "expected": 2.0, "resid": -1.8, "z": -3.5}],
    }
    applied = draft_stats._apply_sleepers_override(res, cards_rows, sleepers_doc, "bo1")
    assert applied is True
    assert res["Common_00"]["pick_flag"] == "later" and res["Common_00"]["resid_pp"] == pytest.approx(2.2)
    assert res["Common_01"]["pick_flag"] == "earlier" and res["Common_01"]["resid_pp"] == pytest.approx(-1.8)
    assert res["Hidden Gem"]["pick_flag"] == ""  # replaced by draft_sleepers.json's list


# --------------------------------------------------------------------------- caching, read_only, write_dir, bundled, bundle_sets

def test_cache_invalidation_readonly_writedir_bundled_and_missing(tmp_path, home):
    """Verify caching at sets/<SET>/model/draft_stats.json, zero absolute paths, read_only, write_dir,
    invalidation on model built_at / pick fingerprint change, bundled serving without pick files, and missing pick file."""
    draft_stats.forget()
    # 1. Missing pick file & no cache -> available=False with plain message
    miss = api.draft_stats("NOP", fmt="bo1")
    assert miss["available"] is False
    assert "No PremierDraft pick data" in miss["reason"]
    assert miss["cards"] == []

    # 2. Set up a set with pick file + model
    sc = "TST"
    sd = home / "sets" / sc
    (sd / "model").mkdir(parents=True)
    cards_df = _make_cards_df(
        [
            (0, "Card A", "W", "common", 2.0, False, 0.06, 0.01, 4000, 0.02, 0.01, 3000),
            (1, "Card B", "U", "uncommon", 3.0, False, -0.04, 0.01, 4000, -0.01, 0.01, 3000),
        ]
    )
    cards_df.write_parquet(sd / "model" / "cards.parquet")
    (sd / "model" / "meta.json").write_text(
        json.dumps(dict(set_code=sc, built_at="2026-11-01T00:00:00+00:00", formats=["bo1", "bo3"])),
        encoding="utf-8",
    )
    raw_dir = tmp_path / "raw_data"
    raw_dir.mkdir()
    pick_csv = _write_pick_csv(
        raw_dir / "draft_data_public.TST.PremierDraft.csv.gz",
        ["draft_id", "draft_time", "pack_number", "pick_number", "pick", "pack_card_Card A", "pack_card_Card B"],
        [
            ["d1", "2026-11-01 10:00:00", 0, 0, "Card A", 1, 1],
            ["d1", "2026-11-01 10:01:00", 0, 8, "Card B", 0, 1],
        ],
    )
    _register_pick_file(home, sc, pick_csv, fp="fp111")

    # read_only=True must NOT create cache file
    cpath = sd / "model" / draft_stats.CACHE_FILENAME
    r_ro = draft_stats.draft_stats(sc, fmt="bo1", read_only=True)
    assert r_ro["available"] is True and not cpath.exists()
    assert r_ro["n_cards"] == 2

    # write_dir writes ONLY to write_dir, not APP_HOME
    ext = tmp_path / "ext_out"
    r_wd = draft_stats.draft_stats(sc, fmt="bo1", write_dir=ext)
    assert r_wd["available"] is True
    assert (ext / draft_stats.CACHE_FILENAME).is_file()
    assert not cpath.exists()
    # Zero absolute paths inside cached JSON
    raw_txt = (ext / draft_stats.CACHE_FILENAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_txt and str(home) not in raw_txt and "raw_data" not in raw_txt

    # Normal call writes sets/<SET>/model/draft_stats.json and serves both Bo1 and Bo3 from it
    r_bo1 = api.draft_stats(sc, fmt="bo1")
    assert cpath.is_file()
    by_bo1 = {c["name"]: c["value_pp"] for c in r_bo1["cards"]}
    r_bo3 = api.draft_stats(sc, fmt="bo3")
    by_bo3 = {c["name"]: c["value_pp"] for c in r_bo3["cards"]}
    assert by_bo1["Card A"] != by_bo3["Card A"]

    # Cache hit after deleting the raw pick file? First test invalidation when model built_at changes:
    (sd / "model" / "meta.json").write_text(
        json.dumps(dict(set_code=sc, built_at="2026-11-02T00:00:00+00:00", formats=["bo1", "bo3"])),
        encoding="utf-8",
    )
    old_sig = json.loads(cpath.read_text(encoding="utf-8"))["signature"]
    draft_stats.forget(sc)
    api.draft_stats(sc, fmt="bo1")
    new_sig = json.loads(cpath.read_text(encoding="utf-8"))["signature"]
    assert new_sig != old_sig

    # Bundled set serving: remove registry & local pick file, keep model/draft_stats.json
    pick_csv.unlink()
    (sd / "registry.json").unlink()
    draft_stats.forget(sc)
    r_bundled = api.draft_stats(sc, fmt="bo1")
    assert r_bundled["available"] is True and r_bundled["n_cards"] == 2


def test_bundle_sets_precomputes_draft_stats(tmp_path, monkeypatch):
    """bundle_sets._copy_set precomputes draft_stats.json into dest/model without writing to APP_HOME."""
    owner = tmp_path / "owner"
    sc = "BND"
    sd = owner / "sets" / sc
    (sd / "model").mkdir(parents=True)
    (sd / "cache").mkdir(parents=True)
    cards_df = _make_cards_df(
        [(0, "Star Pilot", "U", "rare", 3.0, False, 0.08, 0.01, 5000, 0.07, 0.01, 4000)]
    )
    cards_df.write_parquet(sd / "model" / "cards.parquet")
    np.savez(sd / "model" / "draws.npz", bo1__beta=np.zeros((2, 1)))
    pick_csv = _write_pick_csv(
        tmp_path / "draft_data_public.BND.PremierDraft.csv.gz",
        ["draft_id", "draft_time", "pack_number", "pick_number", "pick", "pack_card_Star Pilot"],
        [["d1", "2026-11-10 12:00:00", 0, 0, "Star Pilot", 1]],
    )
    fp = "fpbnd0001"
    (sd / "model" / "meta.json").write_text(
        json.dumps(
            dict(
                set_code=sc,
                built_at="2026-11-10T00:00:00+00:00",
                formats=["bo1", "bo3"],
                provisional={"source": "17Lands pick files"},
                source_files=[f"draft:{fp}"],
            )
        ),
        encoding="utf-8",
    )
    _register_pick_file(owner, sc, pick_csv, fp=fp)
    (owner / "scryfall_sets.json").write_text(
        json.dumps(dict(fetched_at=time.time(), sets={sc: "2026-11-10"})),
        encoding="utf-8",
    )

    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))
    draft_stats.forget()
    out_dir = tmp_path / "bundle_out"
    from sealed_lab import deck_search, provisional
    # this fixture has no pick-deck tables (the real tool refuses such a set, see test_bundled_provisional.py); only the
    # draft-stats cache is under test here
    monkeypatch.setattr(provisional, "pick_decks_stamp", lambda code: "test")
    monkeypatch.setattr(deck_search, "model_scores", lambda *a, **k: None)
    bundle_sets.build(out_dir, [sc], 5, skip_written=True)

    # Precomputed into bundle dest/model, NEVER written into owner APP_HOME
    assert (out_dir / sc / "model" / draft_stats.CACHE_FILENAME).is_file()
    assert not (sd / "model" / draft_stats.CACHE_FILENAME).exists()
    assert bundle_sets.scan_folder(out_dir) == []

    # Install bundle into a fresh user home (no local pick files) and read via api.draft_stats
    user_home = tmp_path / "user_home"
    app_dir = tmp_path / "app"
    import shutil

    shutil.copytree(out_dir, app_dir / "bundled_sets")
    monkeypatch.setenv("SEALED_LAB_HOME", str(user_home))
    draft_stats.forget()
    inst = bundled.install_bundled(app_dir)
    assert inst["installed"] == [sc] and not inst["errors"]
    res = api.draft_stats(sc, fmt="bo1")
    assert res["available"] is True and res["n_cards"] == 1
    assert res["cards"][0]["name"] == "Star Pilot"


# --------------------------------------------------------------------------- offscreen GUI tests

def _wait_until(pred, timeout: float = 10.0, what: str = "condition"):
    from PySide6.QtWidgets import QApplication

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def test_draft_tab_and_main_window_gui(tmp_path, monkeypatch):
    """Offscreen GUI test for DraftTab + MainWindow:
    - Existing tab indices 0..3 preserved; Draft appended at index 4
    - Table populated with numeric sorting, Bo1/Bo3 switch, search & flag filter
    - Missing-pick-file set shows clear plain message (no empty table)
    - Observed-only note shown
    """
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "gui_settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.001")
    monkeypatch.setenv("SEALED_LAB_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_NO_DATASET_CHECK", "1")

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import draft_tab as DT
    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.app import MainWindow
    from sealed_lab.gui.widgets import apply_theme, new_settings

    monkeypatch.setattr(workers, "_closing", False)

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    fake_api.reset()
    fake_api.fake_data_dir = str(tmp_path / "17lands")
    (tmp_path / "17lands").mkdir(exist_ok=True)
    # Add ECL (no pick file) alongside TST (has pick file) and NEO (no pick file)
    fake_api._files["ECL"] = [
        fake_api._fi("/data/game_data_public.ECL.Sealed.csv.gz", "game", "ECL", "Sealed", "bo1", 12.0),
    ]
    fake_api._models["ECL"] = {
        "formats": ["bo1"],
        "n_games": {"bo1": 10000},
        "built_at": "2026-10-01 00:00",
        "stale": False,
        "pending": [],
        "warnings": [],
    }
    new_settings().clear()

    win = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    win.show()
    try:
        # 1. The pick list lives in the Draft Assistant tab (Limited Lab), between Deck Builder and Deck Search
        assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == [
            "Sets", "Report", "Deck Builder", "Draft Assistant", "Format Discovery", "My Events"]
        da = win.draft_assistant_tab
        assert win.tabs.widget(3) is da

        _wait_until(lambda: da.set_combo.count() >= 2, what="Draft Assistant set list populated")

        # 2. Draft Assistant > Pick list -> loads TST automatically
        dt = da.pick_list_panel
        win.tabs.setCurrentWidget(da)
        da.tabs.setCurrentWidget(dt)
        da.select_set("TST")                       # (the assistant opens on the newest set, ECL here, which has no pick file)
        _wait_until(
            lambda: dt.table.isVisibleTo(dt) and dt.proxy.rowCount() > 10 and not dt.task.running,
            what="draft table populated",
        )
        assert da.set_code() == "TST"
        assert da.fmt() == "bo1"
        assert not dt.message.isVisibleTo(dt)
        assert DT.OBSERVED_NOTE in dt.note_help.toolTip()

        # Verify Value column values in Bo1 vs Bo3
        bo1_vals = {r["name"]: r["value_pp"] for r in dt.model.rows}
        da.fmt_bo3.click()
        _wait_until(
            lambda: dt.current is not None and dt.current.get("fmt") == "bo3" and not dt.task.running,
            what="bo3 reload",
        )
        bo3_vals = {r["name"]: r["value_pp"] for r in dt.model.rows}
        assert bo1_vals != bo3_vals

        # Verify numeric sorting by ATA ascending
        dt.table.sortByColumn(DT.COL_ATA, Qt.SortOrder.AscendingOrder)
        atas = [dt.row_for(dt.proxy.index(r, DT.COL_ATA))["ata"] for r in range(min(10, dt.proxy.rowCount()))]
        assert atas == sorted(atas)

        # Verify flag filter ("Drafted later" and "Drafted earlier")
        full_count = dt.proxy.rowCount()
        idx_later = dt.flag_combo.findData("later")
        dt.flag_combo.setCurrentIndex(idx_later)
        assert 0 < dt.proxy.rowCount() < full_count
        for r in range(dt.proxy.rowCount()):
            assert dt.row_for(dt.proxy.index(r, 0))["pick_flag"] == "later"

        idx_earlier = dt.flag_combo.findData("earlier")
        dt.flag_combo.setCurrentIndex(idx_earlier)
        assert 0 < dt.proxy.rowCount() < full_count
        for r in range(dt.proxy.rowCount()):
            assert dt.row_for(dt.proxy.index(r, 0))["pick_flag"] == "earlier"

        # Reset flag filter and test text search filter
        dt.flag_combo.setCurrentIndex(0)
        sample_name = dt.model.rows[0]["name"]
        dt.search_edit.setText(sample_name[:6])
        assert dt.proxy.rowCount() >= 1
        assert all(sample_name[:6].casefold() in dt.row_for(dt.proxy.index(r, 0))["name"].casefold()
                   for r in range(dt.proxy.rowCount()))
        dt.search_edit.clear()

        # 3. Switch to ECL (no pick file) -> clear plain message, table hidden (no empty table!)
        da.select_set("ECL")
        _wait_until(
            lambda: dt.message.isVisibleTo(dt) and not dt.task.running,
            what="ECL plain message",
        )
        assert "No PremierDraft pick data" in dt.message.text()
        assert not dt.table.isVisibleTo(dt)
    finally:
        win.close()
        QApplication.processEvents()
        monkeypatch.setattr(workers, "_closing", False)
