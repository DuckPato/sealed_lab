"""Tests for Task 2.5: Provisional Draft insights (Stage 1 picks-only, Stage 2 provisional model,
Stage 3 full model, quoted CSV headers, caching/invalidation/bundling, and Qt GUI integration)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sealed_lab import api, bundled, config, draft_provisional as DP, provisional as prov  # noqa: E402
from sealed_lab.ingest import registry  # noqa: E402
import bundle_sets  # noqa: E402


# ---------------------------------------------------------------------------------------------
# synthetic pick-file & model fixtures
# ---------------------------------------------------------------------------------------------

def _write_pick_csv(path: Path, cards: list[dict], rows: list[dict], *, quoted_header_map: dict[str, str] | None = None) -> Path:
    """Write a minimal 17Lands PremierDraft pick CSV (or .csv.gz) with `pack_card_<name>` columns."""
    qmap = quoted_header_map or {}
    pack_cols = [f"pack_card_{qmap.get(c['name'], c['name'])}" for c in cards]
    fieldnames = ["draft_id", "draft_time", "event_match_wins", "event_match_losses", "pick_number", "pick", "pick_maindeck_rate"] + pack_cols
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as fh:
        # Write header manually when testing literal doubled-quote headers (as 17Lands exports them)
        fh.write(",".join(f'"{c}"' if ("," in c) else c for c in fieldnames) + "\n")
        w = csv.writer(fh)
        for r in rows:
            pack_set = set(r["pack"])
            line = [
                r["draft_id"],
                r.get("draft_time", "2026-11-15 12:00:00"),
                r.get("wins", 3),
                r.get("losses", 2),
                r["pick_number"],
                r["pick"],
                r.get("rate", 0.9),
            ] + [1 if c["name"] in pack_set else 0 for c in cards]
            w.writerow(line)
    return path


def _register_pick_file(set_code: str, path: Path, fp: str = "fp_pick_0001") -> None:
    sc = set_code.upper()
    sd = config.set_dir(sc)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "registry.json").write_text(
        json.dumps(
            dict(
                version=1,
                files=[
                    dict(
                        path=str(path),
                        kind="draft",
                        set_code=sc,
                        event="PremierDraft",
                        fmt="draft",
                        size=path.stat().st_size,
                        fingerprint=fp,
                        mtime=1.0,
                    )
                ],
            )
        ),
        encoding="utf-8",
    )


def _write_scryfall_cache(set_code: str, cards: list[dict]) -> None:
    sc = set_code.upper()
    cd = config.cache_dir(sc)
    cd.mkdir(parents=True, exist_ok=True)
    sf_cards = [
        dict(
            name=c["name"],
            rarity=c["rarity"],
            colors=list(c["colors"]),
            cmc=c["mana_value"],
            type_line="Creature",
        )
        for c in cards
    ]
    (cd / "scryfall.json").write_text(
        json.dumps(dict(version=1, set=sc, cards=sf_cards, sources={}, searched=True, not_found=[], fields=3)),
        encoding="utf-8",
    )


def _write_model(
    set_code: str,
    cards: list[dict],
    *,
    built_at: str = "2026-11-27T10:00:00+00:00",
    is_provisional: bool = True,
    with_draws: bool = True,
    fp: str = "fp_pick_0001",
) -> None:
    sc = set_code.upper()
    md = config.model_dir(sc)
    md.mkdir(parents=True, exist_ok=True)
    meta = dict(
        set_code=sc,
        built_at=built_at,
        formats=["bo1"],
        source_files=[f"draft:{fp}"],
        n_cards=len(cards),
    )
    if is_provisional:
        meta["provisional"] = dict(source="17Lands pick files", events=["PremierDraft"], n_runs=500, n_games=2500)
    (md / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    df = pl.DataFrame(
        dict(
            card_id=list(range(len(cards))),
            name=[c["name"] for c in cards],
            front_name=[c["name"] for c in cards],
            rarity=[c["rarity"] for c in cards],
            colors=[c["colors"] for c in cards],
            mana_value=[float(c["mana_value"]) for c in cards],
            is_basic=[False for _ in cards],
            is_land=[False for _ in cards],
            is_creature=[True for _ in cards],
            types=["Creature" for _ in cards],
            oracle_text=["" for _ in cards],
            produces=["" for _ in cards],
            beta_bo1=[float(c["value_pp"]) / DP.PP for c in cards],
            se_bo1=[float(c.get("se_pp", 0.25)) / DP.PP for c in cards],
            exposure_bo1=[float(c.get("exposure", 5000.0)) for c in cards],
        )
    )
    df.write_parquet(md / "cards.parquet")

    if with_draws:
        base = np.array([float(c["value_pp"]) / DP.PP for c in cards], dtype=np.float32)
        rng = np.random.default_rng(42)
        draws = np.vstack([base[None, :], base[None, :] + rng.normal(0.0, 0.002, size=(16, len(cards))).astype(np.float32)])
        np.savez(
            md / "draws.npz",
            bo1__beta=draws,
            bo1__theta=np.zeros((17, 1), dtype=np.float32),
            bo1__ref=np.zeros(1, dtype=np.float32),
        )


def _synthetic_set_data():
    """10 commons + 8 rares/mythics with realistic ATA gradient + one clear 'later' sleeper and one 'earlier' overdrafted card."""
    cards: list[dict] = []
    # 10 commons with ATA descending in value, except index 7 (drafted late at pick ~9, high value -> 'later')
    # and index 1 (drafted early at pick ~2, low value -> 'earlier')
    common_specs = [
        ("Alpha Common", "W", 2, 1, 1.2),
        ("Overdrafted Common", "U", 3, 2, -1.6),     # drafted early (ATA ~3), very negative value -> 'earlier'
        ("Gamma Common", "B", 2, 3, 0.8),
        ("Delta Common", "R", 3, 4, 0.5),
        ("Epsilon Common", "G", 4, 5, 0.2),
        ("Zeta Common", "W", 3, 6, 0.0),
        ("Eta Common", "U", 4, 7, -0.2),
        ("Sleeper Common", "B", 2, 9, 1.6),          # drafted late (ATA ~10), very positive value -> 'later'
        ("Iota Common", "R", 5, 10, -0.6),
        ("Kappa Common", "G", 5, 11, -0.8),
    ]
    for nm, col, mv, pn, vpp in common_specs:
        cards.append(dict(name=nm, rarity="common", colors=col, mana_value=mv, target_pn=pn, value_pp=vpp, se_pp=0.22, exposure=6000.0))

    # 8 rare+mythic cards (including a card with embedded quotes)
    rare_specs = [
        ('Dr. Leonard "Bones" McCoy', "rare", "G", 3, 0, 1.8),
        ("Rare Bomb", "mythic", "W", 4, 0, 2.2),
        ("Rare Two", "rare", "U", 3, 1, 1.1),
        ("Rare Three", "rare", "B", 4, 2, 0.6),
        ("Rare Four", "mythic", "R", 5, 3, 0.2),
        ("Rare Five", "rare", "G", 4, 4, -0.1),
        ("Rare Six", "rare", "WU", 3, 6, -0.4),
        ("Rare Seven", "mythic", "BR", 6, 7, -0.7),
    ]
    for nm, rar, col, mv, pn, vpp in rare_specs:
        cards.append(dict(name=nm, rarity=rar, colors=col, mana_value=mv, target_pn=pn, value_pp=vpp, se_pp=0.25, exposure=4000.0))

    rows: list[dict] = []
    # Build enough picks per card so takes >= 30 (we pass min_takes=20 or build 600 rows for default thresholds? Let's build 120 rows per card cleanly, or 550!)
    # Generating 20 drafts x 18 cards = 360 rows is super fast (<0.05s); for default threshold tests we'll pass min_takes=15 or test defaults directly.
    for d in range(25):
        did = f"d{d:03d}"
        for idx, c in enumerate(cards):
            pn = c["target_pn"]
            # Pack contains the picked card plus next 2 cards (so seen > takes)
            others = [cards[(idx + 1) % len(cards)]["name"], cards[(idx + 2) % len(cards)]["name"]]
            rows.append(dict(draft_id=did, draft_time="2026-11-15 10:00:00", pick_number=pn, pick=c["name"], pack=[c["name"]] + others))
        # Explicit wheeling observations: open Alpha Common & Sleeper Common at pick 0, wheel Sleeper Common at pick 8 in half the drafts
        rows.append(
            dict(
                draft_id=did,
                draft_time="2026-11-16 10:00:00",
                pick_number=0,
                pick="Alpha Common",
                pack=["Alpha Common", "Sleeper Common", 'Dr. Leonard "Bones" McCoy'],
            )
        )
        if d < 10:
            rows.append(
                dict(
                    draft_id=did,
                    draft_time="2026-11-16 10:05:00",
                    pick_number=8,
                    pick="Sleeper Common",
                    pack=["Sleeper Common", "Kappa Common"],
                )
            )
    return cards, rows


# ---------------------------------------------------------------------------------------------
# Stage 1, Stage 2, Stage 3, quoted headers
# ---------------------------------------------------------------------------------------------

def test_stage1_picks_only_works_without_model_and_handles_quoted_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    cards, rows = _synthetic_set_data()
    pick_path = _write_pick_csv(
        tmp_path / "raw" / "draft_data_public.NEW.PremierDraft.csv.gz",
        cards,
        rows,
        quoted_header_map={'Dr. Leonard "Bones" McCoy': 'Dr. Leonard ""Bones"" McCoy'},
    )
    _register_pick_file("NEW", pick_path)

    # Even with NO model AND NO scryfall cache, Stage 1 succeeds cleanly with blank rarity/colors/mana_value
    res_no_meta = DP.draft_provisional_insights("NEW", refresh=True, read_only=True)
    assert res_no_meta["available"] is True
    assert res_no_meta["mode"] == "picks_only"
    assert res_no_meta["values_available"] is False
    assert res_no_meta["provisional"] is True
    assert "no model calculated yet" in res_no_meta["banner"]
    assert res_no_meta["n_drafts"] == 25
    assert res_no_meta["n_cards"] == len(cards)
    by_name = {c["name"]: c for c in res_no_meta["cards"]}
    assert 'Dr. Leonard "Bones" McCoy' in by_name
    assert 'Dr. Leonard ""Bones"" McCoy' not in by_name
    bones = by_name['Dr. Leonard "Bones" McCoy']
    assert bones["takes"] == 25
    assert bones["seen"] > bones["takes"]
    assert bones["ata"] == pytest.approx(1.0)
    assert bones["rarity"] == ""
    assert bones["colors"] == ""
    assert bones["mana_value"] is None
    assert bones["value_pp"] is None and bones["expected_pp"] is None and bones["resid_pp"] is None
    assert bones["gap_ci_lo"] is None and bones["gap_ci_hi"] is None and bones["pick_flag"] == ""

    # Wheel probability check on Sleeper Common: opened at pick 0 in 25 packs, seen at pick 8 in 10 packs -> 10/25 = 0.40
    sleeper = by_name["Sleeper Common"]
    assert sleeper["n_opened"] == 25
    assert sleeper["n_wheeled"] == 10
    assert sleeper["wheel_prob"] == pytest.approx(0.4)
    assert sleeper["tws_p6_9"] is not None
    assert sleeper["tws_p10_14"] is not None

    # Adding local Scryfall cache populates rarity/colors/mana_value in Stage 1 without any model
    _write_scryfall_cache("NEW", cards)
    res_api = api.draft_provisional_insights("NEW", refresh=True)
    assert res_api["mode"] == "picks_only"
    assert res_api["values_available"] is False
    bones2 = {c["name"]: c for c in res_api["cards"]}['Dr. Leonard "Bones" McCoy']
    assert bones2["rarity"] == "rare"
    assert bones2["colors"] == "G"
    assert bones2["mana_value"] == 3.0


def test_stage2_provisional_model_and_stage3_full_model_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    cards, rows = _synthetic_set_data()
    pick_path = _write_pick_csv(
        tmp_path / "raw" / "draft_data_public.PRV.PremierDraft.csv.gz",
        cards,
        rows,
        quoted_header_map={'Dr. Leonard "Bones" McCoy': 'Dr. Leonard ""Bones"" McCoy'},
    )
    _register_pick_file("PRV", pick_path)
    _write_model("PRV", cards, is_provisional=True, with_draws=True)

    res = DP.draft_provisional_insights("PRV", refresh=True, min_takes=20, min_exposure=1000.0)
    assert res["available"] is True
    assert res["mode"] == "provisional_model"
    assert res["values_available"] is True
    assert res["provisional"] is True
    assert res["value_label"] == "Provisional values"
    assert "Provisional values" in res["banner"]

    by_name = {c["name"]: c for c in res["cards"]}
    # Sleeper Common drafted late (~pick 10) with +1.6 pp -> flagged 'later'
    sl = by_name["Sleeper Common"]
    assert sl["value_pp"] == pytest.approx(1.6, abs=0.01)
    assert sl["expected_pp"] is not None and sl["resid_pp"] > 0.5
    assert sl["gap_ci_lo"] > 0.0
    assert sl["pick_flag"] == "later"

    # Overdrafted Common drafted early (~pick 3) with -1.6 pp -> flagged 'earlier'
    ov = by_name["Overdrafted Common"]
    assert ov["resid_pp"] < -0.5
    assert ov["gap_ci_hi"] < 0.0
    assert ov["pick_flag"] == "earlier"

    # rare+mythic merged curve populated expected_pp for both rares and mythics (including quoted name)
    assert by_name['Dr. Leonard "Bones" McCoy']["expected_pp"] is not None
    assert by_name["Rare Bomb"]["expected_pp"] is not None

    # Stage 3: normal (non-provisional) full model works seamlessly
    _write_model("PRV", cards, built_at="2026-11-28T10:00:00+00:00", is_provisional=False, with_draws=True)
    res_full = DP.draft_provisional_insights("PRV", refresh=True, min_takes=20, min_exposure=1000.0)
    assert res_full["mode"] == "full_model"
    assert res_full["values_available"] is True
    assert res_full["provisional"] is False


# ---------------------------------------------------------------------------------------------
# Caching, invalidation, read_only, write_dir, bundled serving & bundle_sets
# ---------------------------------------------------------------------------------------------

def test_cache_invalidation_read_only_write_dir_and_bundled_serving(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    cards, rows = _synthetic_set_data()
    pick_path = _write_pick_csv(tmp_path / "raw" / "draft_data_public.TRK.PremierDraft.csv.gz", cards, rows)
    _register_pick_file("TRK", pick_path)

    # read_only=True writes nothing
    r_ro = DP.draft_provisional_insights("TRK", read_only=True)
    assert r_ro["mode"] == "picks_only"
    assert not DP.cache_path("TRK").exists()

    # write_dir writes ONLY to write_dir, never APP_HOME
    out_dir = tmp_path / "custom_out"
    r_wd = DP.draft_provisional_insights("TRK", write_dir=out_dir)
    assert r_wd["mode"] == "picks_only"
    assert (out_dir / DP.CACHE_NAME).is_file()
    assert not DP.cache_path("TRK").exists()
    # Zero absolute paths inside cached JSON
    raw_txt = (out_dir / DP.CACHE_NAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_txt and "raw" not in raw_txt

    # Stage 1 write to normal cache, then verify cache hit without re-streaming
    r1 = DP.draft_provisional_insights("TRK")
    assert r1["mode"] == "picks_only" and DP.cache_path("TRK").is_file()
    with monkeypatch.context() as mp:
        mp.setattr(DP, "stream_pick_files", lambda *a, **k: pytest.fail("should have served from cache"))
        r1_cached = DP.draft_provisional_insights("TRK")
        assert r1_cached["mode"] == "picks_only" and r1_cached["n_cards"] == len(cards)

    # Now build the provisional model (built_at changes from "" to timestamp) -> cache invalidates automatically!
    _write_model("TRK", cards, built_at="2026-11-27T11:00:00+00:00", is_provisional=True)
    r2 = DP.draft_provisional_insights("TRK")
    assert r2["mode"] == "provisional_model"
    assert r2["values_available"] is True
    assert r2["built_at"] == "2026-11-27T11:00:00+00:00"

    # Bundled serving: delete raw pick file and clear registry -> cached draft_provisional.json is still served
    pick_path.unlink()
    (config.set_dir("TRK") / "registry.json").write_text(json.dumps(dict(version=1, files=[])), encoding="utf-8")
    r_bun = DP.draft_provisional_insights("TRK")
    assert r_bun["available"] is True
    assert r_bun["mode"] == "provisional_model"
    assert r_bun["n_cards"] == len(cards)


def test_bundle_sets_precomputes_provisional_insights_without_writing_app_home(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))
    cards, rows = _synthetic_set_data()
    pick_path = _write_pick_csv(tmp_path / "raw" / "draft_data_public.PRV.PremierDraft.csv.gz", cards, rows)
    _register_pick_file("PRV", pick_path, fp="fp_prv_1")
    _write_model("PRV", cards, built_at="2026-11-27T12:00:00+00:00", is_provisional=True, fp="fp_prv_1")
    from sealed_lab import provisional as _prov

    _prov.write_pick_decks(
        "PRV",
        dict(
            runs=pl.DataFrame(
                schema=dict(
                    draft_id=pl.String, draft_time=pl.String, rank=pl.String, skill=pl.Float32,
                    wins=pl.Int32, losses=pl.Int32, deck_key=pl.Int64, main_colors=pl.String,
                    splash_colors=pl.String, n_lands=pl.Int16, n_cards=pl.Int16,
                )
            ),
            deck_cards=pl.DataFrame(schema=dict(deck_key=pl.Int64, card_id=pl.Int32, n=pl.Int8)),
            pools=pl.DataFrame(schema=dict(draft_id=pl.String, card_id=pl.Int32, n=pl.Int8)),
        ),
        "2026-11-27T12:00:00+00:00",
    )
    (owner / "scryfall_sets.json").write_text(
        json.dumps(dict(fetched_at=time.time(), sets=dict(PRV="2026-11-10"))), encoding="utf-8"
    )
    assert not DP.cache_path("PRV").exists()

    from sealed_lab import deck_search as _ds

    monkeypatch.setattr(_ds, "model_scores", lambda *_a, **_k: None)
    out = tmp_path / "bundle_out"
    res = bundle_sets.build(out, ["PRV"], 5, False)
    assert "PRV" in res["sets"] and res["sets"]["PRV"]["provisional"] is True
    # Precomputed in bundle dest/cache, NEVER written into owner's APP_HOME!
    bundled_json = out / "PRV" / "cache" / DP.CACHE_NAME
    assert bundled_json.is_file()
    assert not DP.cache_path("PRV").exists()
    assert bundle_sets.scan_folder(out) == []

    # Install bundle into a fresh user home with no raw pick files -> API serves it immediately!
    user_home = tmp_path / "user_home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(user_home))
    app_dir = tmp_path / "app"
    import shutil

    app_dir.mkdir()
    shutil.copytree(out, app_dir / "bundled_sets")
    inst = bundled.install_bundled(app_dir)
    assert inst["installed"] == ["PRV"] and not inst["errors"]
    got = api.draft_provisional_insights("PRV")
    assert got["available"] is True
    assert got["mode"] == "provisional_model"
    assert got["values_available"] is True
    assert got["n_cards"] == len(cards)


# ---------------------------------------------------------------------------------------------
# Offscreen Qt tests: ProvisionalDraftPanel & ReportTab integration
# ---------------------------------------------------------------------------------------------

def _ensure_qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.path.isdir(r"C:\Windows\Fonts"):
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    os.environ["SEALED_LAB_FAKE_API"] = "1"
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
    cfg = tempfile.mkdtemp(prefix="sealed_lab_dp_cfg_")
    os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(cfg, "settings.ini"))
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def _wait_until(pred, timeout: float = 12.0, what: str = "condition"):
    from PySide6.QtWidgets import QApplication

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def test_provisional_draft_panel_stage1_and_stage2_qt():
    _ensure_qt()
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui import fake_api
    from sealed_lab.gui.provisional_draft_panel import COL_FLAG, COL_GAP, COL_VALUE, ProvisionalDraftPanel

    fake_api.reset()
    # Stage 1: uncalculated pick-only set
    fake_api.add_pick_only_set("PRV", calculated=False)
    d1 = fake_api.draft_provisional_insights("PRV")
    assert d1["mode"] == "picks_only" and d1["values_available"] is False

    panel = ProvisionalDraftPanel(d1)
    panel.show()
    QApplication.processEvents()
    assert "Pick data only" in panel.banner_title.text()
    assert panel.table.isColumnHidden(COL_VALUE)
    assert panel.table.isColumnHidden(COL_GAP)
    assert panel.table.isColumnHidden(COL_FLAG)
    assert not panel.flag_filter.isEnabled()
    assert panel.proxy.rowCount() == d1["n_cards"]

    # Search filters rows in Stage 1
    first_name = d1["cards"][0]["name"]
    panel.search.setText(first_name)
    QApplication.processEvents()
    assert panel.proxy.rowCount() >= 1
    assert all(first_name.casefold() in panel.row_for(panel.proxy.index(r, 0))["name"].casefold() for r in range(panel.proxy.rowCount()))
    panel.search.clear()

    # Transition in-place to Stage 2: calculated provisional model
    fake_api.add_pick_only_set("PRV", calculated=True)
    d2 = fake_api.draft_provisional_insights("PRV")
    assert d2["mode"] == "provisional_model" and d2["values_available"] is True and d2["provisional"] is True
    panel.set_data(d2)
    QApplication.processEvents()
    assert "Provisional values" in panel.banner_title.text()
    assert not panel.table.isColumnHidden(COL_VALUE)
    assert not panel.table.isColumnHidden(COL_GAP)
    assert not panel.table.isColumnHidden(COL_FLAG)
    assert panel.flag_filter.isEnabled()

    # Filter by "Drafted later" and "Drafted earlier"
    panel.flag_filter.setCurrentIndex(panel.flag_filter.findData("later"))
    QApplication.processEvents()
    assert panel.proxy.rowCount() == d2["n_flagged_later"] > 0
    assert all(panel.row_for(panel.proxy.index(r, 0))["pick_flag"] == "later" for r in range(panel.proxy.rowCount()))

    panel.flag_filter.setCurrentIndex(panel.flag_filter.findData("earlier"))
    QApplication.processEvents()
    assert panel.proxy.rowCount() == d2["n_flagged_earlier"] > 0
    assert all(panel.row_for(panel.proxy.index(r, 0))["pick_flag"] == "earlier" for r in range(panel.proxy.rowCount()))

    panel.close()


def test_report_tab_shows_provisional_draft_panel_for_stage1_and_stage2(monkeypatch):
    _ensure_qt()
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.app import MainWindow
    from sealed_lab.gui.widgets import new_settings

    monkeypatch.setattr(workers, "_closing", False)
    real_set_report = fake_api.set_report

    def guarded(code, *a, **k):
        if code == "PRV":
            pytest.fail("set_report must never be called for a provisional/pick-only set")
        return real_set_report(code, *a, **k)

    monkeypatch.setattr(fake_api, "set_report", guarded)

    # Stage 1: uncalculated pick-only set appears in Report tab immediately with pick stats
    fake_api.reset()
    fake_api.add_pick_only_set("PRV", calculated=False)
    new_settings().clear()
    win = MainWindow(fake_api, auto_refresh=True)
    try:
        win.show()
        _wait_until(lambda: win.sets_tab.set_table.rowCount() == 3 and not win.sets_tab.busy, what="initial sets")
        rt = win.report_tab
        win.tabs.setCurrentWidget(rt)
        assert win.set_combo.findData("PRV") >= 0
        rt.select_set("PRV")
        _wait_until(lambda: rt.provisional_panel is not None and not rt.provisional_task.running, what="stage 1 panel")
        assert rt.message.isVisible() and rt.message.text() == prov.UNAVAILABLE
        assert not rt.refresh_action.isEnabled()
        assert rt.current is None
        assert "Pick data only" in rt.provisional_panel.banner_title.text()

        # Stage 2: calculate provisional model -> ReportTab refreshes automatically to provisional values & flags
        fake_api.add_pick_only_set("PRV", calculated=True)
        win.sets_tab.refresh()
        _wait_until(
            lambda: rt.provisional_panel is not None
            and "Provisional values" in rt.provisional_panel.banner_title.text()
            and not rt.provisional_task.running,
            what="stage 2 panel",
        )
        assert rt.message.isVisible() and rt.message.text() == prov.UNAVAILABLE
        assert not rt.refresh_action.isEnabled()
        assert rt.current is None
        assert rt.provisional_panel.flag_filter.isEnabled()
    finally:
        win.close()
        QApplication.processEvents()
        monkeypatch.setattr(workers, "_closing", False)
