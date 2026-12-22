"""Tests for purely descriptive Diamond+ vs Bronze–Gold PremierDraft picking patterns (Task 2.6)."""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, config, draft_rank_picks as drp
from sealed_lab.gui import fake_api
from sealed_lab.ingest import detect, registry

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------ helpers
def _make_draft_ids(prefix: str, count_per_half: int) -> tuple[list[str], list[str]]:
    """Deterministic draft IDs guaranteed to split evenly between crc32 half 0 and half 1."""
    h0: list[str] = []
    h1: list[str] = []
    i = 0
    while len(h0) < count_per_half or len(h1) < count_per_half:
        did = f"{prefix}_{i:05d}"
        if drp.draft_half(did) == 0:
            if len(h0) < count_per_half:
                h0.append(did)
        else:
            if len(h1) < count_per_half:
                h1.append(did)
        i += 1
    return h0, h1


def _write_pick_csv(path: Path, card_names: list[str], rows: list[dict], *, gzipped: bool = True) -> Path:
    """Write a 17Lands-style PremierDraft pick CSV (or .csv.gz) with proper RFC-4180 quoting."""
    meta = [
        "draft_id",
        "draft_time",
        "rank",
        "pack_number",
        "pick_number",
        "pick",
        "pick_maindeck_rate",
    ]
    pcols = [f"pack_card_{n}" for n in card_names]
    header = meta + pcols
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="")) if gzipped else (lambda p: open(p, "w", encoding="utf-8", newline=""))
    with opener(path) as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            pack_set = set(r["pack"])
            w.writerow(
                [
                    r["draft_id"],
                    r["draft_time"],
                    r["rank"],
                    r["pack_number"],
                    r["pick_number"],
                    r["pick"],
                    r.get("pick_maindeck_rate", 1.0),
                ]
                + [1 if n in pack_set else 0 for n in card_names]
            )
    return path


def _write_cards_parquet(dest: Path, specs: list[tuple[int, str, str, str, float, bool, bool]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "card_id": [s[0] for s in specs],
            "name": [s[1] for s in specs],
            "front_name": [s[1] for s in specs],
            "colors": [s[2] for s in specs],
            "rarity": [s[3] for s in specs],
            "mana_value": [s[4] for s in specs],
            "is_creature": [s[5] for s in specs],
            "is_land": [s[6] for s in specs],
            "is_basic": [s[1] in config.BASICS for s in specs],
            "oracle_text": ["" for _ in specs],
            "produces": ["" for _ in specs],
        }
    ).write_parquet(dest)


# ------------------------------------------------------------------------------------------------------ pure math tests
def test_mantel_haenszel_exact_and_simpsons_paradox():
    """Exact Mantel-Haenszel OR + Robins-Breslow-Greenland SE, and immunity to week-confounder Simpson's paradox."""
    # Single stratum sanity check: a=60, b=40 (n1=100, odds=1.5); c=30, d=70 (n0=100, odds=3/7) -> OR = 1.5 / (3/7) = 3.5
    lor, se, n1u, n0u = drp.mantel_haenszel(
        np.array([[60.0]]), np.array([[100.0]]), np.array([[30.0]]), np.array([[100.0]])
    )
    assert math.exp(float(lor[0])) == pytest.approx(3.5, rel=1e-6)
    expected_se = math.sqrt(1 / 60 + 1 / 40 + 1 / 30 + 1 / 70)
    assert float(se[0]) == pytest.approx(expected_se, rel=1e-6)
    assert float(n1u[0]) == 100.0 and float(n0u[0]) == 100.0

    # Simpson's paradox across 2 weeks:
    # Week 0 (early): consensus low, take rate 10% for low, 20% for D+ -> true stratum OR = (0.2/0.8)/(0.1/0.9) = 2.25
    #   Almost everyone is low in Week 0: n_dp=100 (20 taken), n_low=1000 (100 taken)
    # Week 1 (late): consensus rises, take rate 50% for low, 69.23% for D+ -> true stratum OR = (9/4)/(1) = 2.25
    #   Wait: let's flip it so POOLED OR < 1 while EVERY stratum OR = 2.0!
    # Week 0: high take rates (D+ 80% [a=80, n1=100], low 66.67% [c=800, n0=1200] -> OR = 4 / 2 = 2.0)
    # Week 1: low take rates  (D+ 20% [a=240, n1=1200], low 11.11% [c=10, n0=90] -> OR = (1/4)/(1/8) = 2.0)
    # Pooled raw rates: D+ = 320/1300 = 24.6%, low = 810/1290 = 62.8% -> naive pooled OR = 0.193 (< 1.0, WRONG SIGN!)
    a1 = np.array([[80.0, 240.0]])
    n1 = np.array([[100.0, 1200.0]])
    a0 = np.array([[800.0, 10.0]])
    n0 = np.array([[1200.0, 90.0]])
    naive_or = (a1.sum() / (n1.sum() - a1.sum())) / (a0.sum() / (n0.sum() - a0.sum()))
    assert naive_or < 0.25  # naive unstratified is strongly < 1 (Simpson's paradox!)

    lor_s, se_s, n1_s, n0_s = drp.mantel_haenszel(a1, n1, a0, n0)
    assert math.exp(float(lor_s[0])) == pytest.approx(2.0, rel=1e-4)
    assert float(se_s[0]) > 0.0 and math.isfinite(float(se_s[0]))
    assert float(n1_s[0]) == 1300.0 and float(n0_s[0]) == 1290.0

    # Empty stratum for one group must be ignored (not counted in n1_used / n0_used)
    lor_e, _se_e, n1_e, n0_e = drp.mantel_haenszel(
        np.array([[80.0, 50.0]]), np.array([[100.0, 100.0]]), np.array([[800.0, 0.0]]), np.array([[1200.0, 0.0]])
    )
    assert math.exp(float(lor_e[0])) == pytest.approx(2.0, rel=1e-4)
    assert float(n1_e[0]) == 100.0 and float(n0_e[0]) == 1200.0


# ------------------------------------------------------------------------------------------------------ streaming, gating, quotes, floor
def test_streaming_quoted_headers_split_half_gating_and_min_seen_floor(tmp_path):
    """Stream .csv.gz with embedded quotes and commas in pack_card_* headers, enforce MIN_SEEN=300,
    exclude basics, and gate more_readily/less_readily on split-half replication."""
    # Cards:
    # 0: '"Quote" Goblin'   -> D+ takes much MORE in BOTH halves (replicated more_readily)
    # 1: 'Hero, the Bold'   -> D+ takes much LESS in BOTH halves (replicated less_readily)
    # 2: 'Split Fluke'      -> D+ takes MORE in half 0, LESS in half 1 (fails replication!)
    # 3: 'Tiny Shift'       -> tiny effect |log_or| < 0.15 (fails effect threshold!)
    # 4: 'Rare Sighting'    -> only 299 sightings in D+ (< 300 floor -> excluded!)
    # 5: 'Plains'           -> basic land (> 300 sightings -> excluded!)
    # 6: 'Filler Card'      -> neutral filler taken when others are passed
    names = ['"Quote" Goblin', "Hero, the Bold", "Split Fluke", "Tiny Shift", "Rare Sighting", "Plains", "Filler Card"]
    cards_df = pl.DataFrame(
        {
            "card_id": list(range(len(names))),
            "name": names,
            "front_name": names,
            "colors": ["U", "R", "W", "G", "B", "", "C"],
            "rarity": ["uncommon", "rare", "common", "common", "mythic", "common", "common"],
            "mana_value": [2.0, 5.0, 3.0, 3.0, 4.0, 0.0, 2.0],
            "is_creature": [False, True, True, True, True, False, True],
            "is_land": [False, False, False, False, False, True, False],
            "is_basic": [False, False, False, False, False, True, False],
            "oracle_text": ["destroy target creature", "", "", "", "", "", ""],
            "produces": ["", "", "", "", "", "W", ""],
        }
    )

    h0_dp, h1_dp = _make_draft_ids("dp", 200)
    h0_lo, h1_lo = _make_draft_ids("lo", 200)

    rows: list[dict] = []

    def add_card_trials(card: str, dp_h0_take: int, dp_h1_take: int, lo_h0_take: int, lo_h1_take: int, n_dp_per_half: int = 200, n_lo_per_half: int = 200, pack_idx: int = 0, pick_dp: int = 4, pick_lo: int = 5):
        for half_idx, (dids, n_take) in enumerate(((h0_dp[:n_dp_per_half], dp_h0_take), (h1_dp[:n_dp_per_half], dp_h1_take))):
            for k, did in enumerate(dids):
                took = k < n_take
                rows.append(
                    dict(
                        draft_id=did,
                        draft_time="2026-06-15 12:00:00",
                        rank="diamond" if k % 2 == 0 else "mythic",
                        pack_number=pack_idx,
                        pick_number=pick_dp,
                        pick=card if took else "Filler Card",
                        pack=[card, "Filler Card", "Plains"],
                    )
                )
        for half_idx, (dids, n_take) in enumerate(((h0_lo[:n_lo_per_half], lo_h0_take), (h1_lo[:n_lo_per_half], lo_h1_take))):
            for k, did in enumerate(dids):
                took = k < n_take
                rows.append(
                    dict(
                        draft_id=did,
                        draft_time="2026-06-15 12:00:00",
                        rank="gold" if k % 2 == 0 else "silver",
                        pack_number=pack_idx,
                        pick_number=pick_lo,
                        pick=card if took else "Filler Card",
                        pack=[card, "Filler Card", "Plains"],
                    )
                )

    # Note: keep pick_number in same band (BANDS[2] == 2) when comparing MH, and vary ATA via pick_number inside band 4 (picks 4,5)
    # 0. "Quote" Goblin: D+ 130/200 in both halves (65%), low 60/200 in both halves (30%) -> OR ~ 4.33
    add_card_trials('"Quote" Goblin', 130, 130, 60, 60, pick_dp=4, pick_lo=5)
    # 1. Hero, the Bold: D+ 50/200 in both halves (25%), low 120/200 in both halves (60%) -> OR ~ 0.22
    add_card_trials("Hero, the Bold", 50, 50, 120, 120, pick_dp=5, pick_lo=4)
    # 2. Split Fluke: half 0 D+ 150/200 vs low 40/200 (+), half 1 D+ 40/200 vs low 100/200 (-) -> pooled positive, opposite halves!
    add_card_trials("Split Fluke", 150, 40, 40, 100, pick_dp=4, pick_lo=4)
    # 3. Tiny Shift: D+ 102/200 vs low 100/200 in both halves -> |log_or| ~ 0.04 < 0.15
    add_card_trials("Tiny Shift", 102, 102, 100, 100, pick_dp=4, pick_lo=4)
    # 4. Rare Sighting: only 150 + 149 = 299 sightings in D+ (< MIN_SEEN = 300)
    for k, did in enumerate(h0_dp[:150] + h1_dp[:149]):
        rows.append(
            dict(
                draft_id=did,
                draft_time="2026-06-15 12:00:00",
                rank="diamond",
                pack_number=1,
                pick_number=1,
                pick="Rare Sighting" if k < 250 else "Filler Card",
                pack=["Rare Sighting", "Filler Card"],
            )
        )
    for k, did in enumerate(h0_lo[:200] + h1_lo[:200]):
        rows.append(
            dict(
                draft_id=did,
                draft_time="2026-06-15 12:00:00",
                rank="bronze",
                pack_number=1,
                pick_number=1,
                pick="Rare Sighting" if k < 100 else "Filler Card",
                pack=["Rare Sighting", "Filler Card"],
            )
        )

    csv_gz = _write_pick_csv(tmp_path / "draft_data_public.SYN.PremierDraft.csv.gz", names, rows, gzipped=True)
    # Force multi-chunk streaming with tiny chunk_bytes
    acc = drp.accumulate_pick_files([csv_gz], cards=cards_df, chunk_bytes=4096)
    assert acc["ok"] is True
    assert '"Quote" Goblin' in acc["names"] and "Hero, the Bold" in acc["names"]

    res = drp.compute_from_accumulators(acc, cards=cards_df)
    assert res["disclaimer"] == drp.DISCLAIMER
    assert res["min_seen"] == 300

    by_card = {c["name"]: c for c in res["cards"]}
    # Floor & basics exclusion
    assert "Rare Sighting" not in by_card
    assert "Plains" not in by_card
    assert '"Quote" Goblin' in by_card and "Hero, the Bold" in by_card
    assert "Split Fluke" in by_card and "Tiny Shift" in by_card

    # Quoted & comma card names accurately computed
    qg = by_card['"Quote" Goblin']
    assert qg["or_mh"] > 3.5 and qg["ci_lo"] > 2.0 and qg["replicated"] is True
    assert qg["seen_dp"] == 400 and qg["seen_low"] == 400
    assert qg["taken_dp"] == 260 and qg["taken_low"] == 120
    assert qg["ata_dp"] == pytest.approx(5.0) and qg["ata_low"] == pytest.approx(6.0)
    assert qg["d_ata"] == pytest.approx(-1.0)

    hb = by_card["Hero, the Bold"]
    assert hb["or_mh"] < 0.30 and hb["ci_hi"] < 0.50 and hb["replicated"] is True
    assert hb["ata_dp"] == pytest.approx(6.0) and hb["ata_low"] == pytest.approx(5.0)
    assert hb["d_ata"] == pytest.approx(1.0)

    # Split-half gating
    sf = by_card["Split Fluke"]
    assert sf["log_or_h0"] > 0 and sf["log_or_h1"] < 0 and sf["replicated"] is False
    ts = by_card["Tiny Shift"]
    assert abs(ts["log_or"]) < 0.15 and ts["replicated"] is False

    more_names = [r["name"] for r in res["more_readily"]]
    less_names = [r["name"] for r in res["less_readily"]]
    assert '"Quote" Goblin' in more_names
    assert "Hero, the Bold" in less_names
    assert "Split Fluke" not in more_names and "Split Fluke" not in less_names
    assert "Tiny Shift" not in more_names and "Tiny Shift" not in less_names


# ------------------------------------------------------------------------------------------------------ cache, write_dir, read_only, bundled
def test_cache_invalidation_write_dir_read_only_bundled_and_missing(tmp_path, monkeypatch):
    """Verify missing pick file, portable caching, invalidation, read_only, write_dir, and bundled serving."""
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))

    # 1. Missing pick file -> clean available=False with disclaimer
    miss = api.draft_rank_picks("NOPK")
    assert miss["available"] is False
    assert "No PremierDraft pick file" in miss["reason"] and "NOPK" in miss["reason"]
    assert miss["disclaimer"] == drp.DISCLAIMER
    assert miss["more_readily"] == [] and miss["less_readily"] == []

    # Prepare synthetic set SYN with model dir & pick file
    sc = "SYN"
    mdir = config.model_dir(sc)
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "meta.json").write_text(json.dumps({"set_code": sc, "built_at": "2026-11-27T00:00:00Z", "formats": ["bo3"]}), encoding="utf-8")
    _write_cards_parquet(
        mdir / "cards.parquet",
        [
            (0, "Blue Trick", "U", "common", 2.0, False, False),
            (1, "Big Mythic", "R", "mythic", 6.0, True, False),
            (2, "Filler", "W", "common", 3.0, True, False),
        ],
    )

    h0_dp, h1_dp = _make_draft_ids("dp", 160)
    h0_lo, h1_lo = _make_draft_ids("lo", 160)
    rows = []
    for dids, rk, bt_n, bm_n in ((h0_dp, "diamond", 120, 30), (h1_dp, "mythic", 120, 30), (h0_lo, "gold", 40, 110), (h1_lo, "silver", 40, 110)):
        for k, did in enumerate(dids):
            rows.append(dict(draft_id=did, draft_time="2026-07-01 10:00:00", rank=rk, pack_number=0, pick_number=2,
                             pick="Blue Trick" if k < bt_n else "Filler", pack=["Blue Trick", "Filler"]))
            rows.append(dict(draft_id=did, draft_time="2026-07-01 10:00:00", rank=rk, pack_number=0, pick_number=3,
                             pick="Big Mythic" if k < bm_n else "Filler", pack=["Big Mythic", "Filler"]))

    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    pfile = _write_pick_csv(data_dir / "draft_data_public.SYN.PremierDraft.csv.gz", ["Blue Trick", "Big Mythic", "Filler"], rows, gzipped=True)
    info = detect.detect_file(pfile)
    assert info.kind == "draft" and info.event == "PremierDraft" and info.set_code == sc
    registry.register(info)

    # 2. read_only=True computes cleanly without writing anything
    ro = drp.draft_rank_picks(sc, read_only=True)
    assert ro["available"] is True
    assert ro["more_readily"][0]["name"] == "Blue Trick"
    assert ro["less_readily"][0]["name"] == "Big Mythic"
    assert not drp.cache_path(sc).exists()

    # 3. write_dir writes to external directory and never touches APP_HOME
    ext_dir = tmp_path / "ext_model"
    wd = drp.draft_rank_picks(sc, write_dir=ext_dir)
    assert wd["available"] is True
    assert (ext_dir / drp.CACHE_FILENAME).is_file()
    assert not drp.cache_path(sc).exists()
    raw_txt = (ext_dir / drp.CACHE_FILENAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_txt and str(pfile) not in raw_txt  # zero absolute paths!

    # 4. Normal api.draft_rank_picks writes cache in sets/<SET>/model/draft_rank_picks.json and hits cache next time
    r1 = api.draft_rank_picks(sc)
    assert r1["available"] is True
    cpath = drp.cache_path(sc)
    assert cpath.is_file()
    assert str(tmp_path) not in cpath.read_text(encoding="utf-8")

    # Sentinel inside cached JSON proves cache hit without recomputing
    cached = json.loads(cpath.read_text(encoding="utf-8"))
    cached["_sentinel"] = "from_cache"
    cpath.write_text(json.dumps(cached), encoding="utf-8")
    r2 = api.draft_rank_picks(sc)
    assert r2.get("_sentinel") == "from_cache"

    # Changing model built_at invalidates cache and recomputes
    (mdir / "meta.json").write_text(json.dumps({"set_code": sc, "built_at": "2026-11-28T00:00:00Z", "formats": ["bo3"]}), encoding="utf-8")
    r3 = api.draft_rank_picks(sc)
    assert "_sentinel" not in r3 and r3["available"] is True

    # 5. Bundled serving: no registered pick file on a friend's machine, only model/draft_rank_picks.json
    home2 = tmp_path / "friend_home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home2))
    fmdir = config.model_dir(sc)
    fmdir.mkdir(parents=True, exist_ok=True)
    (fmdir / drp.CACHE_FILENAME).write_text(cpath.read_text(encoding="utf-8"), encoding="utf-8")
    rb = api.draft_rank_picks(sc)
    assert rb["available"] is True and rb["more_readily"][0]["name"] == "Blue Trick"


def test_bundle_sets_precomputes_draft_rank_picks_without_touching_home(tmp_path, monkeypatch):
    """tools/bundle_sets.py precomputes draft_rank_picks.json into dest/model, never writes to APP_HOME, and scans clean."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bundle_sets  # noqa: E402
    from tests.test_bundled import dates, make_set  # noqa: E402

    owner = tmp_path / "owner"
    make_set(owner, "AAA", built_at="2026-11-01T00:00:00+00:00")
    dates(owner, AAA="2026-01-01")
    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))

    # Add a registered PremierDraft pick file to AAA (note: game source_files unchanged so AAA stays not stale;
    # write cards.parquet into corpus/ so fake draws.npz does not trigger model_scores loading)
    _write_cards_parquet(
        owner / "sets" / "AAA" / "corpus" / "cards.parquet",
        [
            (0, "Blue Trick", "U", "common", 2.0, False, False),
            (1, "Big Mythic", "R", "mythic", 6.0, True, False),
            (2, "Filler", "W", "common", 3.0, True, False),
        ],
    )
    h0_dp, h1_dp = _make_draft_ids("dp", 160)
    h0_lo, h1_lo = _make_draft_ids("lo", 160)
    rows = []
    for dids, rk, bt_n in ((h0_dp, "diamond", 125), (h1_dp, "mythic", 125), (h0_lo, "gold", 35), (h1_lo, "silver", 35)):
        for k, did in enumerate(dids):
            rows.append(dict(draft_id=did, draft_time="2026-07-01 10:00:00", rank=rk, pack_number=0, pick_number=2,
                             pick="Blue Trick" if k < bt_n else "Filler", pack=["Blue Trick", "Filler"]))
    pfile = _write_pick_csv(tmp_path / "draft_data_public.AAA.PremierDraft.csv.gz", ["Blue Trick", "Big Mythic", "Filler"], rows, gzipped=True)
    registry.register(detect.detect_file(pfile))

    out = tmp_path / "bundle_out"
    bundle_sets.build(out, ["AAA"], 5, skip_written=False)

    bundled_json = out / "AAA" / "cache" / drp.CACHE_FILENAME
    assert bundled_json.is_file()
    assert not (owner / "sets" / "AAA" / "cache" / drp.CACHE_FILENAME).exists()  # APP_HOME untouched!
    assert not (owner / "sets" / "AAA" / "model" / drp.CACHE_FILENAME).exists()  # APP_HOME untouched!
    payload = json.loads(bundled_json.read_text(encoding="utf-8"))
    assert payload["available"] is True and payload["more_readily"][0]["name"] == "Blue Trick"
    assert bundle_sets.scan_folder(out) == []


# ------------------------------------------------------------------------------------------------------ GUI tests
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def test_gui_draft_rank_panel_standalone_and_caveat(qapp):
    """DraftRankPicksPanel displays prominent caveat banner, both tables when available, and plain message when unavailable."""
    from PySide6.QtWidgets import QFrame, QLabel
    from sealed_lab.gui.draft_rank_panel import DraftRankPicksPanel

    fake_api.reset()
    data_ok = fake_api.draft_rank_picks("TST")
    panel = DraftRankPicksPanel(data_ok)
    try:
        caveat = panel.findChild(QFrame, "draftRankCaveat")
        assert caveat is not None
        caveat_text = " ".join(w.text() for w in caveat.findChildren(QLabel)).lower()
        assert "does not predict undervalued cards" in caveat_text
        assert "+0.04" in caveat_text

        all_text = " ".join(w.text() for w in panel.findChildren(QLabel))
        assert "Taken more readily by Diamond+ drafters" in all_text
        assert "Taken less readily by Diamond+ drafters" in all_text
        assert "×" in all_text and "→" in all_text

        # Unavailable state: plain message, no empty tables
        panel.set_data(fake_api.draft_rank_picks("NOPK"))
        unavail_text = " ".join(w.text() for w in panel.findChildren(QLabel))
        assert "No PremierDraft pick file" in unavail_text and "NOPK" in unavail_text
        assert "Taken more readily" not in unavail_text
        assert "Taken less readily" not in unavail_text
    finally:
        panel.close()


def test_gui_report_tab_embeds_draft_rank_panel_and_preserves_nav(qapp, tmp_path, monkeypatch):
    """ReportTab loads DraftRankPicksPanel, preserves the first 4 nav items, shows caveat, and handles ECL/NOPK cleanly."""
    from PySide6.QtWidgets import QApplication, QLabel
    from sealed_lab.gui import workers
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.types import SetStatus

    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()

    tab = ReportTab(fake_api)
    errors: list[str] = []
    tab.errorOccurred.connect(lambda short, tb: errors.append(tb or short))
    try:
        statuses = [
            SetStatus(set_code=sc, files=[], has_corpus=True, has_model=True, stale=False,
                      n_games={"bo1": 1000, "bo3": 2000}, formats=["bo1", "bo3"], built_at="2026-11-27")
            for sc in ("TST", "ECL", "NOPK")
        ]
        tab.refresh_sets(statuses)
        tab.show()
        tab.select_set("TST")
        tab.fmt_bo3.click()
        tab.load()

        def wait_loaded(sc: str, fmt: str):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 30.0:
                QApplication.processEvents()
                if tab._loaded_key == (sc, fmt) and not tab.task.running and not tab.draft_task.running:
                    return
                time.sleep(0.01)
            raise AssertionError(f"timed out loading {sc} {fmt}; loaded={tab._loaded_key}; errors={errors[-1:]}")

        wait_loaded("TST", "bo3")
        shorts = [tab.nav.item(i).text() for i in range(tab.nav.count())]
        assert shorts[:4] == ["Set at a glance", "Summary", "Color pairs", "Cards"]
        tab.set_mode("draft")                       # (Limited Lab: the Drafting sections show in Draft mode; Sealed nav checked above)
        assert "draft_ranks" in tab._secs
        wait_loaded("TST", "bo3")                   # (these sections load on their own, after the report)

        dsec = tab._secs["draft_ranks"]
        joined = " ".join(w.text() for w in dsec.findChildren(QLabel))
        assert "does not predict undervalued cards" in joined.lower()
        assert "Taken more readily by Diamond+ drafters" in joined
        assert "Taken less readily by Diamond+ drafters" in joined

        # Unavailable sets (ECL, NOPK): plain message, no empty tables
        for sc in ("ECL", "NOPK"):
            assert sc in tab.statuses
            tab.select_set(sc)
            wait_loaded(sc, "bo3")
            dsec = tab._secs["draft_ranks"]
            joined = " ".join(w.text() for w in dsec.findChildren(QLabel))
            assert "No PremierDraft pick file" in joined and sc in joined
            assert "Taken more readily" not in joined
    finally:
        tab.wait(3000)
        tab.close()
        QApplication.processEvents()
