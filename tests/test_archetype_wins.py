"""Tests for purely descriptive 'How each archetype wins' (Task 1.3) and its Report tab section."""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, archetype_wins as aw, bundled, config
from sealed_lab.gui import fake_api
from sealed_lab.ingest import replay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bundle_sets  # noqa: E402


def _make_game_row(
    gid: int,
    draft_id: str,
    main_colors: str,
    won: bool,
    num_turns: int,
    *,
    skill: float = 0.55,
    on_play: bool = True,
    turns_done: int | None = None,
    mana_early: tuple[int, int, int, int] = (1, 2, 2, 3),
    mana_late: tuple[int, ...] = (4, 4, 5, 5, 5, 5),
    cre_early: tuple[int, int, int, int] = (0, 1, 1, 1),
) -> dict:
    td = min(num_turns, replay.K_WIDE) if turns_done is None else turns_done
    row: dict = dict(
        gid=gid,
        draft_id=draft_id,
        game_number=1,
        on_play=on_play,
        won=won,
        num_turns=num_turns,
        num_mulligans=0,
        opp_num_mulligans=0,
        main_colors=main_colors,
        opp_colors="WU",
        skill=float(skill),
        turns_done=int(td),
    )
    for k in range(1, 5):
        row[f"mana_{k}"] = mana_early[k - 1] if td >= k else None
        row[f"cre_{k}"] = cre_early[k - 1] if td >= k else None
    for k in range(5, replay.K_WIDE + 1):
        row[f"mana_{k}"] = mana_late[k - 5] if td >= k else None
    return row


def _write_replay_shard(home: Path, sc: str, event: str, fp: str, games_rows: list[dict]) -> None:
    sdir = home / "sets" / sc / "cache" / "replay" / fp
    sdir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(games_rows, infer_schema_length=None).write_parquet(sdir / "games.parquet")
    (sdir / "meta.json").write_text(
        json.dumps({"version": replay.REPLAY_VERSION, "ok": True, "event": event, "fingerprint": fp, "rows": len(games_rows)}),
        encoding="utf-8",
    )


def test_normalize_and_labels():
    assert aw.normalize_group("RW") == "WR"
    assert aw.normalize_group("GU") == "UG"
    assert aw.normalize_group("GW") == "WG"
    assert aw.normalize_group("BGU") == "UBG"
    assert aw.normalize_group("URW") == "WUR"
    assert aw.normalize_group("W") is None
    assert aw.normalize_group("WUBR") is None
    assert aw.normalize_group("") is None
    assert aw.group_label("WR") == "White-Red"
    assert aw.group_label("UBG") == "Blue-Black-Green (Sultai)"
    assert aw.group_label("WUR") == "White-Blue-Red (Jeskai)"


def test_compute_from_games_skill_adjusted_short_long_turns_mana_and_creatures():
    """Verify skill-adjusted short <=7 vs long >=11 WR + 95% CI, mean winning turn, mana T1-4 vs T5+, creatures by T4,
    non-canonical color normalization, named triads, and min_games threshold."""
    rng = random.Random(42)
    rows: list[dict] = []
    gid = 0

    def add_group(
        mc: str,
        n_short: int,
        n_mid: int,
        n_long: int,
        base_logit_short: float,
        base_logit_long: float,
        skill_mean: float,
        mana_early: tuple[int, int, int, int],
        mana_late: tuple[int, ...],
        cre_early: tuple[int, int, int, int],
        short_turn: int,
        mid_turn: int,
        long_turn: int,
    ) -> None:
        nonlocal gid
        # Strong pilot skill effect (+12 * (skill - 0.55) in logit space) to test skill adjustment!
        for regime, count, turns, b_logit in (
            ("short", n_short, short_turn, base_logit_short),
            ("mid", n_mid, mid_turn, 0.0),
            ("long", n_long, long_turn, base_logit_long),
        ):
            for i in range(count):
                sk = max(0.38, min(0.72, skill_mean + rng.gauss(0.0, 0.03)))
                logit = b_logit + 12.0 * (sk - 0.55)
                p_win = 1.0 / (1.0 + float(np.exp(-logit)))
                won = bool(rng.random() < p_win)
                # Every 50th short game ends on turn 3 (turns_done=3) to test null exclusion from T4 / T5+
                td = 3 if (regime == "short" and i % 50 == 0) else min(turns, replay.K_WIDE)
                rows.append(
                    _make_game_row(
                        gid=gid,
                        draft_id=f"{mc}_{gid // 3}",
                        main_colors=mc,
                        won=won,
                        num_turns=turns,
                        skill=sk,
                        on_play=(i % 2 == 0),
                        turns_done=td,
                        mana_early=mana_early,
                        mana_late=mana_late,
                        cre_early=cre_early,
                    )
                )
                gid += 1

    # 1. Aggro pair "RW" (normalizes to "WR"): strong short (+0.9), weak long (-0.7), high T1-4 mana & creatures, low T5+ mana
    add_group("RW", 240, 120, 240, +0.9, -0.7, 0.55, (1, 2, 3, 4), (3, 3, 3, 3, 3, 3), (1, 1, 1, 1), 6, 9, 12)
    # 2. Control triad "BGU" (normalizes to "UBG" / Sultai): weak short (-0.8), strong long (+0.9), low T1-4, high T5+
    add_group("BGU", 240, 120, 240, -0.8, +0.9, 0.55, (0, 1, 2, 2), (5, 5, 6, 6, 6, 6), (0, 0, 1, 0), 7, 9, 13)
    # 3. Confounded pair "WU": same true 0.0 logit in short & long, but played by HIGH-skill pilots (mean 0.64 vs 0.55)!
    #    Raw WR will be ~73%, while skill-adjusted WR should move back close to ~50%!
    add_group("WU", 240, 120, 240, 0.0, 0.0, 0.64, (1, 1, 2, 3), (4, 4, 4, 4, 4, 4), (0, 1, 1, 0), 6, 9, 12)
    # 4. Small group "BR" below MIN_GAMES (only 60 games -> excluded)
    add_group("BR", 20, 20, 20, 0.0, 0.0, 0.55, (1, 2, 2, 3), (4, 4, 4, 4, 4, 4), (0, 1, 1, 1), 6, 9, 12)

    df = pl.DataFrame(rows, infer_schema_length=None)
    out = aw.compute_from_games(df, min_games=200, min_regime_games=30)

    assert out["n_games"] == len(rows)
    assert out["n_short"] == 240 * 3 + 20
    assert out["n_long"] == 240 * 3 + 20
    by_key = {r["key"]: r for r in out["rows"]}
    assert set(by_key) == {"WR", "UBG", "WU"}
    assert "BR" not in by_key

    wr = by_key["WR"]
    ubg = by_key["UBG"]
    wu = by_key["WU"]

    assert wr["kind"] == "pair" and wr["label"] == "White-Red"
    assert ubg["kind"] == "triad" and ubg["triad"] == "Sultai" and ubg["label"] == "Blue-Black-Green (Sultai)"

    # Aggro WR wins more in short games than long games; Control UBG wins more in long games than short games
    assert wr["short_wr"] > 0.62 and wr["long_wr"] < 0.42
    assert wr["short_minus_long_pp"] > 20.0
    assert ubg["short_wr"] < 0.40 and ubg["long_wr"] > 0.62
    assert ubg["short_minus_long_pp"] < -20.0

    # Valid 95% CIs strictly containing point estimates
    for r in (wr, ubg, wu):
        assert 0.0 < r["short_lo"] < r["short_wr"] < r["short_hi"] < 1.0
        assert 0.0 < r["long_lo"] < r["long_wr"] < r["long_hi"] < 1.0
        assert r["n_short"] == 240 and r["n_long"] == 240

    # Skill adjustment check on WU: raw WR is inflated by high-skill pilots (~74%), while skill-adjusted WR standardizes
    # to the population skill distribution (mean skill ~0.58 -> true standardized WR = mean_i expit(12*(skill_i - 0.55)) ~ 0.58)
    short_skills = df.filter(pl.col("num_turns") <= aw.SHORT_MAX_TURNS)["skill"].to_numpy()
    long_skills = df.filter(pl.col("num_turns") >= aw.LONG_MIN_TURNS)["skill"].to_numpy()
    expected_wu_short = float(np.mean(1.0 / (1.0 + np.exp(-12.0 * (short_skills - 0.55)))))
    expected_wu_long = float(np.mean(1.0 / (1.0 + np.exp(-12.0 * (long_skills - 0.55)))))
    assert wu["short_wr_raw"] > 0.68
    assert abs(wu["short_wr"] - expected_wu_short) < 0.05
    assert wu["short_wr"] < wu["short_wr_raw"] - 0.12
    assert wu["long_wr_raw"] > 0.68
    assert abs(wu["long_wr"] - expected_wu_long) < 0.05
    assert wu["long_wr"] < wu["long_wr_raw"] - 0.12

    # Mean winning turn: WR wins faster than UBG; rows sorted fastest first
    assert wr["mean_win_turn"] < wu["mean_win_turn"] < ubg["mean_win_turn"]
    assert [r["key"] for r in out["rows"]] == ["WR", "WU", "UBG"]
    assert wr["mean_win_turn_lo"] < wr["mean_win_turn"] < wr["mean_win_turn_hi"]
    assert wr["n_wins"] > 0

    # Exact mana T1-4, mana T5+/turn, and creatures by T4 (games with turns_done=3 excluded from T4!)
    assert wr["mana_t1_4"] == pytest.approx(10.0)
    assert wr["mana_t1_4_per_turn"] == pytest.approx(2.5)
    assert wr["mana_t5_plus_per_turn"] == pytest.approx(3.0)
    assert wr["creatures_by_t4"] == pytest.approx(4.0)
    assert wr["n_t4"] == 600 - 5  # 240 short -> 5 games with i % 50 == 0 have turns_done=3

    assert ubg["mana_t1_4"] == pytest.approx(5.0)
    assert ubg["mana_t1_4_per_turn"] == pytest.approx(1.25)
    assert ubg["mana_t5_plus_per_turn"] > 5.4
    assert ubg["creatures_by_t4"] == pytest.approx(1.0)


def test_missing_replays_cache_invalidation_read_only_write_dir_and_bundled_serving(tmp_path, monkeypatch):
    """Covers ECL/FRA missing replays, read_only, write_dir, cache hit & invalidation, zero abs paths, and bundled serving."""
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))

    # 1. Missing replay data (ECL, FRA)
    for sc in ("ECL", "FRA"):
        res = aw.archetype_wins(sc, "bo3")
        assert res["available"] is False
        assert f"No replay data is available for {sc}." == res["reason"]
        assert res["note"] == aw.OBSERVED_NOTE
        assert res["rows"] == []

    # 2. Synthetic set with Bo1 (Sealed) shard only
    sc = "SYN"
    cdir = config.corpus_dir(sc)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(json.dumps({"built_at": "2026-11-27T00:00:00Z"}), encoding="utf-8")

    g_rows = [
        _make_game_row(
            gid=i,
            draft_id=f"d{i // 2}",
            main_colors="WB" if i < 220 else "UBG",
            won=(i % 2 == 0),
            num_turns=6 if i % 3 == 0 else (12 if i % 3 == 1 else 9),
            skill=0.52 + 0.04 * (i % 3),
        )
        for i in range(440)
    ]
    _write_replay_shard(home, sc, "Sealed", "fp_bo1", g_rows)

    # read_only=True does NOT write cache
    res_ro = aw.archetype_wins(sc, "bo1", read_only=True)
    assert res_ro["available"] is True and len(res_ro["rows"]) == 2
    assert not aw.cache_path(sc, "bo1").exists()

    # write_dir writes ONLY into write_dir, not APP_HOME cache
    ext = tmp_path / "ext_cache"
    res_wd = aw.archetype_wins(sc, "bo1", write_dir=ext)
    assert res_wd["available"] is True
    assert (ext / "archetype_wins_bo1.json").exists()
    assert not aw.cache_path(sc, "bo1").exists()

    # Normal API call writes portable cache (zero absolute paths) and hits cache
    res_bo1 = api.archetype_wins(sc, "bo1")
    cp = aw.cache_path(sc, "bo1")
    assert res_bo1["available"] is True and cp.exists()
    raw_txt = cp.read_text(encoding="utf-8")
    assert str(home) not in raw_txt and str(tmp_path) not in raw_txt
    assert "archetype_wins_*.json" in bundled.CACHE_PATTERNS

    # Modify cached payload sentinel to verify cache hit
    cached = json.loads(raw_txt)
    cached["_sentinel"] = "from-cache"
    cp.write_text(json.dumps(cached), encoding="utf-8")
    assert aw.archetype_wins(sc, "bo1").get("_sentinel") == "from-cache"

    # Corpus manifest change invalidates cache
    (cdir / "manifest.json").write_text(json.dumps({"built_at": "2026-11-28T00:00:00Z"}), encoding="utf-8")
    fresh = aw.archetype_wins(sc, "bo1")
    assert "_sentinel" not in fresh and fresh["available"] is True

    # Bo3 has no TradSealed shard -> explicitly unavailable for Bo3
    res_bo3 = api.archetype_wins(sc, "bo3")
    assert res_bo3["available"] is False and "Best of 3" in res_bo3["reason"]

    # Bundled ready-made serving: delete replay shards, keep precomputed cache -> still served cleanly!
    shutil.rmtree(replay.replay_dir(sc))
    served = aw.archetype_wins(sc, "bo1")
    assert served["available"] is True and len(served["rows"]) == 2


def test_bundle_sets_precomputes_archetype_wins_without_writing_home(tmp_path, monkeypatch):
    """bundle_sets precomputes archetype_wins_<fmt>.json directly into dest/cache with zero writes to owner APP_HOME."""
    from tests.test_bundled import dates, make_set

    owner = tmp_path / "owner"
    make_set(owner, "AAA")
    dates(owner, AAA="2026-01-01")
    g_rows = [
        _make_game_row(
            gid=i,
            draft_id=f"d{i // 2}",
            main_colors="WR",
            won=(i % 2 == 0),
            num_turns=6 if i % 2 == 0 else 12,
        )
        for i in range(240)
    ]
    _write_replay_shard(owner, "AAA", "TradSealed", "fp_bo3_bundle", g_rows)
    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))

    out_dir = tmp_path / "bundle_out"
    bundle_sets.build(out_dir, ["AAA"], 5, False)

    bundled_json = out_dir / "AAA" / "cache" / "archetype_wins_bo3.json"
    assert bundled_json.is_file()
    data = json.loads(bundled_json.read_text(encoding="utf-8"))
    assert data["available"] is True and data["set_code"] == "AAA" and data["fmt"] == "bo3"
    assert [r["key"] for r in data["rows"]] == ["WR"]
    # Bo1 has no Sealed shard -> not written to bundle cache
    assert not (out_dir / "AAA" / "cache" / "archetype_wins_bo1.json").exists()
    # Owner APP_HOME cache was NOT written to
    assert not (owner / "sets" / "AAA" / "cache" / "archetype_wins_bo3.json").exists()
    # Personal-string scan on bundle is clean
    assert bundle_sets.scan_folder(out_dir) == []


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui.widgets import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def test_gui_report_tab_archetype_wins_section_and_no_replay_sets(qapp, tmp_path, monkeypatch):
    """ReportTab renders 'How each archetype wins' cleanly for replay sets and shows a plain message for ECL/FRA."""
    from PySide6.QtWidgets import QApplication, QLabel
    from sealed_lab.gui import workers
    from sealed_lab.gui.report_tab import ReportTab
    from sealed_lab.gui.widgets import ColorPips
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
            SetStatus(
                set_code=sc,
                files=[],
                has_corpus=True,
                has_model=True,
                stale=False,
                n_games={"bo1": 1000, "bo3": 2000},
                formats=["bo1", "bo3"],
                built_at="2026-11-27",
            )
            for sc in ("TST", "ECL", "FRA")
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
                if tab._loaded_key == (sc, fmt) and not tab.task.running:
                    return
                time.sleep(0.01)
            raise AssertionError(f"timed out loading {sc} {fmt}; errors={errors[-1:]}")

        # 1. Set with replay data (TST Bo3)
        wait_loaded("TST", "bo3")
        sec_keys = list(tab._secs.keys())
        # First nav items unchanged
        assert sec_keys[:4] == ["summary", "glance", "pairs", "cards"]
        assert "archetype_wins" in sec_keys

        asec = tab._secs["archetype_wins"]
        assert asec.title == "How each archetype wins"
        assert len(asec.findChildren(ColorPips)) >= 8
        texts = [w.text() for w in asec.findChildren(QLabel)]
        joined = " ".join(texts)
        for needle in (
            "Short (≤7t)",
            "Long (≥11t)",
            "Avg win turn",
            "Mana T1–4",
            "Mana T5+/t",
            "Creatures by T4",
            "Observed in replay games only; the builder does not use these figures.",
            "Sultai",
        ):
            assert needle in joined, needle
        assert "confidence interval" not in joined.lower() and "p-value" not in joined.lower()

        # 2. Sets without replay data (ECL and FRA): plain message, NO empty table
        for no_rep in ("ECL", "FRA"):
            ix = tab.set_combo.findData(no_rep)
            assert ix >= 0
            tab.set_combo.setCurrentIndex(ix)
            tab._apply_set()
            wait_loaded(no_rep, "bo3")
            asec = tab._secs["archetype_wins"]
            joined = " ".join(w.text() for w in asec.findChildren(QLabel))
            assert "No replay data" in joined and no_rep in joined
            assert "Avg win turn" not in joined and "Creatures by T4" not in joined
            assert len(asec.findChildren(ColorPips)) == 0
    finally:
        tab.wait(3000)
        tab.close()
        QApplication.processEvents()
