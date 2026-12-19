"""Competitive Arena events (config.COMPETITIVE_SEALED_EVENTS / COMPETITIVE_DRAFT_EVENTS): recognised by name, offered and scanned
as game files, a file of a competitive Sealed event on its own is set aside like those rows of a Combined file (fmt "bo1x", in no
model), and Deck Search lists them with plain names, grouped after the queues, Bo3 where the event plays Bo3."""
from __future__ import annotations

import os
import time
from pathlib import Path

import polars as pl
import pytest

from sealed_lab import api, config, deck_search
from sealed_lab.ingest import datasets, folders, game_data
from sealed_lab.ingest.datasets import RemoteFile
from sealed_lab.ingest.detect import detect_file, open_binary


def test_names_formats_and_bo3():
    for ev in config.COMPETITIVE_SEALED_EVENTS:
        assert config.event_format(ev) in ("bo1", "bo3") and not config.combined_keeps(ev, "Sealed")
    for ev in config.COMPETITIVE_DRAFT_EVENTS:
        assert config.event_format(ev) == "draft" and config.is_extra_draft_event(ev)
        assert config.combined_keeps(ev, "PremierDraft")            # an extra draft event: left to the extra-draft hold-out test
    assert config.is_bo3_event("Qualifier_D1_Sealed") and config.is_bo3_event("QualifierPlayInTradSealed")
    assert config.is_bo3_event("TradSealed") and not config.is_bo3_event("QualifierPlayInSealed")
    assert not config.is_bo3_event("LimitedChampionshipQualifier_Draft1") and not config.is_bo3_event(None)
    assert deck_search.is_bo3_event("Qualifier_D2_Sealed")


def test_deck_search_labels_and_order():
    lab = deck_search.event_label
    assert lab("LimitedChampionshipQualifier_Draft1") == "Limited Championship Qualifier Draft 1 (Bo1)"
    assert lab("Qualifier_D1_Sealed") == "Qualifier Weekend Day 1 Sealed (Bo3)"
    assert lab("QualifierPlayInTradSealed") == "Qualifier Play-In Traditional Sealed (Bo3)"
    order = deck_search.EVENT_ORDER
    draft = [e for e in order if config.event_format(e) == "draft"]
    assert order[:len(draft)] == draft                               # draft events first, then Sealed
    assert order.index("Sealed") < order.index("TradSealed") < min(order.index(e) for e in config.COMPETITIVE_SEALED_EVENTS)
    assert order.index("PremierDraft") < min(order.index(e) for e in config.COMPETITIVE_DRAFT_EVENTS)
    assert set(config.COMPETITIVE_SEALED_EVENTS + config.COMPETITIVE_DRAFT_EVENTS) <= set(order)


def test_downloads_offer_and_scan_competitive_game_files_only():
    host = datasets.DOWNLOAD_HOST.rstrip("/")

    def rf(kind, ev):
        return RemoteFile(f"{host}/analysis_data/{kind}_data/{kind}_data_public.FRA.{ev}.csv.gz",
                          f"{kind}_data_public.FRA.{ev}.csv.gz", kind, "FRA", ev, "2026-12-20")
    for ev in config.COMPETITIVE_SEALED_EVENTS + config.COMPETITIVE_DRAFT_EVENTS:
        assert datasets._wanted(rf("game", ev), False), ev
        assert not datasets._wanted(rf("draft", ev), False) and not datasets._wanted(rf("replay", ev), False)
        assert folders._scanned("game", ev) and not folders._scanned("replay", ev)
    assert not datasets._wanted(rf("game", "PickTwoDraft"), False)      # the extra queue events are still not offered
    assert datasets._wanted(rf("game", "Sealed"), False)


def _event_copy(src: Path, dst: Path, event: str) -> Path:
    """`src` as a file of `event` alone (every row's event_type and draft_id changed, so its runs are its own)."""
    df = pl.read_csv(open_binary(src).read(), infer_schema_length=0)
    df = df.with_columns(pl.lit(event).alias("event_type"), (pl.lit("q") + pl.col("draft_id")).alias("draft_id"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(dst)
    t = time.time() + 100
    os.utime(dst, (t, t))
    return dst


def test_a_competitive_sealed_file_on_its_own_is_set_aside(synth_dir, tmp_path):
    out = _event_copy(synth_dir / "game_data_public.TST.TradSealed.csv.gz",
                      tmp_path / "c" / "game_data_public.TST.Qualifier_D1_Sealed.csv", "Qualifier_D1_Sealed")
    info = detect_file(out)
    assert (info.kind, info.event) == ("game", "Qualifier_D1_Sealed")
    meta = game_data.process_game_file(str(out), info.fingerprint, info.event, "TST", tmp_path / "corpus")
    g = pl.read_parquet(tmp_path / "corpus" / "_shards" / info.fingerprint / "games.parquet")
    assert g.height > 0 and g["fmt"].unique().to_list() == [config.EXTRA_SEALED_FMT]
    assert g["event"].unique().to_list() == ["Qualifier_D1_Sealed"]
    assert meta["rows"] == 0 and meta["rows_extra"] == g.height and meta["set_aside_events"] == {"Qualifier_D1_Sealed": g.height}


@pytest.fixture(scope="module")
def qual_home(synth_dir, tmp_path_factory):
    from sealed_lab.ingest.corpus import build_corpus

    base = tmp_path_factory.mktemp("qual")
    f = _event_copy(synth_dir / "game_data_public.TST.TradSealed.csv.gz", base / "f" / "game_data_public.TST.Qualifier_D1_Sealed.csv",
                    "Qualifier_D1_Sealed")
    mp = pytest.MonkeyPatch()
    try:
        mp.setenv("SEALED_LAB_HOME", str(base / "home"))
        api.add_files([str(synth_dir)])
        api.add_files([str(f)])
        build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    finally:
        mp.undo()
    return base / "home"


def test_deck_search_lists_the_file_and_no_model_reads_it(qual_home, monkeypatch):
    from sealed_lab.ingest.corpus import load_corpus

    monkeypatch.setenv("SEALED_LAB_HOME", str(qual_home))
    deck_search.clear_cache()
    try:
        evs = {e["event"]: e for e in deck_search.events("TST")}
        q = evs["Qualifier_D1_Sealed"]
        assert q["fmt"] == config.EXTRA_SEALED_FMT and q["bo3"] and q["n_runs"] > 0
        assert q["label"] == "Qualifier Weekend Day 1 Sealed (Bo3)"
        r = deck_search.search("TST", None, events=["Qualifier_D1_Sealed"], min_games=1, limit=0, with_analytics=False)
        assert r["total"] > 0 and {x["event"] for x in r["results"]} == {"Qualifier_D1_Sealed"}
        g = load_corpus("TST")["games"]
        g = g.collect() if isinstance(g, pl.LazyFrame) else g
        assert "Qualifier_D1_Sealed" not in set(g["event"].unique().to_list())      # the model view leaves it out
    finally:
        deck_search.clear_cache()
