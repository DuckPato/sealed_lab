"""Themed Sealed events (config.THEMED_SEALED): their games are left out of the data (ingest), counted apart, re-ingested when the
table changes, and a set whose whole Sealed Bo1 is themed is a set without a Bo1 model (draft + Bo3 only)."""
from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from sealed_lab import api, config
from sealed_lab.ingest import corpus, game_data, replay
from sealed_lab.ingest.detect import detect_file, open_binary
from tests._lean import LEAN

SEALED = "game_data_public.TST.Sealed.csv.gz"

# draft_time stamps: the day before the window, its first and last second, the day after, the middle, long after
STAMPS = ["2026-04-20 23:59:59", "2026-04-21 00:00:00", "2026-05-15 23:59:59", "2026-05-16 00:00:00", "2026-05-01 12:00:00",
          "2026-07-01 10:00:00"]
INSIDE = {"2026-04-21 00:00:00", "2026-05-15 23:59:59", "2026-05-01 12:00:00"}


def _dated(src: Path, dst: Path, stamps=STAMPS, event_for=None) -> pl.DataFrame:
    """`src` as a plain CSV whose runs (draft_id) get the `stamps` in turn as their draft_time (`event_for(i)`: optional event_type)."""
    df = pl.read_csv(open_binary(src).read(), infer_schema_length=0)
    ids = sorted(df["draft_id"].unique().to_list())
    st = {d: stamps[i % len(stamps)] for i, d in enumerate(ids)}
    df = df.with_columns(pl.col("draft_id").replace_strict(st, return_dtype=pl.String).alias("draft_time"))
    if event_for is not None:
        ev = {d: event_for(i) for i, d in enumerate(ids)}
        df = df.with_columns(pl.col("draft_id").replace_strict(ev, return_dtype=pl.String).alias("event_type"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(dst)
    t = time.time() + 100
    os.utime(dst, (t, t))
    return df


def test_the_table_and_its_helpers():
    assert set(config.THEMED_SEALED) == {("SOS", "Sealed"), ("TDM", "Sealed"), ("ECL", "Sealed")}
    sos = config.themed_sealed("sos", "Sealed")
    assert sos.name.startswith("Factionalized Sealed") and (sos.first, sos.last) == (date(2026, 4, 21), date(2026, 5, 15))
    assert sos.source.startswith("https://magic.wizards.com/")
    assert config.themed_sealed("TDM", "SealedCombined") is config.THEMED_SEALED[("TDM", "Sealed")]      # a Combined file is the event it extends
    assert (config.THEMED_SEALED[("TDM", "Sealed")].first, config.THEMED_SEALED[("TDM", "Sealed")].last) == (date(2025, 4, 8), date(2025, 5, 12))
    assert config.THEMED_SEALED[("ECL", "Sealed")].source.startswith("17Lands data")
    assert config.themed_sealed("SOS", "TradSealed") is None and config.themed_sealed("TRK", "Sealed") is None
    assert config.themed_sealed(None, "Sealed") is None
    assert config.themed_version("SOS", "Sealed") and config.themed_version("TRK", "Sealed") is None
    assert config.themed_version("SOS", "Sealed") != config.themed_version("TDM", "Sealed")
    assert config.themed_table_version() == config.themed_table_version() and len(config.themed_table_version()) == 10
    assert config.themed_version(None, None) is None and config.themed_version("FRA", "Sealed") is None
    assert sos.dates_text() == "Apr 21 - May 15, 2026"
    line = config.themed_notes([dict(name=sos.name, dates=sos.dates_text(), fmt="bo1", games=42403, pools=900)])
    assert line == ["Left out: 42,403 Sealed Best of 1 games of Factionalized Sealed (Apr 21 - May 15, 2026): themed pools, not regular Sealed."]
    assert config.themed_notes([dict(name="x", dates="d", fmt="bo1", games=0)]) == []


def test_rows_inside_the_window_are_left_out_rows_outside_are_kept(synth_dir, tmp_path):
    df = _dated(synth_dir / SEALED, tmp_path / "d" / "game_data_public.SOS.Sealed.csv")
    info = detect_file(tmp_path / "d" / "game_data_public.SOS.Sealed.csv")
    assert (info.set_code, info.event, info.fmt) == ("SOS", "Sealed", "bo1")
    meta = game_data.process_game_file(info.path, info.fingerprint, info.event, "SOS", tmp_path / "corpus")
    inside = df.filter(pl.col("draft_time").is_in(list(INSIDE)))
    n_in, n_out = inside.height, df.height - inside.height
    assert n_in > 0 and n_out > 0
    left = meta["themed_left_out"]
    assert left["games"] == n_in and left["pools"] == inside["draft_id"].n_unique()
    assert left["name"].startswith("Factionalized Sealed") and left["dates"] == "Apr 21 - May 15, 2026" and left["fmt"] == "bo1"
    assert meta["themed_v"] == config.themed_version("SOS", "Sealed")
    assert meta["rows"] == n_out and meta["rows_read"] == df.height and meta["rows_dropped"] == 0
    sd = game_data.shard_path(tmp_path / "corpus", info.fingerprint)
    g = pl.read_parquet(sd / "games.parquet")
    assert g.height == n_out and set(g["fmt"]) == {"bo1"}
    days = g["draft_time"].dt.date()
    assert ((days < date(2026, 4, 21)) | (days > date(2026, 5, 15))).all()
    assert set(g["draft_id"]).isdisjoint(set(inside["draft_id"]))
    assert set(pl.read_parquet(sd / "pools.parquet")["draft_id"]).isdisjoint(set(inside["draft_id"]))     # the pools of the left-out runs are gone too
    assert set(pl.read_parquet(sd / "pool_audit.parquet")["draft_id"]).isdisjoint(set(inside["draft_id"]))
    assert sum(meta["deck_size_hist"].values()) == n_out and meta["pool_events"] == df["draft_id"].n_unique() - inside["draft_id"].n_unique()


def test_a_set_without_an_entry_loses_nothing(synth_dir, tmp_path):
    df = _dated(synth_dir / SEALED, tmp_path / "d" / "game_data_public.TST.Sealed.csv")
    info = detect_file(tmp_path / "d" / "game_data_public.TST.Sealed.csv")
    meta = game_data.process_game_file(info.path, info.fingerprint, info.event, "TST", tmp_path / "corpus")
    assert meta["themed_left_out"] is None and meta["themed_v"] is None
    assert meta["rows"] == df.height and meta["rows_read"] == df.height
    assert pl.read_parquet(game_data.shard_path(tmp_path / "corpus", info.fingerprint) / "games.parquet").height == df.height
    # an entry's other event of the same set (TradSealed) is not touched either
    info2 = detect_file(_copy_as(tmp_path / "d" / "game_data_public.TST.Sealed.csv", tmp_path / "e" / "game_data_public.SOS.TradSealed.csv"))
    m2 = game_data.process_game_file(info2.path, info2.fingerprint, info2.event, "SOS", tmp_path / "corpus")
    assert m2["themed_left_out"] is None and m2["rows"] == df.height


def _copy_as(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    return dst


def test_a_combined_file_leaves_out_only_the_themed_events_rows(synth_dir, tmp_path):
    out = tmp_path / "c" / "game_data_public.SOS.SealedCombined.csv"
    df = _dated(synth_dir / SEALED, out, stamps=["2026-05-01 12:00:00"],            # every run inside the window
                event_for=lambda i: "ArenaDirect_Sealed" if i % 3 == 0 else "Sealed")
    info = detect_file(out)
    assert info.event == "Sealed"
    meta = game_data.process_game_file(info.path, info.fingerprint, info.event, "SOS", tmp_path / "corpus")
    n_ad = int((df["event_type"] == "ArenaDirect_Sealed").sum())
    assert n_ad > 0 and meta["themed_left_out"]["games"] == df.height - n_ad
    g = pl.read_parquet(game_data.shard_path(tmp_path / "corpus", info.fingerprint) / "games.parquet")
    assert g.height == n_ad and set(g["event"]) == {"ArenaDirect_Sealed"} and set(g["fmt"]) == {config.EXTRA_SEALED_FMT}


def test_every_row_left_out_gives_an_empty_shard_that_merges(synth_dir, tmp_path):
    _dated(synth_dir / SEALED, tmp_path / "d" / "game_data_public.SOS.Sealed.csv", stamps=["2026-05-01 12:00:00"])
    info = detect_file(tmp_path / "d" / "game_data_public.SOS.Sealed.csv")
    meta = game_data.process_game_file(info.path, info.fingerprint, info.event, "SOS", tmp_path / "corpus")
    g = pl.read_parquet(game_data.shard_path(tmp_path / "corpus", info.fingerprint) / "games.parquet")
    assert g.height == 0 and "game_key" in g.columns and "fmt" in g.columns and meta["rows"] == 0
    assert meta["themed_left_out"]["games"] == meta["rows_read"] > 0 and meta["n_decks"] == 0


def test_a_shard_is_ingested_again_when_the_table_version_differs_or_is_missing(synth_dir, tmp_path, monkeypatch):
    out = tmp_path / "d" / "game_data_public.SOS.Sealed.csv"
    _dated(synth_dir / SEALED, out)
    info = detect_file(out)
    cdir = tmp_path / "corpus"
    game_data.process_game_file(info.path, info.fingerprint, info.event, "SOS", cdir)
    assert game_data.shard_valid(cdir, info.fingerprint)
    mp = game_data.shard_path(cdir, info.fingerprint) / "meta.json"
    good = json.loads(mp.read_text(encoding="utf-8"))

    def write(**kw):
        d = dict(good)
        d.update(kw)
        mp.write_text(json.dumps(d), encoding="utf-8")

    write(themed_v="0000000000")                                    # another version of the table
    assert game_data.shard_valid(cdir, info.fingerprint) is None
    write(themed_v=None)                                            # a shard of the version before the table
    assert game_data.shard_valid(cdir, info.fingerprint) is None
    d = dict(good)
    d.pop("themed_v")
    mp.write_text(json.dumps(d), encoding="utf-8")
    assert game_data.shard_valid(cdir, info.fingerprint) is None
    write()
    assert game_data.shard_valid(cdir, info.fingerprint)
    # the window changes in a later release: the shard is stale again
    old = config.THEMED_SEALED[("SOS", "Sealed")]
    new = config.ThemedSealed("SOS", "Sealed", old.name, old.first, date(2026, 5, 20), old.source)
    monkeypatch.setitem(config.THEMED_SEALED, ("SOS", "Sealed"), new)
    assert game_data.shard_valid(cdir, info.fingerprint) is None
    out.unlink()                                                    # ... unless its source file is gone: then it is all there is
    assert game_data.shard_valid(cdir, info.fingerprint)
    monkeypatch.undo()
    # a set with no entry is never re-ingested because of the table
    info2 = detect_file(_dated_tst(synth_dir, tmp_path))
    game_data.process_game_file(info2.path, info2.fingerprint, info2.event, "TST", cdir)
    assert game_data.shard_valid(cdir, info2.fingerprint)


def _dated_tst(synth_dir, tmp_path) -> Path:
    out = tmp_path / "t" / "game_data_public.TST.Sealed.csv"
    _dated(synth_dir / SEALED, out)
    return out


def test_a_replay_shard_follows_the_same_rule(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    cols = ["draft_id", "draft_time", "game_time", "match_number", "game_number", "won", "on_play", "num_turns", "opening_hand", "user_turn_1_eot_user_life"]
    rows = [("a", "2026-05-01 10:00:00", "2026-05-01 10:05:00", "1", "1", "True", "True", "8", "1|2|3", "20"),
            ("b", "2026-06-01 10:00:00", "2026-06-01 10:05:00", "1", "1", "False", "False", "9", "1|2|4", "18")]
    df = pl.DataFrame({c: [r[i] for r in rows] for i, c in enumerate(cols)})
    g, d, c, n, left = replay._extract(df, set(cols), "Sealed", ("2026-04-21", "2026-05-15"))
    assert (n, left, g.height) == (2, 1, 1) and g["draft_id"].to_list() == ["b"]
    assert set(d["gid"] if "gid" in d.columns else d["g"]) <= {1}
    g2, *_rest, left2 = replay._extract(df, set(cols), "Sealed", None)
    assert g2.height == 2 and left2 == 0
    sc = "SOS"
    sp = replay.shard_path(sc, "ab" * 10)
    sp.mkdir(parents=True)
    src = tmp_path / "src.csv"
    src.write_text("x")
    meta = dict(version=replay.REPLAY_VERSION, ok=True, path=str(src), event="Sealed", themed_v=config.themed_version(sc, "Sealed"))
    (sp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert replay.shard_meta(sc, "ab" * 10)
    (sp / "meta.json").write_text(json.dumps(dict(meta, themed_v=None)), encoding="utf-8")
    assert replay.shard_meta(sc, "ab" * 10) is None                  # an older shard of an affected set: ingested again ...
    src.unlink()
    assert replay.shard_meta(sc, "ab" * 10)                          # ... unless its source file is gone


# ---------------------------------------------------------------------------------------------
# a set whose whole Sealed Bo1 is themed: draft + Bo3 only, end to end
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def no_bo1(tmp_path_factory):
    from sealed_lab.model import pipeline
    from sealed_lab.synth.generate import generate

    mp = pytest.MonkeyPatch()
    home = tmp_path_factory.mktemp("nobo1_home")
    syn = tmp_path_factory.mktemp("nobo1_synth")
    mp.setenv("SEALED_LAB_HOME", str(home))
    generate(syn, set_code="SOS", seed=0, scale=0.12, events=("PremierDraft", "TradDraft", "TradSealed", "Sealed"))
    sealed = syn / "game_data_public.SOS.Sealed.csv.gz"
    n_sealed = _dated(sealed, syn / "tmp_sealed.csv", stamps=["2026-05-01 12:00:00"]).height
    sealed.unlink()                                                 # replaced by a plain CSV of the same file name, every run inside the window
    (syn / "tmp_sealed.csv").rename(syn / "game_data_public.SOS.Sealed.csv")
    api.add_files([str(syn)])
    corpus.build_corpus("SOS", n_jobs=2, fetch_scryfall=False)
    meta = pipeline.calculate("SOS", n_jobs=2, n_boot=3, **LEAN)
    yield dict(home=home, synth=syn, meta=meta, n_sealed=n_sealed)
    mp.undo()


def test_the_corpus_records_what_was_left_out_and_has_no_bo1(no_bo1):
    man = corpus.read_manifest("SOS")
    aud = man["audit"]
    assert "bo1" not in aud["n_games_by_fmt"] and aud["n_games_by_fmt"]["bo3"] > 0 and aud["n_games_by_fmt"]["draft"] > 0
    (d,) = aud["left_out"]
    assert d["games"] == no_bo1["n_sealed"] and d["pools"] > 0 and d["event"] == "Sealed" and d["fmt"] == "bo1"
    assert d["name"].startswith("Factionalized Sealed") and d["dates"] == "Apr 21 - May 15, 2026"
    sealed = [f for f in man["files"] if f.get("event") == "Sealed"]
    assert sealed and sealed[0]["themed_v"] == config.themed_version("SOS", "Sealed") and sealed[0]["rows"] == 0


def test_the_chain_skips_the_missing_bo1_stage_and_bo3_takes_its_prior_from_draft(no_bo1):
    meta = no_bo1["meta"]
    assert meta["formats"] == ["bo3"]
    assert "bo1" not in meta["stages"] and meta["stages"]["bo3"]["lam_from"] == "draft"
    assert meta["n_games"].get("bo1", 0) == 0 and meta["n_games"]["bo3"] > 0


def test_status_says_what_was_left_out_and_nothing_offers_bo1(no_bo1):
    st = api.set_status("SOS")
    assert st.formats == ["bo3"] and not st.stale and st.has_model
    assert st.left_out and st.left_out[0].startswith("Left out: ") and "Sealed Best of 1 games of Factionalized Sealed" in st.left_out[0]
    assert "themed pools, not regular Sealed." in st.left_out[0]
    ov = api.set_overview("SOS")
    assert ov["games"].get("bo1", 0) == 0 and ov["games"]["bo3"] > 0
    with pytest.raises(ValueError):
        api.set_report("SOS", "bo1")
    assert api.set_report("SOS", "bo3")["fmt"] == "bo3"
    cmp1 = api.format_compare("SOS", "bo1")
    assert cmp1["available"] is False and "Factionalized Sealed" in cmp1["reason"] and "left out" in cmp1["reason"]
    assert corpus.no_sealed_reason("SOS", "bo1") == cmp1["reason"]
    assert corpus.no_sealed_reason("SOS", "bo3") == ""
    assert api.pair_cards("SOS", "bo1")["available"] is False
    assert api.draft_stats("SOS", "bo1")["value_fmt"] == "bo3"
    assert all(e["fmt"] != "bo1" for e in api.deck_search_events("SOS"))
    api.cross_set(["SOS"])                                           # (must not raise; the lessons need several sets)


def test_a_status_of_a_home_built_before_the_table_asks_for_a_calculation(no_bo1):
    p = corpus.manifest_path("SOS")
    man = json.loads(p.read_text(encoding="utf-8"))
    for f in man["files"]:
        f.pop("themed_v", None)
    p.write_text(json.dumps(man), encoding="utf-8")
    st = api.set_status("SOS")
    assert st.stale and any("themed Sealed event" in x for x in st.pending)
    # a rebuild (every shard is stale: it has no version either) puts it right; here the quick path is checked on a restored manifest
    for f in man["files"]:
        if f.get("event") == "Sealed":
            f["themed_v"] = config.themed_version("SOS", "Sealed")
    p.write_text(json.dumps(man), encoding="utf-8")
    assert not api.set_status("SOS").stale


def test_the_bundle_tool_copes_with_a_set_without_a_bo1_model(no_bo1, tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import bundle_sets

    cache = config.cache_dir("SOS")
    for name in ("report_bo1.json", "mulligan_summary_bo1.json", "archetype_proj_bo1.json"):      # leftovers of a model that still had a Bo1
        (cache / name).write_text("{}", encoding="utf-8")
    info = bundle_sets._copy_set("SOS", tmp_path / "out", with_written=False)
    assert info["built_at"]
    shipped = {p.name for p in (tmp_path / "out" / "SOS" / "cache").iterdir()}
    assert "report_bo3.json" in shipped and not any(n.endswith("_bo1.json") and not n.startswith("format_compare") for n in shipped)
    man = json.loads((tmp_path / "out" / "SOS" / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    assert man["audit"]["left_out"][0]["games"] > 0 and "source" not in man["audit"]["left_out"][0]
