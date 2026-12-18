"""17Lands "Combined" files (from TRK on): PremierDraftCombined = PremierDraft + ContenderDraft, SealedCombined = Sealed +
ArenaDirect_Sealed + QualifierPlayInSealed.  Filed under the event they extend, each row read with its own event, the other Sealed
events set aside, the extra draft events left to the extra-draft hold-out test."""
from __future__ import annotations

import os
import time
from pathlib import Path

import polars as pl
import pytest

from sealed_lab import api, config
from sealed_lab.ingest import datasets, game_data, registry
from sealed_lab.ingest.datasets import RemoteFile
from sealed_lab.ingest.detect import detect_file, open_binary
from tests._lean import LEAN


def test_event_names():
    assert config.canonical_event("PremierDraftCombined") == "PremierDraft"
    assert config.canonical_event("SealedCombined") == "Sealed"
    assert config.canonical_event("TradSealed") == "TradSealed" and config.canonical_event("FooCombined") == "FooCombined"
    assert config.is_combined_file("x/game_data_public.TRK.SealedCombined.csv.gz")
    assert not config.is_combined_file("x/game_data_public.TRK.Sealed.csv.gz")
    assert config.combined_keeps("ContenderDraft", "PremierDraft") and config.combined_keeps("PremierDraft", "PremierDraft")
    assert config.combined_keeps("Sealed", "Sealed") and not config.combined_keeps("ArenaDirect_Sealed", "Sealed")
    assert not config.combined_keeps("QualifierPlayInSealed", "Sealed")


def _combined_copy(src: Path, dst: Path, other: str, every: int = 3) -> tuple[Path, int]:
    """`src` with `event_type` = `other` on every `every`-th row, written as a Combined file; returns (path, rows changed)."""
    df = pl.read_csv(open_binary(src).read(), infer_schema_length=0)
    df = df.with_columns(pl.when(pl.int_range(pl.len()) % every == 0).then(pl.lit(other)).otherwise(pl.col("event_type"))
                         .alias("event_type"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(dst)
    t = time.time() + 100
    os.utime(dst, (t, t))
    return dst, int((df["event_type"] == other).sum())


def test_sealed_combined_keeps_the_other_sealed_events_as_their_own_format(synth_dir, tmp_path):
    out, n_other = _combined_copy(synth_dir / "game_data_public.TST.Sealed.csv.gz",
                                  tmp_path / "c" / "game_data_public.TST.SealedCombined.csv", "ArenaDirect_Sealed")
    info = detect_file(out)
    assert (info.kind, info.event, info.fmt) == ("game", "Sealed", "bo1") and "combined" in info.note
    meta = game_data.process_game_file(str(out), info.fingerprint, info.event, "TST", tmp_path / "corpus")
    assert meta["set_aside_events"] == {"ArenaDirect_Sealed": n_other} and n_other > 0 and meta["combined_v"] == 1
    g = pl.read_parquet(tmp_path / "corpus" / "_shards" / info.fingerprint / "games.parquet")
    # kept, not dropped: the extra events keep their names and carry fmt "bo1x"; the model rows are what they were
    assert sorted(g["event"].unique().to_list()) == ["ArenaDirect_Sealed", "Sealed"]
    assert g.filter(pl.col("event") == "ArenaDirect_Sealed")["fmt"].unique().to_list() == [config.EXTRA_SEALED_FMT]
    assert n_other == (g["fmt"] == "bo1x").sum()
    assert g.filter(pl.col("event") == "Sealed")["fmt"].unique().to_list() == ["bo1"]
    assert g.height == meta["rows_read"] - meta["rows_dropped"]
    assert meta["rows"] == g.height - n_other and meta["rows_extra"] == n_other
    assert sum(meta["deck_size_hist"].values()) == meta["rows"]                  # the model statistics leave the extra rows out
    b = pl.read_parquet(tmp_path / "corpus" / "_shards" / info.fingerprint / "builds.parquet")
    assert set(b.filter(pl.col("fmt") == "bo1x")["event"].to_list()) == {"ArenaDirect_Sealed"}


def test_a_combined_shard_without_the_other_events_is_ingested_again(synth_dir, tmp_path):
    import json

    out, _ = _combined_copy(synth_dir / "game_data_public.TST.Sealed.csv.gz",
                            tmp_path / "c" / "game_data_public.TST.SealedCombined.csv", "QualifierPlayInSealed")
    info = detect_file(out)
    game_data.process_game_file(str(out), info.fingerprint, info.event, "TST", tmp_path / "corpus")
    assert game_data.shard_valid(tmp_path / "corpus", info.fingerprint)
    mp = game_data.shard_path(tmp_path / "corpus", info.fingerprint) / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta.pop("combined_v")                                  # a shard of the version that dropped those rows
    mp.write_text(json.dumps(meta), encoding="utf-8")
    assert game_data.shard_valid(tmp_path / "corpus", info.fingerprint) is None
    out.unlink()                                            # ... whose source file is gone stays valid: it is all there is
    assert game_data.shard_valid(tmp_path / "corpus", info.fingerprint)


def test_premier_combined_keeps_contender_draft_as_an_extra_event(synth_dir, tmp_path):
    from sealed_lab.model import pipeline

    out, n_other = _combined_copy(synth_dir / "game_data_public.TST.PremierDraft.csv.gz",
                                  tmp_path / "c" / "game_data_public.TST.PremierDraftCombined.csv", "ContenderDraft", every=5)
    info = detect_file(out)
    assert (info.event, info.fmt) == ("PremierDraft", "draft")
    meta = game_data.process_game_file(str(out), info.fingerprint, info.event, "TST", tmp_path / "corpus")
    assert meta["set_aside_events"] == {}
    g = pl.read_parquet(tmp_path / "corpus" / "_shards" / info.fingerprint / "games.parquet")
    assert set(g["event"].unique().to_list()) == {"PremierDraft", "ContenderDraft"}
    assert pipeline.extra_draft_events(g) == {"ContenderDraft": int((g["event"] == "ContenderDraft").sum())}
    assert config.is_extra_draft_event("ContenderDraft")


def test_a_combined_file_replaces_the_plain_one(synth_dir, home, tmp_path):
    api.add_files([str(synth_dir)])
    plain = next(f for f in registry.files("TST", include_shared=False) if f.kind == "game" and f.event == "Sealed")
    out, _ = _combined_copy(synth_dir / "game_data_public.TST.Sealed.csv.gz",
                            tmp_path / "c" / "game_data_public.TST.SealedCombined.csv", "QualifierPlayInSealed")
    info = api.add_files([str(out)])[0]
    sealed = [f for f in registry.files("TST", include_shared=False) if f.kind == "game" and f.event == "Sealed"]
    assert [f.path for f in sealed] == [str(out)] and plain.path not in {f.path for f in registry.files("TST")}
    assert info.event == "Sealed"


def test_an_entry_filed_under_the_combined_name_is_read_as_its_event(home):
    registry.ensure_tracked("TST")
    p = config.set_dir("TST") / "registry.json"
    p.write_text('{"version": 1, "files": [{"path": "d/game_data_public.TST.SealedCombined.csv.gz", "kind": "game", '
                 '"set_code": "TST", "event": "SealedCombined", "fmt": "bo1", "size": 1, "fingerprint": "ab"}]}', encoding="utf-8")
    assert [(f.event, f.fmt) for f in registry.files("TST", include_shared=False)] == [("Sealed", "bo1")]


def test_downloads_offer_the_combined_file_not_the_plain_one():
    host = datasets.DOWNLOAD_HOST.rstrip("/")
    rf = lambda kind, ev: RemoteFile(f"{host}/analysis_data/{kind}_data/{kind}_data_public.TRK.{ev}.csv.gz",  # noqa: E731
                                     f"{kind}_data_public.TRK.{ev}.csv.gz", kind, "TRK", ev, "2026-12-08")
    files = [rf("game", "Sealed"), rf("game", "SealedCombined"), rf("game", "PremierDraftCombined"), rf("draft", "PremierDraftCombined"),
             rf("game", "TradSealed"), rf("game", "PickTwoDraft")]
    assert datasets._wanted(rf("game", "SealedCombined"), False) and not datasets._wanted(rf("game", "PickTwoDraft"), False)
    names = [r.name for r in datasets._candidates(files, {}, {"TRK"})]
    assert names == ["game_data_public.TRK.SealedCombined.csv.gz", "game_data_public.TRK.PremierDraftCombined.csv.gz",
                     "draft_data_public.TRK.PremierDraftCombined.csv.gz", "game_data_public.TRK.TradSealed.csv.gz"]


def test_the_folder_scan_registers_combined_files():
    from sealed_lab.ingest import folders

    assert folders._scanned("game", "SealedCombined") and folders._scanned("draft", "PremierDraftCombined")
    assert not folders._scanned("draft", "PickTwoDraftCombined")


# ---------------------------------------------------------------------------------------------
# the extra Sealed events in the corpus: visible to Deck Search and the Format Explorer, invisible to every model
# ---------------------------------------------------------------------------------------------

def _runs_copy(src: Path, dst: Path, other: str, blank: bool, every: int = 3) -> tuple[Path, int]:
    """`src` as a SealedCombined file whose every `every`-th run (draft_id) is an `other` event.  With `blank`, those rows lose their
    result instead, so the ingest drops them (the model's view without them, with the very same game numbering)."""
    df = pl.read_csv(open_binary(src).read(), infer_schema_length=0)
    ids = sorted(df["draft_id"].unique().to_list())
    m = df["draft_id"].is_in(ids[::every])
    df = df.with_columns(pl.when(m).then(pl.lit(other)).otherwise(pl.col("event_type")).alias("event_type"))
    if blank:
        df = df.with_columns(pl.when(m).then(pl.lit(None, dtype=pl.String)).otherwise(pl.col("won")).alias("won"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(dst)
    return dst, int(m.sum())


@pytest.fixture(scope="module")
def two_homes(synth_dir, tmp_path_factory):
    """Two homes built from the same synthetic set: `with` = the Sealed file is a Combined one whose every third run is an
    ArenaDirect_Sealed run; `without` = the same file, those rows without a result (dropped at ingest, as every such row was
    before they were kept)."""
    from sealed_lab.ingest.corpus import build_corpus

    out: dict = {}
    mp = pytest.MonkeyPatch()
    try:
        for name, blank in (("with", False), ("without", True)):
            base = tmp_path_factory.mktemp(f"extra_{name}")
            f, n = _runs_copy(synth_dir / "game_data_public.TST.Sealed.csv.gz", base / "f" / "game_data_public.TST.SealedCombined.csv",
                              "ArenaDirect_Sealed", blank)
            mp.setenv("SEALED_LAB_HOME", str(base / "home"))
            api.add_files([str(synth_dir)])
            api.add_files([str(f)])                       # replaces the plain Sealed file
            build_corpus("TST", n_jobs=2, fetch_scryfall=False)
            out[name] = base / "home"
            out["n_extra_games"] = n
    finally:
        mp.undo()
    return out


@pytest.fixture()
def with_extra(two_homes, monkeypatch):
    from sealed_lab import deck_search

    monkeypatch.setenv("SEALED_LAB_HOME", str(two_homes["with"]))
    deck_search.clear_cache()
    yield two_homes
    deck_search.clear_cache()


def _frames(c: dict) -> dict[str, pl.DataFrame]:
    """The tables, without what differs between two homes whose files differ (the file fingerprint `src`, and the file tag in the
    high bits of game_key: the row number in the file stays, so the game numbering is compared)."""
    out = {k: (v.collect() if isinstance(v, pl.LazyFrame) else v) for k, v in c.items() if k != "cards"}
    out["games"] = out["games"].drop("src").with_columns(pl.col("game_key") & ((1 << 36) - 1))
    out["hands"] = out["hands"].with_columns(pl.col("game_key") & ((1 << 36) - 1))
    return out


def test_the_model_view_of_the_corpus_is_what_it_was_without_the_extra_events(two_homes, monkeypatch):
    from sealed_lab.ingest.corpus import load_corpus, read_manifest

    monkeypatch.setenv("SEALED_LAB_HOME", str(two_homes["with"]))
    c_with = _frames(load_corpus("TST"))
    man_with = read_manifest("TST")
    full = _frames(load_corpus("TST", extra_events=True))
    monkeypatch.setenv("SEALED_LAB_HOME", str(two_homes["without"]))
    c_without = _frames(load_corpus("TST"))
    man_without = read_manifest("TST")
    assert "bo1x" not in c_with["games"]["fmt"].unique().to_list()
    for t, df in c_without.items():
        assert c_with[t].equals(df), t                                  # games, decks, deck_cards, builds, pools, pool_audit, hands
    # the whole corpus has them, as their own events with their decks, pools and hands
    ex = full["games"].filter(pl.col("fmt") == "bo1x")
    assert ex.height == two_homes["n_extra_games"] > 0 and ex["event"].unique().to_list() == ["ArenaDirect_Sealed"]
    assert full["games"].height == c_with["games"].height + ex.height
    assert set(ex["deck_key"].to_list()) <= set(full["decks"]["deck_key"].to_list())
    assert set(ex["draft_id"].to_list()) <= set(full["pools"]["draft_id"].to_list())
    assert set(ex["game_key"].to_list()) & set(full["hands"]["game_key"].to_list())
    assert full["decks"].height > c_with["decks"].height
    # every audit number of the manifest is the model's: the extra games are counted apart
    for k in ("n_games_by_fmt", "unique_decks", "unique_builds", "pool_invariance_rate", "pool_events", "deck_size_hist", "hand_violation_rate"):
        assert man_with["audit"][k] == man_without["audit"][k], k
    assert man_with["audit"]["extra_games"] == {"ArenaDirect_Sealed": two_homes["n_extra_games"]} and man_without["audit"]["extra_games"] == {}
    assert not [w for w in man_with["warnings"] if "bo1x" in w]


def test_no_model_value_changes_when_the_extra_events_are_in_the_file(two_homes, monkeypatch):
    """The models cannot see the extra Sealed events: a calculation from the file with them gives the same card values."""
    from sealed_lab.model import pipeline

    vals = {}
    for name in ("with", "without"):
        monkeypatch.setenv("SEALED_LAB_HOME", str(two_homes[name]))
        meta = pipeline.calculate("TST", n_jobs=2, n_boot=2, quick=True, **{**pipeline.QUICK_OPTIONS, **LEAN})
        vals[name] = (pl.read_parquet(config.model_dir("TST") / "cards.parquet"), meta)
        assert "bo1x" not in meta["formats"] and "bo1x" not in (meta.get("n_games") or {})
    assert vals["with"][0].equals(vals["without"][0])
    assert vals["with"][1]["formats"] == vals["without"][1]["formats"] and vals["with"][1]["n_games"] == vals["without"][1]["n_games"]
    monkeypatch.setenv("SEALED_LAB_HOME", str(two_homes["with"]))
    st = api.set_status("TST")
    assert "bo1x" not in st.formats and "bo1x" not in st.n_games and st.n_extra_games == two_homes["n_extra_games"]


def test_deck_search_shows_the_extra_events(with_extra):
    from sealed_lab import deck_search

    evs = {e["event"]: e for e in deck_search.events("TST")}
    ad = evs["ArenaDirect_Sealed"]
    assert ad["label"] == "Arena Direct Sealed (Bo1)" and ad["fmt"] == "bo1x" and not ad["bo3"] and ad["n_runs"] > 0
    assert evs["Sealed"]["fmt"] == "bo1" and list(evs).index("ArenaDirect_Sealed") == list(evs).index("Sealed") + 1
    assert ad["n_games"] == with_extra["n_extra_games"]
    r = deck_search.search("TST", None, events=["ArenaDirect_Sealed"], min_games=1, limit=0, with_analytics=False)
    assert r["total"] > 0 and {x["event"] for x in r["results"]} == {"ArenaDirect_Sealed"}
    assert all(x["fmt"] == "bo1x" for x in r["results"])
    sb = next(x for x in r["results"] if x["sideboard"])
    name = sb["sideboard"][0]["name"]
    # "Pool only": the card is in the run's pool and not in its main deck
    p = deck_search.search("TST", None, events=["ArenaDirect_Sealed"], in_pool_only=[name], min_games=1, limit=0, with_analytics=False)
    assert p["total"] > 0
    for x in p["results"][:50]:
        assert name in {d["name"] for d in x["sideboard"]} and name not in {d["name"] for d in x["main"]}
    # the model's scores never apply to them
    assert all(x.get("model_score") is None for x in r["results"])
    # the other events still answer as before
    s = deck_search.search("TST", None, events=["Sealed"], min_games=1, limit=0, with_analytics=False)
    assert s["total"] > 0 and {x["event"] for x in s["results"]} == {"Sealed"} and all(x["fmt"] == "bo1" for x in s["results"])


def test_format_explorer_data_for_the_extra_events(with_extra):
    from sealed_lab import pair_cards

    assert "bo1x" in pair_cards.FORMATS
    res = pair_cards.pair_cards("TST", "bo1x", refresh=True)
    assert res["fmt"] == "bo1x" and res["available"] and res["n_games"] > 0
    plain = pair_cards.pair_cards("TST", "bo1", refresh=True)
    assert plain["available"] and plain["n_games"] > 0 and plain["n_games"] != res["n_games"]
