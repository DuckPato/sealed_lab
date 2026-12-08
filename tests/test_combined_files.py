"""17Lands "Combined" files (from TRK on): PremierDraftCombined = PremierDraft + ContenderDraft, SealedCombined = Sealed +
ArenaDirect_Sealed + QualifierPlayInSealed.  Filed under the event they extend, each row read with its own event, the other Sealed
events set aside, the extra draft events left to the extra-draft hold-out test."""
from __future__ import annotations

import os
import time
from pathlib import Path

import polars as pl

from sealed_lab import api, config
from sealed_lab.ingest import datasets, game_data, registry
from sealed_lab.ingest.datasets import RemoteFile
from sealed_lab.ingest.detect import detect_file, open_binary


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


def test_sealed_combined_sets_the_other_sealed_events_aside(synth_dir, tmp_path):
    out, n_other = _combined_copy(synth_dir / "game_data_public.TST.Sealed.csv.gz",
                                  tmp_path / "c" / "game_data_public.TST.SealedCombined.csv", "ArenaDirect_Sealed")
    info = detect_file(out)
    assert (info.kind, info.event, info.fmt) == ("game", "Sealed", "bo1") and "combined" in info.note
    meta = game_data.process_game_file(str(out), info.fingerprint, info.event, "TST", tmp_path / "corpus")
    assert meta["set_aside_events"] == {"ArenaDirect_Sealed": n_other} and n_other > 0
    g = pl.read_parquet(tmp_path / "corpus" / "_shards" / info.fingerprint / "games.parquet")
    assert g["event"].unique().to_list() == ["Sealed"] and g.height == meta["rows_read"] - meta["rows_dropped"] - n_other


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
