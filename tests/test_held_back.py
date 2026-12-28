"""New data that breaks a calculation is held back, not allowed to fail the set (ingest/held.py, api.calculate_set);
card names with quotes read from game files (TRK's Dr. Leonard "Bones" McCoy)."""
from __future__ import annotations

import gzip
import os
import time
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from sealed_lab import api
from sealed_lab.ingest import game_data, held, registry
from sealed_lab.ingest.corpus import build_corpus
from sealed_lab.ingest.detect import detect_file, open_binary, read_csv_block
from sealed_lab.procguard import Stalled


def test_read_csv_block_keeps_names_with_quotes_commas_and_accents():
    header = ["won", 'deck_Dr. Leonard "Bones" McCoy', "deck_Aldric, Dawn's Herald", "deck_Jötun"]
    df = read_csv_block(header, b"True,1,0,2\nFalse,0,1,0\n", header[1:], {c: pl.Int16 for c in header[1:]})
    assert df.columns == header[1:] and df['deck_Dr. Leonard "Bones" McCoy'].to_list() == [1, 0]
    assert df.schema["deck_Jötun"] == pl.Int16


def test_a_card_name_with_quotes_is_read_from_a_game_file(synth_dir, tmp_path):
    src = synth_dir / "game_data_public.TST.TradSealed.csv.gz"
    df = pl.read_csv(open_binary(src).read(), infer_schema_length=0)
    old = next(c[len("deck_"):] for c in df.columns if c.startswith("deck_") and c[len("deck_"):] not in ("Plains", "Island")
               and df[c].cast(pl.Int32).sum() > 0)
    new = f'Dr. "{old}" McCoy'
    df = df.rename({c: c.replace(old, new) for c in df.columns if c.endswith("_" + old)})
    out = tmp_path / "q" / "game_data_public.TST.TradSealed.csv"
    out.parent.mkdir()
    df.write_csv(out)                                       # writes the header field quoted, inner quotes doubled
    assert b'""' in out.read_bytes().split(b"\n", 1)[0]
    info = detect_file(out)
    meta = game_data.process_game_file(str(out), info.fingerprint, "TradSealed", "TST", tmp_path / "c")
    assert new in meta["names"] and meta["rows"] == df.height
    dc = pl.read_parquet(tmp_path / "c" / "_shards" / info.fingerprint / "deck_cards.parquet")
    i = meta["names"].index(new)
    col = [c for c in dc.columns if c not in ("deck_key", "n")][0]
    assert dc.filter(pl.col(col) == i).height > 0


def _broken_copy(src: Path, dst: Path) -> Path:
    """A game file with text where card counts belong (as if 17Lands changed the layout)."""
    raw = open_binary(src).read().decode("utf-8")
    head, rest = raw.split("\n", 1)
    rows = rest.splitlines()
    i = next(k for k, h in enumerate(head.split(",")) if h.startswith("deck_"))
    for r in range(0, len(rows), 7):
        f = rows[r].split(",")
        f[i] = "two"
        rows[r] = ",".join(f)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    t = time.time() + 100
    os.utime(dst, (t, t))
    return dst


def test_an_unreadable_new_file_is_held_back_and_the_rest_is_built(synth_dir, home, tmp_path):
    api.add_files([str(synth_dir)])
    bad = _broken_copy(synth_dir / "game_data_public.TST.TradSealed.csv.gz", tmp_path / "new" / "game_data_public.TST.TradSealed.csv.gz")
    info = api.add_files([str(bad)])[0]
    man = build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    assert {f["event"] for f in man["files"] if f["kind"] == "game"} == {"PremierDraft", "TradDraft", "Sealed"}
    hb = held.held("TST")
    assert list(hb) == [info.fingerprint] and "Error" in hb[info.fingerprint]["reason"]
    assert info.fingerprint not in {f.fingerprint for f in registry.files("TST")}
    assert info.fingerprint in {f.fingerprint for f in registry.files("TST", include_held=True)}
    st = api.set_status("TST")
    assert bad.name in st.held_back and "calculated without it" in st.held_back and "app update" in st.held_back
    assert not any(bad.name in p for p in st.pending)        # set aside: not a pending recalculation
    # the next build does not try it again (same app version) and stays up to date
    m2 = build_corpus("TST", n_jobs=1, fetch_scryfall=False)
    assert m2["up_to_date"]


def test_holds_expire_with_an_app_update(home, monkeypatch):
    f = SimpleNamespace(path="x/game_data_public.TST.Sealed.csv.gz", kind="game", fingerprint="abc")
    held.hold("TST", [f], "ValueError: boom")
    assert set(held.held("TST")) == {"abc"} and "1 new data file is" in held.message("TST")
    monkeypatch.setattr(held, "__version__", "99.0.0")
    assert held.held("TST") == {} and held.message("TST") is None
    monkeypatch.undo()
    held.release("TST", ["abc"])
    assert held.held("TST") == {}


def test_calculation_is_retried_without_the_new_files(home, monkeypatch):
    new = [SimpleNamespace(path="d/game_data_public.TST.TradDraft.csv.gz", kind="game", fingerprint="f1")]
    calls = []

    def calc(sc, progress, cancel, **kw):
        calls.append(set(held.held(sc)))
        if not held.held(sc):
            raise KeyError("opening_hand_X")
        return "ok"

    monkeypatch.setattr(api, "_calculate_set", calc)
    monkeypatch.setattr(api, "_new_input_files", lambda sc: [f for f in new if f.fingerprint not in held.held(sc)])
    assert api.calculate_set("TST") == "ok"
    assert calls == [set(), {"f1"}] and "KeyError" in held.held("TST")["f1"]["reason"]


@pytest.mark.parametrize("error", [Stalled(), MemoryError("no memory")])
def test_out_of_memory_does_not_set_the_new_files_aside(home, monkeypatch, error):
    new = [SimpleNamespace(path="d/replay_data_public.TST.Sealed.csv.gz", kind="replay", fingerprint="f1")]
    n = []

    def calc(sc, progress, cancel, **kw):
        n.append(1)
        raise error

    monkeypatch.setattr(api, "_calculate_set", calc)
    monkeypatch.setattr(api, "_new_input_files", lambda sc: list(new))
    with pytest.raises(type(error)):
        api.calculate_set("TST")
    assert n == [1] and held.held("TST") == {}


def test_when_it_fails_without_the_new_files_too_the_hold_is_lifted(home, monkeypatch):
    new = [SimpleNamespace(path="d/game_data_public.TST.TradDraft.csv.gz", kind="game", fingerprint="f1")]
    n = []

    def calc(sc, progress, cancel, **kw):
        n.append(1)
        raise RuntimeError("first" if len(n) == 1 else "second")

    monkeypatch.setattr(api, "_calculate_set", calc)
    monkeypatch.setattr(api, "_new_input_files", lambda sc: list(new))
    with pytest.raises(RuntimeError, match="first"):
        api.calculate_set("TST")
    assert len(n) == 2 and held.held("TST") == {}


def test_without_new_files_the_error_is_raised_at_once(home, monkeypatch):
    n = []

    def calc(sc, progress, cancel, **kw):
        n.append(1)
        raise RuntimeError("model bug")

    monkeypatch.setattr(api, "_calculate_set", calc)
    monkeypatch.setattr(api, "_new_input_files", lambda sc: [])
    with pytest.raises(RuntimeError, match="model bug"):
        api.calculate_set("TST")
    assert n == [1]


def test_an_unreadable_update_keeps_the_previous_version_in_use(synth_dir, home, tmp_path):
    api.add_files([str(synth_dir)])
    m1 = build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    old = next(f for f in m1["files"] if f["kind"] == "game" and f["event"] == "TradSealed")
    n_old = load_rows("TradSealed")
    bad = _broken_copy(synth_dir / "game_data_public.TST.TradSealed.csv.gz", tmp_path / "upd" / "game_data_public.TST.TradSealed.csv.gz")
    info = api.add_files([str(bad)])[0]
    assert "replaces" in info.note
    m2 = build_corpus("TST", n_jobs=2, fetch_scryfall=False)
    ts = [f for f in m2["files"] if f["kind"] == "game" and f["event"] == "TradSealed"]
    assert [f["fingerprint"] for f in ts] == [old["fingerprint"]] and ts[0]["status"] == "cached"
    assert load_rows("TradSealed") == n_old
    st = api.set_status("TST")
    assert "with the previous version of it" in st.held_back and not any("new" in p or "replaced" in p for p in st.pending)
    assert old["fingerprint"] in {f.fingerprint for f in registry.files("TST")}
    assert build_corpus("TST", n_jobs=1, fetch_scryfall=False)["up_to_date"]


def load_rows(event: str) -> int:
    from sealed_lab.ingest.corpus import load_corpus

    return load_corpus("TST")["games"].filter(pl.col("event") == event).collect().height


def test_the_sets_tab_shows_the_set_aside_note():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui.set_panel import SetPanel
    from sealed_lab.types import SetStatus

    QApplication.instance() or QApplication([])
    p = SetPanel()
    p.resize(500, 800)
    p.show()
    note = held.MESSAGE.format(n=1, s="", are="is", names="game_data_public.TRK.TradSealed.csv.gz", This_file="This file",
                               its="its", set="TRK", it="it", how="without it")
    st = SetStatus("TRK", [], True, True, False, ["bo3"], {"bo3": 100}, None, held_back=note)
    p.show_set(st, None, {"key": "ready", "text": "Ready"})
    assert p.held_box.isVisibleTo(p) and "set aside for now" in p.held_label.text() and "TradSealed" in p.held_label.text()
    p.show_set(SetStatus("TRK", [], True, True, False, ["bo3"], {"bo3": 100}, None), None, {"key": "ready", "text": "Ready"})
    assert not p.held_box.isVisibleTo(p)
