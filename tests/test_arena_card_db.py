"""Arena's own card database (Raw_CardDatabase_*.mtga, SQLite) as a name source for grpIds.  Synthetic fixture files only."""
from __future__ import annotations

import json
import sqlite3

import pytest

from sealed_lab import my_events
from sealed_lab.deck import arenalog


def make_db(path, cards, locs):
    con = sqlite3.connect(path)
    con.execute("create table Cards (GrpId integer, TitleId integer, ExpansionCode text, IsToken integer)")
    con.execute("create table Localizations_enUS (LocId integer, Formatted integer, Loc text)")
    con.executemany("insert into Cards values (?,?,?,0)", cards)
    con.executemany("insert into Localizations_enUS values (?,?,?)", locs)
    con.commit()
    con.close()
    return path


@pytest.fixture()
def db(tmp_path, monkeypatch, home):
    p = make_db(tmp_path / "Raw_CardDatabase_abc.mtga",
                [(501, 1, "TRK"), (502, 2, "TRK"), (503, 3, "TRK"), (504, 4, "TRK")],
                [(1, 0, "Alpha Hero"), (2, 0, "Beta Villain"), (2, 1, "<i>Beta</i> Villain!"), (3, 0, "Front Face"), (4, 0, "Back Face")])
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(p))
    return p


def test_resolve_ids_offline_uses_the_card_database_and_caches(db):
    names, unknown, notes = arenalog.resolve_ids([501, 502, 999], "TRK", offline=True)
    assert names == {501: "Alpha Hero", 502: "Beta Villain!"}          # Formatted = 1 preferred, markup stripped
    assert unknown == [999] and notes == []
    assert arenalog.load_ids("TRK") == {501: "Alpha Hero", 502: "Beta Villain!"}      # cached per set, searched flag untouched
    assert not arenalog._searched("TRK")
    db.unlink()                                                       # later: from the cache, no database needed
    assert arenalog.resolve_ids([501], "TRK", offline=True)[0] == {501: "Alpha Hero"}


def test_each_face_has_its_own_grpid_and_title(db):
    assert arenalog.arena_db_names([503, 504]) == {503: "Front Face", 504: "Back Face"}


def test_the_database_comes_before_the_network(db):
    class Boom:
        def get(self, *a, **k):
            raise AssertionError("network used")
    names, unknown, _ = arenalog.resolve_ids([501], "TRK", offline=False, http=Boom())
    assert names == {501: "Alpha Hero"} and not unknown


def test_missing_or_corrupt_database_is_ignored(tmp_path, monkeypatch, home):
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(tmp_path / "nope.mtga"))
    assert arenalog.arena_db_names([501]) == {}
    bad = tmp_path / "Raw_CardDatabase_bad.mtga"
    bad.write_bytes(b"this is not sqlite" * 50)
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(bad))
    assert arenalog.arena_db_names([501]) == {}
    other = tmp_path / "other.mtga"
    sqlite3.connect(other).execute("create table Foo (a)").connection.close()           # no Cards table
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(other))
    assert arenalog.resolve_ids([501], "TRK", offline=True)[0] == {}


def test_database_is_opened_read_only(db):
    before = db.read_bytes()
    arenalog.arena_db_names([501, 502])
    assert db.read_bytes() == before and not list(db.parent.glob("*-journal")) and not list(db.parent.glob("*-wal"))


def test_search_picks_the_newest_file_and_caches_the_path(tmp_path, monkeypatch, home):
    import os

    monkeypatch.delenv(arenalog.CARD_DB_ENV)
    old, new = tmp_path / "Raw_CardDatabase_1.mtga", tmp_path / "Raw_CardDatabase_2.mtga"
    old.write_bytes(b"x")
    new.write_bytes(b"y")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    monkeypatch.setattr(arenalog, "_install_raw_dirs", lambda: [tmp_path])
    monkeypatch.setattr(arenalog, "_DB_CACHE", {})
    assert arenalog.card_db_path() == new
    monkeypatch.setattr(arenalog, "_install_raw_dirs", lambda: [])
    assert arenalog.card_db_path() == new                                # searched once per process


def test_my_events_gets_names_offline_and_builder_text_skips_unnamed(db, tmp_path):
    d = tmp_path / "MTGA"
    d.mkdir()
    c = {"CourseId": "d1", "InternalEventName": "PremierDraft_TRK_20261110", "CurrentModule": "Complete",
         "CourseDeck": {"MainDeck": [{"cardId": 501, "quantity": 1}, {"cardId": 999, "quantity": 1}], "Sideboard": []},
         "CardPool": [501, 502, 999]}
    (d / "Player.log").write_text("DETAILED LOGS: ENABLED\n" + json.dumps({"Courses": [c]}) + "\n", encoding="utf-8")
    r = my_events.update_journal(d)
    e = my_events.list_events()[0]
    assert e["names"] == {501: "Alpha Hero", 502: "Beta Villain!"}
    assert any("could not be named" in w for w in r["warnings"]) and str(tmp_path) not in " ".join(r["warnings"])
    assert e["pool_text"] == "Deck\n1 Alpha Hero\n1 Beta Villain!\n" and e["builder_text"] == e["pool_text"]
    assert my_events.deck_text(e, strict=False) == "Deck\n1 Alpha Hero\n\nSideboard\n1 Beta Villain!\n"
    assert my_events.deck_text(e) == ""                                  # strict (for scoring): a deck with an unnamed card
