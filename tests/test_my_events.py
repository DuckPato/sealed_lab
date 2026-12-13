"""My events journal: synthetic Player.log text, merge rules, privacy, atomic write.  Never touches the real Arena log or app home."""
from __future__ import annotations

import json
import os

import pytest

from sealed_lab import my_events
from sealed_lab.deck import arenalog

HEADER = "Mono path[0] = 'C:/x'\nDETAILED LOGS: ENABLED\nStartup Timestamp: 24/10/2026 11:03:05\n"
IDS = {101: "Alpha Hero", 102: "Beta Villain", 103: "Gamma", 104: "Plains"}


def course(event, pool, cid=None, main=None, side=None, wins=None, losses=None, module="DeckSelect", gate=True):
    c = {"CourseId": cid or "c-" + event, "InternalEventName": event, "CurrentModule": module,
         "CourseDeck": {"MainDeck": [{"cardId": k, "quantity": v} for k, v in (main or {}).items()],
                        "Sideboard": [{"cardId": k, "quantity": v} for k, v in (side or {}).items()]},
         "CardPool": pool}
    if wins is not None and gate:
        g = {"MaxWins": 7, "MaxLosses": 3, "CurrentWins": wins}
        if losses:
            g["CurrentLosses"] = losses                  # Arena leaves out a zero
        c["ModuleInstanceData"] = {"WinLossGate": g}
    return c


def block(stamp, doc):
    return f"[UnityCrossThreadLogger]{stamp}\n<== EventGetCoursesV2(1)\n{json.dumps({'Courses': [doc]}, separators=(',', ':'))}\n"


@pytest.fixture()
def env(tmp_path, home):
    d = tmp_path / "MTGA"
    d.mkdir()
    arenalog.save_ids("MSH", dict(IDS), searched=True)
    arenalog.save_ids("TRK", dict(IDS), searched=True)
    return d


def write(d, name, text):
    (d / name).write_text(text, encoding="utf-8")


def test_scan_reads_course_id_and_record():
    t = HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 102], wins=5, losses=1))
    t += block("24/10/2026 9:05:00", course("Sealed_MSH_20261002", [101], wins=2))              # losses missing: 0
    t += block("24/10/2026 9:06:00", course("Sealed_MSH_20261003", [101]))                      # no gate: unknown
    a, b, c = arenalog.scan_courses(t)
    assert (a.course_id, a.wins, a.losses, a.max_wins) == ("c-Sealed_MSH_20261001", 5, 1, 7)
    assert (b.wins, b.losses) == (2, 0) and (c.wins, c.losses) == (None, None)


def test_update_keeps_sealed_and_draft_and_skips_constructed(env):
    text = HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 101, 102], main={101: 2}, wins=7, losses=2, module="Complete"))
    text += block("24/10/2026 9:10:00", course("Constructed_BestOf3", [101]))
    text += block("25/10/2026 9:10:00", course("TradDraft_TRK_20261110", [102, 103], cid="d1", wins=2, losses=1))
    write(env, "Player.log", text)
    r = my_events.update_journal(env)
    assert (r["added"], r["updated"], r["total"], r["warnings"]) == (2, 0, 2, [])
    evs = {e["event"]: e for e in my_events.list_events()}
    assert set(evs) == {"Sealed_MSH_20261001", "TradDraft_TRK_20261110"}
    s, d = evs["Sealed_MSH_20261001"], evs["TradDraft_TRK_20261110"]
    assert (s["kind"], s["fmt"], s["set"], s["wins"], s["losses"], s["completed"]) == ("sealed", "bo1", "MSH", 7, 2, True)
    assert (d["kind"], d["fmt"], d["set"], d["completed"], d["picks"]) == ("draft", "dbo3", "TRK", False, None)
    assert s["main_cards"] == [{"name": "Alpha Hero", "n": 2}] and s["rest_cards"] == [{"name": "Beta Villain", "n": 1}]
    assert s["label"] == "Sealed \u2014 MSH" and d["label"] == "Traditional Draft \u2014 TRK"
    assert "1 Beta Villain" in s["pool_text"] and s["n_cards"] == 3
    assert [e["event"] for e in my_events.list_events()] == ["TradDraft_TRK_20261110", "Sealed_MSH_20261001"]   # newest first


def test_trad_sealed_is_bo3():
    assert my_events.event_fmt("TradSealed_MSH_1") == "bo3" and my_events.event_fmt("Sealed_MSH_1") == "bo1"
    assert my_events.event_fmt("PremierDraft_TRK_1") == "dbo1" and my_events.event_kind("Explorer_Ranked") is None


def test_draft_course_twice_with_growing_wins(env):
    write(env, "Player.log", HEADER + block("25/10/2026 9:00:00", course("PremierDraft_TRK_20261110", [101, 102], cid="d1", wins=1, losses=0)))
    r1 = my_events.update_journal(env)
    write(env, "Player.log", HEADER + block("25/10/2026 9:00:00", course("PremierDraft_TRK_20261110", [101, 102], cid="d1", wins=1, losses=0))
          + block("25/10/2026 11:00:00", course("PremierDraft_TRK_20261110", [101, 102, 103], cid="d1", wins=3, losses=1)))
    r2 = my_events.update_journal(env)
    assert (r1["added"], r2["added"], r2["total"]) == (1, 0, 1) and r2["updated"] == 1
    e = my_events.list_events()[0]
    assert (e["wins"], e["losses"], len(e["pool"])) == (3, 1, 3)
    assert e["first_seen"] == "2026-10-25T09:00:00" and e["last_seen"] == "2026-10-25T11:00:00"
    again = my_events.update_journal(env)
    assert (again["added"], again["updated"]) == (0, 0)


def test_old_event_gone_from_logs_stays_in_journal(env):
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 102], wins=7, losses=2)))
    my_events.update_journal(env)
    (env / "Player.log").unlink()
    write(env, "Player.log", HEADER + block("26/10/2026 9:00:00", course("PremierDraft_TRK_20261110", [101], cid="d1")))
    r = my_events.update_journal(env)
    assert r["added"] == 1 and r["total"] == 2
    assert {e["event"] for e in my_events.list_events()} == {"Sealed_MSH_20261001", "PremierDraft_TRK_20261110"}


def test_merge_rules_wins_grow_completed_sticks_older_data_does_not_overwrite(env):
    write(env, "Player.log", HEADER + block("25/10/2026 12:00:00", course("Sealed_MSH_20261001", [101, 102, 103], cid="s", main={101: 1}, wins=5, losses=1)))
    my_events.update_journal(env)
    # the previous session (older state) now appears in Player-prev.log: smaller record, older pool
    write(env, "Player-prev.log", HEADER + block("25/10/2026 8:00:00", course("Sealed_MSH_20261001", [101], cid="s", main={102: 1}, wins=2, losses=0)))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert (e["wins"], e["losses"], e["pool"], e["main"]) == (5, 1, [101, 102, 103], {101: 1})
    assert e["first_seen"] == "2026-10-25T08:00:00" and e["last_seen"] == "2026-10-25T12:00:00"
    write(env, "Player.log", HEADER + block("25/10/2026 13:00:00", course("Sealed_MSH_20261001", [101, 102, 103], cid="s", wins=7, losses=1, module="ClaimPrize")))
    my_events.update_journal(env)
    write(env, "Player.log", HEADER + block("25/10/2026 14:00:00", course("Sealed_MSH_20261001", [101, 102, 103], cid="s", wins=7, losses=1)))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert e["completed"] is True and e["wins"] == 7


def test_reaching_the_win_limit_marks_completed(env):
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101], wins=7, losses=2)) +
          block("24/10/2026 9:30:00", course("TradSealed_MSH_20261001", [101], cid="t", wins=1, losses=2)))
    my_events.update_journal(env)
    got = {e["event"]: e["completed"] for e in my_events.list_events()}
    assert got == {"Sealed_MSH_20261001": True, "TradSealed_MSH_20261001": False}     # Bo3: out at 2 losses only if the gate says 2


def test_key_without_course_id_uses_event_and_pool_hash(env):
    c = course("Sealed_MSH_20261001", [102, 101])
    del c["CourseId"]
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", c))
    my_events.update_journal(env)
    my_events.update_journal(env)
    evs = my_events.list_events()
    assert len(evs) == 1 and evs[0]["key"] == my_events.make_key("", "Sealed_MSH_20261001", [101, 102])
    assert evs[0]["key"].startswith("Sealed_MSH_20261001:")


def test_missing_log_and_detailed_logs_off_are_warnings(env, tmp_path):
    r = my_events.update_journal(tmp_path / "nothing")
    assert r["log_found"] is False and r["total"] == 0 and "Arena log not found" in r["warnings"][0]
    assert str(tmp_path) not in " ".join(r["warnings"])
    write(env, "Player.log", "DETAILED LOGS: DISABLED\nsomething\n")
    r = my_events.update_journal(env)
    assert r["log_found"] and r["detailed_logs"] is False and any("Detailed Logs" in w for w in r["warnings"])


def test_no_paths_in_journal_or_warnings(env, tmp_path):
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 102], wins=1)))
    r = my_events.update_journal(env)
    raw = my_events.journal_path().read_text(encoding="utf-8")
    for bad in (str(env), str(tmp_path), "Player.log", "C:\\", "Users"):
        assert bad not in raw
    assert my_events.journal_path().parent.name == "my_events"
    assert str(env) not in json.dumps(r)


def test_atomic_write_keeps_old_journal_when_replace_fails(env, monkeypatch):
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101])))
    my_events.update_journal(env)
    before = my_events.journal_path().read_text(encoding="utf-8")
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 102])))

    def boom(a, b):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", boom)
        r = my_events.update_journal(env)
    assert any("could not be saved" in w for w in r["warnings"])
    assert my_events.journal_path().read_text(encoding="utf-8") == before


def test_save_goes_through_a_temp_file(env, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append((str(a), str(b))), real(a, b))[1])
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101])))
    my_events.update_journal(env)
    assert seen and seen[-1][0].endswith("journal.json.tmp") and seen[-1][1].endswith("journal.json")
    assert not (my_events.journal_path().parent / "journal.json.tmp").exists()


def test_corrupt_journal_is_set_aside_not_overwritten(env):
    p = my_events.journal_path()
    p.parent.mkdir(parents=True)
    p.write_text("{not json", encoding="utf-8")
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101])))
    r = my_events.update_journal(env)
    assert any("set aside" in w for w in r["warnings"]) and r["total"] == 1
    assert (p.parent / "journal.broken.json").read_text(encoding="utf-8") == "{not json"


def test_names_resolved_offline_only(env, monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(arenalog, "_http_get_scryfall", no_net)
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", [101, 999], main={101: 1})))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert e["names"] == {101: "Alpha Hero"} and e["rest_cards"] == [{"name": "Unknown card (#999)", "n": 1}]
    assert "Unknown card" not in e["pool_text"]


NO_TS = "DETAILED LOGS: ENABLED\n"          # no timestamp anywhere, like the real log


def undated(doc):
    return f"<== EventGetCoursesV2(1)\n{json.dumps({'Courses': [doc]}, separators=(',', ':'))}\n"


def test_year_one_times_are_ignored_and_first_seen_is_the_first_refresh(env, monkeypatch):
    stamps = iter(["2026-11-20T10:00:00", "2026-11-21T12:00:00", "2026-11-22T09:00:00", "2026-11-23T09:00:00"])
    monkeypatch.setattr(my_events, "_now", lambda: next(stamps))
    doc = course("PremierDraft_TRK_20261110", [101, 102], cid="d1", wins=1, losses=1)
    doc["CourseDeckSummary"] = {"Attributes": [{"name": "LastPlayed", "value": "0001-01-01T00:00:00"}]}
    write(env, "Player.log", NO_TS + undated(doc))                      # no stamped line, LastPlayed is Arena's "never"
    assert arenalog.scan_courses(NO_TS + undated(doc))[0].last_played in ("", "0001-01-01T00:00:00")   # arenalog drops Arena's "never"; my_events copes either way
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert (e["first_seen"], e["last_seen"]) == ("2026-11-20T10:00:00",) * 2
    my_events.update_journal(env)                                         # nothing changed: last_seen stays
    assert my_events.list_events()[0]["last_seen"] == "2026-11-20T10:00:00"
    doc2 = course("PremierDraft_TRK_20261110", [101, 102], cid="d1", wins=5, losses=3, module="Complete")
    write(env, "Player.log", NO_TS + undated(doc2))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert (e["first_seen"], e["last_seen"], e["wins"], e["completed"]) == ("2026-11-20T10:00:00", "2026-11-22T09:00:00", 5, True)


def test_old_journal_with_year_one_dates_is_repaired(env, monkeypatch):
    monkeypatch.setattr(my_events, "_now", lambda: "2026-11-25T08:00:00")
    write(env, "Player.log", NO_TS + undated(course("Sealed_MSH_20261001", [101], cid="s")))
    my_events.update_journal(env)
    p = my_events.journal_path()
    j = json.loads(p.read_text(encoding="utf-8"))
    j["events"]["s"]["first_seen"] = j["events"]["s"]["last_seen"] = "0001-01-01T00:00"
    p.write_text(json.dumps(j), encoding="utf-8")
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert e["first_seen"] == e["last_seen"] == "2026-11-25T08:00:00"
    assert my_events.clean_time("0001-01-01T00:00") == "" and my_events.clean_time("junk") == ""


def test_online_names_via_api_refresh(env, monkeypatch):
    from sealed_lab import api

    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("PremierDraft_ABC_20261110", [201, 202], cid="d", main={201: 1})))
    monkeypatch.setattr(arenalog, "known_set_codes", lambda: {"ABC"})
    assert all("could not be named" in w for w in my_events.update_journal(env)["warnings"])   # offline: no names yet
    assert my_events.list_events()[0]["names"] == {}
    monkeypatch.setattr(arenalog, "fetch_set_ids", lambda sc, http=None, sleep=None: {201: "Online One", 202: "Online Two"})
    r = api.refresh_my_events(env, sleep=lambda s: None)
    e = my_events.list_events()[0]
    assert e["names"] == {201: "Online One", 202: "Online Two"} and r["warnings"] == []
    assert arenalog.load_ids("ABC") == {201: "Online One", 202: "Online Two"}      # cached for the next time
    assert "Online Two" in e["pool_text"] and e["builder_text"] == e["pool_text"]   # 1-card deck: the whole pool is sent


def test_online_failure_keeps_going_with_a_warning(env, monkeypatch):
    from sealed_lab import api

    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("PremierDraft_ABC_20261110", [201], cid="d")))
    monkeypatch.setattr(arenalog, "known_set_codes", lambda: {"ABC"})

    def down(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(arenalog, "_http_get_scryfall", down)
    r = api.refresh_my_events(env, http=object(), sleep=lambda s: None)
    e = my_events.list_events()[0]
    assert r["total"] == 1 and any("failed" in w for w in r["warnings"])
    assert e["rest_cards"] == [{"name": "Unknown card (#201)", "n": 1}] and e["pool_text"] == ""


def test_builder_text_is_the_deck_when_it_has_40_cards(env):
    ids = {i: f"Card {i}" for i in range(300, 345)}
    arenalog.save_ids("MSH", {**IDS, **ids}, searched=True)
    pool = list(ids)
    write(env, "Player.log", HEADER + block("24/10/2026 9:00:00", course("Sealed_MSH_20261001", pool, main={i: 1 for i in pool[:40]})))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert e["builder_text"].startswith("Deck\n") and "Sideboard" in e["builder_text"] and e["builder_text"].count("\n1 Card") == 45


def test_arenalog_survives_an_utc_year_one_last_played():
    doc = course("PremierDraft_TRK_20261110", [101], cid="d1")
    doc["CourseDeckSummary"] = {"Attributes": [{"name": "LastPlayed", "value": "0001-01-01T00:00:00Z"}]}
    assert arenalog.scan_courses(NO_TS + undated(doc))[0].last_played == ""


# ---------------------------------------------------------------------------------------------
# older logs: Arena's session logs and the 17Lands client's log
# ---------------------------------------------------------------------------------------------

DRAFT = "PremierDraft_TRK_20261110"


def listing(stamp, *docs):
    return f"[UnityCrossThreadLogger]{stamp}\n<== EventGetCoursesV2(1)\n{json.dumps({'Courses': list(docs)}, separators=(',', ':'))}\n"


def sent(time, *docs, extra=None):
    """One line of the 17Lands client's log."""
    d = dict(token="SECRETTOKEN", player_id="SECRETPLAYER", time=time + ".000", courses=list(docs), **(extra or {}))
    return f"2026-12-07 10:00:00,000 [6] INFO mtga_log_client.MainWindow - Posting /api/client/update_ongoing_events of {json.dumps(d)}\n"


def flat(cid, wins=None, losses=None, module="CreateMatch", event=DRAFT, pool=(101, 102)):
    """A course as today's Arena sends it: the record directly on the course, a zero left out."""
    c = {"CourseId": cid, "InternalEventName": event, "CurrentModule": module, "CardPool": list(pool)}
    return c | ({"CurrentWins": wins} if wins else {}) | ({"CurrentLosses": losses} if losses else {})


@pytest.fixture()
def older(env, tmp_path):
    s, t = tmp_path / "sessions", tmp_path / "17Lands"
    s.mkdir()
    t.mkdir()
    write(env, "Player.log", HEADER + listing("07/12/2026 9:00:00", flat("d1", 3)))
    my_events.update_journal(env)
    e = my_events.list_events()[0]
    assert (e["wins"], e["losses"], e["completed"]) == (3, 0, False)
    return env, s, t


def one(key="d1"):
    return next(e for e in my_events.list_events() if e["key"] == key)


def test_final_record_comes_from_an_arena_session_log(older):
    env, s, t = older
    write(s, "UTC_Log - 12-08-2026 10.00.00.log", HEADER + listing("08/12/2026 10:00:00", flat("d1", 7, 2, "ClaimPrize"), flat("d0", 1, 3, "Complete")))
    write(s, "other.log", HEADER + listing("08/12/2026 10:00:00", flat("zz", 1)))
    r = my_events.update_journal(env, session_dir=s)
    assert (r["added"], r["updated"], r["total"]) == (1, 1, 2)
    assert (one()["wins"], one()["losses"], one()["completed"]) == (7, 2, True) and one("d0")["losses"] == 3
    r = my_events.update_journal(env, session_dir=s)
    assert (r["added"], r["updated"]) == (0, 0)


def test_final_record_comes_from_the_17lands_client_and_nothing_private_is_kept(older, home):
    env, s, t = older
    write(t, "17lands_mtga_client.log.1", "noise CourseId\n" + sent("2026-12-07T10:14:31", flat("d1", 4)) + sent("2026-12-07T10:46:42", flat("d1", 7, None, "ClaimPrize")))
    write(t, "17lands_mtga_client.log", 'x Posting /api/client/record_event_join of {"time":"2026-12-07T11:00:00","payload":'
          + json.dumps({"Course": flat("d2", module="PlayerDraft")}) + "}\nx Posting /api/client/update_ongoing_events of {broken \"CourseId\"\n")
    my_events.update_journal(env, tracker_dir=t)
    assert (one()["wins"], one()["losses"], one()["completed"], one()["last_seen"]) == (7, 0, True, "2026-12-07T10:46:42")
    assert one("d2")["completed"] is False
    kept = "".join(p.read_text(encoding="utf-8") for p in (home / "my_events").iterdir())
    assert "SECRET" not in kept and str(t) not in kept and t.name not in kept.replace("17lands_mtga_client", "")


def test_an_unchanged_older_log_is_read_once(older, monkeypatch):
    env, s, t = older
    write(s, "UTC_Log - a.log", HEADER + listing("08/12/2026 10:00:00", flat("d1", 4)))
    my_events.update_journal(env, session_dir=s)
    read = []
    real = arenalog._read_log_bounded
    monkeypatch.setattr(arenalog, "_read_log_bounded", lambda p, *a: read.append(p.name) or real(p, *a))
    my_events.update_journal(env, session_dir=s)
    assert read == ["Player.log"]
    write(s, "UTC_Log - a.log", HEADER + listing("08/12/2026 10:00:00", flat("d1", 4)) + listing("08/12/2026 11:00:00", flat("d1", 5)))
    my_events.update_journal(env, session_dir=s)
    assert read[1:] == ["Player.log", "UTC_Log - a.log"] and one()["wins"] == 5
    my_events.journal_path().unlink()                                     # a lost journal: everything is read again
    my_events.update_journal(env, session_dir=s)
    assert one()["wins"] == 5


def test_an_event_arena_no_longer_lists_is_over(older):
    env, s, t = older
    other = flat("ladder", event="Ladder", pool=())
    write(env, "Player.log", HEADER + listing("06/12/2026 9:00:00", other))                # an earlier list says nothing
    my_events.update_journal(env)
    assert not one().get("closed")
    write(env, "Player.log", HEADER + "[UnityCrossThreadLogger]08/12/2026 9:00:00\n<== EventGetCoursesV2(1)\n{\"Courses\":[]}\n")
    my_events.update_journal(env)                                                          # an empty list neither
    assert not one().get("closed")
    write(env, "Player.log", HEADER + listing("08/12/2026 9:00:00", other))
    my_events.update_journal(env)
    assert one()["closed"] is True and one()["completed"] is False and one()["wins"] == 3
    write(env, "Player.log", HEADER + listing("08/12/2026 9:30:00", other, flat("d1", 4)))  # (another account had been playing)
    my_events.update_journal(env)
    assert not one().get("closed") and one()["wins"] == 4
    write(env, "Player.log", HEADER + listing("09/12/2026 9:00:00", other))
    my_events.update_journal(env)
    assert one()["closed"] is True
    write(s, "UTC_Log - b.log", HEADER + listing("08/12/2026 12:00:00", flat("d1", 4, 3, "ClaimPrize")))      # its end turns up after all
    my_events.update_journal(env, session_dir=s)
    assert one()["completed"] is True and "closed" not in one() and one()["losses"] == 3


def test_the_usual_folders_are_left_alone_with_another_log_folder(env, monkeypatch, tmp_path):
    def never():
        raise AssertionError("the real folders must not be read")
    monkeypatch.setattr(arenalog, "session_log_dir", never)
    monkeypatch.setattr(my_events, "_tracker_dir", never)
    assert my_events._older_logs(env, None, None) == []
    monkeypatch.setenv("SEALED_LAB_ARENA_LOG_DIR", str(env))
    assert my_events._older_logs(None, None, None) == []


def test_session_log_dir_is_found_from_the_install(tmp_path, monkeypatch):
    d = tmp_path / "MTGA" / "MTGA_Data"
    (d / "Logs" / "Logs").mkdir(parents=True)
    monkeypatch.setattr(arenalog, "_install_raw_dirs", lambda: [tmp_path / "x" / "MTGA_Data" / "Downloads" / "Raw", d / "Downloads" / "Raw"])
    assert arenalog.session_log_dir() == d / "Logs" / "Logs"


def test_arena_direct_is_sealed(env):
    ev = "ArenaDirect_TRK_Play_Sealed_20261204"
    assert my_events.event_fmt(ev) == "bo1" and my_events.event_fmt("TradSealed_TRK_20261110") == "bo3"
    write(env, "Player.log", HEADER + listing("05/12/2026 9:00:00", flat("a1", 2, 2, "ClaimPrize", event=ev)))
    my_events.update_journal(env)
    raw = json.loads(my_events.journal_path().read_text(encoding="utf-8"))
    raw["events"]["a1"]["fmt"] = "draft"                                                   # as 0.2.12 stored it
    my_events.journal_path().write_text(json.dumps(raw), encoding="utf-8")
    my_events.update_journal(env)
    assert one("a1")["fmt"] == "bo1"


def test_record_text():
    pytest.importorskip("PySide6")
    from sealed_lab.gui.my_events_tab import record_text

    assert record_text(dict(wins=3, losses=0, completed=False)) == "3–0 (in progress)"
    assert record_text(dict(wins=3, losses=0, completed=False, closed=True)) == "3–0 (end unknown)"
    assert record_text(dict(wins=None, losses=None, completed=False)) == "In progress"
    assert record_text(dict(wins=None, losses=None, completed=False, closed=True)) == "Result unknown"
    assert record_text(dict(wins=3, losses=3, completed=True, closed=True)) == "3–3"
