"""Group 2 (Task M) live pick correctness regression tests (items 3–12)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from sealed_lab import config, live_pick
from sealed_lab.deck import arenalog
from sealed_lab.gui.draft_assistant_tab import ColorsSoFarPanel, DraftAssistantTab
from sealed_lab.gui.draft_tab import PickListPanel
from sealed_lab.gui.live_pick_panel import LivePickPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _status(code: str, *, has_model: bool = True, formats: list[str] | None = None):
    return SimpleNamespace(
        set_code=code,
        has_model=has_model,
        formats=list(formats) if formats is not None else ["bo1", "bo3"],
        built_at="2026-11-28T10:00:00+00:00",
        files=[],
    )


# ---------------------------------------------------------------------------------------------
# Item 3: Session unknown-id cache & retryable reporting + local cache / Arena DB bypass
# ---------------------------------------------------------------------------------------------

class _Resp:
    def __init__(self, status_code: int, body: dict | None = None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body

    def close(self):
        pass


class _ScriptedHttp:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[str] = []

    def get(self, url, **_kwargs):
        self.calls.append(url)
        return self.handler(url)


def test_item3_resolve_ids_retryable_and_local_db_bypass(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(tmp_path / "missing.mtga"))
    live_pick.reset_tail_cache()

    # 1) Rate-limited (429) id is reported retryable and NOT cached in _SESSION_UNKNOWN_IDS
    http_429 = _ScriptedHttp(
        lambda url: _Resp(200, {"data": []}) if "/cards/search" in url else _Resp(429)
    )
    names, unk, _notes, retry = arenalog.resolve_ids(
        [77001], "TST", http=http_429, sleep=lambda _s: None, return_retryable=True
    )
    assert names == {} and unk == [77001] and retry == [77001]

    # 2) Server error (500) is retryable; true 404 is NOT retryable
    def handle_mixed(url):
        if "/cards/search" in url:
            return _Resp(200, {"data": []})
        if url.endswith("/77002"):
            return _Resp(404)
        return _Resp(500)

    http_mix = _ScriptedHttp(handle_mixed)
    names2, unk2, _n2, retry2 = arenalog.resolve_ids(
        [77002, 77003], "TST", http=http_mix, sleep=lambda _s: None, return_retryable=True
    )
    assert names2 == {}
    assert unk2 == [77002, 77003]
    assert retry2 == [77003]  # 77002 was a genuine 404; 77003 hit HTTP 500

    # 3) Cap (> MAX_FALLBACK) marks all as retryable
    many = list(range(88000, 88000 + arenalog.MAX_FALLBACK + 3))
    http_cap = _ScriptedHttp(lambda url: _Resp(200, {"data": []}))
    _n3, unk3, _notes3, retry3 = arenalog.resolve_ids(
        many, "TST", http=http_cap, sleep=lambda _s: None, return_retryable=True
    )
    assert retry3 == many

    # 4) live_draft_state: 429 is NOT cached; 404 IS cached, yet still checks local arena_ids & Arena card DB!
    log_p = tmp_path / "Player.log"
    log_p.write_text(
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"DraftId":"d3","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"77001,77002"}\n',
        encoding="utf-8",
    )
    calls: list[str] = []

    def handle_live(url):
        calls.append(url)
        if "/cards/search" in url:
            return _Resp(200, {"data": []})
        if url.endswith("/77001"):
            return _Resp(404)
        return _Resp(429)

    st1 = live_pick.live_draft_state(log_p, offline=False, http=_ScriptedHttp(handle_live))
    assert set(st1["unknown_ids"]) == {77001, 77002}
    # 77001 (404) is cached; 77002 (429) must NOT be cached
    assert ("TST", 77001) in live_pick._SESSION_UNKNOWN_IDS
    assert ("TST", 77002) not in live_pick._SESSION_UNKNOWN_IDS

    # Now create a local Arena SQLite DB containing 77001 (even though it's in _SESSION_UNKNOWN_IDS!)
    db_path = tmp_path / "Raw_CardDatabase_test.mtga"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE Cards (GrpId INTEGER, TitleId INTEGER)")
    con.execute("CREATE TABLE Localizations_enUS (LocId INTEGER, Loc TEXT, Formatted INTEGER)")
    con.execute("INSERT INTO Cards VALUES (77001, 1)")
    con.execute("INSERT INTO Localizations_enUS VALUES (1, 'Local DB Card', 1)")
    con.commit()
    con.close()
    monkeypatch.setenv(arenalog.CARD_DB_ENV, str(db_path))

    net_calls_2: list[str] = []

    def handle_second(url):
        net_calls_2.append(url)
        if url.endswith("/77002"):
            return _Resp(200, {"name": "Recovered Card"})
        return _Resp(404)

    st2 = live_pick.live_draft_state(log_p, offline=False, http=_ScriptedHttp(handle_second))
    assert st2["pack_cards"] == ["Local DB Card", "Recovered Card"]
    assert st2["unknown_ids"] == []
    assert ("TST", 77001) not in live_pick._SESSION_UNKNOWN_IDS
    # 77001 was resolved locally from Arena's card DB — never queried over network on poll 2
    assert not any(u.endswith("/77001") for u in net_calls_2)
    assert any(u.endswith("/77002") for u in net_calls_2)


# ---------------------------------------------------------------------------------------------
# Item 4: Quick Draft without DraftId, two Quick Drafts, multiset diff, lowercase draftId, Payload wrapper
# ---------------------------------------------------------------------------------------------

def _quick_draft_no_id_lines(
    *,
    event_name: str = "QuickDraft_TST_20261128",
    n_packs: int = 3,
    picks_per_pack: int = 14,
    id_base: int = 60000,
    wrap_payload: bool = False,
    sort_picked: bool = False,
) -> list[str]:
    lines: list[str] = []
    picked: list[int] = []
    for pack0 in range(n_packs):
        for pick0 in range(picks_per_pack):
            rem = picks_per_pack - pick0
            pack_ids = [id_base + pack0 * 1000 + pick0 * 20 + j for j in range(rem)]
            body = {
                "EventName": event_name,
                "DraftStatus": "PickNext",
                "PackNumber": pack0,
                "PickNumber": pick0,
                "DraftPack": [str(x) for x in pack_ids],
                "PickedCards": [str(x) for x in (sorted(picked, reverse=True) if sort_picked else picked)],
            }
            doc = {"Payload": json.dumps(body)} if wrap_payload else body
            lines.append(
                f"[UnityCrossThreadLogger]2026-11-28 11:{pack0 * 15 + pick0:02d}:00 AM BotDraft_DraftStatus {json.dumps(doc)}"
            )
            picked.append(pack_ids[0])
    done_body = {
        "EventName": event_name,
        "DraftStatus": "Complete",
        "PackNumber": n_packs - 1,
        "PickNumber": picks_per_pack - 1,
        "DraftPack": [],
        "PickedCards": [str(x) for x in (sorted(picked, reverse=True) if sort_picked else picked)],
    }
    done_doc = {"Payload": json.dumps(done_body)} if wrap_payload else done_body
    lines.append(f"[UnityCrossThreadLogger]2026-11-28 11:59:00 AM BotDraft_DraftStatus {json.dumps(done_doc)}")
    return lines


def test_item4_quick_draft_3x14_without_draft_id():
    text = "\n".join(_quick_draft_no_id_lines(n_packs=3, picks_per_pack=14, sort_picked=True))
    drafts = live_pick.draft_picks(text)
    assert len(drafts) == 1
    d = drafts[0]
    assert d["draft_id"] is None
    assert d["set"] == "TST"
    assert len(d["picks"]) == 42
    assert [(p["pack"], p["pick"]) for p in d["picks"]] == [(pk, pi) for pk in range(1, 4) for pi in range(1, 15)]
    for p in d["picks"]:
        assert p["picked"] == p["pack_cards"][0]


def test_item4_two_quick_drafts_without_draft_id():
    lines = (
        _quick_draft_no_id_lines(event_name="QuickDraft_TST_20261128", n_packs=3, picks_per_pack=4, id_base=60000)
        + _quick_draft_no_id_lines(event_name="QuickDraft_TST_20261128", n_packs=3, picks_per_pack=4, id_base=70000)
    )
    drafts = live_pick.draft_picks("\n".join(lines))
    assert len(drafts) == 2
    assert len(drafts[0]["picks"]) == 12
    assert len(drafts[1]["picks"]) == 12
    assert drafts[0]["picks"][0]["picked"] == 60000
    assert drafts[1]["picks"][0]["picked"] == 70000


def test_item4_lowercase_draft_id_and_payload_wrapped_bot_draft():
    notify_log = (
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"draftId":"lower-id-1","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001"}\n'
        '[UnityCrossThreadLogger]2026-11-28 10:00:05 AM EventPlayerDraftMakePick '
        '{"draftId":"lower-id-1","Pack":1,"Pick":1,"GrpIds":[91001]}\n'
    )
    drafts_h = live_pick.draft_picks(notify_log)
    assert len(drafts_h) == 1
    assert drafts_h[0]["draft_id"] == "lower-id-1"
    assert drafts_h[0]["picks"][0]["picked"] == 91001

    bot_log = "\n".join(_quick_draft_no_id_lines(n_packs=2, picks_per_pack=3, id_base=50000, wrap_payload=True))
    drafts_b = live_pick.draft_picks(bot_log)
    assert len(drafts_b) == 1
    assert len(drafts_b[0]["picks"]) == 6
    assert drafts_b[0]["picks"][0]["picked"] == 50000

    # Bot pick inference must check that the added card was actually in the open pack
    bad_pick_log = "\n".join([
        '[UnityCrossThreadLogger]2026-11-28 11:00:00 AM BotDraft_DraftStatus '
        '{"EventName":"QuickDraft_TST_20261128","DraftStatus":"PickNext","PackNumber":0,"PickNumber":0,"DraftPack":["101","102"],"PickedCards":[]}',
        '[UnityCrossThreadLogger]2026-11-28 11:01:00 AM BotDraft_DraftStatus '
        '{"EventName":"QuickDraft_TST_20261128","DraftStatus":"PickNext","PackNumber":0,"PickNumber":1,"DraftPack":["102"],"PickedCards":["999"]}',
    ])
    bad_drafts = live_pick.draft_picks(bad_pick_log)
    assert bad_drafts[0]["picks"][0]["picked"] is None


# ---------------------------------------------------------------------------------------------
# Item 5: Pick Two drafts preserve picked_all
# ---------------------------------------------------------------------------------------------

def test_item5_pick_two_keeps_picked_all():
    log = "\n".join([
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"DraftId":"p2","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001,91002"}',
        '[UnityCrossThreadLogger]2026-11-28 10:00:05 AM EventPlayerDraftMakePick '
        '{"DraftId":"p2","Pack":1,"Pick":1,"GrpIds":[91000,91002]}',
    ])
    drafts = live_pick.draft_picks(log)
    assert len(drafts) == 1
    p = drafts[0]["picks"][0]
    assert p["picked"] == 91000
    assert p["picked_all"] == [91000, 91002]


# ---------------------------------------------------------------------------------------------
# Item 6: Unknown DraftId on pick attaches to id-less last session or is dropped (no phantom drafts)
# ---------------------------------------------------------------------------------------------

def test_item6_unknown_draft_id_attaches_or_drops_no_phantom_drafts():
    # 1) Pure orphan pick with unknown DraftId -> dropped (no phantom 1-pick draft)
    orphan = (
        '[UnityCrossThreadLogger]2026-11-28 10:00:05 AM EventPlayerDraftMakePick '
        '{"DraftId":"phantom-999","EventName":"PremierDraft_TST_20261128","Pack":1,"Pick":1,"GrpIds":[91000]}\n'
    )
    assert live_pick.parse_live_draft(orphan) is None
    assert live_pick.draft_picks(orphan) == []

    # 2) Pick with unknown DraftId following an id-less session of the same event -> attaches & sets draft_id
    attach_log = "\n".join([
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001"}',
        '[UnityCrossThreadLogger]2026-11-28 10:00:05 AM EventPlayerDraftMakePick '
        '{"DraftId":"late-id-1","EventName":"PremierDraft_TST_20261128","Pack":1,"Pick":1,"GrpIds":[91000]}',
        # Another pick with a DIFFERENT unknown DraftId -> dropped!
        '[UnityCrossThreadLogger]2026-11-28 10:00:10 AM EventPlayerDraftMakePick '
        '{"DraftId":"other-phantom","EventName":"PremierDraft_TST_20261128","Pack":1,"Pick":1,"GrpIds":[91001]}',
    ])
    drafts = live_pick.draft_picks(attach_log)
    assert len(drafts) == 1
    assert drafts[0]["draft_id"] == "late-id-1"
    assert len(drafts[0]["picks"]) == 1
    assert drafts[0]["picks"][0]["picked"] == 91000


# ---------------------------------------------------------------------------------------------
# Item 7: MakePick without Pack/Pick advances slot instead of overwriting previous pick
# ---------------------------------------------------------------------------------------------

def test_item7_pick_without_pack_pick_advances_instead_of_overwriting():
    log = "\n".join([
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"DraftId":"np","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001,91002"}',
        '[UnityCrossThreadLogger]2026-11-28 10:00:05 AM EventPlayerDraftMakePick {"DraftId":"np","GrpIds":[91000]}',
        # Draft.Notify for P1p2 was lost; second MakePick has no Pack/Pick
        '[UnityCrossThreadLogger]2026-11-28 10:00:10 AM EventPlayerDraftMakePick {"DraftId":"np","GrpIds":[91001]}',
    ])
    drafts = live_pick.draft_picks(log)
    assert len(drafts) == 1
    picks = drafts[0]["picks"]
    assert [(p["pack"], p["pick"], p["picked"]) for p in picks] == [
        (1, 1, 91000),
        (1, 2, 91001),
    ]
    st = live_pick.parse_live_draft(log)
    assert st is not None and st.picked_grp_ids == [91000, 91001]


# ---------------------------------------------------------------------------------------------
# Item 8: LivePickPanel stale state, detected-set sort, stale errors, format clamping
# ---------------------------------------------------------------------------------------------

class _DummyLiveApi:
    def __init__(self, *, fail_on_first: bool = False):
        self.rank_calls: list[tuple[str, str, str, list, list]] = []
        self.list_sets_called = 0
        self.fail_on_first = fail_on_first

    def list_sets(self):
        self.list_sets_called += 1
        return []

    def rank_draft_pack(self, set_code, pack, picked, fmt="bo1", sort="value"):
        self.rank_calls.append((set_code, fmt, sort, list(pack), list(picked)))
        if self.fail_on_first and len(self.rank_calls) == 1:
            raise RuntimeError("stale boom")
        return {
            "set_code": set_code,
            "fmt": fmt,
            "sort": sort,
            "provisional": set_code == "PRV",
            "disclaimer": live_pick.DISCLAIMER,
            "pool_summary": {
                "n_picked": len(picked),
                "n_colored": len(picked),
                "counts": {"W": len(picked), "U": 0, "B": 0, "R": 0, "G": 0},
                "pips": {"W": len(picked), "U": 0, "B": 0, "R": 0, "G": 0},
                "shares": {"W": 1.0 if picked else 0.0, "U": 0.0, "B": 0.0, "R": 0.0, "G": 0.0},
                "values_pp": {"W": 2.0 * len(picked), "U": 0.0, "B": 0.0, "R": 0.0, "G": 0.0},
                "mean_values_pp": {"W": 2.0 if picked else None, "U": None, "B": None, "R": None, "G": None},
                "colorless_count": 0,
                "colorless_value_pp": 0.0,
                "land_count": 0,
                "land_value_pp": 0.0,
                "total_value_pp": 2.0 * len(picked),
                "picked_cards": [
                    {"name": str(c), "colors": "W", "is_land": False, "mana_value": 2.0, "rarity": "common", "value_pp": 2.0}
                    for c in picked
                ],
                "top_colors": ["W"] if len(picked) >= 3 else [],
                "pool_open": len(picked) < 3,
                "label": f"{len(picked)} picked",
            },
            "cards": [
                {
                    "rank": i + 1,
                    "card_id": i,
                    "name": str(c),
                    "colors": "W",
                    "mana_value": 2.0,
                    "rarity": "common",
                    "is_land": False,
                    "value_pp": 2.0,
                    "se_pp": 0.5,
                    "ci_lo": 1.0,
                    "ci_hi": 3.0,
                    "ci_text": "+1.0 to +3.0",
                    "exposure": 5000.0,
                    "low_data": False,
                    "color_fit": "On-color",
                    "fit_score": 3,
                    "color_fit_detail": "",
                    "known": True,
                }
                for i, c in enumerate(pack)
            ],
            "unmatched": [],
        }


def test_item8_live_pick_panel_stale_state_sort_and_format_clamping(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "s.ini"))          # no order remembered by another test
    _app()
    api = _DummyLiveApi()
    panel = LivePickPanel(api, embedded=True)
    panel.refresh_sets([_status("HDR", formats=["bo1", "bo3"]), _status("PRV", formats=["bo1"])])
    panel.set_external_selection("HDR", "bo3")  # header is HDR + Bo3

    # 1) Unmodelled detected set clears _rank_key, _pending_rank, and does NOT set _active_pack
    panel._rank_key = ("old",)
    panel._pending_rank = ("HDR", ["A"], [])
    panel._on_log_result({
        "available": True,
        "set_code": "NOMOD",
        "event_name": "PremierDraft_NOMOD_20261128",
        "draft_id": "d-unmod",
        "pack_number": 1,
        "pick_number": 2,
        "pack_cards": ["Card A"],
        "picked_cards": ["Card B"],
        "warnings": [],
    })
    assert panel._rank_key is None
    assert panel._pending_rank is None
    assert panel._active_pack == []

    # 2) Bo1-only detected set (PRV) while header is HDR + Bo3 -> clamps fmt to bo1 (no error!)
    errors: list[tuple[str, str]] = []
    panel.errorOccurred.connect(lambda m, tb: errors.append((m, tb)))
    panel._on_log_result({
        "available": True,
        "set_code": "PRV",
        "event_name": "PremierDraft_PRV_20261128",
        "draft_id": "d-prv",
        "pack_number": 1,
        "pick_number": 1,
        "pack_cards": ["Card A"],
        "picked_cards": [],
        "warnings": [],
    })
    panel.rank_task.wait(5000)
    QApplication.processEvents()
    assert errors == []
    assert api.rank_calls[-1][:2] == ("PRV", "bo1")

    # 3) Changing sort order must rank against detected set (PRV), NOT header set (HDR)
    assert api.rank_calls[-1][:3] == ("PRV", "bo1", "colors")      # the default order
    panel.sort_combo.setCurrentIndex(panel.sort_combo.findData("my_colors"))
    panel.rank_task.wait(5000)
    QApplication.processEvents()
    assert api.rank_calls[-1][:3] == ("PRV", "bo1", "my_colors")

    # 4) Stale rank error is silently ignored
    panel._rank_key = ("new-key",)
    panel._running_rank_key = ("old-key",)
    panel._on_rank_error("RuntimeError: stale job")
    assert errors == []

    # 5) Not-available log clears _rank_key & _pending_rank
    panel._pending_rank = ("PRV", ["X"], [])
    panel._on_log_result({"available": False, "reason": "No active draft"})
    assert panel._rank_key is None and panel._pending_rank is None


# ---------------------------------------------------------------------------------------------
# Item 9: ColorsSoFarPanel clears on draft change & handles completed / unmodelled drafts
# ---------------------------------------------------------------------------------------------

def test_item9_colors_so_far_clears_and_computes_unmodelled_and_completed_picks():
    _app()
    panel = ColorsSoFarPanel()
    api = _DummyLiveApi()

    # Draft 1 ranked with 3 picks
    d1 = {"available": True, "draft_id": "d1", "event_name": "PremierDraft_AAA_1", "set_code": "AAA", "pack_number": 1, "pick_number": 4, "picked_cards": ["A", "B", "C"]}
    panel.set_draft_state(d1)
    panel.set_rank_result(api.rank_draft_pack("AAA", ["X"], ["A", "B", "C"]))
    assert panel.picks_table.rowCount() == 3

    # Draft 2 starts (different draft_id, P1p1, 0 picks) -> clears stale Draft 1 result & does NOT say "No draft in progress"
    d2 = {"available": True, "draft_id": "d2", "event_name": "PremierDraft_BBB_2", "set_code": "BBB", "pack_number": 1, "pick_number": 1, "picked_cards": []}
    panel.set_draft_state(d2)
    assert panel._rank_result is None
    assert "Draft in progress" in panel.empty_label.text()
    assert "No draft in progress" not in panel.empty_label.text()

    # Unmodelled set with picks -> shows fallback picks list instead of "No draft in progress"
    d3 = {"available": True, "draft_id": "d3", "event_name": "PremierDraft_NEW_3", "set_code": "NEW", "pack_number": 1, "pick_number": 3, "picked_cards": ["Picked One", "Picked Two"]}
    panel.set_draft_state(d3)
    assert panel.picks_table.rowCount() == 2
    assert panel.picks_table.item(0, 1).text() == "Picked One"
    assert "no model" in panel.header_label.text().lower()

    # Completed draft with empty pack on modelled LivePickPanel still computes picks summary!
    lp = LivePickPanel(api, embedded=True)
    lp.refresh_sets([_status("AAA")])
    lp.packUpdated.connect(panel.set_rank_result)
    lp.draftStateChanged.connect(panel.set_draft_state)
    lp._on_log_result({
        "available": True,
        "draft_id": "d-done",
        "event_name": "PremierDraft_AAA_9",
        "set_code": "AAA",
        "pack_number": 3,
        "pick_number": 14,
        "pack_cards": [],
        "picked_cards": ["C1", "C2", "C3"],
        "completed": True,
        "warnings": [],
    })
    lp.rank_task.wait(5000)
    QApplication.processEvents()
    assert panel.picks_table.rowCount() == 3
    assert "total" in panel.header_label.text().lower()


# ---------------------------------------------------------------------------------------------
# Item 10: Hide/show watch timer + incremental parser + head mismatch + split UTF-8 bytes
# ---------------------------------------------------------------------------------------------

def test_item10_watch_timer_pauses_on_hide_and_resumes_on_show():
    _app()
    api = _DummyLiveApi()
    tab = DraftAssistantTab(api)
    tab.refresh_sets([_status("AAA")])
    tab.show()
    QApplication.processEvents()

    tab.live_panel.auto_watch_cb.setChecked(True)
    assert tab.live_panel.watch_timer.isActive()

    tab.hide()
    QApplication.processEvents()
    assert tab.live_panel.auto_watch_cb.isChecked()  # checkbox stays ticked
    assert not tab.live_panel.watch_timer.isActive()  # timer paused while hidden

    tab.show()
    QApplication.processEvents()
    assert tab.live_panel.watch_timer.isActive()  # resumed on show
    tab.wait(2000)
    tab.close()


def test_item10_incremental_parser_head_mismatch_and_split_utf8(tmp_path, monkeypatch):
    live_pick.reset_tail_cache()
    p = tmp_path / "Player.log"
    line1 = (
        '[UnityCrossThreadLogger]2026-11-28 10:00:00 AM Draft.Notify '
        '{"DraftId":"inc-1","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":1,"PackCards":"91000,91001"}\n'
    )
    p.write_text(line1, encoding="utf-8")

    # Track how many lines _iter_draft_docs receives per poll
    line_counts: list[int] = []
    real_iter = live_pick._iter_draft_docs

    def spy_iter(lines, **kwargs):
        line_counts.append(len(lines))
        return real_iter(lines, **kwargs)

    monkeypatch.setattr(live_pick, "_iter_draft_docs", spy_iter)

    st1 = live_pick.read_live_draft(p)
    assert st1 is not None and st1.pick_number == 1
    assert line_counts == [1]

    # Poll with no change -> 0 lines parsed
    st1b = live_pick.read_live_draft(p)
    assert st1b is not None and st1b.pick_number == 1
    assert line_counts == [1]

    # Append 1 new line -> ONLY 1 new line parsed (not 2!)
    line2 = (
        '[UnityCrossThreadLogger]2026-11-28 10:00:10 AM Draft.Notify '
        '{"DraftId":"inc-1","EventName":"PremierDraft_TST_20261128","SelfPack":1,"SelfPick":2,"PackCards":"91001"}\n'
    )
    with p.open("a", encoding="utf-8") as fh:
        fh.write(line2)
    st2 = live_pick.read_live_draft(p)
    assert st2 is not None and st2.pick_number == 2
    assert line_counts == [1, 1]

    # In-place truncate & overwrite with LARGER different file -> head mismatch triggers full re-read!
    replacement = (
        "HEADER DIFFERENT CONTENT " + ("X" * 200) + "\n"
        '[UnityCrossThreadLogger]2026-11-28 10:05:00 AM Draft.Notify '
        '{"DraftId":"inc-2","EventName":"PremierDraft_SOS_20261128","SelfPack":1,"SelfPick":1,"PackCards":"92000"}\n'
    )
    p.write_text(replacement, encoding="utf-8")
    assert p.stat().st_size > len(line1.encode()) + len(line2.encode())
    st3 = live_pick.read_live_draft(p)
    assert st3 is not None and st3.draft_id == "inc-2" and st3.set_code == "SOS"

    # Multi-byte UTF-8 character split across two writes decodes cleanly without U+FFFD
    live_pick.reset_tail_cache()
    p_utf = tmp_path / "Utf.log"
    em_dash = "—".encode("utf-8")  # 3 bytes: \xe2\x80\x94
    part_a = b"prefix " + em_dash[:2]
    part_b = em_dash[2:] + b" suffix\n"
    p_utf.write_bytes(part_a)
    live_pick._read_log_incremental(p_utf)
    with p_utf.open("ab") as fh:
        fh.write(part_b)
    live_pick._read_log_incremental(p_utf)
    ent = live_pick._TAIL_CACHE[p_utf.resolve()]
    assert "text" not in ent and ent["partial_line"] == ""
    assert "�" not in ent["head_text"] and ent["head_text"] == "prefix — suffix\n"


# ---------------------------------------------------------------------------------------------
# Item 11 & Item 12: PickListPanel.showEvent + refresh_sets requires statuses (no GUI list_sets)
# ---------------------------------------------------------------------------------------------

def test_item11_pick_list_panel_show_event_triggers_load():
    _app()
    calls: list[tuple[str, str]] = []

    class _FakePickApi:
        def draft_stats(self, sc, fmt="bo1", refresh=False):
            calls.append((sc, fmt))
            return {"available": False, "set_code": sc, "fmt": fmt, "reason": "none", "cards": []}

    panel = PickListPanel(_FakePickApi())
    panel.set_selection("TST", "bo1", load_now=False)
    assert calls == []
    panel.show()
    QApplication.processEvents()
    panel.wait(3000)
    QApplication.processEvents()
    assert calls == [("TST", "bo1")]
    panel.close()


def test_item12_refresh_sets_requires_statuses_no_gui_list_sets():
    _app()
    api = _DummyLiveApi()
    tab = DraftAssistantTab(api)
    lp = LivePickPanel(api)
    with pytest.raises(TypeError):
        tab.refresh_sets()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        lp.refresh_sets()  # type: ignore[call-arg]
    assert api.list_sets_called == 0
