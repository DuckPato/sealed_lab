"""Review fixes after Task M: show-after-hide poll, unclosed JSON block, tail cache memory, resolve_ids retry rules."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication

from sealed_lab import live_pick
from sealed_lab.deck import arenalog
from sealed_lab.gui.draft_assistant_tab import DraftAssistantTab

HEADER = "Mono path[0] = 'C:/x'\nDETAILED LOGS: ENABLED\nStartup Timestamp: 25/06/2026 19:00:00\n"


def _notify(ts: str, pick: int, cards: str) -> str:
    doc = {"draftId": "d1", "SelfPack": 1, "SelfPick": pick, "PackCards": cards}
    return f"[UnityCrossThreadLogger]{ts} Draft.Notify {json.dumps(doc, separators=(',', ':'))}\n"


def _fields(st):
    if st is None:
        return None
    return (st.event_name, st.set_code, st.draft_id, st.pack_number, st.pick_number, list(st.pack_grp_ids),
            list(st.picked_grp_ids), st.completed)


# ---------------------------------------------------------------- 1. show after hide polls once
def test_show_after_hide_reads_changes_made_while_hidden(tmp_path):
    app = QApplication.instance() or QApplication([])
    log = tmp_path / "Player.log"
    log.write_text(HEADER, encoding="utf-8")
    api = SimpleNamespace(list_sets=lambda: [], live_draft_state=lambda log_path=None: {"available": False, "reason": ""})
    tab = DraftAssistantTab(api)
    tab.live_panel._log_path = str(log)
    reads: list[bool] = []
    tab.live_panel.read_arena_log = lambda quiet=False: reads.append(quiet)  # type: ignore[method-assign]
    tab.show()
    app.processEvents()
    tab.live_panel.auto_watch_cb.setChecked(True)
    assert tab.live_panel._last_log_stat is not None
    n0 = len(reads)
    tab.hide()
    app.processEvents()
    with log.open("a", encoding="utf-8") as fh:
        fh.write(_notify("2026-11-28 10:00:00", 1, "1,2,3"))
    tab.show()
    app.processEvents()
    assert len(reads) == n0 + 1 and tab.live_panel.watch_timer.isActive()
    tab.hide()
    tab.show()                                      # nothing changed this time: no extra read
    app.processEvents()
    assert len(reads) == n0 + 1
    tab.wait(2000)
    tab.close()


# ---------------------------------------------------------------- 2. unclosed block does not freeze the state
def test_unclosed_json_block_ends_at_next_log_entry(tmp_path):
    live_pick.reset_tail_cache()
    text = (HEADER + _notify("2026-11-28 10:00:00", 1, "1,2,3")
            + "[UnityCrossThreadLogger]2026-11-28 10:00:30 Draft.Notify error payload {\n"
            + _notify("2026-11-28 10:01:00", 2, "4,5"))
    full = live_pick.parse_live_draft(text)
    assert full is not None and full.pick_number == 2
    p = tmp_path / "Player.log"
    p.write_text(text, encoding="utf-8")
    inc, _d, _m, _n = live_pick._parse_tail_state(p)
    assert _fields(inc) == _fields(full)
    # same when the log arrives in two writes, the unclosed opener ending the first one
    live_pick.reset_tail_cache()
    cut = text.index("[UnityCrossThreadLogger]2026-11-28 10:01:00")
    p.write_text(text[:cut], encoding="utf-8")
    live_pick._parse_tail_state(p)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(text[cut:])
    inc2, *_ = live_pick._parse_tail_state(p)
    assert _fields(inc2) == _fields(full)


# ---------------------------------------------------------------- 3. tail cache keeps no text; chunk fuzz equals full parse
def _fixture_log() -> str:
    t = HEADER
    t += ("[UnityCrossThreadLogger]25/06/2026 19:01:00 <== EventJoin(1)\n"
          + json.dumps({"Course": {"InternalEventName": "PremierDraft_SOS_20260625",
                                   "ModulePayload": json.dumps({"DraftId": "d1"})}}, indent=2) + "\n")
    for k in range(1, 15):
        t += _notify(f"2026-11-28 10:{k:02d}:00", k, ",".join(str(9000 + k * 20 + j) for j in range(15 - k + 1)))
        pick = {"id": str(k), "request": json.dumps({"DraftId": "d1", "GrpIds": [9000 + k * 20], "Pack": 1, "Pick": k})}
        t += f"[UnityCrossThreadLogger]2026-11-28 10:{k:02d}:20 ==> EventPlayerDraftMakePick {json.dumps(pick, indent=2)}\n"
        if k % 5 == 0:
            t += "[UnityCrossThreadLogger]2026-11-28 10:00:59 Draft.Notify error payload {\n"
        t += "some unrelated \u00e9 \u2014 line\n"
    return t


def test_tail_cache_keeps_no_text_and_chunk_fuzz_equals_full_parse(tmp_path):
    data = _fixture_log().encode("utf-8")
    rng = random.Random(20261128)
    p = tmp_path / "Player.log"
    for trial in range(50):
        live_pick.reset_tail_cache()
        p.write_bytes(b"")
        pos = 0
        while pos < len(data):
            step = rng.choice([1, 3, 17, 80, 400, 2000])
            with p.open("ab") as fh:
                fh.write(data[pos:pos + step])
            pos = min(len(data), pos + step)
            inc, *_ = live_pick._parse_tail_state(p)
            ref = live_pick.parse_live_draft(data[:pos].decode("utf-8", errors="replace"))
            assert _fields(inc) == _fields(ref), (trial, pos)
        ent = live_pick._TAIL_CACHE[p.resolve()]
        assert "text" not in ent and len(ent["head_text"]) <= arenalog.LOG_HEAD_BYTES


# ---------------------------------------------------------------- 4. HTTP codes
class _R:
    def __init__(self, code):
        self.status_code = code

    def close(self):
        pass


def test_non_404_http_errors_are_retryable_not_not_found(monkeypatch, tmp_path):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(arenalog, "arena_db_names", lambda ids: {})
    monkeypatch.setattr(arenalog, "_http_get_scryfall", lambda http, url, **k: _R(403 if url.endswith("/1") else 404))
    names, unknown, _notes, retry = arenalog.resolve_ids([2], "", http=object(), sleep=lambda s: None, return_retryable=True)
    assert unknown == [2] and retry == []                       # 404: definitive
    names, unknown, _notes, retry = arenalog.resolve_ids([1], "", http=object(), sleep=lambda s: None, return_retryable=True)
    assert unknown == [1] and retry == [1]                      # 403: retry later


def test_live_state_queries_card_db_once_per_poll(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    live_pick.reset_tail_cache()
    calls: list[int] = []
    monkeypatch.setattr(arenalog, "arena_db_names", lambda ids: calls.append(1) or {})
    monkeypatch.setattr(arenalog, "_http_get_scryfall", lambda http, url, **k: _R(404))
    p = tmp_path / "Player.log"
    p.write_text(HEADER + _notify("2026-11-28 10:00:00", 1, "7001,7002"), encoding="utf-8")
    live_pick.live_draft_state(p, offline=False, http=object())
    assert len(calls) == 1


def test_splash_econ_version_is_3():
    from sealed_lab import splash_economics as SE
    assert SE.SPLASH_ECON_VERSION == 3
