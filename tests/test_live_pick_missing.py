"""Missing cards when a pack wheels (Draft Assistant, Live pick): parser, api and panel."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import api, live_pick  # noqa: E402
from sealed_lab.deck import arenalog  # noqa: E402

HEADER = "Mono path[0] = 'C:/x'\nDETAILED LOGS: ENABLED\nStartup Timestamp: 25/06/2026 19:00:00\n"
EVENT = "PremierDraft_SOS_20260625"


def _entry(stamp: str, prefix: str, doc: dict) -> str:
    return f"[UnityCrossThreadLogger]{stamp}\n{prefix} {json.dumps(doc, separators=(',', ':'))}\n"


def _log(packs: dict[int, list[int]], picks: dict[int, int | None], last: int) -> str:
    """Human PremierDraft log, pack 1, picks 1..last. `packs[k]` is the pack seen at pick k, `picks[k]` the card taken."""
    text = HEADER + _entry(
        "25/06/2026 19:01:00", "<== EventJoin(1)", {"Course": {"InternalEventName": EVENT}}
    )
    for k in range(1, last + 1):
        text += _entry(
            f"25/06/2026 19:{k:02d}:00", "Draft.Notify",
            {"draftId": "d1", "SelfPack": 1, "SelfPick": k, "PackCards": ",".join(str(g) for g in packs[k])},
        )
        if k < last and picks.get(k) is not None:
            text += _entry(
                f"25/06/2026 19:{k:02d}:30", "==> EventPlayerDraftMakePick",
                {"id": str(k), "request": json.dumps({"DraftId": "d1", "GrpIds": [picks[k]], "Pack": 1, "Pick": k})},
            )
    return text


FIRST = [91000 + i for i in range(14)]


def _wheel_log(first=FIRST, taken=(91003, 91005, 91006, 91009, 91010, 91011, 91013), own=91000, own_known=True,
               last=9, foreign=None):
    gone = Counter(taken) + Counter([own])
    left = []
    for g in first:
        if gone[g] > 0:
            gone[g] -= 1
        else:
            left.append(g)
    if foreign is not None:
        left[-1] = foreign
    packs = {1: first, 9: left}
    for k in range(2, 9):
        packs[k] = [92000 + k * 10 + j for j in range(14 - k + 1)]
    picks = {k: packs[k][0] for k in range(2, 9)}
    picks[1] = own if own_known else None
    return _log(packs, picks, last), left


def test_parse_wheel_missing_cards():
    taken = (91003, 91005, 91006, 91009, 91010, 91011, 91013)
    text, left = _wheel_log(taken=taken)
    assert len(left) == 6
    st = live_pick.parse_live_draft(text)
    assert st is not None and st.pick_number == 9
    assert st.pack_grp_ids == left
    assert Counter(st.missing_grp_ids) == Counter(taken)
    assert st.missing_seen_pick == 1 and st.missing_own_pick_known is True


def test_parse_no_missing_before_pick_nine():
    text, _left = _wheel_log(last=8)
    st = live_pick.parse_live_draft(text)
    assert st.pick_number == 8
    assert st.missing_grp_ids == [] and st.missing_seen_pick == 0


def test_parse_not_the_same_pack_gives_nothing():
    text, _left = _wheel_log(foreign=99999)  # a card in the pick-9 pack that was never in the pick-1 pack
    st = live_pick.parse_live_draft(text)
    assert st.pick_number == 9
    assert 99999 in st.pack_grp_ids
    assert st.missing_grp_ids == [] and st.missing_seen_pick == 0


def test_parse_duplicates_are_a_multiset():
    first = [91000, 91001, 91001, 91002, 91003, 91003, 91004, 91005, 91006, 91007, 91008, 91009, 91010, 91011]
    taken = (91001, 91003, 91004, 91005, 91006, 91007, 91008)
    text, left = _wheel_log(first=first, taken=taken, own=91000)
    # 91001 and 91003 were in the pack twice; one copy of each was taken, one is still there
    assert left.count(91001) == 1 and left.count(91003) == 1
    st = live_pick.parse_live_draft(text)
    assert Counter(st.missing_grp_ids) == Counter(taken)


def test_parse_own_pick_unknown():
    taken = (91003, 91005, 91006, 91009, 91010, 91011, 91013)
    text, left = _wheel_log(taken=taken, own=91000, own_known=False)
    # without a pick-1 line: 14 - 6 current = 8 missing, including your own card
    first = FIRST
    assert len(first) - len(left) == 8
    st = live_pick.parse_live_draft(text)
    assert st.missing_own_pick_known is False
    assert len(st.missing_grp_ids) == 8
    assert Counter(st.missing_grp_ids) == Counter(set(first) - set(left))


# --- wheel_missing directly

def _rec(pack, picked, picked_all=None):
    return {"pack": 1, "pick": 1, "pack_cards": list(pack), "picked": picked,
            "picked_all": list(picked_all if picked_all is not None else ([picked] if picked is not None else []))}


def test_wheel_missing_edge_cases():
    first = list(range(1, 15))
    recs = {(1, 1): _rec(first, 1)}
    cur = [2, 3, 4, 5, 6, 7]
    out = live_pick.wheel_missing(recs, 1, 9, cur)
    assert out == {"seen_pick": 1, "missing_grp_ids": [8, 9, 10, 11, 12, 13, 14],
                   "your_pick_grp_ids": [1], "own_pick_known": True}
    assert live_pick.wheel_missing(recs, 1, 8, cur) is None           # not a wheel pick
    assert live_pick.wheel_missing(recs, 1, 9, []) is None            # empty current pack
    assert live_pick.wheel_missing(recs, 2, 9, cur) is None           # no record for that pack round
    assert live_pick.wheel_missing({(1, 1): _rec([], None)}, 1, 9, cur) is None  # earlier pack not logged
    assert live_pick.wheel_missing(recs, 1, 9, [2, 3, 99]) is None    # not a subset
    assert live_pick.wheel_missing(recs, 1, 9, [1, 2]) is None        # your own pick cannot still be there
    assert live_pick.wheel_missing(recs, 1, 9, [2, 2]) is None        # more copies than were left
    # a second wheel (pick 17 of a 3-pack-round pod does not exist in 8 players, but the arithmetic holds)
    assert live_pick.wheel_missing({(1, 9): _rec(cur, 2)}, 1, 17, [3, 4]) ["missing_grp_ids"] == [5, 6, 7]
    # unknown own pick: must be exactly pod_size missing, flagged
    unk = {(1, 1): _rec(first, None)}
    out = live_pick.wheel_missing(unk, 1, 9, [9, 10, 11, 12, 13, 14])
    assert out["own_pick_known"] is False and out["missing_grp_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]
    out = live_pick.wheel_missing(unk, 1, 9, cur)                     # 14 - 6 = 8: still valid, own pick in the list
    assert out["missing_grp_ids"] == [1, 8, 9, 10, 11, 12, 13, 14]
    assert live_pick.wheel_missing(unk, 1, 9, [2, 3, 4, 5, 6, 7, 8]) is None  # 7 missing is not a whole pod round


# --- api

def test_api_live_draft_state_missing_cards(home, tmp_path):
    names = {91000 + i: f"Card {i}" for i in range(14)}
    arenalog.save_ids("SOS", names, searched=True)
    taken = (91003, 91005, 91006, 91009, 91010, 91011, 91013)
    text, _left = _wheel_log(taken=taken)
    log_file = tmp_path / "Player.log"
    log_file.write_text(text, encoding="utf-8")
    live_pick.reset_tail_cache()
    st = api.live_draft_state(log_path=str(log_file))
    assert st["available"] is True and st["pick_number"] == 9
    assert st["missing_seen_pick"] == 1 and st["missing_own_pick_known"] is True
    assert Counter(st["missing_grp_ids"]) == Counter(taken)
    assert st["missing_cards"] == [names[g] for g in st["missing_grp_ids"]]
    assert len(st["missing_cards"]) == 7


def test_api_live_draft_state_unavailable_has_missing_keys(tmp_path):
    st = api.live_draft_state(log_path=str(tmp_path / "nope.log"))
    assert st["available"] is False
    assert st["missing_seen_pick"] == 0 and st["missing_grp_ids"] == [] and st["missing_cards"] == []
    assert st["missing_own_pick_known"] is True


# --- GUI (fake_api)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api, workers  # noqa: E402
from sealed_lab.gui.draft_assistant_tab import DraftAssistantTab  # noqa: E402
from sealed_lab.types import FileInfo, SetStatus  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_until(pred, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for Qt condition")


def _status(code: str) -> SetStatus:
    f = FileInfo(path=f"draft_data_public.{code}.PremierDraft.csv.gz", kind="draft", set_code=code,
                 event="PremierDraft", fmt="draft", size=1024, fingerprint=f"fp_{code}")
    return SetStatus(set_code=code, files=[f], has_corpus=True, has_model=True, stale=False,
                     n_games={"bo1": 1000, "bo3": 1000}, formats=["bo1", "bo3"], built_at="2026-11-28",
                     provisional=False)


def _read(tab):
    lp = tab.live_panel
    lp.draft_state = None
    lp.read_arena_log(quiet=True)
    _wait_until(lambda: not lp.log_task.running and lp.draft_state is not None)
    _wait_until(lambda: not lp.rank_task.running and lp.last_result is not None)


def _make_tab(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.002")
    monkeypatch.setattr(workers, "_closing", False)
    fake_api.reset()
    tab = DraftAssistantTab(fake_api)
    tab.refresh_sets([_status("TST")])
    tab.show()
    return tab


def test_missing_box_hidden_on_normal_read(qapp, tmp_path, monkeypatch):
    tab = _make_tab(qapp, tmp_path, monkeypatch)
    try:
        _read(tab)
        assert tab.live_panel.draft_state["pick_number"] == 4
        assert tab.live_panel.grid.tiles
        assert not tab.live_panel.missing_box.isVisible()
        assert not tab.live_panel.missing_grid.tiles
    finally:
        workers._closing = True
        tab.wait(5000)
        tab.close()
        QApplication.processEvents()
        workers._closing = False


def test_missing_box_shows_on_wheel_and_hides_for_manual_pack(qapp, tmp_path, monkeypatch):
    tab = _make_tab(qapp, tmp_path, monkeypatch)
    try:
        fake_api._live_wheel = True
        _read(tab)
        lp = tab.live_panel
        assert lp.draft_state["pick_number"] == 9
        _wait_until(lambda: lp.missing_box.isVisible())
        assert len(lp.missing_grid.tiles) == 7
        assert "7 cards taken since you saw it at pick 1" in lp.missing_header.text()
        assert "could not be read" not in lp.missing_header.text()
        assert lp.missing_header.toolTip()
        assert lp.missing_colors_label.text() == "Taken: W 2 · U 1 · B 0 · R 3 · G 1 · colorless 0"
        # sorted by value, best first
        vals = []
        for t in lp.missing_grid.tiles:
            txt = t.lines[-1][0].removeprefix("Value ")
            vals.append(float("-inf") if txt == "—" else float(txt))
        assert vals == sorted(vals, reverse=True)
        names = set(lp.missing_grid.names())
        assert names == {fake_api._CARDS[i]["name"] for i in (4, 5, 14, 31, 32, 33, 43)}

        # a manual pack afterwards hides it
        c0 = fake_api._CARDS[0]["name"]
        c2 = fake_api._CARDS[2]["name"]
        lp.manual_pack_edit.setPlainText(f"{c0}\n{c2}")
        lp.rank_manual_pack()
        _wait_until(lambda: not lp.missing_box.isVisible())
        assert not lp.missing_grid.tiles
        _wait_until(lambda: not lp.rank_task.running)
        assert not lp.missing_box.isVisible()
    finally:
        fake_api._live_wheel = False
        workers._closing = True
        tab.wait(5000)
        tab.close()
        QApplication.processEvents()
        workers._closing = False
