"""My events: the pick-by-pick review of draft events (journal matching, pick_review names / dbo fallback, api.my_event_review).
Synthetic log text and temp homes only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import api, config, live_pick, my_events  # noqa: E402
from tests.test_draft_picks_review import _premier_draft_lines  # noqa: E402
from tests.test_my_events import HEADER, block, course, write  # noqa: E402

EVENT = "PremierDraft_TST_20261128"


def _pick(p, k, picked, pack=None, time=None, **extra):
    return dict(pack=p, pick=k, pack_cards=pack or [picked, 1], picked=picked, time=time or f"2026-11-28T10:{p:02d}:{k:02d}", **extra)


def _draft(picks, draft_id="d-1", event=EVENT):
    return dict(event=event, set="TST", draft_id=draft_id, picks=picks)


def _entry(key, pool, first_seen="2026-11-28T10:00:00", event=EVENT):
    return dict(key=key, event=event, kind="draft", pool=list(pool), first_seen=first_seen, picks=None)


# ------------------------------------------------------------------ journal matching
def test_match_by_event_and_pool_multiset():
    picks = [_pick(1, 1, 10), _pick(1, 2, 11), _pick(1, 3, 10)]
    ents = {"a": _entry("a", [10, 11, 12]), "b": _entry("b", [10, 10, 11]), "c": _entry("c", [10, 10, 11], event="QuickDraft_TST_1")}
    assert my_events._attach_picks(ents, [_draft(picks)])
    assert ents["a"]["picks"] is None and ents["c"]["picks"] is None
    assert [p["picked"] for p in ents["b"]["picks"]] == [10, 11, 10] and ents["b"]["draft_id"] == "d-1"
    assert set(ents["b"]["picks"][0]) == {"pack", "pick", "pack_cards", "picked", "time"}


def test_ambiguous_ties_leave_the_draft_out_and_closest_wins():
    picks = [_pick(1, 1, 10, time="2026-11-28T10:30:00")]
    ents = {"a": _entry("a", [10], "2026-11-28T10:00:00"), "b": _entry("b", [10], "2026-11-28T10:00:00")}
    assert not my_events._attach_picks(ents, [_draft(picks)])
    assert ents["a"]["picks"] is None and ents["b"]["picks"] is None
    ents["b"]["first_seen"] = "2026-11-28T10:29:00"
    assert my_events._attach_picks(ents, [_draft(picks)])
    assert ents["a"]["picks"] is None and ents["b"]["picks"] is not None


def test_no_match_no_erase_never_shorter_and_merge_across_logs():
    ents = {"a": _entry("a", [10, 11, 12])}
    first = [_pick(1, 1, 10), _pick(1, 2, 11)]
    second = [_pick(1, 2, 11), _pick(1, 3, 12)]                          # a draft spanning both logs: joined by draft id
    assert my_events._attach_picks(ents, [_draft(first), _draft(second)])
    assert [(p["pack"], p["pick"]) for p in ents["a"]["picks"]] == [(1, 1), (1, 2), (1, 3)]
    before = json.dumps(ents["a"]["picks"])
    assert not my_events._attach_picks(ents, [])                         # nothing parsed: nothing erased
    assert not my_events._attach_picks(ents, [_draft([_pick(1, 3, 12)])])   # a shorter list matches by draft id but adds nothing
    assert json.dumps(ents["a"]["picks"]) == before
    ents["a"]["picks"][2]["picked"] = 12
    my_events._attach_picks(ents, [_draft([dict(_pick(1, 3, 12), picked=None)])])
    assert ents["a"]["picks"][2]["picked"] == 12                         # a record without the card never replaces one with it


def test_picked_all_is_the_multiset_when_present():
    picks = [_pick(1, 1, 10, picked_all=[10, 11]), _pick(1, 2, 12, picked_all=[12, 13])]
    ents = {"a": _entry("a", [10, 11, 12, 13]), "b": _entry("b", [10, 12])}
    my_events._attach_picks(ents, [_draft(picks)])
    assert ents["b"]["picks"] is None and ents["a"]["picks"][0]["picked_all"] == [10, 11]


def test_update_journal_end_to_end_json_ints_and_no_paths(tmp_path, home, monkeypatch):
    lines = _premier_draft_lines(draft_id="arena-d1", event_name=EVENT)
    pool = [80000 + p * 100 + k * 10 for p in (1, 2, 3) for k in range(1, 15)]
    d = tmp_path / "MTGA"
    d.mkdir()
    text = HEADER + block("28/11/2026 9:00:00", course(EVENT, pool, cid="course-1")) + "\n".join(lines) + "\n"
    write(d, "Player.log", text)
    r = my_events.update_journal(d)
    assert r["total"] == 1 and r["added"] == 1
    raw = json.loads(my_events.journal_path().read_text(encoding="utf-8"))
    e = raw["events"]["course-1"]
    assert e["draft_id"] == "arena-d1" and len(e["picks"]) == 42
    assert (e["picks"][0]["pack"], e["picks"][-1]["pick"]) == (1, 14) and isinstance(e["picks"][0]["picked"], int)
    assert str(tmp_path) not in json.dumps(raw)
    r2 = my_events.update_journal(d)                                      # again: unchanged
    assert json.loads(my_events.journal_path().read_text(encoding="utf-8"))["events"]["course-1"]["picks"] == e["picks"]
    write(d, "Player.log", HEADER + block("28/11/2026 9:00:00", course(EVENT, pool, cid="course-1")))   # picks gone from the log
    my_events.update_journal(d)
    assert len(my_events.list_events()[0]["picks"]) == 42 and r2["total"] == 1


# ------------------------------------------------------------------ pick_review: names and dbo fallback
def _make_model(sc: str, formats: list[str], names: list[str], betas: dict[str, list[float]]):
    mdir = config.model_dir(sc)
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "meta.json").write_text(json.dumps(dict(set_code=sc, formats=formats)), encoding="utf-8")
    n = len(names)
    data = dict(card_id=list(range(n)), name=names, colors=["W"] * n, mana_value=[2.0] * n, rarity=["common"] * n, is_land=[False] * n,
                is_basic=[False] * n, produces=[""] * n)
    for f, b in betas.items():
        data[f"beta_{f}"] = b
        data[f"se_{f}"] = [0.01] * n
        data[f"exposure_{f}"] = [5000.0] * n
    pl.DataFrame(data).write_parquet(mdir / "cards.parquet")


@pytest.fixture()
def model_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "home"))
    return tmp_path


def test_pick_review_names_dbo_fallback_and_known_counts(model_home):
    _make_model("NMS", ["bo1", "bo3"], ["Alpha", "Beta", "Gamma"], dict(bo1=[0.10, 0.04, 0.02], bo3=[0.1, 0.1, 0.1]))
    picks = [dict(pack=1, pick=1, pack_cards=[5001, 5002, 5003, 5004], picked=5002, time="t")]
    names = {5001: "Alpha", 5002: "Beta", 5003: "Gamma"}                 # 5004: no name, no value
    rows = live_pick.pick_review("NMS", "dbo1", picks, names=names)
    r = rows[0]
    assert r["values_from"] == "Sealed Bo1 (no draft model)" and r["picked_name"] == "Beta" and r["best_card"] == "Alpha"
    assert (r["n_known"], r["n_unknown"], r["rank_in_pack"], r["pack_size"]) == (3, 1, 2, 4)
    assert live_pick.pick_review("NMS", "bo1", picks, names=names)[0]["values_from"] == "Sealed Bo1"
    assert live_pick.pick_review("NMS", "dbo3", picks, names=names)[0]["values_from"] == "Sealed Bo3 (no draft model)"
    assert live_pick.pick_review("NMS", "bo1", picks)[0]["picked_name"] != "Beta"      # without the names the ids stay unknown
    with pytest.raises(ValueError):
        live_pick.pick_review("NMS", "xx", picks)


def test_pick_review_uses_the_draft_model_when_it_has_one(model_home):
    _make_model("DMS", ["bo1", "dbo1"], ["Alpha", "Beta"], dict(bo1=[0.10, 0.04], dbo1=[0.01, 0.09]))
    picks = [dict(pack=1, pick=1, pack_cards=[1, 2], picked=1, time="t")]
    r = live_pick.pick_review("DMS", "dbo1", picks, names={1: "Alpha", 2: "Beta"})[0]
    assert r["values_from"] == "Draft Bo1" and r["best_card"] == "Beta" and r["value_diff_pp"] < 0


# ------------------------------------------------------------------ api.my_event_review
def _seed_journal(entries: dict):
    for e in entries.values():
        e.setdefault("main", {})
        e.setdefault("side", {})
        e.setdefault("names", {})
        e.setdefault("last_seen", e.get("first_seen", ""))
    my_events._save(entries, "")


def test_api_my_event_review_reasons(model_home):
    picks = [dict(pack=1, pick=1, pack_cards=[1, 2], picked=1, time="t")]
    base = dict(kind="draft", fmt="dbo1", set="RVW", pool=[1], first_seen="2026-11-28T10:00:00", event="PremierDraft_RVW_1")
    _seed_journal({"nopicks": dict(base, key="nopicks", picks=None), "nomodel": dict(base, key="nomodel", picks=picks),
                   "ok": dict(base, key="ok", picks=picks, names={1: "Alpha", 2: "Beta"}),
                   "sealed": dict(base, key="sealed", kind="sealed", fmt="bo1", event="Sealed_RVW_1", picks=None)})
    assert api.my_event_review("zzz")["reason"] == "This event is not in your journal."
    assert api.my_event_review("sealed")["available"] is False
    r = api.my_event_review("nopicks")
    assert not r["available"] and r["reason"] == api.NO_PICKS_REASON and r["rows"] == [] and r["note"] == live_pick.PICK_REVIEW_NOTE
    r = api.my_event_review("nomodel")
    assert not r["available"] and "no calculated model" in r["reason"]
    _make_model("RVW", ["bo1"], ["Alpha", "Beta"], dict(bo1=[0.08, 0.02]))
    r = api.my_event_review("ok")
    assert r["available"] and r["values_from"] == "Sealed Bo1 (no draft model)" and r["rows"][0]["picked_name"] == "Alpha"
