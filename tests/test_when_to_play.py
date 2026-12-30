""""When to play it" (sealed_lab/when_to_play.py): on invented events, a card played with its kind is found with the right shares and the right gain, a card
played at random is not, and the answer is kept while the set's games stay the same."""
from __future__ import annotations

import fnmatch
import json

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, bundled, config, prepare
from sealed_lab import play_reasons as PR
from sealed_lab import when_to_play as WP

GAIN = 3.0                                       # points the captain adds when drawn for every more machine beside it
MACHINES, SOLDIERS = 22, 22


def _set(home, built="1", events=2600, seed=3):
    rng = np.random.default_rng(seed)
    cards = [("Captain of Machines", "Artifact Creature — Robot", "Artifact creatures you control get +1/+0."), ("Coin Flip", "Sorcery", "Draw a card."),
             ("Staple", "Instant", "Destroy target creature."), ("Rarity", "Instant", "Draw a card."),
             *[(f"Machine {i}", "Artifact Creature — Robot", "") for i in range(MACHINES)], *[(f"Soldier {i}", "Creature — Soldier", "") for i in range(SOLDIERS)],
             ("Plains", "Basic Land — Plains", "")]
    n, first = len(cards), 4
    tab = pl.DataFrame([dict(card_id=i, name=nm, types=t, oracle_text=o, is_creature="Creature" in t, is_land="Land" in t, is_basic="Basic" in t, power=2.0, toughness=2.0,
                             keywords="", mana_value=float(1 + i % 4), rarity="common", colors="" if "Land" in t else "W", beta_dbo1=0.0) for i, (nm, t, o) in enumerate(cards)])
    deck, pool = np.zeros((events, n), int), np.zeros((events, n), int)
    for e in range(events):
        m = int(rng.integers(0, 21))
        deck[e, first + rng.choice(MACHINES, m, replace=False)] = 1
        deck[e, first + MACHINES + rng.choice(SOLDIERS, 20 - m, replace=False)] = 1
        deck[e, 0] = rng.random() < 1 / (1 + np.exp(-0.8 * (m - 9)))
        deck[e, 1], deck[e, 2], deck[e, n - 1] = rng.random() < 0.5, 1, 17
        pool[e] = deck[e]
        pool[e, :3] = 1
        pool[e, 3] = e < 50
    per = 6
    row = np.repeat(np.arange(events), per)
    machines = deck[:, first:first + MACHINES].sum(1)
    drawn = rng.random((len(row), n)) < 0.4
    p = 0.5 + GAIN / 100 * (machines[row] - 13) * deck[row, 0] * drawn[:, 0]
    ids = [f"d{e:05d}" for e in range(events)]
    g = pl.DataFrame(dict(game_key=np.arange(len(row)), event=[("PremierDraft", "Sealed")[e % 2] for e in row], draft_id=[ids[e] for e in row], deck_key=row.astype(np.int64),
                          game_time=np.arange(len(row)), main_colors=["WU"] * len(row), skill=np.full(len(row), 0.55), won=rng.random(len(row)) < p.clip(0, 1)))
    cd, md = config.corpus_dir("TST"), config.model_dir("TST")
    cd.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    tab.write_parquet(md / "cards.parquet")
    g.write_parquet(cd / "games.parquet")
    r, c = np.nonzero(deck)
    pl.DataFrame(dict(deck_key=r.astype(np.int64), card_id=c.astype(np.int64), n=deck[r, c])).write_parquet(cd / "deck_cards.parquet")
    r, c = np.nonzero(pool)
    pl.DataFrame(dict(draft_id=[ids[i] for i in r], card_id=c.astype(np.int64), n=pool[r, c])).write_parquet(cd / "pools.parquet")
    r, c = np.nonzero(drawn & (deck[row] > 0))
    pl.DataFrame(dict(game_key=r.astype(np.int64), card_id=c.astype(np.int64), opening=np.zeros(len(r), int), drawn=np.ones(len(r), int))).write_parquet(cd / "hands.parquet")
    (cd / "manifest.json").write_text(json.dumps(dict(built_at=built)), encoding="utf-8")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "h"))
    return tmp_path / "h"


def test_the_planted_reason_is_found_and_the_answer_is_kept(home):
    _set(home)
    d = api.when_to_play("tst")
    assert d["available"] and d["set_code"] == "TST" and d["n_events"] == 2600
    row = {r["name"]: r for r in d["rows"]}["Captain of Machines"]
    assert d["rows"][0] is row and row["lock"] and row["events"] == 2600
    q = row["reasons"][0]
    assert (q["label"], q["kind"], q["more"], q["lock"]) == ("artifact creatures", "text", True, True) and q["few"] < 5 and q["many"] > 15
    assert q["played_few"] < 0.1 and q["played_many"] > 0.9
    assert q["gain_se"] < q["gain"] and abs(q["gain"] / q["per"] - GAIN) < 3.5 * q["gain_se"] / q["per"]
    c = q["curve"]                                                                           # never fewer than 50 decks; the numbers follow one another
    assert 4 <= len(c) <= WP.CURVE_BINS and sum(b["n"] for b in c) == 2600 and min(b["n"] for b in c) >= 50
    assert all(b["lo"] > a["hi"] and b["played"] > a["played"] for a, b in zip(c, c[1:])) and c[0]["played"] < 0.1 and c[-1]["played"] > 0.9
    why = {r["name"]: r["why"] for r in d["others"]}
    assert why["Coin Flip"] == "none" and why["Staple"] == "one_sided" and why["Rarity"] == "few" and "Plains" not in why
    assert not set(why) & {r["name"] for r in d["rows"]} and d["headline"].startswith(f"{len(d['rows'])} of the {d['n_cards']} TST cards")
    f = WP.cache_path("TST")
    f.write_text(json.dumps(dict(json.loads(f.read_text(encoding="utf-8")), headline="kept")), encoding="utf-8")
    assert api.when_to_play("TST")["headline"] == "kept"
    (config.corpus_dir("TST") / "manifest.json").write_text(json.dumps(dict(built_at="2")), encoding="utf-8")       # calculated again
    assert api.when_to_play("TST")["headline"] == d["headline"]


def test_partners_of_a_card_reach_the_answer(home):
    _set(home)
    dc = config.corpus_dir("TST") / "deck_cards.parquet"                                      # Coin Flip is now played where Soldier 0 is
    t = pl.read_parquet(dc)
    with_ = t.filter(pl.col("card_id") == 4 + MACHINES)["deck_key"].unique()
    rng = np.random.default_rng(8)
    keep = {int(k): bool(rng.random() < (0.9 if k in set(with_.to_list()) else 0.1)) for k in sorted(t["deck_key"].unique())}      # (sorted: unique() has no fixed order, and each deck draws its own number)
    t = t.filter(pl.col("card_id") != 1)
    add = pl.DataFrame(dict(deck_key=[k for k, on in keep.items() if on]), schema=dict(deck_key=pl.Int64)).with_columns(card_id=pl.lit(1, pl.Int64), n=pl.lit(1, t["n"].dtype))
    pl.concat([t, add.select(t.columns)]).write_parquet(dc)
    d = api.when_to_play("TST")
    # (Machines and Soldiers are always 20 together, an exact tie that rounding breaks differently on each system: weaker reasons may stand beside this one)
    q = next(q for r in d["rows"] if r["name"] == "Coin Flip" for q in r["reasons"] if q["kind"] == "card")
    assert (q["kind"], q["cards"], q["label"], q["more"], q["lock"]) == ("card", ["Soldier 0"], "Soldier 0", True, True)
    assert q["played_few"] < 0.2 and q["played_many"] > 0.8 and [b["lo"] for b in q["curve"]] == [0, 1]
    assert d["check"] and all(r["name"] == "Coin Flip" and r["note"].startswith("no reason seen in the text; ") for r in d["check"])


def test_of_two_names_for_the_same_cards_one_stays():
    member = np.zeros((20, 3), bool)
    member[:10, 0] = member[:8, 1] = member[10:15, 2] = True                                 # 1 is inside 0; 2 is something else
    tr = PR.Traits(["artifact creature", "Borg", "counters"], member, member, member.any(0))
    r = lambda j, few, many, **k: dict(j=j, trait=tr.names[j], sign=1.0, kept=True, kind="text", played_few=few, played_many=many) | k  # noqa: E731
    got = WP.distinct([r(1, 0.1, 0.8), r(0, 0.1, 0.9), r(2, 0.3, 0.6)], tr)
    assert [x["trait"] for x in got] == ["artifact creature", "counters"]                    # the widest difference first
    assert WP.distinct([r(0, 0.1, 0.9, kept=False), r(1, 0.1, 0.9, kind="theme"), r(2, 0.3, 0.6, kind="none")], tr) == []
    assert [x["trait"] for x in WP.distinct([r(2, 0.8, 0.3, sign=-1.0, kind="enough"), r(0, 0.4, 0.6)], tr)] == ["counters", "artifact creature"]


def test_wins_below_the_minimum_equal_a_count_by_hand():
    import scipy.sparse as sp
    rng = np.random.default_rng(4)
    decks, n, games = 40, 12, 3000
    D = sp.csr_matrix((rng.random((decks, n)) < 0.7).astype(float))
    D[:, 0] = 1
    D = sp.csr_matrix(D)
    D.sort_indices()
    land, value = np.arange(n) == 11, rng.permutation(n).astype(float)
    gr, y, low = rng.integers(0, decks, games), rng.normal(size=games), np.arange(decks) % 2 == 0
    S = (rng.random((games, n)) < 0.4) & (D.toarray()[gr] > 0)
    gi, ca = np.nonzero(S)
    d, s = WP.against_weakest(0, low, np.arange(decks), D, land, value, gr, gr, y, np.sort(gi.astype(np.int64) * n + ca), n)
    a, b, wa, wb = [], [], [], []
    for g in np.flatnonzero(low[gr]):
        (a if S[g, 0] else b).append(y[g])
        o = sorted((c for c in range(1, 11) if D[gr[g], c]), key=lambda c: value[c])[:3]
        for c in o:
            (wa if S[g, c] else wb).append(y[g])
    assert d == pytest.approx(np.mean(a) - np.mean(b) - np.mean(wa) + np.mean(wb)) and 0 < s < 1
    assert WP.against_weakest(0, low, np.arange(decks), D, land, value, gr, gr, y, np.sort(gi[ca > 0].astype(np.int64) * n + ca[ca > 0]), n) is None     # never drawn


def _partner_data(rng, n=4000, m=30):
    Y = (rng.random((n, m)) < 0.3).astype(np.float32)
    g = rng.integers(0, 4, n)
    return Y, g, (np.arange(n) % 2).astype(np.int8), rng.normal(size=n)


def test_partner_cards_are_found_in_both_halves_and_never_by_chance():
    rng = np.random.default_rng(5)
    Y, g, half, v = _partner_data(rng)
    K = np.zeros((len(Y), 0), np.float32)
    y = (rng.random(len(Y)) < 0.2 + 0.5 * Y[:, 7] + 0.2 * Y[:, 3] * (1 - Y[:, 7]) + 0.05 * (g == 1)).astype(float)
    assert PR.partners(Y, K, y, v, g, half)[0] == 7
    assert PR.partners(Y, K, (rng.random(len(Y)) < 0.4).astype(float), v, g, half) == []
    assert PR.partners(Y, K, (rng.random(len(Y)) < 0.7 - 0.5 * Y[:, 7]).astype(float), v, g, half) == []       # only what makes it played more
    assert PR.partners(Y, K, np.where(half == 0, y, rng.random(len(Y)) < 0.4).astype(float), v, g, half) == []   # one half alone is not enough
    assert 7 not in PR.partners(Y, Y[:, [7]], y, v, g, half)                                                    # already explained by a kept reason


def test_gain_with_a_partner_equals_a_count_by_hand():
    rng = np.random.default_rng(6)
    decks, n, games = 30, 10, 3000
    D = rng.random((decks, n)) < 0.7
    D[:, 0] = True
    gr, y, with_ = rng.integers(0, decks, games), rng.normal(size=games), np.arange(decks) % 3 == 0
    S = (rng.random((games, n)) < 0.4) & D[gr]
    gi, ca = np.nonzero(S)
    d, s = WP.partner_gain(0, np.arange(decks), with_, gr, gr, y, np.sort(gi.astype(np.int64) * n + ca), n, D.sum(1).astype(float), S.sum(1).astype(float))
    want = 0.0
    for side, sg in ((with_[gr], 1), (~with_[gr], -1)):
        own = y[side & S[:, 0]].mean() - y[side & ~S[:, 0]].mean()
        Yy = np.repeat(y[side][:, None], n - 1, 1)
        o, dk = S[side][:, 1:], D[gr[side]][:, 1:]
        want += sg * (own - (Yy[o].mean() - Yy[~o & dk].mean()))
    assert d == pytest.approx(want) and 0 < s < 1


def test_labels_are_plain_words():
    assert WP.trait_label("named Big Machine / Soldier 3") == "copies of Big Machine or Soldier 3" and WP.trait_label("Whale") == "Whales"
    assert [WP.trait_label(t) for t in ("kinds of land", "artifact creature", "Elf", "keyword surveil", "keyword face a dilemma", "mana value 5+", "Food", "Treefolk")] == [
        "different lands", "artifact creatures", "Elves", "cards with surveil", 'cards with "face a dilemma"', "expensive cards (5 mana or more)", "Food", "Treefolk"]


def test_headline():
    assert WP.headline("TST", [], 90) == "None of the 90 TST cards that some decks play and others leave out has a clear reason."
    assert "1 of them is almost never" in WP.headline("TST", [dict(lock=True), dict(lock=False)], 90)
    assert WP.headline("TST", [dict(lock=False)], 90) == "1 of the 90 TST cards that some decks play and others leave out has a clear reason."


def test_a_set_without_games_says_why(home):
    d = WP.when_to_play("TST")
    assert not d["available"] and "no 17Lands game data" in d["reason"] and d["rows"] == [] == d["others"] and not WP.cache_path("TST").exists()
    _set(home, events=300)
    d = WP.when_to_play("TST")
    assert not d["available"] and "at least 800 events" in d["reason"] and "300" in d["reason"]


def test_it_travels_with_a_ready_made_set_and_is_prepared_ahead(monkeypatch):
    assert any(fnmatch.fnmatch("when_to_play.json", p) for p in bundled.CACHE_PATTERNS)
    monkeypatch.setattr(api, "set_status", lambda sc: type("S", (), dict(formats=["bo1"]))())
    asked = []
    monkeypatch.setattr(api, "when_to_play", lambda sc: asked.append(sc))
    dict(prepare.steps("tst"))["when to play it"]()
    assert asked == ["TST"]
