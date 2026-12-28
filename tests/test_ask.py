"""The Ask page's reader (sealed_lab/ask.py) and its numbers (sealed_lab/ask_data.py): sentences are read as meant, the app's own wording of a
question reads back into the same question, and the numbers agree with a plain count of the same games."""
from __future__ import annotations

import os

os.environ.setdefault("SEALED_LAB_FAKE_DELAY", "0")

import numpy as np
import polars as pl
import pytest

from sealed_lab import ask, ask_data, role_rules
from sealed_lab.gui import fake_api


@pytest.fixture(scope="module")
def world():
    fake_api.reset()
    return fake_api._ask_tables("HOB")


@pytest.fixture(scope="module")
def v(world):
    return world[0]


@pytest.fixture(scope="module")
def t(world):
    return world[1]


# --------------------------------------------------------------------------- reading
READINGS = [
    ("graph avg winrate for dawn drake against number of knights in deck", "win rate of decks with Dawn Drake by number of Knights, in Sealed Bo1"),
    ("Dawn Drake winrate vs number of Knights", "win rate of decks with Dawn Drake by number of Knights, in Sealed Bo1"),
    ("win rate by number of lands, split by play or draw", "win rate by number of lands, split by play or draw, in Sealed Bo1"),
    ("how many lands should I play?", "win rate by number of lands, in Sealed Bo1"),
    ("how many creatures do decks play", "share of decks by number of creatures, in Sealed Bo1"),
    ("how many creatures do winning decks play", "win rate by number of creatures, in Sealed Bo1"),
    ("how many colors do decks play", "share of decks by number of colors, in Sealed Bo1"),
    ("best 5 red commons in premier draft", "best 5 red commons by win rate when drawn, in Premier Draft"),
    ("win rate with 16 vs 17 lands", "win rate of decks with 16 to 17 lands by number of lands, in Sealed Bo1"),
    ("win rate of WU decks with at least 14 creatures on the play", "win rate of decks with 14 or more creatures in WU decks on the play, in Sealed Bo1"),
    ("win rate with and without Dawn Drake by color pair", "win rate by color pair, comparing with and without Dawn Drake, in Sealed Bo1"),
    ("compare Dawn Drake and Ember Knight", "win rate of Dawn Drake vs Ember Knight, in Sealed Bo1"),
    ("average number of creatures in decks with Dawn Drake", "average number of creatures of decks with Dawn Drake, in Sealed Bo1"),
    ("popularity of color pairs over time", "share of decks by week, split by color pair, in Sealed Bo1"),
    ("win rate by rank in premier draft", "win rate by rank, in Premier Draft"),
    ("how many games go past turn 10", "share of games with 11 or more turns, in Sealed Bo1"),
    ("percentage of games with a mulligan by number of lands", "mulligan rate by number of lands, in Sealed Bo1"),
    ("win rate with few vs many creatures by color pair", "win rate by number of creatures, split by color pair, in Sealed Bo1"),
    ("win rate of decks with few creatures vs decks with many creatures", "win rate by number of creatures, in Sealed Bo1"),
    ("Dawn Drake win rate at equal player skill", "win rate of decks with Dawn Drake, in Sealed Bo1, at equal player skill"),
    ("gih wr of commons", "best 15 commons by win rate when drawn, in Sealed Bo1"),
    ("how many knights are in the average deck with Dawn Drake", "average number of Knights of decks with Dawn Drake, in Sealed Bo1"),
    ("win rate of decks with low mana value", "win rate of decks with low average mana value, in Sealed Bo1"),
    ("winrate of dwan drake", "win rate of decks with Dawn Drake, in Sealed Bo1"),                              # a typing error
]


@pytest.mark.parametrize("text,read", READINGS, ids=[r[0][:40] for r in READINGS])
def test_a_sentence_is_read_as_meant_and_its_wording_reads_back(v, text, read):
    r = ask.parse(text, v)
    assert r.text == read and not r.unread
    again = ask.parse(r.text, v)
    assert again.query == r.query and not again.unread and again.text == r.text


def test_every_card_and_kind_of_card_reads_back_as_itself(v):
    for cid, row in v.rows.items():
        k = v.card([cid], "")
        q = ask.parse(f"win rate of decks with {ask._q(k)} by number of creatures", v).query
        assert [w.kind.text for w in q.where if w.kind] == [row["name"]]
    for words, p in v.kinds.items():
        q = ask.parse(f"win rate by number of {' '.join(words)}", v).query
        assert set(q.axis.kind.ids) == set(p.ids), words


@pytest.mark.parametrize("sc", ["TRK", "FRA", "HOB", "MSH", "SOS"])
def test_real_card_names_read_back_as_themselves(sc):
    """The card names of the 5 newest sets (from the app's own list of card roles): a name with "win", "draw" or a number in it is still the card."""
    names = sorted(role_rules._load()["sets"][sc]["cards"])
    assert len(names) > 100
    real = ask.Vocab(sc, pl.DataFrame([dict(card_id=i, name=n, rarity="common", colors="W", mana_value=2.0, types="Creature", is_land=False, is_basic=False,
                                            is_creature=True, oracle_text="", keywords="", power=2.0) for i, n in enumerate(names)]))
    wrong = [r["name"] for c, r in real.rows.items()
             if [w.kind.text for w in ask.parse(f"win rate of decks with {ask._q(real.card([c], ''))} by number of lands", real).query.where if w.kind] != [r["name"]]]
    assert not wrong


def test_words_that_mean_nothing_here_are_named(v):
    r = ask.parse("win rate by number of lands for flubber decks", v)
    assert r.unread == ["flubber"] and r.text == "win rate by number of lands, in Sealed Bo1"
    for s in ("", "   "):
        with pytest.raises(ask.NotUnderstood, match="Type a question"):
            ask.parse(s, v)
    for s in ("win rate of aggro decks", "hello", "what is the meaning of life"):
        with pytest.raises(ask.NotUnderstood, match="found no card"):
            ask.parse(s, v)
    with pytest.raises(ask.NotUnderstood, match="Draft picks"):
        ask.parse("what should I first pick", v)


def test_winning_decks_only_is_said_not_to_be_possible(v):
    r = ask.parse("average number of creatures in winning decks", v)
    assert r.query.measure == "average" and any("not only winning or trophy decks" in n for n in r.notes)


def test_a_third_split_is_left_out_with_a_note(v):
    r = ask.parse("win rate by number of creatures, by number of lands and by color pair", v)
    assert r.query.axis.kind.text == "creatures" and r.query.series.kind.text == "lands"
    assert any("two splits at most" in n for n in r.notes)


def test_a_part_of_a_name_offers_the_other_cards_and_a_corrected_name_is_said(world):
    v, t, links = world
    a = ask_data.answer("win rate of Ember", v, t, "bo1", links)
    first = a["read_as"].split(" with ")[1].split(",")[0]
    assert first.startswith("Ember ") and f"“Ember” was read as {first}." in a["notes"]
    name, q = a["others"][0]
    assert name.startswith("Ember ") and name != first and ask.parse(q, v).query.where[0].kind.text == name
    assert "“dwan drake” was read as Dawn Drake." in [n.replace("“Dwan", "“dwan") for n in ask.parse("winrate of dwan drake", v).notes]
    r = ask.parse('"Tide Drake" win rate', v)                              # no such card
    assert r.unread or r.notes


def test_find_set_takes_the_set_out_of_the_sentence():
    sets = {"HOB": "The Hobbit", "FRA": "Reality Fracture", "SOS": "Secrets of Strixhaven"}
    assert ask.find_set("best commons in FRA", sets)[0] == "FRA"
    code, rest = ask.find_set("win rate by color pair in the hobbit", sets)
    assert code == "HOB" and "hobbit" not in rest.lower() and "color pair" in rest
    assert ask.find_set("win rate by color pair", sets) == ("", "win rate by color pair")


# --------------------------------------------------------------------------- numbers, against a plain count
def _count(t, ids) -> dict[int, int]:
    return dict(t.deck_cards.filter(pl.col("card_id").is_in(list(ids))).group_by("deck_key").agg(pl.col("n").sum()).collect().iter_rows())


def _ask(v, t, text, fmt="bo1"):
    return ask_data.run(ask.parse(text, v, fmt).query, t)


def test_win_rate_by_number_of_creatures_is_the_plain_share_of_wins(v, t):
    a = _ask(v, t, "win rate by number of creatures")
    n = _count(t, [i for i, r in v.rows.items() if r["is_creature"]])
    games = t.games.filter(pl.col("event") == "Sealed").collect()
    x, won = np.array([n.get(d, 0) for d in games["deck_key"]]), games["won"].to_numpy()
    assert a["chart"] == "line" and a["total"]["games"] == games.height and sum(p["games"] for p in a["series"][0]["points"]) == games.height
    pts = a["series"][0]["points"]
    for p in pts[1:-1]:
        lab = p["label"]
        m = x == int(lab)
        assert p["games"] == m.sum() and p["y"] == pytest.approx(100 * won[m].mean(), abs=0.006)
        assert p["lo"] < p["y"] < p["hi"]
    first, last = int(pts[0]["label"].split()[0]), int(pts[-1]["label"].split()[0])
    assert pts[0]["label"].endswith("or fewer") and pts[0]["games"] == (x <= first).sum() and pts[-1]["games"] == (x >= last).sum()
    assert "rises" in a["headline"]                                            # planted: +4 points for each creature


def test_a_condition_a_comparison_and_the_other_measures(v, t):
    drake = next(i for i, r in v.rows.items() if r["name"] == "Dawn Drake")
    has = _count(t, [drake])
    g = t.games.filter(pl.col("event") == "PremierDraft").collect()
    mask, won = np.array([d in has for d in g["deck_key"]]), g["won"].to_numpy()
    a = _ask(v, t, "Dawn Drake win rate in premier draft")
    p = a["series"][0]["points"]
    assert [q["label"] for q in p] == ["decks with Dawn Drake", "all other decks"]
    assert [q["games"] for q in p] == [mask.sum(), (~mask).sum()]
    assert p[0]["y"] == pytest.approx(100 * won[mask].mean(), abs=0.006) and p[1]["y"] == pytest.approx(100 * won[~mask].mean(), abs=0.006)
    wu = _ask(v, t, "Dawn Drake win rate in WUB decks on the play", "premier")
    assert [q["label"] for q in wu["series"][0]["points"]] == ["WUB decks with Dawn Drake on the play", "all other WUB decks on the play"]
    assert "for all other WUB decks on the play" in wu["headline"]
    b = _ask(v, t, "win rate by play or draw in premier draft")["series"][0]["points"]
    play = g["on_play"].to_numpy()
    assert {q["label"]: q["games"] for q in b} == {"on the play": play.sum(), "on the draw": (~play).sum()} and b[0]["y"] > b[1]["y"]
    c = _ask(v, t, "share of decks with Dawn Drake in premier draft")
    decks = g.unique("draft_id")
    assert c["rows_are"] == "decks" and c["series"][0]["points"][0]["y"] == pytest.approx(100 * np.mean([d in has for d in decks["deck_key"]]), abs=0.006)
    d = _ask(v, t, "how many games go past turn 10", "premier")
    assert d["rows_are"] == "games" and d["series"][0]["points"][0]["y"] == pytest.approx(100 * (g["num_turns"] > 10).mean(), abs=0.006)
    e = _ask(v, t, "mulligan rate in WU decks", "premier")
    wu = g.filter(pl.col("main_colors") == "WU")
    assert e["series"][0]["points"][0]["y"] == pytest.approx(100 * (wu["num_mulligans"] > 0).mean(), abs=0.006)
    f = _ask(v, t, "average number of creatures by color pair", "premier")
    n = _count(t, [i for i, r in v.rows.items() if r["is_creature"]])
    ur = decks.filter(pl.col("main_colors") == "UR")
    assert next(q for q in f["series"][0]["points"] if q["label"] == "UR")["y"] == pytest.approx(np.mean([n[k] for k in ur["deck_key"]]), abs=0.006)


def test_the_best_cards_are_counted_in_the_games_that_drew_them(v, t):
    a = _ask(v, t, "best 3 commons")
    assert a["chart"] == "cards" and len(a["series"][0]["points"]) == 3 and a["reference"]["label"] == "average"
    p = a["series"][0]["points"][0]
    cid = next(i for i, r in v.rows.items() if r["name"] == p["label"])
    assert v.rows[cid]["rarity"] == "common"
    keys = t.hands.filter(pl.col("card_id") == cid).select("game_key").unique()
    g = t.games.filter(pl.col("event") == "Sealed").join(keys, on="game_key", how="semi").collect()
    assert p["games"] == g.height and p["y"] == pytest.approx(100 * g["won"].mean(), abs=0.006)
    worst = _ask(v, t, "worst 3 commons")["series"][0]["points"]
    assert worst[0]["y"] < p["y"] and not {q["label"] for q in worst} & {q["label"] for q in a["series"][0]["points"]}


def test_equal_player_skill_takes_the_skill_out(v, t):
    raw, eq = (_ask(v, t, f"win rate by player skill{s}")["series"][0]["points"] for s in ("", " at equal player skill"))
    spread = lambda pts: max(q["y"] for q in pts) - min(q["y"] for q in pts)  # noqa: E731
    assert spread(eq) < 0.6 * spread(raw)


def test_lines_with_an_order_and_a_quiet_answer(v, t):
    a = _ask(v, t, "win rate by number of creatures, split by number of lands")
    assert a["ordered"] and len(a["series"]) in (2, 3)
    b = _ask(v, t, "win rate by opponent colors")
    assert "within what luck gives" in b["headline"]
    with pytest.raises(ask_data.NoGames, match="no player rank"):
        ask_data.run(ask.parse("win rate by rank", v).query, t)


# --------------------------------------------------------------------------- what the page gets
def test_answer_carries_the_reading_the_words_left_out_and_what_to_ask_next(world):
    v, t, links = world
    a = ask_data.answer("win rate of Dawn Drake by number of fliers for flubber decks", v, t, "bo1", links)
    assert a["ok"] and a["unread"] == ["flubber"] and a["read_as"] == "win rate of decks with Dawn Drake by number of fliers, in Sealed Bo1"
    assert a["counted"] and a["counted"][0].startswith("Fliers:") and any("not what causes it" in n for n in a["notes"])
    for label, q in a["next"]:
        b = ask_data.answer(q, v, t, "bo1", links)
        assert not b["unread"] and b["read_as"] == q, label                       # every button is a question that is understood
    r = ask_data.answer("win rate by rank", v, t, "bo1", links)
    assert not r["ok"] and "no player rank" in r["message"] and r["next"] == [("In Premier Draft", "win rate by rank, in Premier Draft")]
    assert ask_data.answer("win rate by rank", v, t, "draft", links)["ok"]
    assert not ask_data.answer("blub", v, t, "bo1", links)["ok"]


def test_every_example_question_is_answered(world):
    v, t, links = world
    ex = ask_data.examples(v, links, "bo1")
    assert ex[0] == "graph win rate of Dawn Drake against number of fliers in deck"
    for q in ex:
        a = ask_data.answer(q, v, t, "bo1", links)
        assert a["ok"] and not a["unread"], (q, a["message"])


def test_a_set_without_games_of_the_format_uses_the_nearest_one(world):
    assert ask_data.default_format("draft", ("PremierDraft",)) == "premier"
    assert ask_data.default_format("bo1", ("PremierDraft", "TradSealed")) == "bo3"
    assert ask_data.default_format("bo3", ("Sealed", "PremierDraft")) == "bo1"
    assert ask_data.default_format("bo1", ("PremierDraft",)) == "premier"
    v, t, links = world
    few = ask.Vocab("HOB", t.cards, v.plays, v.sets, ("PremierDraft",))
    a = ask_data.answer("win rate by number of lands", few, t, "bo1", links)
    assert a["read_as"].endswith("in Premier Draft") and any(n == "HOB has no Sealed Bo1 games here, so this is Premier Draft." for n in a["notes"])


def test_the_theme_cards_figure_is_added(world):
    v, t, links = world
    row = dict(name="Dawn Drake", label="fliers", per5=1.5, per5_se=0.4)
    a = ask_data.answer("Dawn Drake win rate by number of fliers", v, t, "bo1", links, [row])
    assert any("5 more fliers are worth +1.5 ± 0.4 points to Dawn Drake" in n for n in a["notes"])


# --------------------------------------------------------------------------- api.ask on files
def test_api_ask_reads_the_sets_files_and_gives_a_reason_without_them(tmp_path, monkeypatch, world):
    from sealed_lab import api, config
    from sealed_lab.ingest import registry

    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "h"))
    api._ASK_CACHE.clear()
    v, t, _ = world
    for sc in ("TST", "OTH"):
        cd = config.corpus_dir(sc)
        cd.mkdir(parents=True, exist_ok=True)
        registry.ensure_tracked(sc)
        t.cards.write_parquet(cd / "cards.parquet")
        for n in ("games", "deck_cards", "hands"):
            getattr(t, n).collect().write_parquet(cd / f"{n}.parquet")
    a = api.ask("tst", "win rate by number of creatures", "bo1")
    assert a["ok"] and a["set_code"] == "TST" and a["total"]["games"] == 3000 and set(api._ASK_CACHE) == {"TST"}
    b = api.ask("TST", "best commons in OTH", "draft")
    assert b["ok"] and b["set_code"] == "OTH" and all(q.endswith(", set OTH") for _l, q in b["next"])
    c = api.ask("TST", b["next"][0][1], "draft")
    assert c["ok"] and c["set_code"] == "OTH" and not c["unread"]
    assert api.ask_examples("TST")[0].startswith("graph win rate of Dawn Drake")
    n = api.ask("NIL", "win rate by number of lands")
    assert not n["ok"] and n["message"] == "NIL has no 17Lands game data on this computer: questions need the games."
    assert api.ask_examples("NIL") == []
    api._ASK_CACHE.clear()


# --------------------------------------------------------------------------- the event groups follow 17Lands' event names
def test_event_groups_use_the_names_17lands_uses(v):
    from sealed_lab import config

    names = {"Sealed", "TradSealed", *config.CORE_DRAFT_EVENTS, *config.EXTRA_DRAFT_EVENTS, *config.COMPETITIVE_SEALED_EVENTS, *config.COMPETITIVE_DRAFT_EVENTS}
    assert {e for _, evs in ask.FORMATS.values() for e in evs} == names            # no unknown name, and none left out
    assert {"QualifierPlayInSealed", "Qualifier_D1_Sealed", "Qualifier_D2_Sealed"} <= set(ask.FORMATS["qualifier"][1])
    for words in ("qualifier weekend", "qualifier play in", "arena championship qualifier", "qualifier sealed"):
        q = ask.parse(f"win rate by number of lands in {words}", v).query
        assert q is not None and q.fmt == "qualifier", words
