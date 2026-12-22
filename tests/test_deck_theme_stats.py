"""Theme cards view (sealed_lab/deck_theme_stats.py): a planted lord is found with the right size, and the answer is cached per corpus."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from sealed_lab import config
from sealed_lab import deck_theme_stats as DT

SLOPE = 0.25                                     # log-odds for every 5 more Dwarves beside the Dwarf lord


def _corpus(home, built="1", n_decks=5000, seed=5):
    """Two lords that count on their kind: only the Dwarf lord's worth really follows it."""
    rng = np.random.default_rng(seed)
    cards = [("Dwarf King", "Creature - Dwarf", "Other Dwarves you control get +1/+1."), ("Elf King", "Creature - Elf", "Other Elves you control get +1/+1."),
             *[(f"Dwarf {k}", "Creature - Dwarf", "") for k in range(10)], *[(f"Elf {k}", "Creature - Elf", "") for k in range(10)],
             *[(f"Bear {k}", "Creature - Bear", "") for k in range(10)], ("Forest", "Basic Land - Forest", "")]
    n = len(cards)
    tab = pl.DataFrame([dict(card_id=i, name=nm, types=t, oracle_text=o, is_creature="Creature" in t, is_land="Land" in t, is_basic="Basic" in t, power=2,
                             toughness=2, keywords="", mana_value=float(1 + i % 5), rarity="common", colors="G") for i, (nm, t, o) in enumerate(cards)])
    copies = np.zeros((n_decks, n), dtype=int)
    for d in range(n_decks):
        p = np.ones(n - 1)
        p[2:12] *= rng.uniform(0.1, 3)
        p[12:22] *= rng.uniform(0.1, 3)
        p[:2] = 2.0
        copies[d, rng.choice(n - 1, size=16, replace=False, p=p / p.sum())] = 1
        copies[d, n - 1] = 17
    dwarves = copies[:, 2:12].sum(1)
    lo = 0.1 + SLOPE / 5 * copies[:, 0] * (dwarves - 5)
    row = np.repeat(np.arange(n_decks), 5)
    g = pl.DataFrame(dict(event=["PremierDraft", "Sealed"] * (len(row) // 2), deck_key=row.astype(np.int64), on_play=rng.random(len(row)) < 0.5,
                          main_colors=["WG"] * len(row), splash_colors=[""] * len(row), won=rng.random(len(row)) < expit(lo[row]),
                          skill=rng.normal(0.55, 0.05, len(row)).clip(0.3, 0.8), n_games_bucket=np.full(len(row), 100)))
    r, c = np.nonzero(copies)
    cd = config.corpus_dir("TST")
    cd.mkdir(parents=True, exist_ok=True)
    tab.write_parquet(cd / "cards.parquet")
    g.write_parquet(cd / "games.parquet")
    pl.DataFrame(dict(deck_key=r.astype(np.int64), card_id=c.astype(np.int64), n=copies[r, c].astype(np.int64))).write_parquet(cd / "deck_cards.parquet")
    (cd / "manifest.json").write_text(json.dumps(dict(built_at=built)), encoding="utf-8")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path / "h"))
    return tmp_path / "h"


def test_the_planted_lord_is_found_and_the_answer_is_cached(home):
    _corpus(home)
    d = DT.deck_themes("tst")
    assert d["available"] and d["set_code"] == "TST" and d["n_games"] == 25000
    r = {x["name"]: x for x in d["rows"]}
    a, b = r["Dwarf King"], r["Elf King"]
    assert a["label"] == "Dwarves" and b["label"] == "Elves"
    want = SLOPE * DT.PP
    assert a["clear"] and abs(a["per5"] - want) < 3 * a["per5_se"] and a["per5"] > 0.5 * want
    assert abs(b["per5"]) < 0.5 * want and a["per5"] > 2 * abs(b["per5"])
    assert a["few"] < a["usual"] < a["many"] and a["few_pp"] < 0 < a["many_pp"]
    assert a["many_pp"] == pytest.approx(a["per5"] * (a["many"] - a["usual"]) / 5, abs=0.12)
    assert a["worth_from"] in ("3", "4", "5", "6", "7") and a["few"] < int(a["worth_from"]) < a["many"]          # planted: 5 is the zero point
    assert d["rows"][0] is a and d["headline"].startswith("2 TST cards count on a kind of card. In ")
    f = DT.cache_path("TST")
    saved = json.loads(f.read_text(encoding="utf-8"))
    f.write_text(json.dumps(dict(saved, headline="from the cache")), encoding="utf-8")
    assert DT.deck_themes("TST")["headline"] == "from the cache"
    m = config.corpus_dir("TST") / "manifest.json"
    m.write_text(json.dumps(dict(built_at="2")), encoding="utf-8")                              # the set was calculated again
    assert DT.deck_themes("TST")["headline"] == d["headline"]


def test_worth_it_from():
    assert DT.worth_from(0.05, 0.05, 10, 4, 15) == "5"                    # 5 fewer than usual still makes up for its own +0.05
    assert DT.worth_from(-0.03, 0.05, 10, 4, 15) == "13" and DT.worth_from(0.0, 0.05, 9.6, 4, 15) == "10"
    assert DT.worth_from(0.10, 0.05, 10, 4, 15) == "always" and DT.worth_from(-0.10, 0.05, 10, 4, 15) == "never"
    assert DT.worth_from(0.10, -0.01, 10, 4, 15) == ""


def test_the_note_says_whether_the_deck_builder_uses_it():
    assert "calculate it again" in DT.use_text("TRK", None)
    assert DT.use_text("TRK", dict(applied=True)) == "TRK: the Deck Builder uses it for drafted decks."
    assert "did not hold" in DT.use_text("TRK", dict(applied=False, gain={"dbo1": {}}, reason="x"))
    assert "(the draft formats were not calculated)" in DT.use_text("TRK", dict(applied=False, gain={}, reason="the draft formats were not calculated"))


def test_a_set_without_games_says_why(home):
    d = DT.deck_themes("TST")
    assert not d["available"] and "no 17Lands game data" in d["reason"] and d["rows"] == [] and not DT.cache_path("TST").exists()
    _corpus(home, n_decks=400)
    d = DT.deck_themes("TST")
    assert not d["available"] and "2,000" in d["reason"]
