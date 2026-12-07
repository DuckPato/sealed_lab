"""The Format Explorer's per-pair card numbers (sealed_lab.pair_cards) on small synthetic games."""
import numpy as np
import polars as pl
import pytest

from sealed_lab import pair_cards as PC


def _data(seed=0, n_events=1500, games_per=4):
    """WU and UB decks.  Card 1 'Specialist' (W/U-ish, colorless here) wins in WU only; card 2 'Pro' is drawn by strong pilots but
    has no effect; card 3 'Rare' is in hand in few games but nearly always wins; card 4 'Red' is a red splash; card 9 is a basic;
    cards 10-39 are neutral fillers (a real set has ~250 cards, so no single card moves the pair's baseline much)."""
    rng = np.random.default_rng(seed)
    g, h = [], []
    key = 0
    for e in range(n_events):
        pair = "WU" if e % 2 == 0 else "UB"
        skill = rng.normal(0, 0.05)
        for _ in range(games_per):
            key += 1
            has = {1: rng.random() < 0.5, 2: rng.random() < (0.8 if skill > 0 else 0.2), 3: rng.random() < 0.02,
                   4: rng.random() < 0.3, 9: True}
            has.update({f: rng.random() < 0.5 for f in range(10, 40)})
            logit = 6.0 * skill + (0.8 if (has[1] and pair == "WU") else 0.0) + (3.0 if has[3] else 0.0)
            won = rng.random() < 1 / (1 + np.exp(-logit))
            g.append(dict(game_key=key, draft_id=f"d{e}", fmt="draft", main_colors=pair, on_play=bool(rng.random() < .5),
                          num_mulligans=0, opp_num_mulligans=0, won=bool(won), skill=float(skill)))
            for cid, on in has.items():
                if on:
                    h.append(dict(game_key=key, card_id=cid, opening=1, drawn=0))
    fill = list(range(10, 40))
    cards = pl.DataFrame(dict(card_id=[1, 2, 3, 4, 9] + fill, name=["Specialist", "Pro", "Rare", "Red", "Island"] + [f"F{f}" for f in fill],
                              rarity=["common", "common", "mythic", "uncommon", "basic"] + ["common"] * 30,
                              colors=["", "U", "U", "R", "U"] + [""] * 30, is_basic=[False, False, False, False, True] + [False] * 30),
                         schema_overrides=dict(card_id=pl.Int32))
    hands = pl.DataFrame(h, schema=dict(game_key=pl.Int64, card_id=pl.Int32, opening=pl.Int8, drawn=pl.Int8))
    return pl.DataFrame(g), hands, cards


@pytest.fixture(scope="module")
def res():
    g, h, c = _data()
    return PC.compute(g, h, c, "draft", "TST")


def _row(res, name, pair):
    card = next(c for c in res["cards"] if c["name"] == name)
    return next((r for r in card["rows"] if r["pair"] == pair), None)


def test_pair_specialist_is_better_here_than_elsewhere(res):
    wu, ub = _row(res, "Specialist", "WU"), _row(res, "Specialist", "UB")
    assert wu["eff_raw"] > 6 and wu["eff"] > 2 and wu["x"] > 2   # good in WU and better there than on average (shrunk: few real effects here)
    assert ub["x"] < -2                            # worse in UB than its average


def test_skill_is_taken_out(res):
    r = _row(res, "Pro", "WU")
    assert r["wr"] - next(p for p in res["pairs"] if p["key"] == "WU")["gih_wr"] > 3   # raw: strong pilots draw it
    assert abs(r["eff"]) < 2.5                                                         # adjusted: no effect


def test_few_games_are_pulled_toward_zero(res):
    r = _row(res, "Rare", "WU")
    assert r["n"] < 100 and r["eff_raw"] > 15 and 0 < r["eff"] < 0.8 * r["eff_raw"]


def test_splash_and_basics(res):
    assert _row(res, "Red", "WU")["splash"] and not _row(res, "Pro", "WU")["splash"]
    assert all(c["name"] != "Island" for c in res["cards"])
    assert [p["key"] for p in res["pairs"]] == ["WU", "UB"]


def test_format_without_games_is_unavailable():
    g, h, c = _data(n_events=10)
    r = PC.compute(g, h, c, "bo1", "TST")
    assert r["available"] is False and r["cards"] == []


def test_cache_follows_the_corpus(home, monkeypatch):
    from sealed_lab import config
    g, h, c = _data(n_events=200)
    d = config.corpus_dir("TST"); d.mkdir(parents=True)
    g.write_parquet(d / "games.parquet"); h.write_parquet(d / "hands.parquet"); c.write_parquet(d / "cards.parquet")
    (d / "manifest.json").write_text('{"built_at": "a"}', encoding="utf-8")
    first = PC.pair_cards("TST", "draft")
    assert PC.cache_path("TST", "draft").exists()
    calls = []
    monkeypatch.setattr(PC, "compute", lambda *a, **k: calls.append(1) or first)
    assert PC.pair_cards("TST", "draft")["signature"] == first["signature"] and calls == []
    (d / "manifest.json").write_text('{"built_at": "b"}', encoding="utf-8")
    PC.pair_cards("TST", "draft")
    assert calls == [1]


def _runs(seed=1, n_runs=3000):
    """Pick-file style runs: WU and UB rebuilt decks with a Bo1 record; card 1 lifts WU decks only, card 2 is played by strong
    pilots without an effect; 30 neutral fillers."""
    rng = np.random.default_rng(seed)
    runs, dc = [], []
    for i in range(n_runs):
        pair = "WU" if i % 2 == 0 else "UB"
        skill = rng.normal(0, 0.05)
        deck = {1: rng.random() < 0.5, 2: rng.random() < (0.8 if skill > 0 else 0.2)}
        deck.update({f: rng.random() < 0.5 for f in range(10, 40)})
        p = 1 / (1 + np.exp(-(6.0 * skill + (0.5 if (deck[1] and pair == "WU") else 0.0))))
        w = l = 0
        while w < 7 and l < 3:
            if rng.random() < p:
                w += 1
            else:
                l += 1
        runs.append(dict(draft_id=f"r{i}", skill=float(skill), wins=w, losses=l, deck_key=i, main_colors=pair))
        dc += [dict(deck_key=i, card_id=c, n=1) for c, on in deck.items() if on] + [dict(deck_key=i, card_id=9, n=8)]
    _, _, cards = _data(n_events=2)
    return pl.DataFrame(runs), pl.DataFrame(dc, schema=dict(deck_key=pl.Int64, card_id=pl.Int32, n=pl.Int8)), cards


def test_pick_runs_give_in_deck_numbers():
    runs, dc, cards = _runs()
    res = PC.compute_runs(runs, dc, cards, "PRV")
    assert res["available"] and res["source"] == "picks" and res["measure"] == "in deck" and res["fmt"] == "draft"
    assert res["n_games"] == int((runs["wins"] + runs["losses"]).sum())
    wu, ub = _row(res, "Specialist", "WU"), _row(res, "Specialist", "UB")
    assert wu["eff_raw"] > 3 and wu["x"] > ub["x"]                # good in WU, better there than elsewhere
    pro = _row(res, "Pro", "WU")
    assert abs(pro["eff_raw"]) < 2.5                              # skill taken out
    assert all(c["name"] != "Island" for c in res["cards"])


def test_a_pick_set_has_draft_only(home, monkeypatch):
    from sealed_lab import provisional
    runs, dc, cards = _runs(n_runs=400)
    d = PC.config.model_dir("PRV"); d.mkdir(parents=True)
    runs.write_parquet(d / "pick_decks.parquet"); dc.write_parquet(d / "pick_deck_cards.parquet"); cards.write_parquet(d / "cards.parquet")
    monkeypatch.setattr(provisional, "is_provisional", lambda sc: True)
    monkeypatch.setattr(provisional, "pick_decks_stamp", lambda sc: "1:a:400")
    r = PC.pair_cards("PRV", "draft")
    assert r["available"] and r["source"] == "picks" and PC.cache_path("PRV", "draft").exists()
    s = PC.pair_cards("PRV", "bo1")
    assert not s["available"] and "Choose Draft" in s["reason"]
    monkeypatch.setattr(provisional, "is_provisional", lambda sc: False)
    assert not PC.pair_cards("PRV", "draft", refresh=True)["available"]


def test_spread_takes_the_luck_out():
    import numpy as np
    from sealed_lab.pair_cards import card_spread

    se2 = np.full(4, 0.02 ** 2)
    assert card_spread(np.array([0.01, -0.01, 0.0, 0.005]), se2) == 0.0          # scatter within luck
    assert card_spread(np.array([0.10, -0.10, 0.08, -0.08]), se2) > 0.05 ** 2     # real differences


def test_spread_text_says_what_it_can():
    from sealed_lab.gui.format_explorer import spread_text

    q = dict(q50=0.3, q75=0.9, q90=1.8)
    assert "fits one pair only" in spread_text(dict(spread=None, spread_pairs=1, colors="WB"), q)
    assert "too few games" in spread_text(dict(spread=None, spread_pairs=1, colors="W"), q)
    assert "no clear difference" in spread_text(dict(spread=0.0, spread_pairs=4, colors="W"), q)
    assert "most specialized" in spread_text(dict(spread=2.5, spread_pairs=4, colors="W"), q)
    assert "2.5 pts" in spread_text(dict(spread=2.5, spread_pairs=4, colors="W"), q)
