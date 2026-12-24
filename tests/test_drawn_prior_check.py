"""Pure parts of scripts/drawn_prior_check.py (docs/drawn_prior/RULE.md) on invented numbers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import drawn_prior_check as dp  # noqa: E402


def test_drawn_lead_is_against_the_average_card_and_shrinks_rare_ones():
    n = np.array([10_000.0, 10_000.0, 100.0, 5_000.0, 0.0])
    s = n * np.array([0.05, -0.05, 0.30, 0.50, 0.0])
    d = dp.drawn_lead(n, s, np.array([False, False, False, True, False]))
    assert d[0] > 0.04 and d[1] < -0.04
    assert 0.05 < d[2] < 0.15            # 100 games: most of the 30 points are taken back
    assert d[3] == 0 and d[4] == 0       # lands and cards never drawn start at 0


def test_game_gain_prefers_the_right_numbers_and_is_zero_for_equal_ones():
    rng = np.random.default_rng(3)
    n = 60_000
    group, cluster = rng.integers(0, 6, n), np.repeat(np.arange(n // 5), 5)
    true, noise = rng.normal(0, 1, n), rng.normal(0, 1, n)
    won = (rng.random(n) < 0.5 + 0.05 * group / 6 + 0.04 * true).astype(float)
    r = dp.game_gain(won, true + noise, true, group, cluster)
    assert r["gain"] > 3 * r["se"] > 0
    assert abs(dp.game_gain(won, true, 2 * true + 1, group, cluster)["gain"]) < 1e-9      # only the scale differs
    assert dp.game_gain(won, true, true + noise, group, cluster)["gain"] < 0


def test_decide_needs_every_line():
    good = ((1.5, 0.4, 2.6), [1.0, 2.0], (0.1, -0.3, 0.5))
    assert dp.decide(*good)[0] == "PASS"
    assert dp.decide((0.8, 0.4, 1.2), *good[1:])[0] == "FAIL"           # too small
    assert dp.decide((1.5, -0.1, 3.0), *good[1:])[0] == "FAIL"
    assert dp.decide(good[0], [3.2, -0.2], good[2])[0] == "FAIL"
    assert dp.decide(good[0], good[1], (-0.5, -0.9, -0.1))[0] == "FAIL"  # picks clearly worse


def test_leads_of_a_fold_do_not_see_its_games():
    rng = np.random.default_rng(5)
    games, cards = 4000, 6
    won, group = (rng.random(games) < 0.5).astype(float), rng.integers(0, 4, games)
    game, card = np.repeat(np.arange(games), 3), rng.integers(0, cards, games * 3)
    fold = rng.integers(0, 5, games)
    q = dp.Leads(won, group, game, card, np.zeros(cards, bool))
    other = won.copy()
    other[fold == 2] = 1 - other[fold == 2]                          # other results in the scored fold only
    p = dp.Leads(other, group, game, card, np.zeros(cards, bool))
    assert np.allclose(q.lead(fold != 2), p.lead(fold != 2))
    assert not np.allclose(q.lead(), p.lead())
