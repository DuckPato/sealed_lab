"""The pure parts of scripts/close_call_order_check.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import close_call_order_check as cc  # noqa: E402


def test_surest_first_card():
    # the owner's pack (score, standard error): Tea, Red Alert!, Drone, Surveyor, Specialist, Lore, then cards outside the close call
    pack = [(-0.49, 0.83), (-0.51, 1.17), (-0.55, 0.36), (-0.64, 0.38), (-0.64, 0.39), (-0.72, 0.83), (-2.23, 1.03), (-4.05, 0.33)]
    assert cc.surest([(s, e / 1.96) for s, e in pack]) == 2
    assert cc.surest([(2.0, 0.1), (1.0, 0.05)]) == 0                 # not a close call: nothing changes
    assert cc.surest([(1.0, 0.5), (0.9, None), (None, 0.1)]) == 0    # cards without a range are never moved up
    assert cc.surest([(1.0, None), (0.99, 0.1)]) == 0
    assert cc.surest([(1.0, 0.2), (1.0, 0.2)]) == 0                  # equal: today's order


def test_step_back():
    pack = [(-0.49, 0.83), (-0.51, 1.17), (-0.55, 0.36), (-0.64, 0.38)]
    assert cc.step_back(pack, 1.0) == 0                              # the first card is known well enough: nothing changes
    assert cc.step_back(pack, 0.8) == 2
    assert cc.step_back(pack[:2], 0.5) == 0                          # all little known: today's order
    assert cc.step_back([(2.0, 1.0), (0.1, 0.1)], 0.5) == 0          # not a close call


def test_drawn_effects_see_only_the_shuffler():
    rng = np.random.default_rng(3)
    n = 60000
    card, seen = rng.integers(0, 2, n), rng.integers(7, 20, n)
    good = rng.random(n) < 0.5                                       # card 0 is played by better players
    drawn = (rng.random(n) < seen / 40).astype(float)
    won = (rng.random(n) < 0.45 + 0.10 * (good & (card == 0)) + 0.05 * drawn * (card == 1) - 0.01 * (seen - 13)).astype(float)
    d, infl = cc.drawn_effects(won, card, drawn, card * 100 + seen, 2)
    se = np.sqrt(np.bincount(card, infl ** 2))
    assert abs(d[0]) < 3 * se[0] and abs(d[1] - 0.05) < 3 * se[1] and se.max() < 0.01


def test_decision_lines():
    sets, ways = dict(a=.1, b=.1, c=.1, d=.1, e=-.1), dict(even=.1, odd=.1)
    ok = (.2, -.1, .3)
    assert cc.decide((.2, .1, .3), sets, ways, ok)[0] == "PASS"
    assert cc.decide((.2, .1, .3), sets, ways, (-.2, -.3, -.1))[0] == "INCONCLUSIVE"
    assert cc.decide((.2, -.01, .3), sets, ways, ok)[0] == "INCONCLUSIVE"
    assert cc.decide((.2, .1, .3), dict(sets, d=-.1), ways, ok)[0] == "INCONCLUSIVE"
    assert cc.decide((-.2, -.3, -.1), sets, ways, ok)[0] == "WORSE"
