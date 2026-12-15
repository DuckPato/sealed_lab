"""Pure parts of scripts/deck_help_sim.py (docs/deck_help/RULE.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import deck_help_sim as dh  # noqa: E402


def test_swap_help_is_the_part_of_the_score_the_card_values_leave_out():
    beta = {1: 0.02, 2: -0.01, 3: 0.0}
    bonus = {1: 0.05, 2: 0.01, 3: 0.0}

    def logit(d):
        return sum(n * (beta[c] + bonus[c]) for c, n in d.items())

    deck = {1: 1, 2: 2, 3: 1}
    assert dh.swap_help(logit, beta, deck, 1, 2) == pytest.approx(dh.PP * 0.04)
    assert dh.swap_help(logit, beta, deck, 1, 3) == pytest.approx(dh.PP * 0.05)
    assert deck == {1: 1, 2: 2, 3: 1}                                      # the deck itself is left alone


def test_shrink_and_arm_weights():
    assert dh.shrink([]) == 0.0
    assert dh.shrink([2.0] * 20) == pytest.approx(1.0)
    assert dh.arm_help(None, False, 2.0) == 0.0
    assert dh.arm_help("S05", False, 2.0) == 1.0 and dh.arm_help("S1", True, 2.0) == 0.0 and dh.arm_help("L1", True, 2.0) == 2.0


def test_fit_games_finds_both_slopes_and_keeps_groups_apart():
    rng = np.random.default_rng(0)
    n = 40000
    v, h, g = rng.normal(0, 3, n), rng.normal(0, 2, n), rng.integers(0, 4, n)
    won = rng.random(n) < (50 + 1.0 * v + 0.5 * h + 4 * g) / 100
    (a, sa), (b, sb) = dh.fit_games(won, v, h, [g], np.arange(n) // 4)
    assert abs(a - 1.0) < 4 * sa and abs(b - 0.5) < 4 * sb and 0 < sb < 0.3


def test_decide_needs_the_real_games_line():
    up, sets = (0.2, 0.1, 0.3), {s: (0.1, -0.1, 0.3) for s in "abcde"}
    args = (up, sets, dict(e=up, l=up), {0: up})
    assert dh.decide(*args, up, sets)[0] == "PASS"
    assert dh.decide(*args, (0.2, -0.1, 0.5), sets)[0] == "FAIL"
    assert dh.decide(*args, up, dict(sets, a=(-0.1, -1, 1), b=(-0.1, -1, 1)))[0] == "FAIL"
