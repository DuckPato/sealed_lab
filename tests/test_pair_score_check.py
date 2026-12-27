"""Pure parts of scripts/pair_score_check.py (docs/pair_score/RULE.md)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pair_score_check as q  # noqa: E402


def test_spread_is_zero_for_luck_and_found_when_real():
    rng = np.random.default_rng(0)
    v = np.full(4, 1.0)
    luck = [(rng.normal(size=4), v) for _ in range(4000)]
    real = [(rng.normal(size=4) + 2 * rng.normal(size=4), v) for _ in range(4000)]
    assert q.pair_spread(luck) < 0.1
    assert abs(q.pair_spread(real) - 4) < 0.3
    assert q.pair_spread([(np.array([5.0]), np.array([1.0]))]) == 0.0


def test_leads_average_to_zero_and_thin_pairs_stay_near_the_cards_mean():
    y, v, n = np.array([1.0, 1.0, -9.0]), np.array([0.1, 0.1, 1000.0]), np.array([5000, 5000, 30])
    lead, left = q.pair_leads(y, v, n, 1.0)
    assert abs((lead * n).sum()) < 1e-9
    assert abs(lead[2]) < 0.1 and left[2] > 0.99          # nine points worse on 30 games: luck
    known, _ = q.pair_leads(y, np.array([0.1, 0.1, 0.1]), n, 1.0)
    assert known[2] < -8
    assert q.pair_leads(np.array([3.0]), np.array([0.1]), np.array([500]), 1.0)[0].tolist() == [0.0]


def test_decide():
    per, ways = dict(a=1, b=1, c=1, d=1, e=-1), dict(even=1, odd=1)
    assert q.decide((0.2, 0.1, 0.3), per, ways, (0.1, -1, 1))[0] == "PASS"
    assert q.decide((0.2, 0.1, 0.3), per, ways, (-0.1, -1, 1))[0] == "INCONCLUSIVE"
    assert q.decide((-0.2, -0.3, -0.1), per, ways, (0.1, -1, 1))[0] == "WORSE"


def test_clear_colors():
    owner = ["B"] * 5 + ["R"] * 7
    assert q.clear_colors(owner, ("B", "R"))
    assert q.clear_colors(owner + ["W", "G", "G"], ("B", "R"))
    assert not q.clear_colors(owner + ["W"] * 3, ("B", "R"))          # three White against five Black
    assert not q.clear_colors(["B"] * 3 + ["R"] * 9, ("B", "R"))
    assert q.clear_colors(["BR"] * 4, ("B", "R"))
    assert not q.clear_colors(owner, ("R",))


def test_decide_2_needs_five_of_six_and_the_cards_own_worth():
    ways = dict(even=1, odd=1)
    five = dict(a=1, b=1, c=1, d=1, e=1, f=-1)
    assert q.decide_2((0.2, 0.1, 0.3), five, ways, 0.1)[0] == "PASS"
    assert q.decide_2((0.2, 0.1, 0.3), dict(five, a=-1), ways, 0.1)[0] == "INCONCLUSIVE"
    assert q.decide_2((0.2, 0.1, 0.3), five, ways, -0.1)[0] == "INCONCLUSIVE"
    assert q.decide_2((-0.2, -0.3, -0.1), five, ways, 0.1)[0] == "WORSE"
