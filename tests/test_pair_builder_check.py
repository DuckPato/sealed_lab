"""Pure parts of scripts/pair_builder_check.py (docs/pair_builder/RULE.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pair_builder_check as q  # noqa: E402


def test_centred_leads_have_no_mean_per_pair():
    lead, n = {(1, "BR"): 1.0, (2, "BR"): -0.5, (1, "WU"): 0.3}, {(1, "BR"): 100, (2, "BR"): 300, (1, "WU"): 50}
    got = q.centre_leads(lead, n)
    assert abs(got[(1, "BR")] * 100 + got[(2, "BR")] * 300) < 1e-9
    assert abs(got[(1, "BR")] - got[(2, "BR")] - 1.5) < 1e-9          # cards of one pair keep their distance
    assert got[(1, "WU")] == 0


def test_decide():
    per, ways = dict(a=1, b=1, c=1, d=1, e=-1), dict(even=1, odd=1)
    assert q.decide((1, 0.1, 2), per, ways, (0, -1, 1))[0] == "PASS"
    assert q.decide((1, 0.1, 2), per, ways, (-1, -2, -0.1))[0] == "INCONCLUSIVE"
    assert q.decide((-1, -2, -0.1), per, ways, (0, -1, 1))[0] == "WORSE"


def test_rate_leads_keep_the_pairs_mean_value():
    rate, value = {(1, "BR"): 0.8, (2, "BR"): -0.4}, {1: 0.1, 2: 0.3}
    n = {(1, "BR"): 100, (2, "BR"): 100}
    lead = q.rate_leads(rate, value, n)
    new = {c: value[c] + lead[(c, "BR")] for c in (1, 2)}
    assert abs(new[1] - new[2] - 1.2) < 1e-9                      # the cards stand as far apart as their rates
    assert abs(sum(new.values()) - sum(value.values())) < 1e-9    # and their mean value stays
