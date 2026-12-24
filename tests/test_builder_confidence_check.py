"""Pure parts of scripts/builder_confidence_check.py, and the builder's switch it uses (docs/builder_confidence/RULE.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import builder_confidence_check as bc  # noqa: E402


def test_little_known_compares_with_the_sets_commons_and_uncommons():
    se = np.array([0.2, 0.2, 0.31, 0.29, 0.9, 0.9])
    spell = np.array([True, True, True, True, True, False])
    common = np.array([True, True, True, True, False, True])       # the fifth card is a rare, the sixth a land
    assert bc.little_known(se, spell, common).tolist() == [False] * 6      # median 0.245, limit 0.3675
    se[2] = 0.45                                                           # (the median of the four stays 0.245)
    assert bc.little_known(se, spell, common).tolist() == [False, False, True, False, False, False]


def test_decide_needs_every_line():
    good = dict(gain=(0.5, 0.1, 0.9), per_set=dict(a=1, b=1, c=1, d=1, e=-1), directions=dict(x=1, y=1), fresh=(0.3, 0.01, 0.6), sealed=(-0.1, -0.5, 0.2))
    assert bc.decide(**good)[0] == "PASS"
    assert bc.decide(**dict(good, fresh=(0.3, -0.01, 0.6))) == ("INCONCLUSIVE", dict(gain=True, consistent=True, confirmed=True, fresh=False, sealed=True))
    assert bc.decide(**dict(good, sealed=(-0.6, -0.9, -0.1)))[0] == "INCONCLUSIVE"
    assert bc.decide(**dict(good, gain=(-0.5, -0.9, -0.1)))[0] == "WORSE"


def test_pooled_is_the_mean_of_the_sets_and_ways():
    cell = lambda g: dict(all=dict(arms=dict(half=dict(gain=g, se=0.1))))  # noqa: E731
    parts = {f"{s}_{w}": cell(i + (w == "odd")) for i, s in enumerate(bc.SETS) for w in bc.WAYS}
    v, lo, hi = bc.pooled(parts, "half")
    assert abs(v - 2.5) < 1e-12 and abs((hi - lo) / 2 - bc.Z * 0.1 / np.sqrt(10)) < 1e-12
