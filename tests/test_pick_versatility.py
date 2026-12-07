"""Pure parts of scripts/pick_versatility_split.py (docs/pick_versatility/RULE.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pv = pytest.importorskip("pick_versatility_split")

PAIRS = ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG")
SHARE = {p: 0.1 for p in PAIRS}


def test_castable_pairs():
    assert pv.castable_pairs("W", False, PAIRS) == ["WU", "WB", "WR", "WG"]
    assert pv.castable_pairs("WB", False, PAIRS) == ["WB"]
    assert pv.castable_pairs("", False, PAIRS) == list(PAIRS)
    assert set(pv.castable_pairs("WB", True, PAIRS)) == {"WU", "WB", "WR", "WG", "UB", "BR", "BG"}


def test_flex_value_weights_castable_pairs_and_pair_deviation():
    # one-color card worth 1 pp: 4 pairs x 0.1 share
    assert pv.flex_value(1.0, "W", False, SHARE, {}) == pytest.approx(0.4)
    # a gold card worth 2 pp counts in one pair only
    assert pv.flex_value(2.0, "WB", False, SHARE, {}) == pytest.approx(0.2)
    # narrow: +0.6 in WB, -0.3 in WR, no row elsewhere (0)
    assert pv.flex_value(1.0, "W", False, SHARE, {"WB": 0.6, "WR": -0.3}) == pytest.approx(0.4 + 0.1 * 0.6 - 0.1 * 0.3)
    assert pv.flex_value(1.0, "", False, SHARE, {}) == pytest.approx(1.0)


def test_pick_flex_ties_go_to_live_order():
    assert pv.pick_flex(["a", "b", "c"], {"a": 0.2, "b": 0.5, "c": 0.5}) == "b"
    assert pv.pick_flex(["a", "b"], {"a": 0.5, "b": 0.5}) == "a"
    assert pv.pick_flex(["a"], {}) is None
