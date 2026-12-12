"""Pure parts of scripts/land_rank_sim.py (docs/land_rank_sim/RULE.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import land_rank_sim as lrs  # noqa: E402

from sealed_lab import live_pick as lp  # noqa: E402

ROWS = [dict(card_id=i, name=n, colors=c, mana_value=2.0, rarity="common", is_land=land, is_basic=False, beta=v / lp.PP_SCALE,
             se=0.01, exposure=9000.0, types="Land" if land else "Creature", produces=p)
        for i, (n, c, land, v, p) in enumerate([("Spell A", "W", False, -0.2, ""), ("Spell B", "W", False, -1.5, ""),
                                                ("Good Land", "", True, 0.3, "W"), ("Poor Land", "", True, -0.1, "W")], start=1)]


def _tops(pack, shift):
    return [lp.rank_pack_from_rows("TST", ROWS, pack, [], sort="color_fit", land_shift_pp=shift * s)["cards"] for s in (1.0, 0.0, 0.5)]


def test_compare_tops_finds_the_land_and_whether_half_the_shift_is_enough():
    d = lrs.compare_tops(*_tops(["Spell A", "Good Land", "Poor Land"], -1.2))
    assert (d["land"], d["top"], d["h"]) == ("Good Land", "Spell A", False) and abs(d["margin"] - 0.5) < 1e-9   # 0.3 - 0.6 < -0.2
    assert lrs.compare_tops(*_tops(["Spell A", "Good Land"], -0.8))["h"] is True                                  # 0.3 - 0.4 > -0.2


def test_compare_tops_agrees_when_the_same_card_or_a_land_is_on_top_anyway():
    assert lrs.compare_tops(*_tops(["Spell B", "Good Land"], -1.2)) is None        # the land wins even when shifted
    assert lrs.compare_tops(*_tops(["Good Land", "Poor Land"], -1.2)) is None
    assert lrs.compare_tops([], [], []) is None


def test_decide_needs_every_line():
    good = dict(per_set={s: (0.1, 0, 0.2) for s in "abcde"}, halves={"e": (0.1, 0, 0.2), "l": (0.1, 0, 0.2)}, packs={1: (0.0, -0.1, 0.1)})
    assert lrs.decide(300, (0.1, 0.01, 0.2), **good)[0] == "PASS"
    assert lrs.decide(199, (0.1, 0.01, 0.2), **good)[0] == "INCONCLUSIVE"
    assert lrs.decide(300, (0.1, -0.01, 0.2), **good)[0] == "FAIL"
    assert lrs.decide(300, (0.1, 0.01, 0.2), **{**good, "packs": {1: (-0.2, -0.3, -0.1)}})[0] == "FAIL"
    assert lrs.decide(300, (0.1, 0.01, 0.2), **{**good, "halves": {"e": (0.1, 0, 0.2), "l": (-0.1, -0.2, 0.1)}})[0] == "FAIL"


def test_cluster_ci_is_the_mean_with_an_interval_around_it():
    m, lo, hi = lrs.cluster_ci({str(i): [float(i % 3)] for i in range(90)})
    assert abs(m - 1.0) < 1e-9 and lo < m < hi
