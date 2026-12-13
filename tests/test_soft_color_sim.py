"""Pure parts of scripts/soft_color_sim.py (docs/soft_color/RULE.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import soft_color_sim as sc  # noqa: E402


def _c(colors, value, pips=None, land=False):
    return dict(colors=list(colors), value=value, pips=pips or dict.fromkeys(colors, 1), is_land=land)


def test_top_colors_by_symbols_or_by_quality():
    picked = [_c("W", -1.0), _c("W", -1.1), _c("W", -1.2), _c("R", 2.0), _c("R", 1.5), _c("G", 0.0), _c("G", 0.1), _c("U", 5.0, land=True)]
    assert sc.top_colors(picked, "pips", -1.2)[0] == "W"
    assert sc.top_colors(picked, "quality", -1.2) == ("R", "G")          # three weak white cards count for little
    assert sc.top_colors([], "pips", -1.2) == ()
    assert sc.top_colors([_c("W", None)], "quality", -1.2) == ("W",)


def test_one_color_so_far_leaves_the_second_open():
    assert sc.completions(("W",)) == ["WU", "WB", "WR", "WG"]
    assert len(sc.completions(())) == 10 and sc.completions(("R", "W")) == ["WR"]


def test_penalty_grows_and_then_stays():
    arm = ("penalty", "pips", 2.0, 14)
    assert sc.score(arm, 1, 1.0, 0, -1.0) == 1.0                          # first pick: no penalty
    assert sc.score(arm, 1, 1.0, 7, -1.0) == 0.0 and sc.score(arm, 2, 1.0, 7, -1.0) == 0.5
    assert sc.score(arm, 1, 1.0, 14, -1.0) == sc.score(arm, 1, 1.0, 40, -1.0) == -1.0
    assert sc.score(arm, 3, 1.0, 40, -1.0) == 1.0 and sc.score(arm, 3, None, 1, -1.0) == -99.0


def test_play_rate_score_weights_the_gain_over_the_weakest_spell():
    play = {"pips": {"3": [.8] * 6, "2": [.4] * 6, "1": [.1] * 6}}
    arm = ("play", "pips", 0.0, 0)
    assert abs(sc.score(arm, 3, 1.0, 20, -1.0, play) - 1.6) < 1e-9 and abs(sc.score(arm, 1, 1.0, 20, -1.0, play) - 0.2) < 1e-9
    assert sc.score(arm, 1, -1.5, 20, -1.0, play) == -0.5                 # worse than the weakest spell: below 0 in any color


def test_decide_needs_every_line():
    up, down = (0.1, 0.02, 0.2), (-0.1, -0.2, -0.02)
    sets = dict.fromkeys("abcde", up)
    assert sc.decide(up, sets, dict(e=up, l=up), {0: up})[0] == "PASS"
    assert sc.decide((0.1, -0.01, 0.2), sets, dict(e=up, l=up), {0: up})[0] == "FAIL"
    assert sc.decide(up, sets | dict(a=down, b=down), dict(e=up, l=up), {0: up})[0] == "FAIL"
    assert sc.decide(up, sets, dict(e=up, l=down), {0: up})[0] == "FAIL"
    assert sc.decide(up, sets, dict(e=up, l=up), {0: up, 7: down})[0] == "FAIL"


def test_arms_are_the_fourteen_of_the_rule():
    assert len(sc.ARMS) == 14 and {v[0] for v in sc.ARMS.values()} == {"penalty", "play"}
