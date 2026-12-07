import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pick_versatility_sim as sim  # noqa: E402


def test_first_lap_packs_are_the_real_ones():
    assert sim.seen_pack(["a", "b"], 3, {}, {3: "x"}) == ["a", "b"]


def test_the_wheel_loses_the_card_the_arm_took_instead_of_the_drafters():
    real_picks = {0: "d"}
    # pick 9 (k=8) sees pick 1's pack again; the real pack lacks "d", the arm took "f" there instead
    assert sim.seen_pack(["f", "g", "h"], 8, real_picks, {0: "f"}) == ["g", "h"]
    # same card as the drafter: nothing to change
    assert sim.seen_pack(["f", "g"], 8, real_picks, {0: "d"}) == ["f", "g"]
    # second pack, pick 9 of it (k=22) looks at k=14
    assert sim.seen_pack(["f", "g"], 22, {14: "d"}, {14: "g"}) == ["f"]


def test_the_bot_takes_live_picks_first_card_in_the_pack():
    assert sim.pick_bot(["z", "b", "a"], ["a", "b"]) == "b"
    assert sim.pick_bot([], ["a", "b"]) == "a"
