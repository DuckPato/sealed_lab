"""scripts/anomaly_color_sim.py: which lands the arm reads by their color identity (docs/anomaly_color/RULE.md)."""
import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "anomaly_color_sim.py"
_spec = importlib.util.spec_from_file_location("anomaly_color_sim", _p)


def _mod():
    import sys
    sys.path.insert(0, str(_p.parent))
    m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(m)
    return m


def test_arm_row_reads_a_colorless_land_with_a_colored_ability_by_its_identity():
    m = _mod()
    anomaly = dict(name="Artificial Anomaly", is_land=True, is_basic=False, colors="", color_identity="B")
    alt = m.arm_row(anomaly, "Colorless / Land")
    assert alt["is_land"] is False and alt["colors"] == "B" and anomaly["is_land"] is True
    assert m.arm_row(dict(anomaly, color_identity=""), "Colorless / Land") is None          # Starfleet Academy: stays colorless
    assert m.arm_row(anomaly, "On-color") is None                                          # a land Live pick already reads by color
    assert m.arm_row(dict(anomaly, is_basic=True), "Colorless / Land") is None
    assert m.arm_row(dict(anomaly, is_land=False), "Colorless / Land") is None


def _real():
    import importlib.util as iu
    import sys
    p = Path(__file__).resolve().parents[1] / "scripts" / "anomaly_real_check.py"
    sys.path.insert(0, str(p.parent))
    spec = iu.spec_from_file_location("anomaly_real_check", p)
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_deck_group_dead_in_color_and_mixed():
    m = _real()
    assert m.deck_group({"Artificial Anomaly": 1, "Plains": 8}, "WU", "") == "dead"
    assert m.deck_group({"Artificial Anomaly": 1}, "WU", "B") == "in"          # splashed black: the ability can be used
    assert m.deck_group({"Artificial Anomaly": 1, "Subspace Anomaly": 1}, "WU", "") is None
    assert m.deck_group({"Plains": 8}, "WU", "") is None
    assert m.deck_group({"Artificial Anomaly": 0}, "WU", "") is None


def test_strat_effect_compares_within_strata_and_weights_by_treated():
    m = _real()
    # stratum x: treated 60%, control 50% -> +10 pp; stratum y: treated 40%, control 40% -> 0; treated weights 10 and 30 -> +2.5 pp
    units = [("x", True, 6, 10), ("x", False, 50, 100), ("y", True, 12, 30), ("y", False, 40, 100), ("z", True, 5, 5)]
    e = m.strat_effect(units, reps=200)
    assert abs(e["mean"] - 2.5) < 1e-9 and e["dropped"] == 5 and e["low"] - 1e-9 <= e["mean"] <= e["high"] + 1e-9
