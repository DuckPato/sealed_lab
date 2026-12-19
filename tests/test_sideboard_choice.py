"""Unit tests for scripts/sideboard_choice.py (the played-versus-benched test of docs/sideboard_choice/RULE.md)."""
import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parent.parent / "scripts" / "sideboard_choice.py"
_spec = importlib.util.spec_from_file_location("sideboard_choice", _p)
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)


def test_effect_is_within_strata_and_weighted_by_benched():
    # stratum x: played +0.2, benched 0.0 (3 benched); stratum y: played 0.0, benched 0.0 (1 benched); stratum z: only played
    resid = np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9])
    played = np.array([1, 1, 0, 0, 0, 1, 0, 1], bool)
    strat = np.array(["x", "x", "x", "x", "x", "y", "y", "z"])
    e = sb.card_effect(resid, played, strat)
    assert abs(e["effect"] - 100 * (3 * 0.2 + 1 * 0.0) / 4) < 1e-9
    assert e["n_played"] == 3 and e["n_benched"] == 4          # stratum z (no benched) is dropped


def test_pool_strength_confounding_is_removed_by_strata():
    # strong pools bench more and win more; within each stratum playing changes nothing
    rng = np.random.default_rng(0)
    n = 4000
    strong = rng.random(n) < 0.5
    played = rng.random(n) < np.where(strong, 0.2, 0.8)
    resid = np.where(strong, 0.1, -0.1) + rng.normal(0, 0.05, n)
    raw = 100 * (resid[played].mean() - resid[~played].mean())
    e = sb.card_effect(resid, played, np.where(strong, "s", "w"))
    assert raw < -5 and abs(e["effect"]) < 3 * e["se"] + 0.5


def test_bh_and_decision():
    assert sb.bh_select(np.array([0.001, 0.02, 0.5, 0.9]), 0.10).tolist() == [True, True, False, False]
    rng = np.random.default_rng(1)
    noise = [dict(a_effect=float(a), a_se=1.0, b_effect=float(b), b_se=1.0) for a, b in rng.normal(0, 1, (60, 2))]
    assert sb.decide(noise)["result"] == "FAIL"
    real = [dict(a_effect=t + float(rng.normal(0, .3)), a_se=0.3, b_effect=t + float(rng.normal(0, .3)), b_se=0.3)
            for t in np.linspace(-3, 3, 60)]
    d = sb.decide(real)
    assert d["result"] == "PASS" and d["rho_lo"] > 0 and len(d["confirmed"]) >= 5


def test_halves_are_fixed():
    assert sb.half_of("abc") == sb.half_of("abc") and {sb.half_of(str(i)) for i in range(50)} == {0, 1}
