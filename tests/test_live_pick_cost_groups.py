"""Live pick color fit reads the castable cost (`cost_groups`): hybrid and prepare cards (audit 1129, findings 1 and 2)."""
from __future__ import annotations

import pytest

from sealed_lab.live_pick import classify_color_fit

WB = {"pool_open": False, "top_colors": ["W", "B"]}
UR = {"pool_open": False, "top_colors": ["U", "R"]}


def fit(colors: str, cost_groups, pool):
    return classify_color_fit({"name": "x", "is_land": False, "colors": colors, "cost_groups": cost_groups}, pool)[0]


@pytest.mark.parametrize("colors,cg,pool,want", [
    ("RG", "RG RG", UR, "On-color"),            # {2}{R/G}{R/G}: red pays both symbols
    ("WU", "WU WU", WB, "On-color"),            # {3}{W/U}{W/U} in W/B
    ("RG", "RG RG", WB, "Off-color"),           # no red or green
    ("WG", "W", WB, "On-color"),                # prepare: {3}{W} main face // {G/W}
    ("BR", "R", UR, "On-color"),                # prepare: {2}{R} // {B/R}
    ("BR", "R", WB, "Off-color"),
    ("WG", "WG", WB, "On-color"),               # {G/W} // {G/W}
    ("WU", "W U", WB, "Partial / Splash"),      # true gold {W}{U}: one symbol off-color
    ("UB", "U B", UR, "Partial / Splash"),
    ("B", "-", UR, "On-color"),                 # Phyrexian {1}{B/P}{B/P}: no colored symbol to pay
    ("G", "G", WB, "Off-color"),
])
def test_cost_groups_decide(colors, cg, pool, want):
    assert fit(colors, cg, pool) == want


@pytest.mark.parametrize("cg", [None, ""])
def test_unknown_cost_falls_back_to_colors(cg):
    assert fit("RG", cg, UR) == "Partial / Splash"     # the old rule: colors R and G, only R is yours
    assert fit("W", cg, WB) == "On-color"


def test_open_pool_and_colorless_unchanged():
    assert fit("RG", "RG RG", {"pool_open": True, "top_colors": []}) == "On-color"
    assert fit("", "-", WB) == "Colorless / Land"


def land(name, text, produces="", types="Land"):
    return {"name": name, "is_land": True, "is_basic": False, "produces": produces, "oracle_text": text, "types": types}


@pytest.mark.parametrize("row,want", [
    # TRK Anomaly: Scryfall's produced mana (WUBRG) comes from the Planet token its sacrifice makes; the land taps for {C}
    (land("Artificial Anomaly", "{T}: Add {C}.\n{3}{B}, {T}, Sacrifice this land: Each opponent loses 2 life and you gain 2 "
          "life. Create a tapped Planet land token named New Planet with \"{T}: Add one mana of any color.\"", "WUBRG"),
     "Colorless / Land"),
    # colored mana restricted to some spells is not counted (as the builder's castability does)
    (land("Villainous Hideout", "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a Villain spell "
          "or to activate an ability of a Villain source.", "WUBRG"), "Colorless / Land"),
    # a land that fetches a basic fixes your colors
    (land("Unexplored Territory", "{T}: Add {C}.\n{1}, {T}, Sacrifice this land: Search your library for a basic land card, "
          "put it onto the battlefield tapped, then shuffle."), "On-color"),
    (land("Dual UR", "This land enters tapped.\n{T}: Add {U} or {R}.", "UR"), "Off-color"),
    (land("Dual WU", "This land enters tapped.\n{T}: Add {W} or {U}.", "WU"), "Partial / Splash"),
    (land("Dual WB", "This land enters tapped.\n{T}: Add {W} or {B}.", "WB"), "On-color"),
])
def test_lands_read_like_the_builder(row, want):
    assert classify_color_fit(row, WB)[0] == want
