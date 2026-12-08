"""Deck-shape rules per color pair and card roles, from the study in `docs/role_rules` (shipped as `data/role_rules.json`,
made by `tools/make_role_rules.py`).

A rule ("5+ removal") was found on half of a set's Premier Draft runs and held up on the other half; "beyond card strength"
means it still held after taking out the deck's mean card value.  Sets the study did not cover have no rules.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "role_rules.json"

# role -> (singular, plural) as the rules read: "1 sweeper", "5+ removal spells"
NOUNS = {
    "creature": ("creature", "creatures"), "removal": ("removal spell", "removal spells"), "sweeper": ("sweeper", "sweepers"),
    "trick": ("combat trick", "combat tricks"), "counter": ("counterspell", "counterspells"),
    "card_advantage": ("card-advantage card", "card-advantage cards"), "selection": ("card-selection card", "card-selection cards"),
    "ramp_fixing": ("ramp or fixing card", "ramp or fixing cards"), "flyer": ("flyer", "flyers"),
    "evasion": ("other evasive creature", "other evasive creatures"), "offense_early": ("offensive early drop", "offensive early drops"),
    "defense_early": ("defensive early drop", "defensive early drops"), "late_payoff": ("late-game payoff", "late-game payoffs"),
    "bomb_early": ("early bomb", "early bombs"), "bomb_late": ("late bomb", "late bombs"),
    "token_maker": ("token maker", "token makers"), "lifegain": ("life-gain card", "life-gain cards"), "buff": ("buff", "buffs"),
    "mana_sink": ("mana sink", "mana sinks"), "synergy": ("archetype card", "archetype cards"),
}
SHORT = {
    "creature": "creature", "removal": "removal", "sweeper": "sweeper", "trick": "combat trick", "counter": "counterspell",
    "card_advantage": "card advantage", "selection": "card selection", "ramp_fixing": "ramp / fixing", "flyer": "flyer",
    "evasion": "evasion", "offense_early": "offensive early drop", "defense_early": "defensive early drop",
    "late_payoff": "late-game payoff", "bomb_early": "early bomb", "bomb_late": "late bomb", "token_maker": "token maker",
    "lifegain": "life gain", "buff": "buff", "mana_sink": "mana sink", "synergy": "archetype card",
}


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        return json.loads(DATA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"sets": {}}


def covered(set_code: str) -> bool:
    return set_code.upper() in _load()["sets"]


def source(set_code: str) -> str | None:
    """'games' (real decks) or 'picks' (decks rebuilt from pick files), or None if the study did not cover the set."""
    s = _load()["sets"].get(set_code.upper())
    return None if s is None else s["source"]


def group(set_code: str, pair: str) -> dict | None:
    """The pair's entry (decks, decks_6plus, mean_all, mean_6plus, rules), or 'all' for every pair; None if not covered."""
    s = _load()["sets"].get(set_code.upper())
    return None if s is None else s["groups"].get(pair)


def card_roles(set_code: str, name: str) -> list[str]:
    s = _load()["sets"].get(set_code.upper())
    return [] if s is None else list(s["cards"].get(name, []))


def range_text(rule: dict) -> str:
    """'5+ removal spells', '0 combat tricks', '1 sweeper', '4-13 creatures'."""
    lo, hi = rule["lo"], rule["hi"]
    one, many = NOUNS.get(rule["role"], (rule["role"], rule["role"]))
    if rule["open"]:
        return f"{lo}+ {many}"
    if lo == hi:
        return f"{lo} {one if lo == 1 else many}"
    return f"{lo}–{hi} {many}"
