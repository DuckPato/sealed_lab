"""Card roles: what each card does in a Limited deck, read from its type line, stats and rules text.

A card can have several roles (a 2/2 flyer that draws a card is "flyer", "offense_early" and "card_advantage").  Two
roles come from data, not text: "bomb" (the set's strongest rares and mythics by the model's card value) and "synergy"
(a card whose value depends on the color pair: gold, or among the set's most specialized cards by `pair_cards`).

    python scripts/card_roles.py TRK            # the table for one set, written next to the study
"""
from __future__ import annotations

import re
import sys

import polars as pl

ROLES = (
    "creature", "removal", "sweeper", "trick", "counter", "card_advantage", "selection", "ramp_fixing", "flyer",
    "evasion", "offense_early", "defense_early", "late_payoff", "bomb_early", "bomb_late", "token_maker", "lifegain",
    "buff", "mana_sink", "synergy",
)
LABELS = {
    "creature": "Creature (a body: creatures and spells that make one)",
    "removal": "Removal (kills, exiles, shrinks, fights or locks one creature)",
    "sweeper": "Sweeper (hits every creature or many)",
    "trick": "Combat trick (instant that pumps or protects your creature)",
    "counter": "Counterspell",
    "card_advantage": "Card advantage (draws, two bodies, returns cards, casts again)",
    "selection": "Card selection (scry, surveil, loot, look at the top)",
    "ramp_fixing": "Ramp / fixing (makes mana, fetches lands, dual lands)",
    "flyer": "Flyer",
    "evasion": "Other evasion (menace, can't be blocked, trample)",
    "offense_early": "Offensive early drop (creature MV <= 3, attacks well)",
    "defense_early": "Defensive early drop (creature MV <= 3, blocks well)",
    "late_payoff": "Late-game payoff (MV >= 5, or a big mana sink)",
    "bomb_early": "Early/mid-game bomb (top rare/mythic, MV <= 4)",
    "bomb_late": "Late bomb (top rare/mythic, MV >= 5)",
    "token_maker": "Go-wide (makes creature tokens)",
    "lifegain": "Life gain",
    "buff": "Buff (aura, equipment, anthem, +1/+1 counters)",
    "mana_sink": "Mana sink (repeatable paid ability)",
    "synergy": "Archetype card (gold, or among the most pair-specialized)",
}
BOMB_SHARE = 0.10          # rares and mythics in the top 10% of the set's non-land cards by card value
SYNERGY_Q = "q75"          # mono-color cards at or above the set's 75th percentile of pair spread

_REMINDER = re.compile(r"\([^)]*\)")
_OPP = r"(?:target |up to (?:one|two|three) target )(?:[\w\-/ ,]*?)(?:creature|permanent|planeswalker|spacecraft)"
REMOVAL = [
    re.compile(r"\b(?:destroy|exile)s?\s+" + _OPP + r"(?! (?:you|that player) controls?)(?! you own)"),
    re.compile(r"\bdeals?\s+(?:twice\s+)?(?:\d+|x|that much|damage equal to [^.]*?)\s*(?:damage\s+)?(?:divided as you choose\s+)?to\s+"
               r"(?:any target|target\s+(?:[\w\-/ ]+ )?(?:creature|planeswalker)|up to (?:one|two|three) target|"
               r"target creature or planeswalker)"),
    re.compile(r"\btarget\s+(?:[\w\-/ ]+ )?creature[\w\-/ ]*(?: an opponent controls)?\s+gets?\s+-(?:\d+|x)/-(?:\d+|x)"),
    re.compile(r"\bfights? (?:up to one )?(?:another )?target"),
    re.compile(r"\bdeals? damage equal to (?:its|their) power to (?:target|another target|up to one target)"),
    re.compile(r"\btarget (?:[\w\- ]+ )?creature[^.]*owner puts it on"),
    re.compile(r"\benchanted creature gets -\d+/-"),
    re.compile(r"enchanted (?:creature|permanent) (?:can't attack or block|can't attack, block|doesn't untap|loses all abilities)"),
    re.compile(r"\b(?:target|each) opponent sacrifices? (?:a|an|one) (?:creature|nonland permanent|attacking)"),
    re.compile(r"\bput target (?:[\w\- ]+ )?(?:creature|permanent) [\w ]*on (?:the )?(?:top|bottom) of its owner's library"),
    re.compile(r"\breturn target (?:[\w\- ]+ )?(?:creature|nonland permanent)[\w ]* to its owner's hand"),
    re.compile(r"\btap target creature[^.]*\. it doesn't untap"),
    re.compile(r"\bexile up to one target (?:[\w\- ]+ )?creature"),
]
SWEEPER = re.compile(r"(?:destroy|exile) all (?:[\w\- ]+ )?creatures|deals? \w+ damage to each creature|"
                     r"(?:all|each) (?:other )?creatures? (?:your opponents control |you don't control )?gets? -\d+/-\d+|"
                     r"deals? \w+ damage to each (?:other )?creature")
DRAW = re.compile(r"\bdraws?\s+(?:a|an additional|two|three|four|x|\d+|that many)\s+cards?\b")
LOOT = re.compile(r"\b(?:draw a card, then discard|discard a card, then draw|scry \d|surveil \d|look at the top|"
                  r"reveal the top)")
RECUR = re.compile(r"\breturn (?:target |up to one target |a |another target )?[\w\-/ ]*card[\w\-/ ]* from your graveyard to "
                   r"(?:your hand|the battlefield)")
IMPULSE = re.compile(r"exile the top (?:card|two cards|three cards)[^.]*\.[^.]*you may (?:play|cast)")
FLASHBACK = re.compile(r"\b(?:flashback|beam me up|disturb|escape|unearth|embalm|retrace|jump-start)\b")
COUNTER = re.compile(r"\bcounter target\b")
TOKEN = re.compile(r"\bcreates?\b(?P<n>[^.\n]*?)\b(?:creature|[0-9]+/[0-9]+)[^.\n]*?\btokens?\b")
TOKEN_N = re.compile(r"\bcreates? (two|three|four|x|\d+)\b")
MANA = re.compile(r"\{t\}(?:, [^:]*)?: add\b|\badd (?:one mana|\{[wubrgc]\}|two mana|three mana)|"
                  r"search your library for (?:a|up to \w+) (?:basic )?land|\btreasure token|"
                  r"put (?:those|that|a|the) (?:basic )?land cards? onto the battlefield")
LIFE = re.compile(r"\bgains? (?:\d+|x|that much) life|\blifelink\b|\byou gain life equal")
SINK = re.compile(r"(?:^|\n)\s*\{(?:\d+|x)\}[^:\n]*:|(?:^|\n)\s*(?:station|level up|monstrosity|adapt|outlast|channel)\b")
PUMP = re.compile(r"\bgets? \+\d+/\+\d+|\+1/\+1 counters? on|\bget \+\d+/\+\d+")
PROTECT = re.compile(r"\bgains? (?:hexproof|indestructible|protection)|\bget (?:hexproof|indestructible)")
ANTHEM = re.compile(r"\bcreatures you control get \+\d+/\+\d+|\bother [\w ]*creatures you control get \+\d+/\+\d+")


def _keywords(r: dict) -> set[str]:
    k = {x.strip() for x in (r.get("keywords") or "").lower().split(",") if x.strip()}
    text = _REMINDER.sub("", (r.get("oracle_text") or "").lower())
    for line in text.split("\n"):
        for p in re.split(r",|;", line):
            p = p.strip()
            if p in ("flying", "menace", "trample", "reach", "defender", "deathtouch", "first strike", "double strike",
                     "haste", "lifelink", "vigilance"):
                k.add(p)
    return k


def text_roles(r: dict) -> set[str]:
    """Roles read from the card's type line, stats and rules text (no data)."""
    types = (r.get("types") or "").lower()
    head = types.split(" - ")[0].split(" — ")[0].split()
    sub = types.split(" - ")[-1].split() if " - " in types else []
    text = _REMINDER.sub("", (r.get("oracle_text") or "").lower())
    mv = float(r.get("mana_value") or 0.0)
    kw = _keywords(r)
    out: set[str] = set()
    if r.get("is_land"):
        if r.get("is_basic"):
            return out
        if len(set(r.get("produces") or "") & set("WUBRG")) >= 2 or MANA.search(text) and "search" in text:
            out.add("ramp_fixing")
        if SINK.search(text):
            out.add("mana_sink")
        return out
    creature = "creature" in head
    vehicle = "vehicle" in sub or "spacecraft" in sub
    tokens = TOKEN.search(text)
    n_tok = 1
    if tokens:
        m = TOKEN_N.search(text)
        n_tok = {"two": 2, "three": 3, "four": 4, "x": 2}.get(m.group(1), int(m.group(1)) if m and m.group(1).isdigit() else 1) if m else 1
    if creature or vehicle or (tokens and not creature):
        out.add("creature")
    if tokens:
        out.add("token_maker")
        if creature or n_tok >= 2:
            out.add("card_advantage")   # a body plus another body
    if any(p.search(text) for p in REMOVAL):
        out.add("removal")
    if SWEEPER.search(text):
        out.add("sweeper")
    instant = "instant" in head or "flash" in kw
    if "instant" in head and "removal" not in out and (PUMP.search(text) or PROTECT.search(text)):
        out.add("trick")
    if COUNTER.search(text):
        out.add("counter")
    if DRAW.search(text) and not re.search(r"draw a card, then discard|discard a card, then draw", text):
        out.add("card_advantage")
    if RECUR.search(text) or IMPULSE.search(text) or FLASHBACK.search(text + " " + (r.get("keywords") or "").lower()):
        out.add("card_advantage")
    if LOOT.search(text):
        out.add("selection")
    if MANA.search(text):
        out.add("ramp_fixing")
    if LIFE.search(text) or "lifelink" in kw:
        out.add("lifegain")
    if ("aura" in sub and "removal" not in out) or "equipment" in sub or ANTHEM.search(text) or (
            not creature and not instant and PUMP.search(text) and "removal" not in out):
        out.add("buff")
    if SINK.search(text):
        out.add("mana_sink")
    if creature or vehicle:
        if "flying" in kw or re.search(r"\d+\+ \| [^\n]*\bflying", text):   # a Spacecraft that flies once stationed
            kw = kw | {"flying"}
            out.add("flyer")
        elif kw & {"menace", "trample"} or "can't be blocked" in text:
            out.add("evasion")
        p, t = r.get("power"), r.get("toughness")
        p = float(p) if p is not None else 0.0
        t = float(t) if t is not None else 0.0
        if creature and mv <= 3:
            fast = kw & {"haste", "first strike", "double strike", "menace", "flying", "trample"}
            if "defender" in kw or (t >= p + 1 and t >= 3) or ({"reach", "deathtouch"} & kw and p <= t):
                out.add("defense_early")
            elif p >= 2 and (p >= t or fast):
                out.add("offense_early")
            elif p >= 1 and fast:
                out.add("offense_early")
        if mv >= 5 and (p + t >= 9 or "flying" in kw and p >= 3):
            out.add("late_payoff")
    if mv >= 5 and not (creature or vehicle) and ("card_advantage" in out or "sweeper" in out or "token_maker" in out):
        out.add("late_payoff")
    return out


def data_roles(cards: pl.DataFrame, value_col: str, spread: dict | None) -> dict[int, set[str]]:
    """'bomb_early' / 'bomb_late' / 'synergy' per card_id, from card values and the pair_cards spread."""
    nl = cards.filter(~pl.col("is_land") & pl.col(value_col).is_not_null())
    cut = float(nl[value_col].quantile(1.0 - BOMB_SHARE)) if nl.height else float("inf")
    out: dict[int, set[str]] = {}
    for r in cards.iter_rows(named=True):
        s: set[str] = set()
        v = r.get(value_col)
        if not r["is_land"] and v is not None and v >= cut and r["rarity"] in ("rare", "mythic"):
            s.add("bomb_early" if float(r["mana_value"] or 0) <= 4 else "bomb_late")
        cols = set(r.get("color_identity") or r.get("colors") or "") & set("WUBRG")
        if not r["is_land"] and len(cols) == 2:
            s.add("synergy")
        if spread and r["card_id"] in spread and spread[r["card_id"]] is not None and spread["_cut"] is not None \
                and spread[r["card_id"]] >= spread["_cut"] and len(cols) <= 1:
            s.add("synergy")
        out[r["card_id"]] = s
    return out


def role_table(cards: pl.DataFrame, value_col: str = "beta_bo1", spread: dict | None = None) -> pl.DataFrame:
    """One row per non-basic card: card_id, name, and a boolean column per role."""
    dr = data_roles(cards, value_col, spread)
    rows = []
    for r in cards.filter(~pl.col("is_basic")).iter_rows(named=True):
        s = text_roles(r) | dr.get(r["card_id"], set())
        rows.append({"card_id": r["card_id"], "name": r["name"], **{k: (k in s) for k in ROLES}})
    return pl.DataFrame(rows)


if __name__ == "__main__":
    import os
    sc = sys.argv[1]
    c = pl.read_parquet(os.path.join(os.environ["LOCALAPPDATA"], "sealed_lab", "sets", sc, "model", "cards.parquet"))
    t = role_table(c)
    for r in t.iter_rows(named=True):
        print(f"{r['name'][:38]:38} " + ", ".join(k for k in ROLES if r[k]))
