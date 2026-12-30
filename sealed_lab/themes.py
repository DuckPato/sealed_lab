"""Cards whose worth depends on the rest of the deck, read from the card texts: which card (the payoff) counts on which kind of card
(the class), and which cards of a set belong to that kind.

Example: Locutus, the One Who Speaks says "Artifact creatures you control get +1/+1", so it counts on the class "artifact creature";
every artifact creature of the deck is support for it.  Nothing here reads a win rate: the lists come from the texts alone, so a
measurement on real games (docs/deck_themes) is not led by the results.

Classes: the card types artifact, enchantment, equipment, vehicle, spacecraft, instant or sorcery, noncreature, legendary, artifact
creature; every creature type the set has enough cards of; creatures with flying; creatures with power 4 or more; cards that gain
life; cards that put +1/+1 counters.  A card that makes tokens of a class (a Treasure is an artifact) counts for it too.
"""
from __future__ import annotations

import re

import polars as pl

MIN_MEMBERS = 5                       # a class with fewer cards in the set is no theme of its decks
ARTIFACT_TOKENS = ("treasure", "clue", "food", "map", "blood", "powerstone", "junk", "gold", "lander", "mutagen", "thopter", "servo")
_REMINDER = re.compile(r"\([^)]*\)")
_AGAINST = re.compile(r"\b(destroy|exile|counter|tap|return|deals? \d+ damage to|gain control of|fights?)\b[^.;,]*\btarget\b", re.I)
_OPPONENT = re.compile(r"\b(opponents?|defending player|an opponent|they control|that player)\b", re.I)
# a sentence that counts on your own cards says so with one of these
_MINE = re.compile(r"\b(you control|you cast|for each|other|another|your graveyard|your library|your hand|enters? under your control|"
                   r"cast (?:an?|your)|you've cast|sacrifice (?:an?|another)|as long as|whenever|cards? (?:of|from)|costs? \{\d\} less|affinity for|reveal)\b", re.I)
# words that name a class without counting on it: what a card becomes, an exception, a permission, or a choice that any creature meets too
_IDLE = re.compile(r"in addition to (?:its|their|his|her) other|\bbecomes?\b|isn't|~ is an?\b|could cast an instant|amass|copy of|"
                   r"(?:artifacts?|creatures?|enchantments?|lands?)(?:,)? (?:and/or|or|and) (?:another )?(?:artifacts?|creatures?|enchantments?|lands?)\b", re.I)
_WORD = {"artifact creature": r"artifact creatures?", "artifact": r"artifacts?(?! creature)", "enchantment": r"enchantments?", "equipment": r"equipment",
         "vehicle": r"vehicles?", "spacecraft": r"spacecrafts?", "instant or sorcery": r"instants?|sorcer(?:y|ies)",
         "noncreature": r"noncreature spells?", "legendary": r"legendary", "flying": r"creatures? (?:you control )?with flying", "power 4+": r"power 4 or greater",
         "life gain": r"you gain(?:ed)? (?:\d+ or more )?life|gained life", "counters": r"\+1/\+1 counters?"}


def _plural(t: str) -> str:
    """Regex for a creature type, singular or plural (Elf / Elves, Ally / Allies)."""
    if t.endswith("f"):
        return f"(?:{t}|{t[:-1]}ves)"
    if t.endswith("fe"):
        return f"(?:{t}|{t[:-2]}ves)"
    if t.endswith("y"):
        return f"(?:{t}|{t[:-1]}ies)"
    if t.endswith("man") and t != "Human":
        return f"(?:{t}|{t[:-3]}men)"
    return f"{t}(?:e?s)?"


def _sentences(text: str, name: str) -> list[str]:
    t = _REMINDER.sub(" ", text or "")
    for n in {name, name.split(",")[0], name.split(" // ")[0]}:
        if len(n) > 2:
            t = t.replace(n, "~")
    t = re.sub(r"\b[Tt]his (?:artifact creature|artifact|enchantment|equipment|vehicle|spacecraft|creature|[A-Z]\w+)\b", "~", t)       # the card itself
    return [s.strip() for s in re.split(r"[.\n;]| // ", t) if s.strip()]


def _made_tokens(sentences: list[str]) -> list[str]:
    return [m.group(0).lower() for s in sentences for m in re.finditer(r"\bcreates?\b[^.]*?\btokens?\b|\bamass \w+", s, re.I)]


def creature_types(types: str) -> list[str]:
    """Creature subtypes of a type line ("Legendary Artifact Creature - Borg Scout" -> ["Borg", "Scout"])."""
    out: list[str] = []
    for face in str(types or "").split("//"):
        a, _, b = face.replace(" - ", " — ").partition("—")
        if "Creature" in a:
            out += [w for w in b.split() if w[:1].isupper()]
    return list(dict.fromkeys(out))


def find(cards: pl.DataFrame) -> dict:
    """{"members": {class: {card_id, ...}}, "payoffs": [(card_id, class, sentence)]} of a set's card table (corpus or model
    `cards.parquet`: card_id, name, types, oracle_text, is_creature, is_land, is_basic, power, keywords)."""
    rows = [r for r in cards.to_dicts() if not r.get("is_basic")]
    sents = {int(r["card_id"]): _sentences(str(r.get("oracle_text") or ""), str(r.get("name") or "")) for r in rows}
    made = {c: _made_tokens(s) for c, s in sents.items()}
    types = {int(r["card_id"]): str(r.get("types") or "") for r in rows}
    members: dict[str, set[int]] = {k: set() for k in _WORD}
    subs: dict[str, set[int]] = {}
    for r in rows:
        c, ty = int(r["card_id"]), types[int(r["card_id"])]
        cre, land = bool(r.get("is_creature")), bool(r.get("is_land"))
        text = " ".join(sents[c])
        tok = " ".join(made[c])
        art_tok = "artifact" in tok or any(re.search(rf"\b{t}s?\b", tok) for t in ARTIFACT_TOKENS)
        flags = {"artifact": "Artifact" in ty or art_tok, "artifact creature": ("Artifact" in ty and cre) or "artifact creature" in tok,
                 "enchantment": "Enchantment" in ty, "equipment": "Equipment" in ty or "equipment token" in tok, "vehicle": "Vehicle" in ty,
                 "spacecraft": "Spacecraft" in ty, "instant or sorcery": "Instant" in ty or "Sorcery" in ty, "noncreature": not cre and not land,
                 "legendary": "Legendary" in ty and not land, "flying": (cre and bool(re.search(r"\bflying\b", str(r.get("keywords") or "") + " " + text.split("creature")[0], re.I)))
                 or "with flying" in tok, "power 4+": cre and (r.get("power") or 0) >= 4,
                 "life gain": bool(re.search(r"\byou gain (?:\d+|x|that much) life|\blifelink\b", text + " " + str(r.get("keywords") or ""), re.I)),
                 "counters": bool(re.search(r"\bputs? [^.]*\+1/\+1 counters?|enters with [^.]*\+1/\+1 counters?", text, re.I))}
        for k, on in flags.items():
            if on:
                members[k].add(c)
        for t in creature_types(ty):
            subs.setdefault(t, set()).add(c)
    for c, toks in made.items():                                    # tokens of a creature type support it too
        for tok in toks:
            for t in subs:
                if re.search(rf"\b{_plural(t)}\b", tok, re.I):
                    subs[t].add(c)
    members = {k: v for k, v in members.items() if len(v) >= MIN_MEMBERS}
    members |= {t: v for t, v in subs.items() if len(v) >= MIN_MEMBERS}
    payoffs = []
    for r in rows:
        c = int(r["card_id"])
        for k in members:
            rx = re.compile(rf"\b(?:{_WORD.get(k) or _plural(k)})\b", 0 if k in subs else re.I)
            for s in sents[c]:
                s2 = re.sub(r"\bcreates?\b[^.]*?\btokens?\b", " ", s, flags=re.I)              # making a token is support, not a payoff
                m = rx.search(s2)
                if not m or not _MINE.search(s2) or _OPPONENT.search(s2) or _IDLE.search(s2) or re.search(rf"\bnon-?{re.escape(m.group(0))}", s2, re.I):
                    continue
                if _AGAINST.search(s2[:m.end()]):
                    continue
                if k in ("counters",) and not re.search(r"with (?:an?|one or more|\w+) \+1/\+1 counters?|for each \+1/\+1|counters? (?:is|are|on (?:them|it|creatures))", s2, re.I):
                    continue
                if k == "life gain" and not re.search(r"whenever you gain|if you(?:'ve| have)? gained|gained (?:\d+ or more )?life this turn", s2, re.I):
                    continue
                payoffs.append((c, k, s))
                break
    return {"members": members, "payoffs": payoffs}


def kind_label(cls: str) -> str:
    """A kind of card in words, plural: "artifact creatures", "Dwarves", "noncreature spells"."""
    fixed = {"instant or sorcery": "instants and sorceries", "noncreature": "noncreature spells", "legendary": "legendary cards", "flying": "fliers",
             "power 4+": "creatures with power 4 or more", "life gain": "cards that gain life", "counters": "cards with +1/+1 counters",
             "artifact": "artifacts", "artifact creature": "artifact creatures", "enchantment": "enchantments", "equipment": "Equipment", "vehicle": "Vehicles",
             "spacecraft": "Spacecraft"}
    if cls in fixed:
        return fixed[cls]
    if cls in ("Borg", "Merfolk", "Kithkin", "Eldrazi", "Samurai", "Ninja", "Treefolk", "Food"):
        return cls
    for a, b in (("f", "ves"), ("fe", "ves"), ("man", "men")):
        if cls.endswith(a) and cls != "Human":
            return cls[:-len(a)] + b
    if cls.endswith("y") and cls[-2:-1] not in "aeiou":
        return cls[:-1] + "ies"
    if cls == "Hero":
        return "Heroes"
    return cls + ("es" if cls.endswith(("s", "x", "ch", "sh")) else "s")
