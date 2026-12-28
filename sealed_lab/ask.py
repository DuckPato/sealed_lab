"""Questions in plain English about a set's games: the sentence is read into a `Query` (this module), `ask_data` works out the numbers.

    "graph avg winrate for conquest mission against number of artifacts in deck"
        -> win rate of the decks with Conquest Mission, by the number of artifacts in the deck

A small grammar, not a language model: it runs on the user's computer, gives the same answer every time, and says which words it did not
use.  Steps:
  1. the sentence is cut into words; phrases are looked up, longest first, among the words of the grammar (`LEXICON`), the set's kinds of card
     (types, creature types, colors, rarities, keywords, roles, mana values) and the set's card names;
  2. words that are left over are matched to card names and grammar words with a typing error or a part of the name ("locutus");
  3. each thing found gets its place from the words before it: "by / against / per ..." makes it the axis, "with / at least 8 ..." a condition,
     "A vs B" and "split by" the lines of the chart.
`describe` writes a Query back as a sentence that reads into the same Query: it is what the page shows as "Read as".
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any

import polars as pl

from sealed_lab import config, role_rules, themes

WUBRG = "WUBRG"
COLOR_WORDS = {"white": "W", "blue": "U", "black": "B", "red": "R", "green": "G"}
COLOR_NAME = {v: k for k, v in COLOR_WORDS.items()}
GUILDS = {"azorius": "WU", "dimir": "UB", "rakdos": "BR", "gruul": "RG", "selesnya": "WG", "orzhov": "WB", "izzet": "UR", "golgari": "BG", "boros": "WR",
          "simic": "UG", "esper": "WUB", "grixis": "UBR", "jund": "BRG", "naya": "WRG", "bant": "WUG", "abzan": "WBG", "jeskai": "WUR", "sultai": "UBG",
          "mardu": "WBR", "temur": "URG"}
RANKS = ("bronze", "silver", "gold", "platinum", "diamond", "mythic")
RARITIES = ("common", "uncommon", "rare", "mythic")
_QUALIFIER = tuple(e for e in config.COMPETITIVE_SEALED_EVENTS if e.startswith("Qualifier"))          # Play-In (Bo1, Bo3) and the Weekend days
# format key -> (words, 17Lands events)
FORMATS: dict[str, tuple[str, tuple[str, ...]]] = {
    "premier": ("Premier Draft", ("PremierDraft",)), "trad": ("Traditional Draft", ("TradDraft",)), "bo1": ("Sealed Bo1", ("Sealed",)),
    "bo3": ("Sealed Bo3", ("TradSealed",)), "picktwo": ("Pick Two Draft", ("PickTwoDraft", "PickTwoTradDraft")), "contender": ("Contender Draft", ("ContenderDraft",)),
    "direct": ("Arena Direct Sealed", ("ArenaDirect_Sealed",)), "qualifier": ("Qualifier Sealed", _QUALIFIER),
    "drafts": ("all drafts", ("PremierDraft", "TradDraft", *config.EXTRA_DRAFT_EVENTS, *config.COMPETITIVE_DRAFT_EVENTS)),
    "sealeds": ("all Sealed", ("Sealed", "TradSealed", *config.COMPETITIVE_SEALED_EVENTS)),
    "all": ("all formats", ()),
}
MAX_TOP = 40
TOP = 15
NUMERIC = ("count", "turns", "mulligans", "skill", "mv", "ncolors", "size", "week", "day")
DIM_TEXT = {"colors": "color pair", "rank": "rank", "week": "week", "day": "day", "play": "play or draw", "opp": "opponent colors", "turns": "game length",
            "mulligans": "mulligans", "format": "format", "splash": "splash", "skill": "player skill", "mv": "average mana value", "ncolors": "number of colors",
            "size": "deck size"}


@dataclass(frozen=True)
class Kind:
    """Something a deck has a number of: one card, or all the cards of a kind."""
    text: str                         # as `describe` writes it ("artifact creatures", "Conquest Mission")
    ids: tuple[int, ...] = field(compare=False)
    note: str = field(default="", compare=False)          # what is counted, for the reader
    card: bool = False
    others: tuple[str, ...] = field(default=(), compare=False)           # other cards the same words could mean
    word: str = field(default="", compare=False)          # the words of the question it was read from
    quote: bool = field(default=False, compare=False)     # a card named like a word of the grammar or a kind ("Vulcan"): written in quotes


@dataclass(frozen=True)
class Dim:
    """What the axis or the lines of the chart are."""
    name: str                         # a key of DIM_TEXT, "count" (of `kind`), "has" (`kind` or not), "card" (each card of `kind`), "cards" (each of `only`)
    kind: Kind | None = None
    only: tuple = ()                  # just these values


@dataclass(frozen=True)
class Where:
    """A condition: `name` as in Dim, or "days"."""
    name: str
    kind: Kind | None = None
    lo: float | None = None
    hi: float | None = None
    values: tuple = ()                # ranks, colors, True / False, "many" / "few", "first" / "last"


@dataclass(frozen=True)
class Query:
    measure: str = "winrate"          # winrate | share | average | turns | mulligans
    of: Dim | None = None             # what "average" is of
    axis: Dim | None = None
    series: Dim | None = None
    where: tuple[Where, ...] = ()
    fmt: str = "bo1"
    hand: str = ""                    # "" = the deck has the card | "drawn" | "opening"
    adjust: bool = False              # at equal player skill
    worst: bool = False
    top: int = TOP


@dataclass
class Reading:
    """What became of a sentence.  `query` is None when it holds nothing to look up."""
    query: Query | None
    unread: list[str] = field(default_factory=list)       # words without a meaning here
    notes: list[str] = field(default_factory=list)        # what the reader should know about how it was read
    text: str = ""                    # `describe(query)`
    named_fmt: bool = False           # the sentence says which format


class NotUnderstood(ValueError):
    """The sentence holds nothing this page can look up; the message says what it can."""


# ------------------------------------------------------------------------------------------------ words
_NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
                                      "nineteen twenty".split())}


def _plain(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-"))
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def name_words(name: str) -> tuple[str, ...]:
    """A card name as the words of a sentence: "U.S.S. Cerritos, Following Up" -> uss cerritos following up."""
    return tuple(re.sub(r"[^a-z0-9]+", " ", re.sub(r"['.]", "", _plain(name).lower())).split())


def split_words(text: str) -> list[str]:
    """The words of a sentence, in their own upper or lower case, with signs written out ("8+" -> 8 or more)."""
    t = _plain(text)
    for word, how in (("past|after|beyond", "more than"), ("before", "less than"), ("by", "at most")):              # "games that go past turn 10"
        t = re.sub(rf"\b(?:{word})\s+turn\s+(\d+)\b", rf" with {how} \1 turns ", t, flags=re.I)
    t = re.sub(r"\+1\s*/\s*\+1", " plusone ", t)
    t = re.sub(r"\b17\s?lands(?:\.com)?\b(?!\s+(?:deck|vs|or|and|by|in|win))", " ", t) if re.search(r"\b17lands", t, re.I) else t
    t = re.sub(r"(\d)\s*\+", r"\1 or more ", t)
    t = re.sub(r"(\d)\s*-\s*(\d)", r"\1 to \2", t)
    t = re.sub(r">=|=>|≥", " at least ", t)
    t = re.sub(r"<=|=<|≤", " at most ", t)
    t = t.replace(">", " more than ").replace("<", " less than ").replace("=", " exactly ").replace("%", " pct ").replace("#", " number of ").replace("&", " and ")
    t = re.sub(r"\bw/o\b", " without ", t, flags=re.I)
    t = re.sub(r"\bw/(?=\s|\w)", " with ", t, flags=re.I)
    t = t.replace("'", "")
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", "", t)
    return re.sub(r"[^A-Za-z0-9.]+", " ", t).split()


def _p(kind: str, value: Any, *phrases: str) -> dict:
    return {tuple(p.split()): (kind, value) for p in phrases}


LEXICON: dict[tuple[str, ...], tuple[str, Any]] = {
    # what is measured
    **_p("measure", "winrate", "win rate", "winrate", "win rates", "winrates", "win pct", "win percentage", "win percent", "winning percentage", "win ratio", "wins", "win",
         "winning", "won", "performance", "perform", "performs", "performing", "how good", "how well", "success rate", "success", "win more", "wins more", "win most", "win the most"),
    **_p("measure", "share", "play rate", "playrate", "play rates", "popularity", "popular", "how popular", "how often", "how common", "how frequently", "share", "share of decks", "share of games",
         "share of the decks", "frequency", "pct of decks", "percentage of decks", "percent of decks", "percentage of the decks", "percentage of games", "percent of games", "pct of games", "percentage of the games", "fraction of games", "fraction of decks", "percentage", "meta share", "metagame share", "distribution", "histogram",
         "how many decks", "number of decks", "how many games", "number of games", "metagame", "inclusion rate"),
    **_p("bestshare", None, "most played", "most popular", "most common", "most used", "played most", "played the most"),
    **_p("measure", "mulligans", "mulligan rate", "mull rate", "how often do players mulligan"),
    **_p("avg", None, "average", "avg", "mean", "averages", "typical", "on average"),
    # dimensions
    **_p("dim", "colors", "color", "colors", "colour", "colours", "color pair", "color pairs", "colour pair", "colour pairs", "archetype", "archetypes", "color combination",
         "color combinations", "deck color", "deck colors", "guild", "guilds", "pair", "pairs", "main colors"),
    **_p("dim", "ncolors", "number of colors", "how many colors", "number of main colors", "number of colours", "color count"),
    **_p("dim", "rank", "rank", "ranks", "player rank", "ranked tier", "rank tier"),
    **_p("dim", "week", "week", "weeks", "weekly", "over time", "time", "trend", "over the season", "by time"),
    **_p("dim", "day", "day", "days", "daily", "date", "dates"),
    **_p("dim", "play", "play draw", "play or draw", "play and draw", "play vs draw", "play versus draw", "play first or draw", "play first or draw first", "going first or second", "go first or second",
         "first or second", "on the play or draw", "on the play or on the draw", "on the play vs on the draw", "on the play vs draw", "on the play and on the draw", "play or draw first",
         "going first vs second", "going first vs going second", "who goes first", "on play or draw"),
    **_p("dim", "opp", "opponent color", "opponent colors", "opponents colors", "opponents color", "opposing colors", "opponent color pair", "opponents color pair", "opponent archetype", "opponents archetype",
         "opponents deck", "opponent colours", "opponents colours", "opposing color pair", "matchup", "matchups", "opponent", "opponents"),
    **_p("dim", "turns", "game length", "turns", "turn", "number of turns", "length of the game", "length of game", "length of games", "how long", "game duration", "long the game", "how many turns", "duration"),
    **_p("dim", "mulligans", "mulligans", "mulligan", "number of mulligans", "mulligan count", "mulliganed", "mulls", "how many mulligans"),
    **_p("dim", "format", "format", "formats", "event", "events", "event type"),
    **_p("dim", "splash", "splash", "splashes", "splashing", "splash color", "splash colors", "splashed", "a splash"),
    **_p("dim", "skill", "player skill", "skill", "skill level", "players skill", "player win rate", "players win rate", "player winrate", "player strength", "player level"),
    **_p("dim", "mv", "mana value", "mana cost", "mana values", "mana costs", "average mana value", "avg mana value", "average cmc", "avg cmc", "average mv", "avg mv", "average mana cost", "avg mana cost", "mana curve", "curve", "mean mana value", "average converted mana cost"),
    **_p("dim", "size", "deck size", "cards in deck", "cards in the deck", "number of cards in deck", "number of cards in the deck", "decksize", "size of the deck"),
    # cues
    **_p("cue", "by", "by", "per", "for each", "for every", "each", "every", "depending on", "dependent on", "as a function of", "as function of", "according to", "based on", "across", "in relation to", "relative to", "over",
         "with respect to", "for different", "for various", "grouped by", "on the x axis", "x axis", "correlation", "correlate", "relationship", "relation", "affect", "affects", "impact", "effect of", "effect", "influence", "influences",
         "change with", "changes with", "change", "changes", "scale with", "scales with", "matter", "matters", "gets better with", "get better with", "better with", "improve with", "improves with"),
    **_p("cue", "split", "split by", "split", "broken down by", "separated by", "separately for", "separate lines for", "lines for", "one line per", "a line per", "grouped into", "colored by"),
    **_p("cue", "against", "against", "facing", "when facing", "playing against", "versus opponents", "against opponents", "beating"),
    **_p("cue", "vs", "vs", "versus", "v", "or", "compared to", "compared with", "rather than", "instead of", "better than", "worse than", "stronger than", "weaker than"),
    **_p("cue", "and", "and", "also", "plus", "as well as", "together with", "alongside"),
    **_p("cue", "compare", "compare", "comparison", "difference between", "comparing"),
    **_p("cue", "with", "with", "having", "that have", "that play", "playing", "running", "containing", "including", "that run", "that include", "contain", "contains", "has", "have", "run", "runs", "using", "include", "includes",
         "which have", "which play", "that contain", "when playing", "when i have", "if i have", "when you have", "if you have", "if there are", "when there are"),
    **_p("cue", "without", "without", "not playing", "with no", "no", "lacking", "excluding", "that dont play", "that do not play", "without any", "not running", "not"),
    **_p("cue", "both", "with and without", "with or without", "with vs without", "with versus without", "with without", "with compared to without"),
    **_p("cue", "number", "number of", "the number of", "count of", "amount of", "nr of", "quantity of", "total", "total number of", "numbers of", "num", "number", "amount"),
    **_p("cue", "howmany", "how many"),
    **_p("cue", "copies", "copies of", "copy of", "copies", "number of copies of", "number of copies", "how many copies of", "copy"),
    **_p("cue", "more", "more", "fewer", "less", "extra", "additional", "another", "increasing", "growing", "good with", "good in", "work with", "works with", "works well with", "work well with", "goes well with", "go well with", "good together with"),
    **_p("cue", "best", "best", "top", "strongest", "highest", "best performing", "good"),
    **_p("cue", "worst", "worst", "weakest", "lowest", "bottom", "worst performing"),
    **_p("cue", "which", "which", "what", "list", "list of", "show all"),
    **_p("many", "many", "many", "lots of", "a lot of", "plenty of", "heavy", "loads of", "a high number of", "high"),
    **_p("many", "few", "few", "a few", "not many", "hardly any", "light", "a low number of", "low"),
    **_p("post", "count", "count", "counts"),
    **_p("deck", None, "deck", "decks", "pool", "pools", "list", "lists", "build", "builds"),
    **_p("cardword", None, "card", "cards", "spell", "spells"),
    # values
    **_p("play", True, "on the play", "on play", "play first", "playing first", "going first", "go first", "being on the play", "when on the play", "goes first"),
    **_p("play", False, "on the draw", "on draw", "draw first", "drawing first", "going second", "go second", "being on the draw", "when on the draw", "play second", "goes second"),
    **_p("playmore", None, "play more", "run more", "play fewer", "play less", "run fewer", "use more", "use fewer", "play extra"),
    **_p("hand", "drawn", "when drawn", "drawn", "in hand", "when in hand", "games in hand", "once drawn", "if drawn", "when i draw it", "when you draw it", "when seen", "gih wr", "gih", "gihwr", "when it is drawn", "gih win rate"),
    **_p("hand", "opening", "in opening hand", "in the opening hand", "opening hand", "when in the opening hand", "in the starting hand", "starting hand", "oh wr", "opening hand win rate", "in opening hands"),
    **_p("hand", "deck", "when in the deck", "when in deck", "when played", "gp wr", "in the main deck", "maindeck", "main deck", "maindecked", "when maindecked"),
    **_p("adjust", True, "at equal player skill", "at equal skill", "equal skill", "skill adjusted", "adjusted for skill", "adjusted for player skill", "adjusting for skill", "adjusting for player skill", "for equal players", "same player skill",
         "controlling for skill", "controlling for player skill", "adjusted"),
    **_p("skillv", "many", "good players", "strong players", "top players", "best players", "skilled players", "better players"),
    **_p("skillv", "few", "weak players", "bad players", "worse players", "unskilled players", "new players"),
    **_p("fmt", "premier", "premier draft", "premier drafts", "premier", "draft", "drafts", "drafting", "bo1 draft", "draft bo1", "best of one draft", "limited draft"),
    **_p("fmt", "trad", "traditional draft", "trad draft", "bo3 draft", "draft bo3", "best of three draft", "traditional drafts", "best of 3 draft"),
    **_p("fmt", "sealed", "sealed"), **_p("fmt", "bo1", "sealed bo1", "bo1 sealed", "best of one sealed", "best of 1 sealed", "sealed best of one", "sealed best of 1"),
    **_p("fmt", "bo3", "sealed bo3", "bo3 sealed", "traditional sealed", "trad sealed", "best of three sealed", "best of 3 sealed", "sealed best of three", "sealed best of 3"),
    **_p("bo", "bo1", "bo1", "best of one", "best of 1"), **_p("bo", "bo3", "bo3", "best of three", "best of 3", "traditional"),
    **_p("fmt", "picktwo", "pick two draft", "pick two", "pick 2 draft", "pick 2"), **_p("fmt", "contender", "contender draft", "contender"),
    **_p("fmt", "direct", "arena direct", "arena direct sealed"), **_p("fmt", "qualifier", "qualifier", "qualifier sealed", "qualifiers", "qualifier play in", "qualifier weekend", "qualifier weekend sealed", "arena championship qualifier"),
    **_p("fmt", "drafts", "all drafts", "all draft", "any draft"), **_p("fmt", "sealeds", "all sealed", "any sealed"),
    **_p("fmt", "all", "all formats", "every format", "any format", "all games", "all events", "overall", "draft and sealed together"),
    # words that say a win rate is asked for without being one ("how many lands should I play")
    **_p("winish", None, "should", "should i play", "should i run", "need", "needs", "want", "wants", "optimal", "ideal", "enough", "right", "better", "get better", "gets better", "is it better", "worth", "correct", "improve", "improves"),
    # not in the games
    **_p("other", "my", "my", "mine", "i won", "my decks", "my own"),
    **_p("other", "picks", "pick", "picks", "picked", "first pick", "pick order", "ata", "alsa", "wheel", "wheels", "pack", "packs", "last seen", "taken"),
    **_p("other", "quick", "quick draft", "quickdraft"),
    **_p("other", "winners", "winning deck", "winning decks", "losing deck", "losing decks", "trophy deck", "trophy decks", "trophy", "trophies", "7 win deck", "7 win decks", "undefeated decks", "undefeated"),
    **_p("avgdeck", None, "average deck", "avg deck", "typical deck", "average decks", "typical decks"),
}
IGNORED = set("""graph plot chart draw show display give tell me us please can could would you i we the a an of in on for to at from is are was were be been do does did it its their them they that this these those there then
than as if when while so just also about see like make visualize visualise create build line bar table data set sets how what who whose where why my your our dependence function against number value values rate rates get gets
got go goes any some all only more most x y axis vs versus play plays played game games player players level tier using use used have has if into out up between look find compute calculate query question according
last lasts lasting go goes different various one being same main contain it's lets let want know much many good result results stats statistics statistic get chance chances odds likely really actually overall total 17lands season limited magic mtg arena
matches match put here compared each during within based whether with number not but by under rated having come comes people everyone anyone whats hows whos worse longer shorter""".split())
_CMP_LO = {("at", "least"): 0, ("atleast",): 0, ("minimum",): 0, ("min",): 0, ("no", "less", "than"): 0, ("no", "fewer", "than"): 0, ("more", "than"): 1, ("over",): 1, ("above",): 1, ("greater", "than"): 1, ("higher", "than"): 1, ("longer", "than"): 1}
_CMP_HI = {("at", "most"): 0, ("max",): 0, ("maximum",): 0, ("up", "to"): 0, ("no", "more", "than"): 0, ("less", "than"): 1, ("fewer", "than"): 1, ("under",): 1, ("below",): 1, ("lower", "than"): 1, ("shorter", "than"): 1}
_POST_LO = (("or", "more"), ("or", "higher"), ("or", "greater"), ("or", "above"), ("and", "up"), ("and", "above"), ("and", "more"), ("or", "over"), ("plus",))
_POST_HI = (("or", "less"), ("or", "fewer"), ("or", "lower"), ("or", "below"), ("and", "below"), ("or", "under"), ("and", "less"))


def _num(w: str) -> float | None:
    if w in _NUMBERS:
        return float(_NUMBERS[w])
    try:
        return float(w)
    except ValueError:
        return None


@dataclass
class Range:
    lo: float | None
    hi: float | None
    pct: bool = False
    several: bool = False              # "16 or 17": both are asked for, not just the span


def read_range(w: list[str], i: int) -> tuple[Range, int] | None:
    """A number or a range of numbers at word i, and the index after it."""
    def after(table):
        for ph, strict in table.items():
            if tuple(w[i:i + len(ph)]) == ph and i + len(ph) < len(w) and _num(w[i + len(ph)]) is not None:
                j = i + len(ph)
                v = _num(w[j])
                pct = j + 1 < len(w) and w[j + 1] == "pct"
                return v, strict, pct, j + (2 if pct else 1)
        return None

    step = lambda v, pct: 0.0 if pct or v != int(v) else 1.0  # noqa: E731
    if (r := after(_CMP_LO)):
        v, strict, pct, j = r
        return Range(v + strict * step(v, pct), None, pct), j
    if (r := after(_CMP_HI)):
        v, strict, pct, j = r
        return Range(None, v - strict * step(v, pct), pct), j
    if w[i] in ("exactly", "just", "only") and i + 1 < len(w) and _num(w[i + 1]) is not None:
        return Range(_num(w[i + 1]), _num(w[i + 1])), i + 2
    k = i + 1 if w[i] in ("between", "from") else i
    if k >= len(w) or (v := _num(w[k])) is None:
        return None
    j = k + 1
    pct = j < len(w) and w[j] == "pct"
    j += pct
    for ph in _POST_LO:
        if tuple(w[j:j + len(ph)]) == ph:
            return Range(v, None, pct), j + len(ph)
    for ph in _POST_HI:
        if tuple(w[j:j + len(ph)]) == ph:
            return Range(None, v, pct), j + len(ph)
    got, several = [v], False
    while j < len(w):                                    # "16 to 18", "16 or 17", "16 vs 17", "16, 17 and 18"
        joined = w[j] in ("to", "or", "vs", "versus", "and", "through")
        nxt = j + 1 if joined else j
        if nxt >= len(w) or (u := _num(w[nxt])) is None:
            break
        several |= w[j] not in ("to", "through") and w[i] not in ("between", "from")
        got.append(u)
        j = nxt + 1
        if j < len(w) and w[j] == "pct":
            pct, j = True, j + 1
    return Range(min(got), max(got), pct, several), j


# ------------------------------------------------------------------------------------------------ the set's own words
@dataclass(frozen=True)
class Pred:
    """A word (or phrase) for some cards of the set."""
    one: str                          # "artifact"
    many: str                         # "artifacts"
    ids: frozenset
    note: str = ""
    noun: bool = True                 # can end a phrase ("artifacts"); False = "red", "cheap"
    tail: bool = False                # stands after the noun: "with flash", "with mana value 5 or more"


class Vocab:
    """The words of one set: card names and kinds of card, from its card table."""

    def __init__(self, set_code: str, cards: pl.DataFrame, plays: dict[int, int] | None = None, sets: dict[str, str] | None = None, events: tuple[str, ...] = ()):
        self.set_code = set_code.upper()
        self.plays = plays or {}
        self.sets = {c.upper(): n for c, n in (sets or {}).items()}
        self.events = tuple(events)
        self.rows = {int(r["card_id"]): r for r in cards.to_dicts()}
        self.names: dict[tuple[str, ...], list[int]] = {}
        self.parts: dict[str, set[int]] = {}               # single words of the names
        self.kinds: dict[tuple[str, ...], Pred] = {}
        for cid, r in self.rows.items():
            nm = str(r["name"])
            full = {nm, *nm.split(" // ")}
            for n in full | {x.split(",")[0] for x in full} | ({nm + "s"} if r.get("is_basic") and not nm.endswith("s") else set()):
                key = name_words(n)
                if key and (n in full or len(" ".join(key)) >= 4):
                    self.names.setdefault(key, []).append(cid)
            for w in name_words(nm):
                if len(w) >= 4 and w not in IGNORED:
                    self.parts.setdefault(w, set()).add(cid)
        for ids in self.names.values():
            ids.sort(key=lambda c: -self.plays.get(c, 0))
        self._kinds()
        self._joined = {" ".join(k): k for k in self.names}

    def name(self, cid: int) -> str:
        return str(self.rows[cid]["name"])

    def _add(self, one: str, many: str, ids, note: str, *extra: str, noun: bool = True, tail: bool = False) -> None:
        ids = frozenset(ids)
        if not ids:
            return
        p = Pred(one, many, ids, note, noun, tail)
        for t in (one, many, *extra):
            k = tuple(split_words(t.lower()))
            if k not in LEXICON or t in extra:
                self.kinds.setdefault(k, p)

    def _kinds(self) -> None:
        R = self.rows.values()
        typed = lambda t: {int(r["card_id"]) for r in R if re.search(rf"\b{t}\b", str(r.get("types") or ""))}  # noqa: E731
        lands = {int(r["card_id"]) for r in R if r.get("is_land")}
        basics = {int(r["card_id"]) for r in R if r.get("is_basic")}
        spells = set(self.rows) - lands
        line = "cards with {} on their type line".format
        self._add("land", "lands", lands, "every land, basic lands included")
        self._add("basic land", "basic lands", basics, "", "basics", "basic")
        self._add("nonbasic land", "nonbasic lands", lands - basics, "", "nonbasics", "non basic lands", "non basic land", "nonbasic", "dual lands", "duals", "dual")
        self._add("nonland card", "nonland cards", spells, "", "nonland", "nonlands", "non land cards", "non lands", "nonland spells")
        cre = typed("Creature")
        self._add("noncreature spell", "noncreature spells", spells - cre, "every card that is neither a creature nor a land", "noncreature", "noncreatures", "non creature", "non creatures", "non creature spells",
                  "non creature spell", "noncreature cards", "non creature cards")
        for t, many, *x in (("Artifact", "artifacts", "artefact", "artefacts"), ("Creature", "creatures"), ("Enchantment", "enchantments"), ("Instant", "instants"), ("Sorcery", "sorceries"),
                            ("Planeswalker", "planeswalkers", "walkers"), ("Battle", "battles"), ("Legendary", "legendary cards", "legends", "legendaries", "legendary")):
            ids = typed(t) & spells
            self._add(t.lower(), many, ids, line(t), *x)
        self._add("instant or sorcery", "instants and sorceries", (typed("Instant") | typed("Sorcery")) & spells, line("Instant or Sorcery"), "instants or sorceries", "instant and sorcery", "instants sorceries", "instant sorcery")
        for t, ids in self._subtypes().items():
            many = t if t in ("Equipment", "Spacecraft") else themes.kind_label(t)
            low = [t.lower(), many.lower(), t.lower() + "s"]
            self._add(t, many, ids, line(t), *([low[2]] if tuple(low[2].split()) not in LEXICON else []))
        for w, c in COLOR_WORDS.items():
            self._add(w, f"{w} cards", {i for i, r in self.rows.items() if c in str(r.get("colors") or "") and i not in lands}, f"cards that are {w}, multicolor ones included", noun=False)
        self._add("colorless", "colorless cards", {i for i in spells if not self.rows[i].get("colors")}, "", "colourless", noun=False)
        self._add("multicolor", "multicolor cards", {i for i in spells if len(str(self.rows[i].get("colors") or "")) > 1}, "cards of two or more colors", "multicolored", "multicolour", "gold cards", "gold card", "multi color", noun=False)
        for r in RARITIES:
            many = r + "s"
            self._add(r, many, {i for i in self.rows if str(self.rows[i].get("rarity") or "") == r and i not in basics}, "", f"{r} cards")
        self._add("cheap", "cheap cards", {i for i in spells if (self.rows[i].get("mana_value") or 0) <= 2}, "cards with mana value 2 or less", noun=False)
        self._add("expensive", "expensive cards", {i for i in spells if (self.rows[i].get("mana_value") or 0) >= 5}, "cards with mana value 5 or more", noun=False)
        kws: dict[str, set[int]] = {}
        for i, r in self.rows.items():
            for k in str(r.get("keywords") or "").split(","):
                if len(k.strip()) > 2:
                    kws.setdefault(k.strip().lower(), set()).add(i)
        fly = kws.get("flying", set()) & cre
        self._add("flier", "fliers", fly, "creatures with flying", "flyer", "flyers", "flying creatures", "flying creature", "evasive creatures")
        for k, ids in kws.items():
            if len(ids) >= 2 and k not in ("double", "enchant", "equip", "food", "treasure"):
                self._add(f"with {k}", f"cards with {k}", ids, "", k, f"{k} cards", noun=False, tail=True)
        self._add("with +1/+1 counters", "cards with +1/+1 counters", {i for i, r in self.rows.items() if "+1/+1 counter" in str(r.get("oracle_text") or "")}, "cards whose text names +1/+1 counters", "+1/+1 counters", "+1/+1 counter",
                  noun=False, tail=True)
        self.covered = role_rules.covered(self.set_code)
        if self.covered:
            roles: dict[str, set[int]] = {}
            for i in spells:
                for r in role_rules.card_roles(self.set_code, self.name(i)):
                    roles.setdefault(r, set()).add(i)
            for keys, one, many, *x in ((("removal",), "removal spell", "removal spells", "removal", "removals", "kill spells"), (("trick",), "combat trick", "combat tricks", "trick", "tricks"),
                                        (("counter",), "counterspell", "counterspells", "counter magic"), (("sweeper",), "sweeper", "sweepers", "board wipes", "wraths", "board wipe"),
                                        (("card_advantage",), "card-advantage card", "card-advantage cards", "card advantage", "card draw"),
                                        (("ramp_fixing",), "ramp or fixing card", "ramp or fixing cards", "fixing", "fixers", "fixer", "ramp", "mana fixing"),
                                        (("token_maker",), "token maker", "token makers", "tokens"), (("lifegain",), "life-gain card", "life-gain cards", "life gain", "lifegain"),
                                        (("bomb_early", "bomb_late"), "bomb", "bombs")):
                self._add(one, many, set().union(*(roles.get(k, set()) for k in keys)), "from the app's own list of card roles", *x)

    def _subtypes(self) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for i, r in self.rows.items():
            if r.get("is_basic"):
                continue
            for face in str(r.get("types") or "").split("//"):
                for t in face.replace(" - ", " — ").partition("—")[2].split():
                    if t[:1].isupper() and len(t) > 2:
                        out.setdefault(t, set()).add(i)
        return out

    def mana_value(self, r: Range) -> Pred:
        ids = {i for i, c in self.rows.items() if not c.get("is_land") and (r.lo is None or (c.get("mana_value") or 0) >= r.lo) and (r.hi is None or (c.get("mana_value") or 0) <= r.hi)}
        t = f"with mana value {range_text(r.lo, r.hi)}"
        return Pred(t, f"cards {t}", frozenset(ids), "", False, True)

    def power(self, r: Range) -> Pred:
        ids = {i for i, c in self.rows.items() if c.get("is_creature") and c.get("power") is not None and (r.lo is None or c["power"] >= r.lo) and (r.hi is None or c["power"] <= r.hi)}
        t = f"with power {range_text(r.lo, r.hi)}"
        return Pred(t, f"creatures {t}", frozenset(ids), "", False, True)

    def card(self, ids: list[int], word: str) -> Kind:
        ids = sorted(dict.fromkeys(ids), key=lambda c: -self.plays.get(c, 0))
        key = name_words(self.name(ids[0]))
        return Kind(self.name(ids[0]), (ids[0],), "", True, tuple(self.name(i) for i in ids[1:6]), word, key in self.kinds or key in LEXICON or len(key) == 1 and (key[0] in IGNORED or len(key[0]) < 4))


def range_text(lo: float | None, hi: float | None) -> str:
    n = lambda v: f"{v:g}"  # noqa: E731
    if lo is not None and hi is not None:
        return n(lo) if lo == hi else f"{n(lo)} to {n(hi)}"
    return f"{n(lo)} or more" if lo is not None else f"{n(hi or 0)} or less"


# ------------------------------------------------------------------------------------------------ sentence -> chunks
@dataclass
class Chunk:
    kind: str
    value: Any
    i: int
    j: int                            # words i..j-1 of the sentence


def find_set(text: str, sets: dict[str, str]) -> tuple[str, str]:
    """(set code named in the sentence or "", the sentence without it): "in TRK", "in Star Trek"."""
    found: list[str] = []
    out = text
    for code, name in sorted(sets.items(), key=lambda kv: -len(kv[1])):
        bare = re.sub(r"^(the|marvel)\s+", "", name, flags=re.I)
        for pat, fl in ((rf"\b{re.escape(name)}\b", re.I), (rf"\b{re.escape(bare)}\b", re.I) if len(bare) > 4 else (r"(?!)", 0), (rf"\b{code}\b", 0), (rf"\b(?:in|for|from|of|set)\s+{code}\b", re.I)):
            new = re.sub(rf"(?:\b(?:in|for|from|of|the|set)\s+)*{pat}(?:\s+set\b)?", " ", out, count=1, flags=fl) if fl == 0 else re.sub(rf"(?:\b(?:in|for|from|of|the|set)\s+)*(?:{pat})(?:\s+set\b)?", " ", out, count=1, flags=fl)
            if new != out:
                found.append(code)
                out = new
                break
    return (found[0] if found else ""), (out if found else text)


def _scan(words: list[str], quoted: dict[str, str], v: Vocab) -> list[Chunk]:
    low = [w.lower() for w in words]
    n = len(low)
    out: list[Chunk] = []
    i = 0
    other_win = sum(1 for k in range(n) if low[k].startswith("winr") or (low[k] == "win"))
    while i < n:
        w = low[i]
        if w in quoted:
            key = name_words(quoted[w])
            ids = v.names.get(key) or []
            if not ids:
                near = difflib.get_close_matches(" ".join(key), list(v._joined), n=1, cutoff=0.6)
                ids = v.names[v._joined[near[0]]] if near else []
            out.append(Chunk("card", v.card(ids, quoted[w]), i, i + 1) if ids else Chunk("unknown", quoted[w], i, i + 1))
            i += 1
            continue
        best: Chunk | None = None

        def take(kind, value, j, best=None):
            return Chunk(kind, value, i, j) if best is None or j > best.j else best

        for L in range(min(8, n - i), 0, -1):
            ph = tuple(low[i:i + L])
            if ph in LEXICON:
                best = take(*LEXICON[ph], i + L, best)
            if ph in v.kinds:
                best = take("pred", v.kinds[ph], i + L, best)
            if ph in v.names and (L > 1 or len(ph[0]) > 3) and not (L == 1 and ph[0] in IGNORED):
                best = take("card", v.card(v.names[ph], " ".join(ph)), i + L, best)
            if best:
                break
        # numbers: a mana value ("2-drops", "2 mana", "mana value 5 or more"), a power, or an amount
        for lead, make in ((("mana", "value"), v.mana_value), (("cmc",), v.mana_value), (("mv",), v.mana_value), (("mana", "cost"), v.mana_value), (("costing",), v.mana_value), (("that", "cost"), v.mana_value),
                           (("with", "power"), v.power), (("power",), v.power)):
            L = len(lead)
            if tuple(low[i:i + L]) == lead:
                k = i + L + (1 if i + L < n and low[i + L] in ("of", "is") else 0)
                if k < n and (r := read_range(low, k)):
                    best = take("pred", make(r[0]), r[1], best)
        if (r := read_range(low, i)):
            rg, j = r
            if j < n and low[j] in ("drop", "drops", "mana", "cmc", "mv") and not (low[j] == "mana" and j + 1 < n and low[j + 1] == "value"):
                best = take("pred", v.mana_value(rg), j + 1, best)
            elif j < n and low[j] in ("color", "colors", "colour", "colored", "coloured") and max(rg.lo or 0, rg.hi or 0) <= 5:
                best = take("ncolors", rg, j + 1, best)
            else:
                best = take("amount", rg, j, best)
        if w in ("mono", "monocolored", "monocolor") and i + 1 < n:
            c = COLOR_WORDS.get(low[i + 1]) or (low[i + 1].upper() if len(low[i + 1]) == 1 and low[i + 1].upper() in WUBRG else "")
            best = take("colors", ("mono", c), i + 2, best) if c else take("ncolors", Range(1, 1), i + 1, best)
        if w == "multicolor" and i + 1 < n and low[i + 1] in ("deck", "decks"):
            best = Chunk("ncolors", Range(3, None), i, i + 1)
        if w in COLOR_WORDS:
            best = Chunk("colorword", COLOR_WORDS[w], i, i + 1) if best is None or best.j == i + 1 else best
        if w in GUILDS:
            best = Chunk("colors", ("is", GUILDS[w]), i, i + 1)
        elif 2 <= len(w) <= 5 and set(w.upper()) <= set(WUBRG) and len(set(w)) == len(w) and (best is None or w == "wr"):
            pair = "".join(c for c in WUBRG if c in w.upper())
            nxt = low[i + 1] if i + 1 < n else ""
            if w != "wr" or nxt in ("deck", "decks", "pair") or other_win:
                best = Chunk("colors", ("is", pair), i, i + 1)
        if w == "wr" and best is None:
            best = Chunk("measure", "winrate", i, i + 1)
        if w in RANKS or w == "plat":
            r = "platinum" if w == "plat" else w
            if w not in ("gold", "mythic") or not _names_cards(low, i, v, out):
                more = i + 1 < n and low[i + 1] in ("rank", "ranked", "players", "player", "tier", "level")
                best = Chunk("rank", r, i, i + 1 + more) if best is None or best.j == i + 1 else best
        # "first 5 days", "last week"
        if w in ("first", "last", "opening") and i + 1 < n:
            r = read_range(low, i + 1)
            k = r[1] if r else i + 1
            if k < n and low[k] in ("day", "days", "week", "weeks"):
                m = (r[0].hi or 1) if r else 1
                best = Chunk("days", ("last" if w == "last" else "first", m * (7 if low[k].startswith("week") else 1)), i, k + 1)
        if best is None:
            best = Chunk("skip" if w in IGNORED or w == "pct" else "unknown", words[i], i, i + 1)
        out.append(best)
        i = best.j
    return out


def _names_cards(low: list[str], i: int, v: Vocab, before: list[Chunk]) -> bool:
    """Whether "mythic" or "gold" at word i is about cards (a rarity, multicolor), not about the rank of the players."""
    nxt = tuple(low[i + 1:i + 2])
    if nxt and (nxt in v.kinds or nxt[0] in ("card", "cards", "spell", "spells") or nxt[0] in COLOR_WORDS):
        return True
    return bool(before) and (before[-1].kind == "cue" and before[-1].value in ("best", "worst", "which", "number", "howmany") or before[-1].kind == "amount") and nxt[:1] not in (("players",), ("rank",))


def _repair(chunks: list[Chunk], words: list[str], v: Vocab, notes: list[str]) -> list[Chunk]:
    """Unknown words: a card name with a typing error, a grammar word with one, or a part of a card name."""
    low = [w.lower() for w in words]
    names = list(v._joined)
    guard = 0
    while guard < 8:
        guard += 1
        bad = [c for c in chunks if c.kind == "unknown" and c.value == words[c.i]]
        if not bad:
            break
        best: tuple[float, int, int, str] | None = None
        for c in bad:                                    # card names over two or more words, with an error in one
            for a in range(max(0, c.i - 4), c.i + 1):
                for b in range(max(a + 2, c.i + 1), min(len(low), c.i + 5) + 1):
                    if any(low[k].startswith("zzq") for k in range(a, b)):
                        continue
                    s = " ".join(low[a:b])
                    for nm in difflib.get_close_matches(s, names, n=1, cutoff=0.86):
                        q = difflib.SequenceMatcher(None, s, nm).ratio() + 0.01 * (b - a)
                        if best is None or q > best[0]:
                            best = (q, a, b, nm)
        if best:
            _, a, b, nm = best
            chunks = [c for c in chunks if c.j <= a] + [Chunk("card", v.card(v.names[v._joined[nm]], " ".join(low[a:b])), a, b)] + [c for c in chunks if c.i >= b]
            continue
        c = bad[0]
        w = low[c.i]
        ids = v.parts.get(w)
        new: Chunk | None = None
        if ids:
            new = Chunk("card", v.card(list(ids), words[c.i]), c.i, c.j)
        elif len(w) >= 4:
            single = {k[0]: k for k in (*LEXICON, *v.kinds) if len(k) == 1 and len(k[0]) >= 4}
            m = difflib.get_close_matches(w, list(single), n=1, cutoff=0.82)
            part = difflib.get_close_matches(w, list(v.parts), n=1, cutoff=0.84 if len(w) > 5 else 0.9)
            r = lambda x: difflib.SequenceMatcher(None, w, x).ratio()  # noqa: E731
            if m and (not part or r(m[0]) >= r(part[0])):
                k = single[m[0]]
                new = Chunk(*(LEXICON[k] if k in LEXICON else ("pred", v.kinds[k])), c.i, c.j)
                notes.append(f"“{words[c.i]}” was read as “{m[0]}”.")
            elif part:
                new = Chunk("card", v.card(list(v.parts[part[0]]), words[c.i]), c.i, c.j)
        if new is None:
            new = Chunk("unknown", words[c.i] + " ", c.i, c.j)                     # (looked at: stays unknown)
        chunks = [new if x is c else x for x in chunks]
    return chunks


# ------------------------------------------------------------------------------------------------ chunks -> things with a place
@dataclass
class Thing:
    kind: str                         # np | card | dim | colors | rank | play | fmt | ncolors | days
    value: Any
    cues: list[str]                   # the cue words since the thing before
    near: str = ""                    # the cue right before it
    amount: Range | None = None
    level: str = ""                   # many | few
    deck: bool = False                # "artifact decks"


def _noun_phrases(chunks: list[Chunk], v: Vocab) -> list[Chunk]:
    """Runs of words for cards become one kind of card: "red artifact creatures", "instants or sorceries", "creatures with flash"."""
    out: list[Chunk] = []
    comparing = any(c.kind == "cue" and c.value == "compare" for c in chunks)
    i, n = 0, len(chunks)
    while i < n:
        c = chunks[i]
        run: list[Chunk] = []
        j = i
        while j < n and chunks[j].kind in ("pred", "colorword"):
            run.append(chunks[j])
            j += 1
            if j < n and chunks[j].kind == "skip" and str(chunks[j].value).lower() in ("cards", "card"):
                j += 1
        if not run:
            if c.kind == "cardword" and i + 2 < n and chunks[i + 1].kind == "cue" and chunks[i + 1].value == "with" and chunks[i + 2].kind == "pred" and chunks[i + 2].value.tail:
                i += 2                                    # "cards with flash"
                continue
            out.append(c)
            i += 1
            continue
        if all(x.kind == "colorword" for x in run):
            letters = [x.value for x in run]
            k = j
            while k + 1 < n and chunks[k].kind == "cue" and chunks[k].value == "and" and chunks[k + 1].kind == "colorword":      # "blue and red"
                letters.append(chunks[k + 1].value)
                k += 2
            counted = bool(out) and out[-1].kind == "cue" and out[-1].value in ("number", "howmany", "more")                       # "number of red"
            cards_next = counted or k < n and (chunks[k].kind == "cardword" or chunks[k].kind == "pred")
            if not cards_next:
                pair = "".join(x for x in WUBRG if x in letters)
                out.append(Chunk("colors", ("has" if len(pair) == 1 else "is", pair), run[0].i, chunks[k - 1].j))
                i = k
                continue
            if k > j:                                     # "red and green creatures"
                word = " or ".join(COLOR_NAME[x] for x in letters)
                ids = frozenset().union(*(v.kinds[(COLOR_NAME[x],)].ids for x in letters if (COLOR_NAME[x],) in v.kinds))
                run, j = [Chunk("pred", Pred(word, f"{word} cards", ids, "", False), run[0].i, chunks[k - 1].j)], k
                while j < n and chunks[j].kind == "pred":
                    run.append(chunks[j])
                    j += 1
        preds = [x.value if x.kind == "pred" else v.kinds.get((COLOR_NAME[x.value],)) for x in run]
        before_deck = j < n and chunks[j].kind == "deck"
        if before_deck and run[0].kind == "colorword" and len(run) > 1:       # "red artifact decks": red decks with many artifacts
            out.append(Chunk("colors", ("has", run[0].value), run[0].i, run[0].j))
            preds, run = preds[1:], run[1:]
        if j < n and chunks[j].kind == "cardword":
            j += 1
        while j + 1 < n and ((chunks[j].kind == "cue" and chunks[j].value == "with") or chunks[j].kind == "skip") and chunks[j + 1].kind == "pred" and chunks[j + 1].value.tail:     # "creatures with flash"
            preds.append(chunks[j + 1].value)
            j += 2
        preds = [p for p in preds if p is not None]
        kind = _kind(preds)
        while j + 1 < n and not comparing and chunks[j].kind == "cue" and chunks[j].value in ("and", "vs") and chunks[j + 1].kind == "pred" and _joins(preds, chunks[j + 1].value, out) \
                and not (j + 2 < n and chunks[j + 2].kind in ("pred",)):                              # "commons and uncommons"
            p = chunks[j + 1].value
            kind = Kind(f"{kind.text} and {p.many}", tuple(sorted(set(kind.ids) | p.ids)), "; ".join(x for x in (kind.note, p.note) if x))
            j += 2
        out.append(Chunk("np", kind, run[0].i, chunks[j - 1].j))
        i = j
    return out


def _joins(preds: list[Pred], p: Pred, before: list[Chunk]) -> bool:
    """"artifacts and enchantments" is one kind of card; "8 artifacts and creatures" too; lands never join with other cards."""
    return all(x.noun and not x.tail for x in preds) and p.noun and not p.tail and "land" not in p.one and not any("land" in x.one for x in preds)


def _kind(preds: list[Pred]) -> Kind:
    ids = frozenset.intersection(*(p.ids for p in preds))
    heads = [p for p in preds if not p.tail]
    tails = [p for p in preds if p.tail]
    if not heads:
        text = " ".join([tails[0].many, *(f"and {t.one}" for t in tails[1:])])
    else:
        nouns = [p for p in heads if p.noun]
        adj = [p.one for p in heads if not p.noun]
        rar = [p for p in nouns if p.one in RARITIES]
        if len(nouns) > 1 and rar:                        # "common creatures", not "creature commons"
            nouns = rar + [p for p in nouns if p not in rar]
        body = [p.one for p in nouns[:-1]] + ([nouns[-1].many] if nouns else [])
        text = " ".join(adj + body) if nouns else (heads[-1].many if len(heads) == 1 else " ".join(adj) + " cards")
        text = " ".join([text, *(t.one if k == 0 else f"and {t.one}" for k, t in enumerate(tails))])
    note = preds[0].note if len(preds) == 1 else ""
    return Kind(text, tuple(sorted(ids)), note)


def _things(chunks: list[Chunk], say: dict, words: list[str] | None = None) -> list[Thing]:
    """Chunks with their cues and amounts put together; the words about the measure go into `say`."""
    out: list[Thing] = []
    cues: list[str] = []
    near = ""
    amount: Range | None = None
    level = ""
    for k, c in enumerate(chunks):
        nxt = chunks[k + 1] if k + 1 < len(chunks) else None
        if c.kind == "cue":
            if c.value == "howmany":
                say["howmany"] = True
                cues.append("number")
            else:
                cues.append(c.value)
            near = cues[-1]
            if c.value in ("best", "worst"):
                say[c.value] = True
        elif c.kind == "measure":
            say.setdefault("measure", c.value)
            say["n_measures"] = say.get("n_measures", 0) + 1
            if c.value == "winrate" and say["measure"] != "winrate":
                say["measure2"] = True
            cues, near = [x for x in cues if x in ("compare", "both", "with", "without")], ""           # "lands against win rate", "best cards by win rate"
        elif c.kind == "playmore":                        # "do good players play more lands": the average number, not a win rate
            say["playmore"] = "measure" not in say
            cues += ["avg", "number"] if say["playmore"] else ["more"]
            near = cues[-1]
        elif c.kind == "bestshare":
            say["measure"], say["best"] = "share", True
            cues.append("best")
            near = "best"
        elif c.kind == "avg":
            if not (nxt and nxt.kind == "measure"):
                cues.append("avg")
                near = "avg"
        elif c.kind == "many":
            if out and c.value == "many" and near == "" and nxt is not None and nxt.kind == "deck" and out[-1].kind == "np":        # "artifact heavy decks"
                out[-1].level = "many"
            else:
                level = "both" if level and level != c.value else c.value                    # "few vs many artifacts"
        elif c.kind == "amount":
            if near in ("best", "worst") and c.value.lo is not None and c.value.lo == c.value.hi and c.value.lo >= 1:              # "top 10"
                say["top"] = int(c.value.lo)
            elif nxt is not None and nxt.kind in ("np", "card", "dim", "cue", "cardword") and not (nxt.kind == "cue" and nxt.value not in ("copies", "number", "more")):
                if nxt.kind == "cardword":
                    out.append(Thing("dim", "size", cues, near, c.value))
                    cues, near = [], ""
                else:
                    amount = c.value
            elif out and out[-1].kind in ("np", "card", "dim") and out[-1].amount is None and not cues:
                out[-1].amount = c.value                                                                                           # "number of artifacts at least 8"
            else:
                say.setdefault("loose", []).append(f"{range_text(c.value.lo, c.value.hi)}")
        elif c.kind == "post":
            if out and out[-1].kind in ("np", "card"):
                out[-1].cues.append("number")
        elif c.kind == "deck":
            if out and k and chunks[k - 1].kind == "np" and out[-1].amount is None and "number" not in out[-1].cues:
                out[-1].deck = True
        elif c.kind == "cardword":
            if near in ("best", "worst", "which") or (near == "with" and "which" in cues):
                out.append(Thing("dim", "card", cues, near))
                cues, near = [], ""
        elif c.kind == "hand":
            say["hand"] = c.value
        elif c.kind == "adjust":
            say["adjust"] = True
        elif c.kind == "avgdeck":
            say["avgdeck"] = True
        elif c.kind == "winish":
            say["winish"] = True
        elif c.kind == "bo":
            say["bo"] = c.value
        elif c.kind == "other" and c.value == "winners" and say.get("howmany"):            # "how many creatures do winning decks play": which number wins
            say["winish"] = True
        elif c.kind == "other":
            say.setdefault("other", []).append(c.value)
        elif c.kind == "skillv":
            out.append(Thing("dim", "skill", cues, near, None, c.value))
            cues, near = [], ""
        elif c.kind in ("np", "card", "dim", "colors", "rank", "play", "fmt", "ncolors", "days"):
            if c.kind == "dim" and [w.lower() for w in (words or [])[c.i:c.i + 2]] == ["how", "many"]:          # "how many colors do decks play"
                say["howmany"] = True
            if level == "both":
                cues, level = [x for x in cues if x != "vs"] + ["split"], ""
            out.append(Thing(c.kind, c.value, cues, near, amount, level))
            cues, near, amount, level = [], "", None, ""
        elif c.kind == "skip":
            continue
    if amount is not None:
        say.setdefault("loose", []).append(range_text(amount.lo, amount.hi))
    if say.get("avgdeck"):                                  # "how many artifacts are in the average deck with X"
        t = next((t for t in out if t.kind in ("np", "card", "dim") and "number" in t.cues), None)
        if t is not None:
            t.cues.append("avg")
    say["cues_left"] = cues
    return out


# ------------------------------------------------------------------------------------------------ things -> query
def parse(text: str, v: Vocab, default_fmt: str = "bo1") -> Reading:
    """Read a sentence about the set of `v`.  `default_fmt`: the format when the sentence names none."""
    quoted: dict[str, str] = {}

    def hide(m: re.Match) -> str:
        key = f"zzq{len(quoted)}"
        quoted[key] = m.group(1)
        return f" {key} "

    text = text.replace("“", '"').replace("”", '"')
    for r in v.rows.values():                             # a nickname inside a card's name is not a quoted card
        if '"' in str(r["name"]):
            text = re.sub(re.escape(r["name"]), lambda m: m.group(0).replace('"', ""), text, flags=re.I)
    words = split_words(re.sub(r'"([^"]{2,60})"', hide, text))
    if not words:
        raise NotUnderstood("Type a question first.")
    notes: list[str] = []
    chunks = _repair(_scan(words, quoted, v), words, v, notes)
    unread = [str(c.value).strip() for c in chunks if c.kind == "unknown"]
    chunks = _noun_phrases(chunks, v)
    say: dict = {}
    things = _things(chunks, say, words)
    q, unread = _assemble(things, say, v, default_fmt, notes, unread)
    if "my" in say.get("other", ()):
        notes.append("This page answers from every player's games on 17Lands, not from your own events (those are on the My Events tab).")
    if "picks" in say.get("other", ()):
        notes.append("Draft picks are not part of these games: the Draft side of the Report has them.")
    if "quick" in say.get("other", ()):
        notes.append("17Lands publishes no Quick Draft games for these sets.")
    if "winners" in say.get("other", ()):
        notes.append("This counts all decks, not only winning or trophy decks.  Ask for the win rate by a number to see what the winners do differently; Deck Search finds trophy decks.")
    if q is None and notes:
        raise NotUnderstood(" ".join(notes))
    if q is None:
        raise NotUnderstood("I found no card, kind of card or split in this question." + (f"  Not understood: {', '.join(unread)}." if unread else ""))
    for k in _kinds_of(q):
        if k.others or k.card and k.word and not set(name_words(k.word)) <= set(name_words(k.text)):              # one of several, or a corrected name
            notes.append(f"“{k.word}” was read as {k.text}.")
    return Reading(q, unread, notes, describe(q), any(t.kind == "fmt" for t in things) or "bo" in say)


def _kinds_of(q: Query) -> list[Kind]:
    out = [d.kind for d in (q.axis, q.series, q.of) if d is not None and d.kind is not None]
    out += [k for d in (q.axis, q.series) if d is not None and d.name == "cards" for k in d.only]
    out += [w.kind for w in q.where if w.kind is not None]
    return list({k.text: k for k in out}.values())


kinds_of = _kinds_of


def _assemble(things: list[Thing], say: dict, v: Vocab, default_fmt: str, notes: list[str], unread: list[str]) -> tuple[Query | None, list[str]]:
    dims: list[Dim] = []
    splits: list[Dim] = []
    where: list[Where] = []
    cards: list[tuple[Kind, str]] = []
    colors: list[tuple[str, str]] = []
    ranks: list[str] = []
    ranks_vs = False
    plays: list[bool] = []
    fmts: list[str] = []
    unread = list(unread)
    measure = say.get("measure")
    of: Dim | None = None
    pool: Kind | None = None
    list_cards = False
    bare: Kind | None = None                              # a kind of card with nothing said about it
    compare = False
    prev = ""

    def dim(d: Dim, t: Thing) -> None:
        (splits if t.near == "split" or "split" in t.cues else dims).append(d)

    def near_with(t: Thing) -> bool:
        return "with" in t.cues and "by" not in t.cues and "split" not in t.cues

    def span(t: Thing) -> Where:
        return Where("count", t.value, t.amount.lo, t.amount.hi)

    for n, t in enumerate(things):
        cue = t.cues
        family = t.kind
        vs = "vs" in cue and prev == family
        by = "by" in cue or "split" in cue or ("vs" in cue and prev != family) or "against" in cue
        compare |= "compare" in cue
        if t.kind in ("np", "card"):
            listed = t.kind == "np" and (t.near in ("best", "worst", "which") or ("best" in cue or "worst" in cue) and not by and "with" not in cue and "number" not in cue)
            counted = "number" in cue or "more" in cue or "copies" in cue
            if t.amount is not None:
                if t.amount.several and not any(d.name == "count" for d in dims):
                    dims.append(Dim("count", t.value))
                where.append(span(t))
            elif "both" in cue:
                dim(Dim("has", t.value), t)
            elif "without" in cue:
                where.append(Where("count", t.value, 0, 0))
            elif "avg" in cue and measure in (None, "winrate") and not by and of is None and not (measure == "winrate" and t.kind == "card"):
                measure, of = "average", Dim("count", t.value)
            elif counted and measure == "average" and not by and of is None:
                of = Dim("count", t.value)
            elif t.level or (t.deck and not by and not listed):
                where.append(Where("count", t.value, values=(t.level or "many",)))
            elif listed:
                pool, list_cards = t.value, True
            elif counted or (by and not vs):
                dim(Dim("count", t.value), t)
            elif t.kind == "card":
                cards.append((t.value, "vs" if vs else ""))
            elif "with" in cue or measure == "share" or "and" in cue and prev in ("np", "card") and where and where[-1].name == "count":
                where.append(Where("count", t.value, 1, None))
            else:
                bare = t.value if t.kind == "np" and not cue else None
                dim(Dim("count", t.value), t)
        elif t.kind == "dim":
            if t.value == "card":
                list_cards = True
            elif t.amount is not None and t.value in ("turns", "mulligans", "skill", "mv", "size"):
                r = t.amount
                s = 0.01 if t.value == "skill" and max(r.lo or 0, r.hi or 0) > 1 else 1.0
                if r.several:
                    dims.append(Dim(t.value))
                where.append(Where(t.value, None, None if r.lo is None else r.lo * s, None if r.hi is None else r.hi * s))
            elif t.level and t.value in ("turns", "skill", "mv", "mulligans") and not say.get("playmore"):
                where.append(Where(t.value, values=(t.level,)))
            elif t.value == "splash" and ("with" in cue or "without" in cue or "both" in cue or ("number" not in cue and not by)):
                dims.append(Dim("splash")) if "both" in cue else where.append(Where("splash", values=("without" not in cue,)))
            elif t.value == "mulligans" and measure == "share" and near_with(t):                          # "share of games with a mulligan"
                measure = "mulligans"
            elif "avg" in cue and t.value in ("turns", "mulligans") and measure in (None, "winrate") and not by:
                measure = t.value
            elif t.value == "turns" and measure is None and not by and any(x.kind == "dim" or "by" in x.cues for x in things[n + 1:]):
                measure = "turns"
            elif t.value == "mv" and measure is None and not by and (n == 0 and len(things) > 1):
                measure, of = "average", Dim("mv")
            else:
                dim(Dim(t.value), t)
        elif t.kind == "colors":
            if "against" in cue or ("vs" in cue and prev not in ("colors", "")):
                where.append(Where("opp", values=(t.value,)))
            else:
                colors.append(t.value)
        elif t.kind == "rank":
            ranks.append(t.value)
            ranks_vs |= vs
        elif t.kind == "play":
            plays.append(t.value)
        elif t.kind == "fmt":
            fmts.append(t.value)
        elif t.kind == "ncolors":
            where.append(Where("ncolors", None, t.value.lo, t.value.hi))
        elif t.kind == "days":
            where.append(Where("days", None, None, t.value[1], (t.value[0],)))
        prev = family

    # several values of one thing: the lines (or bars) of the chart
    colors = list(dict.fromkeys(colors))
    if len(colors) > 1:
        splits.append(Dim("colors", only=tuple(colors)))
    elif colors:
        where.append(Where("colors", values=(colors[0],)))
    ranks = sorted(set(ranks), key=RANKS.index)
    if ranks and say.get("playmore"):
        dims.append(Dim("rank"))
    elif len(ranks) > 1 and (ranks_vs or compare):
        splits.append(Dim("rank", only=tuple(ranks)))
    elif ranks:
        where.append(Where("rank", values=tuple(ranks)))
    if {w.values for w in where if w.name == "splash"} == {(True,), (False,)}:                       # "splashing vs not splashing"
        where = [w for w in where if w.name != "splash"]
        dims.append(Dim("splash"))
    if len(set(plays)) > 1:
        splits.append(Dim("play"))
    elif plays:
        where.append(Where("play", values=(plays[0],)))
    ks = list({k.text: k for k, _ in cards}.values())
    if len(ks) > 1 and (compare or any(how == "vs" for _, how in cards)):
        splits.append(Dim("cards", only=tuple(ks)))
    else:
        where += [Where("count", k, 1, None) for k in ks]
    where, again = _repeated(where)
    splits += [d for d in again if d.name == "has"]
    dims += [d for d in again if d.name != "has"]
    fmt = _format(fmts, say.get("bo"), default_fmt, splits, v.events)

    if bare is not None and say.get("hand") in ("drawn", "opening") and dims == [Dim("count", bare)] and not splits and not cards:         # "win rate of commons when drawn"
        pool, list_cards, dims = bare, True, []
    if list_cards:
        nonland = Kind("cards", tuple(i for i, r in v.rows.items() if not r.get("is_land")))
        k = pool or nonland
        dims.insert(0, Dim("card", replace(k, ids=tuple(i for i in k.ids if not v.rows[i].get("is_basic")))))
    hand = say.get("hand", "")
    if list_cards and measure is None:
        measure = "winrate"
    if measure is None:
        measure = "share" if say.get("howmany") and not say.get("winish") and not say.get("best") and dims and not say.get("measure2") else "winrate"
    seen: list[Dim] = []
    for d in dims + splits:
        if d not in seen:
            seen.append(d)
    if seen and seen[0].name not in NUMERIC and seen[0].name != "card" and len(seen) > 1 and seen[1].name in NUMERIC:
        seen[0], seen[1] = seen[1], seen[0]                       # numbers go along the axis, names become the lines
    if len(seen) > 1 and seen[0].name in ("has", "cards", "play", "splash") and seen[1].name in ("colors", "opp", "rank", "format", "ncolors"):
        seen[0], seen[1] = seen[1], seen[0]                       # two or three things to compare are the lines, not the axis
    if seen and len(seen) > 1 and seen[1].name == "card":
        seen[0], seen[1] = seen[1], seen[0]
    if seen and seen[0].name == "card" and len(seen) > 1:
        notes.append(f"A list of cards has one bar per card: “{dim_text(seen[1])}” was left out.")
        seen = seen[:1]
    if len(seen) > 2:
        notes.append(f"A chart shows two splits at most: “{', '.join(dim_text(d) for d in seen[2:])}” was left out.")
    axis, series = (seen + [None, None])[:2]
    if list_cards and not hand and measure == "winrate":
        hand = "drawn"
    hand = "" if hand == "deck" else hand
    one_card = any(w.name == "count" and w.kind and w.kind.card and w.lo == 1 for w in where)
    compared = any(d is not None and d.name == "cards" for d in (axis, series))
    if hand and not (one_card or list_cards or compared):
        notes.append("“When drawn” needs a card: it was left out.")
        hand = ""
    if hand and measure != "winrate":
        hand = ""
    if say.get("adjust") and measure != "winrate":
        notes.append("Only a win rate can be shown at equal player skill.")
    if say.get("loose"):
        unread += say["loose"]
    where = list({(w.name, w.kind, w.lo, w.hi, w.values): w for w in where}.values())
    if "picks" in say.get("other", ()) and not say.get("measure"):
        return None, unread
    if axis is None and not where and of is None and (unread or say["cues_left"] or measure == "winrate" and not say.get("measure") and not fmts):
        return None, unread                                       # (nothing but "win rate" and words that mean nothing here)
    if measure == "average" and of is None:
        measure = "winrate"
    return Query(measure, of, axis, series, tuple(where), fmt, hand, bool(say.get("adjust")) and measure == "winrate", bool(say.get("worst")), max(3, min(MAX_TOP, int(say.get("top", TOP))))), unread


def _repeated(where: list[Where]) -> tuple[list[Where], list[Dim]]:
    """Several conditions on one thing are a comparison: "with X vs without X", "2 color vs 3 color decks", "16 lands or 18 lands"."""
    groups: dict[tuple, list[Where]] = {}
    for w in where:
        groups.setdefault((w.name, w.kind) if (not w.values or w.values[0] in ("many", "few")) and w.name != "days" else (w,), []).append(w)
    out, dims = [], []
    for ws in groups.values():
        w = ws[0]
        if len(set(ws)) == 1:
            out.append(w)
        elif {x.values for x in ws} == {("many",), ("few",)}:                                   # "decks with few artifacts vs decks with many artifacts"
            dims.append(Dim(w.name, w.kind))
        elif any(x.values for x in ws):
            out += list(dict.fromkeys(ws))
        elif w.name == "count" and any(x.lo == 0 and x.hi == 0 for x in ws) and any(x.lo == 1 and x.hi is None for x in ws):
            dims.append(Dim("has", w.kind))
        else:
            dims.append(Dim(w.name, w.kind))
            los, his = [x.lo for x in ws], [x.hi for x in ws]
            out.append(replace(w, lo=None if None in los else min(los), hi=None if None in his else max(his)))
    return out, dims


def _format(fmts: list[str], bo: str | None, default: str, splits: list[Dim], events: tuple[str, ...] = ()) -> str:
    side = "draft" if default in ("premier", "trad") else "sealed"
    want: list[str] = []
    for f in dict.fromkeys(fmts):
        if f == "sealed":
            f = bo or (default if default in ("bo1", "bo3") else "bo3" if events and "Sealed" not in events else "bo1")
        elif f == "premier" and bo == "bo3":
            f = "trad"
        want.append(f)
    if not want and bo:
        want = [{"draft": {"bo1": "premier", "bo3": "trad"}, "sealed": {"bo1": "bo1", "bo3": "bo3"}}[side][bo]]
    want = list(dict.fromkeys(want))
    if len(want) > 1:
        splits.append(Dim("format", only=tuple(want)))
        return "all"
    return want[0] if want else default


# ------------------------------------------------------------------------------------------------ query -> sentence
def dim_text(d: Dim) -> str:
    if d.name == "count":
        return f"copies of {_q(d.kind)}" if d.kind.card else f"number of {d.kind.text}"
    if d.name == "has":
        return f"with and without {_q(d.kind)}"
    if d.name == "card":
        return d.kind.text
    if d.name == "cards":
        return " vs ".join(_q(k) for k in d.only)
    if d.only and d.name == "colors":
        return " vs ".join(f"{colors_text(c)} decks" for c in d.only)
    if d.only and d.name == "rank":
        return " vs ".join(d.only)
    if d.only and d.name == "format":
        return " vs ".join(FORMATS[f][0] for f in d.only)
    return DIM_TEXT[d.name]


def _q(k: Kind) -> str:
    return f'"{k.text}"' if k.quote else k.text


def colors_text(c: tuple[str, str]) -> str:
    how, letters = c
    return f"mono {COLOR_NAME[letters]}" if how == "mono" else COLOR_NAME[letters] if how == "has" else letters


def where_text(w: Where) -> str:
    """The condition after "decks" / "games"."""
    r = range_text(w.lo, w.hi) if w.lo is not None or w.hi is not None else ""
    if w.name == "count":
        if w.values:
            return f"with {w.values[0]} {w.kind.text}"
        if w.lo == 0 and w.hi == 0:
            return f"without {_q(w.kind)}"
        if w.lo == 1 and w.hi is None and w.kind.card:
            return f"with {_q(w.kind)}"
        return f"with {r} copies of {_q(w.kind)}" if w.kind.card else f"with {r} {w.kind.text}"
    if w.name == "colors":
        return f"in {colors_text(w.values[0])} decks"
    if w.name == "opp":
        return f"against {colors_text(w.values[0])} decks"
    if w.name == "rank":
        return f"at {' and '.join(w.values)}"
    if w.name == "play":
        return "on the play" if w.values[0] else "on the draw"
    if w.name == "splash":
        return "with a splash" if w.values[0] else "without a splash"
    if w.name == "ncolors":
        return f"with {r} colors"
    if w.name == "days":
        return f"in the {w.values[0]} {w.hi:g} days"
    if w.name == "skill":
        if w.values:
            return "for good players" if w.values[0] == "many" else "for weak players"
        pct = replace(w, lo=None if w.lo is None else round(100 * w.lo, 1), hi=None if w.hi is None else round(100 * w.hi, 1))
        return f"with player skill {range_text(pct.lo, pct.hi)}"
    if w.values:
        word = {"many": "high", "few": "low"}.get(w.values[0], w.values[0]) if w.name == "mv" else w.values[0]
        return f"with {word} {DIM_TEXT[w.name]}"
    return {"turns": f"with {r} turns", "mulligans": f"with {r} mulligans", "size": f"with {r} cards", "mv": f"with average mana value {r}"}[w.name]


_ORDER = ("count", "colors", "ncolors", "splash", "size", "mv", "opp", "rank", "play", "turns", "mulligans", "skill", "days")


def _sorted(where) -> list[Where]:
    return sorted(where, key=lambda w: (_ORDER.index(w.name), w.lo == 0 and w.hi == 0, w.kind is not None and not w.kind.card))


def conditions(where) -> list[str]:
    """The conditions in words, those with "with" joined: ["with Locutus and 8 or more artifacts", "in WB decks"]."""
    out: list[str] = []
    for w in _sorted(where):
        t = where_text(w)
        if out and t.startswith("with") and out[-1].startswith("with"):
            out[-1] += " and " + (t if t.startswith("without") else t.removeprefix("with "))
        else:
            out.append(t)
    return out


def per_game(q: Query) -> bool:
    """Whether a share is of games, not of decks: something in the question changes from game to game."""
    return q.measure == "share" and any(x is not None and x.name in ("turns", "play", "mulligans", "opp") for x in (*q.where, q.axis, q.series))


def describe(q: Query) -> str:
    """The query as a sentence that reads back into it."""
    conds = conditions(q.where)
    hand = {"drawn": "when drawn", "opening": "in the opening hand", "": ""}[q.hand]
    what = {"winrate": "win rate", "share": "share of games" if per_game(q) else "share of decks", "turns": "average game length", "mulligans": "mulligan rate"}.get(q.measure) or (
        "average mana value" if q.of and q.of.name == "mv" else f"average number of {q.of.kind.text}" if q.of else "")
    if q.axis is not None and q.axis.name == "card":
        adj = "worst" if q.worst else "most played" if q.measure == "share" else "best"
        s = f"{adj} {q.top} {q.axis.kind.text}"
        if q.measure == "winrate":
            s += f" by win rate {hand or 'when in the deck'}"
        parts = [s, *conds]
    else:
        deck_colors = next((w for w in q.where if w.name == "colors"), None)
        if q.measure == "share" and deck_colors is not None and not per_game(q):                              # "share of UR decks with Locutus"
            what = f"share of {colors_text(deck_colors.values[0])} decks"
            conds.remove(where_text(deck_colors))
        parts = [what]
        if conds and conds[0].startswith("with") and q.measure != "share":
            parts.append("of decks")
        parts += conds
        if hand:
            parts.append(hand)
        if q.axis is not None:
            comparing = q.axis.name in ("has", "cards") or q.axis.only
            if q.axis.name == "cards" and not conds:
                parts = [what + " of", dim_text(q.axis)]
            else:
                parts.append((", comparing " if conds else "of decks " if q.axis.name == "has" else "") + dim_text(q.axis) if comparing else "by " + dim_text(q.axis))
        if q.series is not None:
            parts.append((", comparing " if q.series.only or q.series.name == "has" else ", split by ") + dim_text(q.series))
    s = " ".join(parts).replace(" ,", ",")
    named = any(d is not None and d.name == "format" and d.only for d in (q.axis, q.series))
    s += "" if named else f", in {FORMATS[q.fmt][0]}"
    return s + (", at equal player skill" if q.adjust else "")
