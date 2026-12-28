"""App home, constants."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path


def _app_home() -> Path:
    env = os.environ.get("SEALED_LAB_HOME")
    if env:
        return Path(env)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "sealed_lab"
    return Path.home() / ".sealed_lab"


PROJECT_URL = "https://github.com/DuckPato/sealed_lab"


def user_agent() -> str:
    """What the app sends as User-Agent to Scryfall, 17Lands' file list and GitHub: name, version and where to find the project
    (Scryfall asks API users to identify their app)."""
    from sealed_lab import __version__

    return f"sealed_lab/{__version__} (+{PROJECT_URL})"


def app_home() -> Path:
    """Resolve the app home at call time (so tests can monkeypatch SEALED_LAB_HOME)."""
    return _app_home()


def __getattr__(name: str):
    # `config.APP_HOME` is resolved lazily so that tests (and the GUI) can change SEALED_LAB_HOME at runtime.
    if name == "APP_HOME":
        return _app_home()
    raise AttributeError(name)

FORMAT_EVENTS: dict[str, set[str]] = {
    "draft": {"PremierDraft", "TradDraft", "QuickDraft", "PickTwoDraft", "PickTwoTradDraft"},
    "bo1": {"Sealed"},
    "bo3": {"TradSealed"},
}

# The draft stage's standard data is PremierDraft + TradDraft; every other draft event (PickTwo, QuickDraft ...) is an EXTRA draft
# event, which the model keeps only if it passes its hold-out test (model/pipeline.py, component "extra_draft").
CORE_DRAFT_EVENTS: tuple[str, ...] = ("PremierDraft", "TradDraft")
EXTRA_DRAFT_EVENTS: tuple[str, ...] = ("PickTwoDraft", "PickTwoTradDraft", "QuickDraft")      # the ones the folder scan registers

# Competitive Arena events, by their 17Lands names.  They arrive inside a Combined file (TRK on) or, if 17Lands publishes one, as a file
# of their own.  The Sealed ones are never in a model: they are stored as EXTRA_SEALED_FMT ("bo1x") for Deck Search and the Format
# Explorer (decks and opponents differ from the Sealed queue; two hold-out tests failed).  The draft ones are extra draft events: the
# model keeps them only if they pass the extra-draft hold-out test, like PickTwo / QuickDraft (ContenderDraft was tested and left out).
COMPETITIVE_SEALED_EVENTS: tuple[str, ...] = ("ArenaDirect_Sealed", "QualifierPlayInSealed", "QualifierPlayInTradSealed",
                                              "Qualifier_D1_Sealed", "Qualifier_D2_Sealed")
COMPETITIVE_DRAFT_EVENTS: tuple[str, ...] = ("ContenderDraft", "LimitedChampionshipQualifier_Draft1", "LimitedChampionshipQualifier_Draft2")
# Best-of-three events whose name does not say "Trad": the Qualifier Weekend days play Bo3 matches.
BO3_EVENT_NAMES: frozenset[str] = frozenset({"Qualifier_D1_Sealed", "Qualifier_D2_Sealed"})
# The model format of the best-of-one ones (docs/competitive_sealed/RESULT_2.md, model/competitive.py): a model of their own for the Deck
# Builder, in sets with enough of these games.  They still enter no other model.
COMPETITIVE_FMT = "bo1c"
COMPETITIVE_BO1_EVENTS: tuple[str, ...] = tuple(e for e in COMPETITIVE_SEALED_EVENTS if "trad" not in e.lower() and e not in BO3_EVENT_NAMES)


def is_bo3_event(event: str | None) -> bool:
    """Bo3 events count matches: 17Lands' Traditional events and the Qualifier Weekend days."""
    return bool(event) and (event in BO3_EVENT_NAMES or "trad" in event.lower())

RUN_RULES: dict[str, tuple[int, int]] = {"bo1": (7, 3), "bo3": (4, 2), "dbo1": (7, 3), "dbo3": (4, 2), "bo1c": (7, 2)}      # ("bo1c": Arena Direct's; a Qualifier Play-In ends at 6 wins)

# Draft TARGET formats of the model (docs/draft_mode/RULE.md; behind `pipeline.calculate(draft_formats=True)`): `dbo1` = the games of
# event type PremierDraft (Bo1, Arena's hand smoother), `dbo3` = TradDraft (Bo3, plain shuffle).  Other draft events are no target.
DRAFT_FORMAT_EVENT: dict[str, str] = {"dbo1": "PremierDraft", "dbo3": "TradDraft"}
DRAFT_FORMATS: tuple[str, ...] = ("dbo3", "dbo1")          # model order, as FMT_ORDER (Bo3 first)


def is_draft_format(fmt: str) -> bool:
    """True for a draft TARGET format of the model ("dbo1" / "dbo3"), False for the Sealed formats (and the draft prior stage)."""
    return fmt in DRAFT_FORMAT_EVENT


def is_competitive_bo1(event: str | None) -> bool:
    """A best-of-one competitive Sealed event, by its 17Lands name ("ArenaDirect_Sealed") or Arena's own ("ArenaDirect_TRK_Play_Sealed_...")."""
    low = (event or "").lower()
    return low.startswith(("arenadirect", "qualifierplayin")) and "sealed" in low and "trad" not in low and "bo3" not in low


def is_sealed_queue(fmt: str) -> bool:
    """The two regular Sealed queues ("bo1" / "bo3"): what the reports, rates and cross-set statistics are about.  False for the draft
    formats and for the competitive events ("bo1c"), which only have a model for the Deck Builder."""
    return fmt in ("bo1", "bo3")


def is_bo3_format(fmt: str) -> bool:
    """Best-of-three queues: Traditional Sealed ("bo3") and Traditional Draft ("dbo3")."""
    return fmt in ("bo3", "dbo3")

BASICS: dict[str, str] = {
    "Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G",
    "Wastes": "",
    "Snow-Covered Plains": "W", "Snow-Covered Island": "U", "Snow-Covered Swamp": "B",
    "Snow-Covered Mountain": "R", "Snow-Covered Forest": "G", "Snow-Covered Wastes": "",
}

COLORS = "WUBRG"

GAME_META_COLUMNS = [
    "expansion", "event_type", "draft_id", "draft_time", "game_time", "build_index", "match_number",
    "game_number", "rank", "opp_rank", "main_colors", "splash_colors", "on_play", "num_mulligans",
    "opp_num_mulligans", "opp_colors", "num_turns", "won", "user_n_games_bucket",
    "user_game_win_rate_bucket",
]

FILE_NAME_RE = re.compile(
    r"(game|draft|replay)_data_public\.([A-Za-z0-9]+)\.([A-Za-z0-9]+)\.csv(\.gz)?$", re.IGNORECASE
)


def event_format(event: str | None) -> str | None:
    """Map a 17lands event type to 'draft' | 'bo1' | 'bo3'."""
    if not event:
        return None
    for fmt, events in FORMAT_EVENTS.items():
        if event in events:
            return fmt
    low = event.lower()
    if "sealed" in low and "trad" in low:
        return "bo3"
    if "sealed" in low:
        return "bo1"
    return "draft"


# 17Lands' "Combined" files (from TRK on): `PremierDraftCombined` = PremierDraft + ContenderDraft, `SealedCombined` = Sealed +
# ArenaDirect_Sealed + QualifierPlayInSealed, one row per game with its real event in `event_type`.  The app files them under the
# event they extend (so a Combined file replaces the plain one and the games are never counted twice) and reads each row's own
# event: the extra draft events go through the extra-draft hold-out test like PickTwo / QuickDraft, and the other Sealed events
# are kept out of the model (their decks and opponents differ from the Sealed queue; two hold-out tests failed).
# Those other Sealed events are not dropped: they are stored with the format EXTRA_SEALED_FMT ("bo1x") so Deck Search and the Format
# Explorer can show them as their own events.  "bo1x" is NOT a model format: two hold-out tests showed they make the models worse,
# `ingest.corpus.load_corpus` hides them by default and no model, rate or report reads them (see tests/test_combined_files.py).
EXTRA_SEALED_FMT = "bo1x"
EXTRA_SEALED_LABEL = "Arena Direct / Qualifier Sealed"
COMBINED_SUFFIX = "Combined"
_KNOWN_EVENTS = frozenset().union(*FORMAT_EVENTS.values())


def canonical_event(event: str | None) -> str | None:
    """The event a file belongs to: `PremierDraftCombined` -> `PremierDraft`, `SealedCombined` -> `Sealed` (any known event +
    "Combined"); every other name unchanged."""
    if event and event.endswith(COMBINED_SUFFIX) and event[:-len(COMBINED_SUFFIX)] in _KNOWN_EVENTS:
        return event[:-len(COMBINED_SUFFIX)]
    return event


def is_combined_event(event: str | None) -> bool:
    """True for a 17Lands Combined event name (`PremierDraftCombined`, `SealedCombined` ...)."""
    return bool(event) and canonical_event(event) != event


def is_combined_file(path) -> bool:
    """True when a data file's name is a 17Lands Combined file (`game_data_public.TRK.SealedCombined.csv.gz`)."""
    m = FILE_NAME_RE.search(Path(str(path)).name)
    return bool(m) and is_combined_event(m.group(3))


def combined_keeps(row_event: str | None, file_event: str) -> bool:
    """Whether a row of a Combined file is used: every draft event of a draft file (the extra ones are tested by the pipeline),
    only the file's own event for Sealed."""
    if not row_event:
        return True
    if event_format(file_event) == "draft":
        return event_format(row_event) == "draft"
    return row_event == file_event


# Themed Sealed events: Arena events played in the Sealed queue whose pools are built differently from normal boosters (college-themed
# pools, clan-themed packs, pair-themed pools).  How a pool is built decides what the cards do, so these games are left out of EVERY
# part of the app (models, reports, Deck Search, Format Explorer, Pool Trainer): the ingest drops the rows of the file whose
# `draft_time` day is inside the window (inclusive); rows of the same file outside it are kept, so a later file with normal games
# still works.  Keyed by (set code, canonical file event).  Change a window or add an event and the shards of that set and event are
# ingested again from their source file (`themed_version`), so existing homes pick it up with their next calculation.
@dataclass(frozen=True)
class ThemedSealed:
    set_code: str
    event: str            # canonical file event ("Sealed")
    name: str
    first: date           # first day (inclusive), by the game's draft_time date
    last: date            # last day (inclusive)
    source: str

    def version(self) -> str:
        """Short stable version of this entry (name and window)."""
        return hashlib.sha1(f"{self.set_code}|{self.event}|{self.name}|{self.first}|{self.last}".encode()).hexdigest()[:10]

    def dates_text(self) -> str:
        """"Apr 21 - May 15, 2026" (the year after each date when the window spans two years)."""
        a, b = self.first, self.last
        if a.year == b.year:
            return f"{a.strftime('%b')} {a.day} - {b.strftime('%b')} {b.day}, {b.year}"
        return f"{a.strftime('%b')} {a.day}, {a.year} - {b.strftime('%b')} {b.day}, {b.year}"


THEMED_SEALED: dict[tuple[str, str], ThemedSealed] = {
    (t.set_code, t.event): t for t in (
        ThemedSealed("SOS", "Sealed", "Factionalized Sealed (college-themed pools)", date(2026, 4, 21), date(2026, 5, 15),
                     "https://magic.wizards.com/en/news/mtg-arena/secrets-of-strixhaven-event-schedule"),
        ThemedSealed("TDM", "Sealed", "Clan Sealed (clan-themed packs)", date(2025, 4, 8), date(2025, 5, 12),
                     "https://magic.wizards.com/en/news/mtg-arena/tarkir-dragonstorm-clan-sealed"),
        ThemedSealed("ECL", "Sealed", "themed Sealed (pair-themed pools)", date(2026, 1, 20), date(2026, 2, 13),
                     "17Lands data: every pool concentrated in one of five fixed pairs"),
    )
}


def themed_sealed(set_code: str | None, event: str | None) -> ThemedSealed | None:
    """The themed Sealed event of (set, file event) whose games are left out, or None.  A Combined event name counts as the event it extends."""
    if not set_code or not event:
        return None
    return THEMED_SEALED.get((set_code.upper(), canonical_event(event) or event))


def themed_table_version() -> str:
    """Version of the whole themed table."""
    return hashlib.sha1("|".join(sorted(t.version() for t in THEMED_SEALED.values())).encode()).hexdigest()[:10]


def themed_version(set_code: str | None, event: str | None) -> str | None:
    """Version of the themed table entry of (set, event); None when there is none (or when the set or the event is unknown, as in a
    shard meta written without them: such a shard is never re-ingested for this)."""
    t = themed_sealed(set_code, event)
    return t.version() if t else None


def themed_notes(left_out: list[dict]) -> list[str]:
    """Plain lines for the Sets tab: "Left out: 42,403 Sealed Best of 1 games of Factionalized Sealed (Apr 21 - May 15, 2026): themed
    pools, not regular Sealed."  `left_out` = the manifest's audit entries (name, dates, fmt, games, pools)."""
    out = []
    for d in left_out or []:
        if not d.get("games"):
            continue
        bo = "Best of 3" if d.get("fmt") == "bo3" else "Best of 1"
        short = str(d["name"]).split(" (")[0]
        out.append(f"Left out: {int(d['games']):,} Sealed {bo} games of {short} ({d['dates']}): themed pools, not regular Sealed.")
    return out


def is_extra_draft_event(event: str | None) -> bool:
    """True for a draft event outside the standard draft data (PremierDraft / TradDraft)."""
    return bool(event) and event_format(event) == "draft" and event not in CORE_DRAFT_EVENTS


# Hand/draw regimes of the mana simulator (see model/manasim.py): how Arena shuffles in each queue.
#   random : best-of-three ("Trad") queues - a plain random shuffle, the real keep rule only
#   hand   : best-of-one draft queues (Premier / Quick / Pick-Two) - the Arena hand smoother
#            and the best-of-one competitive Sealed events: their kept hands and later draws match Premier Draft's, not the Sealed queue's
#            (17Lands' FRA and TRK files, 17-land decks: 21.7% / 57.7% / 20.2% of kept sevens have 2 / 3 / 4 lands; Premier 21.6 / 57.8 / 20.2,
#            Sealed 17.6 / 66.1 / 16.3)
#   sealed : the best-of-one Sealed queue - hand smoother plus land-balanced draws
REGIMES = ("random", "hand", "sealed")


def event_regime(event: str | None) -> str:
    """Hand/draw regime of a 17lands event type. Unknown Trad events are random, other unknown events smoothed Bo1."""
    if not event:
        return "random"
    low = event.lower()
    if "trad" in low or event in BO3_EVENT_NAMES:
        return "random"
    if event in COMPETITIVE_BO1_EVENTS:
        return "hand"
    if "sealed" in low:
        return "sealed"
    return "hand"


def format_regime(fmt: str) -> str:
    """Regime of the model format: bo3 -> random, bo1 -> sealed, draft (dbo1: Premier) -> hand, dbo3 (Traditional draft) -> random,
    bo1c (Arena Direct / Qualifier) -> hand."""
    return {"bo3": "random", "dbo3": "random", "bo1": "sealed"}.get(fmt, "hand")


def sets_dir() -> Path:
    return app_home() / "sets"


SET_CODE_RE = re.compile(r"[A-Z0-9]{2,8}")


def valid_set_code(code) -> str | None:
    """The upper-cased set code if it is 2-8 ASCII letters/digits (no separators, dots, colons), else None.

    Set codes come from file contents (an `expansion` column, Scryfall JSON) and become folder names, so they are validated."""
    if not isinstance(code, str):
        return None
    c = code.strip().upper()
    return c if SET_CODE_RE.fullmatch(c) and c.isascii() else None


def set_dir(set_code: str) -> Path:
    code = valid_set_code(set_code)
    if code is None:
        raise ValueError(f"invalid set code: {set_code!r}")
    return sets_dir() / code


def corpus_dir(set_code: str) -> Path:
    return set_dir(set_code) / "corpus"


def model_dir(set_code: str) -> Path:
    return set_dir(set_code) / "model"


def cache_dir(set_code: str) -> Path:
    return set_dir(set_code) / "cache"


def ensure_set_dirs(set_code: str) -> Path:
    d = set_dir(set_code)
    for sub in ("corpus", "model", "cache"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d
